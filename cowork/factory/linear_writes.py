"""Approve each visible Linear write in Cowork and bind the user's decision to its exact target."""

import asyncio
import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Event
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import CodeProject
from cowork.coding.redaction import redact_text
from cowork.factory.ask_answers import AskError, LinearTicketAnswer, ReachesPeopleAnswer, invalid_answer
from cowork.factory.ask_broker import (
    HOLD_LOST, call_cancel_reason, get_ask_broker, record_opening_in_transaction, settle_in_transaction,
    withdraw_in_transaction,
)
from cowork.factory.ask_records import Ask, Grant, ask_from_row
from cowork.factory.connector_reads import LINEAR_CONNECTION_MISSING, LINEAR_TEAM_MISSING
from cowork.factory.contract import (
    ASK_USER_TIMEOUT_SECONDS, DIALOG_PROMPT_GRACE_SECONDS, LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL,
)
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import AskReturned, AskReturnedData
from cowork.factory.handoffs import (
    approved_start_draft, current_flow_session, latest_writer_plan, signed_draft_in_transaction,
)
from cowork.factory.library import LibraryError, read_user_story_in_transaction, save_note_text_in_transaction
from cowork.factory.library_linear_markdown import (
    escape_text, inline_references, parse_page, replace_spans, shown_text,
)
from cowork.factory.linear_contracts import (
    LINEAR_DECISIONS, LINEAR_DESCRIPTION_MAX_CHARS, LINEAR_TITLE_MAX_CHARS, LinearBinding, LinearCard, LinearChange,
    LinearCreateInput, LinearDraft, LinearPart, LinearPartsCard, LinearRefusal, LinearTextChange, LinearTicketCard,
    LinearUpdateCard, LinearUpdateInput,
)
from cowork.factory.mcp_questions import QuestionRequest, RecentCancellations
from cowork.factory.models import AskRow, FactoryEventRow, LibraryPageRow, LinearWriteReceipt
from cowork.factory.notifier import notifier_for
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.user_story import signed_story_version, ticket_edit_saved
from cowork.factory.work_item_contracts import Part, SourceLink, WorkItem
from cowork.factory.work_item_lock import linear_write_lock, work_item_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import (
    publish_library_page_after_commit, read_transaction, write_transaction, writer_lock,
)
from cowork.services.projects import ProjectNotFoundError

#: How long before the harness's own limit a call stops waiting for the person. An approval in the last second still
#: has this long to reach Linear, as a draft PR's push has (``draft_prs.PUSH_ALLOWANCE_SECONDS``).
WRITE_ALLOWANCE_SECONDS = 30
#: Why a newer request withdrew the card, in the engine's own words.
_SUPERSEDED = "Superseded by a newer request"
#: How an image's address starts when the image isn't a file on this computer: it is on the web, or the address holds
#: the image's own bytes.
_NOT_LOCAL = ("https:", "http:", "data:")
_CARD: TypeAdapter[LinearCard] = TypeAdapter(LinearCard)


def _binding(row: AskRow) -> LinearBinding:
    return LinearBinding.model_validate(row.linear_binding)


def _bind(*, db: Session, row: AskRow, **changes: object) -> None:
    row.linear_binding = _binding(row).model_copy(update=changes).model_dump(mode="json")
    db.add(row)


def _same_write(*, row: AskRow, card: LinearCard) -> bool:
    """Whether the row's card asks for the same change. The team's name and the text the person published are no part
    of what an agent asks for. Neither is a ticket's text: its description follows the User story, and its title can be
    the person's own (``_ticket_title``), while the fingerprint holds the title the agent asked for. The sub-issues keep
    the priority their card opened with."""
    ignored = {"team_name", "published"}
    if card.kind == "ticket":
        ignored |= {"title", "description", "story_version", "replaces_story"}
    elif card.kind == "sub_issues":
        ignored.add("priority")
    return _CARD.validate_python(row.linear_write).model_dump(exclude=ignored) == card.model_dump(exclude=ignored)


def _connection(*, db: Session, project_id: str) -> tuple[CodeProject, str, str]:
    """The Project with the one Linear connection and team its writes go through."""
    try:
        project, team = connector_read_scope_in_session(session=db, project_id=project_id)
    except ProjectNotFoundError:
        raise LinearRefusal("not_allowed") from None
    except ValueError:
        raise LinearRefusal("out_of_scope") from None
    names = {conn.name for conn in project.connections if conn.provider == "linear"}
    if len(names) > 1:
        raise LinearRefusal("connection_ambiguous")
    if not names:
        raise LinearRefusal(LINEAR_CONNECTION_MISSING)
    if not team:
        raise LinearRefusal(LINEAR_TEAM_MISSING)
    return project, names.pop(), team


def _out_of_date(*, db: Session, row: AskRow) -> bool:
    """Whether the card names a team, a connection, a ticket priority or a version of the User story that has changed
    since. A ticket's card follows its User story, so it falls behind only when it can't show the new text
    (``refresh_ticket_story_in_transaction``)."""
    assert row.work_item_id is not None
    binding = _binding(row)
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=row.user_id, work_item_id=row.work_item_id)
        _, connection, team = _connection(db=db, project_id=row.project_id)
    except (WorkItemNotFound, LinearRefusal):
        return True
    if (connection, team) != (binding.connection, binding.team):
        return True
    if row.linear_write["kind"] != "ticket":
        return False
    story = read_user_story_in_transaction(session=db, item=item)
    return story is None or (item.priority, story.version) != (binding.priority, binding.story_version)


def _edited(answer: LinearTicketAnswer) -> LinearDraft:
    """The person's text, when the card can show all of it. A blank description is refused with the rest, since the
    text becomes the User story too."""
    try:
        draft = LinearDraft(title=answer.title, description=answer.description)
    except ValidationError:
        draft = None
    if draft is None or not draft.description.strip() or _hidden_text(draft) is not None:
        raise AskError(status_code=422, body={"reason": "linear_text_refused"})
    return draft


def _save_ticket_edit(*, db: Session, row: AskRow, draft: LinearDraft) -> None:
    """Save the description the person edited on the ticket's card as the next version of the User story, by them and
    under the card's own id, in the answer's write. The save puts that version on the card and its binding
    (``refresh_ticket_story_in_transaction``). A page that can't take it refuses the answer with 409 and the
    ``LibraryError`` code (``contract.START_DRAFT_SIGN_OFF_REFUSALS``), and the card stays open."""
    item = get_work_item_in_transaction(session=db, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    assert item.notes_page_id is not None
    try:
        save_note_text_in_transaction(
            session=db, owner_user_id=row.user_id, page_id=item.notes_page_id, markdown=draft.description,
            base_version=_binding(row).story_version, save_id=row.ask_id,
        )
    except LibraryError as error:
        raise AskError(status_code=409, body={"reason": error.code}) from None
    publish_library_page_after_commit(session=db, page_id=item.notes_page_id)


def answer_linear(*, db: Session, row: AskRow, body: object) -> None:
    """Record the window's answer, with the ticket's text as the person approved it. A tab's allow can't write it."""
    if row.kind != "reaches_people" or not row.linear_binding or row.secret or "inbox" not in row.answerable_in:
        raise invalid_answer()
    kind = row.linear_write["kind"]
    edits = kind == "ticket" and isinstance(body, dict) and body.get("decision") == "allow_once"
    try:
        answer = (LinearTicketAnswer if edits else ReachesPeopleAnswer).model_validate(body)
    except ValidationError:
        raise invalid_answer() from None
    if answer.decision not in ("allow_once", "deny") or "note" in answer.model_fields_set:
        raise invalid_answer()
    if answer.decision == "allow_once":
        if _out_of_date(db=db, row=row):
            # The card stays open, with the person's edits still in it.
            raise AskError(status_code=409, body={"reason": "linear_changed"})
        if isinstance(answer, LinearTicketAnswer):
            if answer.story_version != _binding(row).story_version:
                # The person read a version of the User story that the card has moved on from.
                raise AskError(status_code=409, body={"reason": "linear_changed"})
            draft = _edited(answer)
            if draft.description != row.linear_write["description"]:
                _save_ticket_edit(db=db, row=row, draft=draft)
            row.linear_write = {**row.linear_write, "published": draft.model_dump()}
    decision = LINEAR_DECISIONS[kind] if answer.decision == "allow_once" else "not_now"
    settle_in_transaction(session=db, row=row, decision=decision, source="window", answered_in="inbox")


def _open_ticket_cards(*, db: Session, work_item_id: str) -> Sequence[AskRow]:
    return db.exec(select(AskRow).where(
        AskRow.work_item_id == work_item_id, AskRow.state == "open",
        col(AskRow.linear_write)["kind"].as_string() == "ticket",
    )).all()


def refresh_ticket_priority_in_transaction(*, db: Session, work_item_id: str, priority: int) -> None:
    """Keep the open ticket card on the work item's priority, which its Create sends."""
    for row in _open_ticket_cards(db=db, work_item_id=work_item_id):
        row.linear_write = {**row.linear_write, "priority": priority}
        _bind(db=db, row=row, priority=priority)


@dataclass(frozen=True)
class _TicketText:
    """The description a ticket's card shows, the version of the User story it was read at, and whether an edit of it
    takes other text off that page. The names are the card's own (``LinearTicketCard``)."""

    description: str
    story_version: int
    replaces_story: bool


def _ticket_text(*, db: Session, item: WorkItem) -> _TicketText:
    """The ticket's description: the User story as it stands, without the characters that show nothing on a card.

    A plan signed off before the sign-off saved it as the User story is there among other text, so its ticket takes
    the draft the person signed, until an edit they make on the card is saved as the User story. That save replaces the
    other text, which ``replaces_story`` says. A text the card can't show whole refuses with what to do about it."""
    story = read_user_story_in_transaction(session=db, item=item)
    if story is None:
        raise LinearRefusal("not_allowed: the work item has no User story")
    text, replaces_story = story.markdown, False
    if (signed_story_version(session=db, work_item_id=item.id) is None
            and not ticket_edit_saved(session=db, work_item_id=item.id, page_id=story.page_id)):
        signed = signed_draft_in_transaction(session=db, item=item)
        if signed is None:
            raise LinearRefusal("not_allowed")
        text, replaces_story = signed.draft, signed.draft != story.markdown
    text = strip_hidden_characters(text=text)
    if len(text) > LINEAR_DESCRIPTION_MAX_CHARS:
        raise LinearRefusal(f"invalid_argument: the User story holds {len(text):,} characters, and a Linear description "
                            f"takes at most {LINEAR_DESCRIPTION_MAX_CHARS:,}. Ask the person to shorten it.")
    if (line := _hidden_line(text)) is not None:
        raise LinearRefusal(f"invalid_argument: the User story, line {line} holds text that looks like a credential, "
                            "which the card can't show in full. Ask the person to take it out of the User story.")
    return _TicketText(description=text, story_version=story.version, replaces_story=replaces_story)


def _ticket_title(*, db: Session, item: WorkItem, asked: str) -> str:
    """The title a new ticket card opens with: the one the person last approved for the same request, or the one the
    agent asks for when they approved none. A request with another title is another proposal, so its card shows that
    title. An approved card here made no ticket, since a work item that has one opens no card
    (``_authorize_ticket``)."""
    row = db.exec(select(AskRow).where(
        AskRow.work_item_id == item.id, AskRow.decision == "create_ticket",
        col(AskRow.linear_binding)["fingerprint"].as_string() == _request_fingerprint(LinearCreateInput(title=asked)),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()
    published = LinearTicketCard.model_validate(row.linear_write).published if row is not None else None
    return published.title if published is not None else asked


def refresh_ticket_story_in_transaction(*, db: Session, page: LibraryPageRow) -> None:
    """Put the User story's new head on its work item's open ticket card, in the write that saved it, so its Create
    sends the text the person reads. A head the card can't show leaves the card as it was, and its Create then answers
    ``linear_changed`` (``_out_of_date``)."""
    if page.work_item_id is None:
        return
    rows = _open_ticket_cards(db=db, work_item_id=page.work_item_id)
    if not rows:
        return
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=page.owner_user_id, work_item_id=page.work_item_id)
        text = _ticket_text(db=db, item=item)
    except (WorkItemNotFound, LinearRefusal):
        return
    for row in rows:
        card = LinearTicketCard.model_validate(row.linear_write).model_copy(update=asdict(text))
        row.linear_write = card.model_dump(mode="json")
        _bind(db=db, row=row, story_version=text.story_version)


@dataclass(frozen=True)
class _Target:
    item: WorkItem
    project: CodeProject
    connection: str
    team: str


@dataclass(frozen=True)
class _Preview:
    """What a card shows from Linear, read before the writer transaction that opens it."""

    connection: str
    team: str
    team_name: str | None
    changes: list[LinearChange] = field(default_factory=list)
    description_digest: str | None = None


@dataclass(frozen=True)
class _Call:
    """One tool call that waits for the person."""

    id: str
    expires: datetime
    cancelled: Event


def _target(*, db: Session, scope: SessionScope, session_id: str) -> _Target:
    # The permission hook opens a card without asking which tools the agent is offered, so a sub-session's write is
    # refused here too.
    if not scope.work_item_id or scope.flow_agent == "sub_session":
        raise LinearRefusal("not_allowed")
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)
    except WorkItemNotFound:
        raise LinearRefusal("not_allowed") from None
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    if (not launch or launch.seq != scope.launch_seq or launch.work_item_id != item.id
            or item.project_id != scope.project_id or item.state != "in_progress"
            or session_id not in item.session_ids):
        raise LinearRefusal("not_allowed")
    return _Target(item, *_connection(db=db, project_id=scope.project_id))


def _parent(item: WorkItem) -> str | None:
    return next((source.ref for source in item.sources if source.provider == "linear"), None)


def _authorize_update(*, target: _Target, args: LinearUpdateInput) -> None:
    allowed = {source.ref.casefold() for source in target.item.sources if source.provider == "linear"}
    allowed.update(part.ticket_ref.casefold() for part in target.item.parts if part.ticket_ref)
    if args.issue.casefold() not in allowed:
        raise LinearRefusal("not_allowed")


def preview_write(*, session_id: str, scope: SessionScope, tool_name: str, arguments: dict) -> _Preview | None:
    """Read what the card shows from Linear, outside the broker's writer transaction. A sub-issue shows its split's
    card, which is open already."""
    from cowork.factory.linear_provider import LinearProvider

    args = _arguments(tool_name=tool_name, arguments=arguments)
    if isinstance(args, LinearCreateInput) and args.parent is not None:
        return None
    with read_transaction(db_uri=scope.db_uri) as db:
        target = _target(db=db, scope=scope, session_id=session_id)
        if isinstance(args, LinearUpdateInput):
            _authorize_update(target=target, args=args)
        else:
            _authorize_ticket(db=db, target=target, scope=scope, session_id=session_id)
    with LinearProvider(project=target.project, connection=target.connection, team=target.team,
                        sources=target.item.sources) as provider:
        if isinstance(args, LinearCreateInput):
            return _Preview(target.connection, target.team, provider.team_name())
        update = provider.preview(args)
        return _Preview(target.connection, target.team, provider.team_name(), update.changes, update.description_digest)


def _arguments(*, tool_name: str, arguments: dict) -> LinearCreateInput | LinearUpdateInput:
    """The call's arguments. A hook brings them unread, so a bad one gets the reason the tool itself would give."""
    from cowork.factory.mcp_tools import invalid_argument_text

    models = {LINEAR_CREATE_TOOL: LinearCreateInput, LINEAR_UPDATE_TOOL: LinearUpdateInput}
    try:
        return models[tool_name].model_validate(arguments)
    except ValidationError as error:
        raise LinearRefusal(invalid_argument_text(error=error)) from None


def _authorize_ticket(*, db: Session, target: _Target, scope: SessionScope, session_id: str) -> None:
    item = target.item
    if (parent := _parent(item)) is not None:
        raise LinearRefusal(f"not_allowed: the work item already has {parent}")
    if (scope.flow_agent != "start_work" or item.flow_step != "start_work" or item.work_kind == "general"
            or item.agent_step != "create_ticket" or current_flow_session(session=db, item=item) != session_id
            or approved_start_draft(session=db, item=item, subject_session_id=session_id) is None):
        raise LinearRefusal("not_allowed")


def _part(*, part: Part, parent: str, item: WorkItem) -> LinearPart:
    """A part as its sub-issue. A behavior too long for a title keeps its whole text in the description."""
    repositories = ", ".join(next((repo.repo for repo in item.repositories if repo.resource_id == rid), rid)
                             for rid in part.repository_ids)
    description = f"Part {part.label} of {parent}. Repositories: {repositories}."
    title = behavior = strip_hidden_characters(text=part.behavior)
    if len(behavior) > LINEAR_TITLE_MAX_CHARS:
        title = f"{behavior[:LINEAR_TITLE_MAX_CHARS - 1].rstrip()}\u2026"
        description = f"{behavior}\n\n{description}"
    return LinearPart(label=part.label, title=title, description=description)


def _parts_card(*, db: Session, target: _Target, scope: SessionScope, session_id: str) -> tuple[LinearPartsCard, str]:
    """The approved split's card and the fingerprint its approval binds."""
    from cowork.factory.launch_frame import builds_a_part

    item = target.item
    parent = _parent(item)
    if (scope.flow_agent != "build" or item.flow_step != "build" or not parent
            or builds_a_part(session=db, session_id=session_id, item=item)
            or current_flow_session(session=db, item=item, same_part_as=session_id) != session_id):
        raise LinearRefusal("not_allowed")
    approval = latest_writer_plan(session=db, item=item, session_id=session_id)
    if (not approval or approval.state != "answered" or approval.decision != "approve_review_edits"
            or not approval.parts):
        raise LinearRefusal("not_allowed")
    # Only the approved proposal confers membership: a combine may have added unrelated Done parts.
    actual = {part.label: part for part in item.parts}
    parts = []
    for suggested in approval.parts:
        part = actual.get(suggested["label"])
        if not part or (part.behavior, part.repository_ids) != (suggested["behavior"], suggested["repository_ids"]):
            raise LinearRefusal("not_allowed")
        parts.append(_part(part=part, parent=parent, item=item))
    card = LinearPartsCard(team=target.team, priority=item.priority, parent=parent, parts=parts)
    return card, _fingerprint(LINEAR_CREATE_TOOL, approval.opened_seq)


def _fingerprint(tool_name: str, data: object) -> str:
    return hashlib.sha256(json.dumps([tool_name, data], ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def _request_fingerprint(args: LinearCreateInput | LinearUpdateInput) -> str:
    """What the agent asked for. A ticket's description is Cowork's, so two calls that differ only in theirs ask for the
    same ticket."""
    if isinstance(args, LinearUpdateInput):
        return _fingerprint(LINEAR_UPDATE_TOOL, args.model_dump())
    return _fingerprint(LINEAR_CREATE_TOOL, args.model_dump(exclude={"description"}))


def _texts(shown: LinearCard | LinearDraft) -> Iterator[tuple[str, str]]:
    """Each free text of a card, with the name the agent gave it."""
    if isinstance(shown, (LinearDraft, LinearTicketCard)):
        yield from (("title", shown.title), ("description", shown.description))
    elif isinstance(shown, LinearPartsCard):
        for part in shown.parts:
            yield from ((f"part {part.label}", part.title), (f"part {part.label}", part.description))
    else:
        for change in shown.changes:
            if isinstance(change, LinearTextChange) and change.label == "description":
                yield from (("description_patch.old", change.before), ("description_patch.new", change.after))


def _hidden_line(text: str) -> int | None:
    """The first line of ``text`` where the card would hide text that looks like a credential, counted from 1."""
    safe = redact_text(text)
    if safe == text:
        return None
    pairs = zip(text.split("\n"), safe.split("\n"), strict=False)
    return next((number for number, (written, shown_line) in enumerate(pairs, 1) if written != shown_line), 1)


def _hidden_text(shown: LinearCard | LinearDraft) -> str | None:
    """Where the card would hide text that looks like a credential, which a person could then approve unread."""
    for name, text in _texts(shown):
        if (line := _hidden_line(text)) is not None:
            return f"{name}, line {line}"
    return None


def _open(*, db: Session, target: _Target, scope: SessionScope, session_id: str, ask_id: str, tool_name: str,
          card: LinearCard, fingerprint: str, hook: bool, call: _Call | None,
          description_digest: str | None = None, story_version: int | None = None) -> Ask:
    """The one card of this request: the open or answered one that fits it, or a new one."""
    from cowork.factory.contract import COWORK_MCP_SERVER

    now = datetime.now(UTC)
    rows = db.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.work_item_id == target.item.id,
                                      col(AskRow.linear_binding)["fingerprint"].as_string() == fingerprint)
                   .order_by(col(AskRow.opened_seq).desc())).all()
    group = card.kind == "sub_issues"
    for row in rows:
        binding = _binding(row)
        if (binding.abandoned or row.state not in ("open", "answered")
                or not group and binding.launch != scope.launch_seq
                or (binding.connection, binding.team) != (target.connection, target.team)
                or row.state == "open" and row.expires_at is not None and row.expires_at <= now):
            continue
        if group or row.ask_id == ask_id:
            if not _same_write(row=row, card=card):
                raise LinearRefusal("go_changed")
            return ask_from_row(row=row)
        waits_for_call = binding.hook and binding.call_id is None
        if waits_for_call and (call is not None or row.state == "open") and _same_write(row=row, card=card):
            # A hook's card stays open after the hook ends, so the tool call, or the hook of another try, takes it over
            # with the person's edits. The call brings its own deadline.
            if call is not None:
                _bind(db=db, row=row, call_id=call.id)
            if row.state == "open":
                _bind(db=db, row=row, description_digest=description_digest)
                # The tab's prompt answered it alone while nothing held the call (``LinearHookWait._card_to_tab``).
                row.answerable_in = ["inbox", "tab"]
                if call is not None:
                    row.expires_at, row.expiry_effect = call.expires, "no_answer"
            return ask_from_row(row=row)
        if waits_for_call:
            if call is not None and row.state == "answered":
                raise LinearRefusal("go_changed")
            # An answer to an earlier hook isn't one to this request, and neither is a card that shows other text.
            _drop_unused(db=db, row=row, reason=_SUPERSEDED)
        elif call is not None and row.state == "open":
            # Two calls cannot race to spend the same proposed write.
            raise LinearRefusal("not_allowed")
    if (hidden := _hidden_text(card)) is not None:
        raise LinearRefusal(f"invalid_argument: {hidden} holds text that looks like a credential, which the card can't "
                            "show in full. Leave it out, or pick a passage without it.")
    name = f"mcp__{COWORK_MCP_SERVER}__{tool_name}"
    summary = {"ticket": "Create the Linear ticket", "sub_issues": "Create the Linear sub-issues",
               "update": "Update the Linear issue"}[card.kind]
    expires = call.expires if call is not None else None
    ask = Ask(ask_id=ask_id, kind="reaches_people", work_item_id=target.item.id, session_id=session_id,
              harness=scope.harness, summary=summary, grant=Grant(type="mcp_tool", tool_name=name),
              linear_write=card, answerable_in=["inbox", "tab"], expires_at=expires,
              expiry_effect="no_answer" if expires else None)
    opened, created = record_opening_in_transaction(db=db, ask=ask, user_id=scope.user_id, project_id=scope.project_id,
                                                   launch_seq=scope.launch_seq, source="sidecar" if group else "mcp",
                                                   tool_name=name)
    if not created or opened is None or opened.linear_write != card or "inbox" not in opened.answerable_in:
        raise LinearRefusal("invalid_argument")
    row = db.get(AskRow, ask_id)
    row.linear_binding = LinearBinding(
        fingerprint=fingerprint, connection=target.connection, team=target.team, launch=scope.launch_seq, hook=hook,
        call_id=call.id if call is not None else None, priority=target.item.priority, story_version=story_version,
        description_digest=description_digest,
    ).model_dump(mode="json")
    db.add(row)
    return opened


def open_linear_parts(*, db: Session, scope: SessionScope, session_id: str) -> Ask:
    """Called after the approved split writes its parts, in the same transaction."""
    target = _target(db=db, scope=scope, session_id=session_id)
    card, fingerprint = _parts_card(db=db, target=target, scope=scope, session_id=session_id)
    return _open(db=db, target=target, scope=scope, session_id=session_id, ask_id=str(uuid4()),
                 tool_name=LINEAR_CREATE_TOOL, card=card, fingerprint=fingerprint, hook=False, call=None)


def _part_ask(*, db: Session, target: _Target, scope: SessionScope, session_id: str, args: LinearCreateInput) -> Ask:
    """The split's shared card. Only the split's approval opens it, and each part's hook and call wait on that one."""
    card, fingerprint = _parts_card(db=db, target=target, scope=scope, session_id=session_id)
    if args.parent != card.parent:
        raise LinearRefusal("not_allowed")
    part = next((part for part in target.item.parts if part.label == args.part_label), None)
    if part is None or args.part_label not in {shown.label for shown in card.parts}:
        raise LinearRefusal("invalid_argument: part_label names no part of the approved split")
    created = created_part_source(session=db, work_item_id=target.item.id, label=part.label)
    if existing := part.ticket_ref or (created.ref if created else None):
        raise LinearRefusal(f"not_allowed: part {part.label} already has {existing}")
    row = db.exec(select(AskRow).where(
        AskRow.work_item_id == target.item.id, AskRow.session_id == session_id,
        col(AskRow.linear_binding)["fingerprint"].as_string() == fingerprint,
    ).order_by(col(AskRow.opened_seq).desc())).first()
    if row is None or not _same_write(row=row, card=card):
        raise LinearRefusal("not_allowed")
    binding = _binding(row)
    if (binding.connection, binding.team) != (target.connection, target.team):
        raise LinearRefusal("go_changed")
    ask = ask_from_row(row=row)
    if row.state == "open":
        # Cowork opened the card before Build waited on it (``ask_records.opened_ahead``), so it held nothing until
        # this hook or call. Build waits on it now, until its answer or its close.
        append_in_transaction(session=db, event=AskReturned(
            user_id=row.user_id, project_id=row.project_id, session_id=row.session_id, work_item_id=row.work_item_id,
            harness=row.harness, source="sidecar", at=datetime.now(UTC),
            data=AskReturnedData(ask_id=row.ask_id, opened_seq=row.opened_seq or None,
                                 tool_name=ask.grant.tool_name if ask.grant is not None else None),
        ))
    return ask


def _prepare(*, db: Session, session_id: str, scope: SessionScope, tool_name: str, arguments: dict, ask_id: str,
             preview: _Preview | None, hook: bool, call: _Call | None) -> Ask:
    target = _target(db=db, scope=scope, session_id=session_id)
    args = _arguments(tool_name=tool_name, arguments=arguments)
    if isinstance(args, LinearCreateInput) and args.parent is not None:
        return _part_ask(db=db, target=target, scope=scope, session_id=session_id, args=args)
    current = preview is not None and (preview.connection, preview.team) == (target.connection, target.team)
    team_name = preview.team_name if preview is not None and current else None
    card: LinearCard
    story_version = None
    if isinstance(args, LinearCreateInput):
        _authorize_ticket(db=db, target=target, scope=scope, session_id=session_id)
        text = _ticket_text(db=db, item=target.item)
        story_version = text.story_version
        card = LinearTicketCard(team=target.team, team_name=team_name, priority=target.item.priority,
                                title=_ticket_title(db=db, item=target.item, asked=args.title), **asdict(text))
    else:
        _authorize_update(target=target, args=args)
        if preview is None or not current:
            raise LinearRefusal("go_changed")
        card = LinearUpdateCard(team=target.team, team_name=team_name, issue=args.issue, changes=preview.changes)
    return _open(db=db, target=target, scope=scope, session_id=session_id, ask_id=ask_id, tool_name=tool_name,
                 card=card, fingerprint=_request_fingerprint(args), hook=hook, call=call,
                 description_digest=preview.description_digest if preview is not None else None,
                 story_version=story_version)


def prepare_hook(*, db: Session, session_id: str, scope: SessionScope, tool_name: str, arguments: dict, ask_id: str,
                 preview: _Preview | None = None) -> Ask:
    """Open the card while a tab's permission hook holds the call. It has no deadline until the tool call brings one."""
    return _prepare(db=db, session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments,
                    ask_id=ask_id, preview=preview, hook=True, call=None)


def _drop_unused(*, db: Session, row: AskRow, reason: str) -> None:
    """Close a hook's card, or its answer, that no tool call took over, so that no later call can spend it."""
    _bind(db=db, row=row, abandoned=True)
    if row.state == "open":
        withdraw_in_transaction(session=db, row=row, reason=reason)


def drop_unused_hook_asks_in_transaction(*, db: Session, end: FactoryEventRow) -> None:
    """Close the hook cards that the agent moved past without their tool call, as after a No in the Terminal: the turn
    that raised them ended, or another began. A prompt the person queued just before the dialog opened can land after
    the dialog's hook, so a new turn closes only the cards that opened well before it, as other dialogs' do. A prompt
    typed while the turn runs starts one too, so a new turn leaves an answer alone: the window's approval already let
    the call through, which takes it over once it reaches the tool. Only the turn's end, a stop or a failure shows that
    the call never came. A message from another Claude Code session starts a turn too, and closes no card."""
    started = end.kind == "turn.started"
    if started and end.data.get("opened_by") == "peer_message":
        return
    grace = DIALOG_PROMPT_GRACE_SECONDS if started else 0
    for row in db.exec(select(AskRow).where(
        AskRow.session_id == end.session_id, col(AskRow.state).in_(("open",) if started else ("open", "answered")),
        AskRow.opened_at <= end.at - timedelta(seconds=grace),
        col(AskRow.linear_binding)["hook"].as_boolean().is_(True),
        col(AskRow.linear_binding)["call_id"].as_string().is_(None),
        col(AskRow.linear_binding)["abandoned"].as_boolean().is_(False),
    )).all():
        _drop_unused(db=db, row=row, reason=HOLD_LOST)


#: The running calls' cancellations, by database and call. The writer lock guards both maps.
_calls: dict[tuple[str, str], Event] = {}
#: A cancellation uses its own socket, so it can come before the call it cancels.
_cancelled_first: dict[str, RecentCancellations] = {}


@contextmanager
def _running(*, db_uri: str, call_id: str, expires: datetime) -> Iterator[_Call]:
    """Hold the call's cancellation for as long as the call runs, however long Linear takes to answer its preview."""
    with writer_lock(db_uri=db_uri):
        if expires <= datetime.now(UTC) or call_id in _cancelled_first.get(db_uri, ()):
            raise LinearRefusal("no_answer")
        cancelled = _calls.setdefault((db_uri, call_id), Event())
    try:
        yield _Call(id=call_id, expires=expires, cancelled=cancelled)
    finally:
        with writer_lock(db_uri=db_uri):
            _calls.pop((db_uri, call_id), None)


def cancel(*, db_uri: str, call_id: str, disconnected: bool) -> None:
    """The MCP client's cancel of the call, or, when ``disconnected``, the bridge's exit or the end of the call's own
    task."""
    with writer_lock(db_uri=db_uri):
        running = _calls.get((db_uri, call_id))
        if running is not None:
            running.set()
        else:
            _cancelled_first.setdefault(db_uri, RecentCancellations()).add(call_id)
        with write_transaction(db_uri=db_uri) as db:
            row = db.exec(select(AskRow).where(col(AskRow.linear_binding)["call_id"].as_string() == call_id,
                                               AskRow.state == "open")).first()
            if row is not None:
                reason = call_cancel_reason(engine=row.harness == "codex_engine", disconnected=disconnected)
                withdraw_in_transaction(session=db, row=row, reason=reason)
    notifier_for(db_uri=db_uri).publish()


def _answered(*, db_uri: str, ask_id: str) -> bool:
    """Whether the person approved the card, or False while it waits. Every other end refuses the call."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row is None or row.state not in ("open", "answered")
                or row.state == "answered" and row.answered_in != "inbox"):
            raise LinearRefusal("no_answer")
        if row.state == "answered" and row.decision == "not_now":
            raise LinearRefusal("ask_denied")
        return row.state == "answered"


def _admit(*, scope: SessionScope, session_id: str, tool_name: str, arguments: dict, call: _Call) -> Ask:
    preview = preview_write(session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments)
    with write_transaction(db_uri=scope.db_uri) as db:
        if call.cancelled.is_set() or call.expires <= datetime.now(UTC):
            raise LinearRefusal("no_answer")
        ask = _prepare(db=db, session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments,
                       ask_id=call.id, preview=preview, hook=False, call=call)
    # A card the call took over changes its deadline and where it is answered, which no event carries.
    notifier_for(db_uri=scope.db_uri).publish_state_change()
    return ask


@dataclass(frozen=True)
class _Approved:
    target: _Target
    card: LinearCard
    binding: LinearBinding
    #: The ticket's or the part's text, or None for an update.
    draft: LinearDraft | None


def _approved(*, db: Session, scope: SessionScope, session_id: str, ask_id: str,
              args: LinearCreateInput | LinearUpdateInput, call: _Call) -> _Approved:
    """The person's approval of exactly this write, checked against everything it was given for."""
    target = _target(db=db, scope=scope, session_id=session_id)
    row = db.get(AskRow, ask_id)
    if (row is None or row.user_id != scope.user_id or row.project_id != scope.project_id
            or row.session_id != session_id or row.work_item_id != target.item.id
            or row.state != "answered" or row.answered_in != "inbox" or not row.linear_binding
            or call.cancelled.is_set()):
        raise LinearRefusal("no_answer")
    card = ask_from_row(row=row).linear_write
    if card is None or row.decision != LINEAR_DECISIONS[card.kind]:
        raise LinearRefusal("ask_denied")
    binding = _binding(row)
    if (binding.team, binding.connection) != (target.team, target.connection):
        raise LinearRefusal("go_changed")
    if card.kind != "sub_issues" and binding.call_id != call.id:
        raise LinearRefusal("go_changed")
    if isinstance(args, LinearUpdateInput):
        _authorize_update(target=target, args=args)
        if card.kind != "update" or card.issue != args.issue:
            raise LinearRefusal("go_changed")
        return _Approved(target, card, binding, None)
    if args.parent is None:
        _authorize_ticket(db=db, target=target, scope=scope, session_id=session_id)
        if (card.kind != "ticket" or card.published is None or target.item.priority != binding.priority
                or binding.fingerprint != _request_fingerprint(args)):
            raise LinearRefusal("go_changed")
        return _Approved(target, card, binding, card.published)
    current, fingerprint = _parts_card(db=db, target=target, scope=scope, session_id=session_id)
    if (card.kind != "sub_issues" or not _same_write(row=row, card=current) or args.parent != card.parent
            or binding.fingerprint != fingerprint):
        raise LinearRefusal("go_changed")
    part = next((part for part in card.parts if part.label == args.part_label), None)
    if part is None:
        raise LinearRefusal("not_allowed")
    return _Approved(target, card, binding, LinearDraft(title=part.title, description=part.description))


def _receipt_key(*, ask_id: str, args: LinearCreateInput | LinearUpdateInput) -> str:
    """What the receipt is for: the ticket, one part's sub-issue, or one approved update. A part keeps its label for
    the work item's life, so a later split that uses the label again finds the sub-issue it already has."""
    if isinstance(args, LinearUpdateInput):
        return f"update:{ask_id}"
    return f"part:{args.part_label}" if args.parent is not None else "ticket"


def _refuse_a_second_issue(receipt: LinearWriteReceipt | None) -> None:
    """Refuse what the receipt already made: the ticket and each part get one issue, and an approval one update."""
    if receipt is not None and receipt.source:
        kind, _, label = receipt.target.partition(":")
        if kind == "update":
            # The approval is spent. Its card matches again only after someone undid the update, so a new call asks.
            raise LinearRefusal("go_changed")
        created = SourceLink.model_validate(receipt.source).ref
        owner = f"part {label}" if kind == "part" else "the work item"
        raise LinearRefusal(f"not_allowed: {owner} already has {created}")


def _needs_new_issue_id(*, approved: _Approved, earlier: LinearBinding, provider_id: str) -> bool:
    """Whether the create needs another issue UUID than the one ``earlier``'s approval reserved. The issue a lost reply
    left at that UUID decides, in whatever team it is now, since a person may have moved it. In this approval's team the
    create takes it over, and in another team it refuses the create and is named, so the work item never gets two. An
    archived one needs a new UUID. With no issue there, the UUID stays for the same connection and team. Another one
    needs a new UUID, since Linear may refuse a UUID it saw elsewhere.

    A Project holds one Linear connection, so a replaced one can no longer be asked."""
    from cowork.factory.linear_provider import LinearProvider

    target = approved.target
    with LinearProvider(project=target.project, connection=target.connection, team=target.team,
                        sources=target.item.sources) as provider:
        left = provider.reserved(provider_id)
    if left is None:
        return (earlier.connection, earlier.team) != (target.connection, target.team)
    if left.archived:
        return True
    if left.team == target.team:
        return False  # The create takes over its own issue.
    raise LinearRefusal(f"go_changed: an earlier approval already created {left.source.ref} in team {left.team}. "
                        "Archive it in Linear to create another, or select that team in the Project to link it.")


def _without_local_images(*, markdown: str) -> str:
    """The description as Linear gets it. An image that is a file on this computer opens for nobody there, so its
    caption, or its file's name when it has none, stands in its place. Every other image and the text in code stay as
    they are. The card and the User story keep the image itself."""
    page = parse_page(body=inline_references(markdown=markdown), outbound=False)
    local = [image for image in page.images if not image.href.lower().startswith(_NOT_LOCAL)]
    if not local:
        return markdown
    return replace_spans(body=page.body, patches=[
        (image.start, image.end, escape_text(text=shown_text(text=image.text.strip(), href=image.href)))
        for image in local
    ])


def _complete(*, session_id: str, scope: SessionScope, ask_id: str, call: _Call,
              args: LinearCreateInput | LinearUpdateInput) -> dict:
    """Make the approved write once. Its UUID is reserved before the first request, so a reply lost after Linear took
    the create finds the same issue at the next approval."""
    from cowork.factory.linear_provider import LinearProvider, ReservedIssueArchived

    assert scope.work_item_id is not None
    work_item_id, key = scope.work_item_id, _receipt_key(ask_id=ask_id, args=args)

    def reserve(*, fresh: bool) -> tuple[_Approved, str]:
        with work_item_lock(work_item_id), write_transaction(db_uri=scope.db_uri) as db:
            approved = _approved(db=db, scope=scope, session_id=session_id, ask_id=ask_id, args=args, call=call)
            receipt = db.get(LinearWriteReceipt, (work_item_id, key))
            _refuse_a_second_issue(receipt)
            if receipt is None:
                receipt = LinearWriteReceipt(work_item_id=work_item_id, target=key, ask_id=ask_id,
                                             provider_id=str(uuid4()))
            elif fresh:
                receipt.provider_id = str(uuid4())
            receipt.ask_id = ask_id
            db.add(receipt)
            return approved, receipt.provider_id

    # Each update checks the issue as it reads it, then writes, and a description patch sends the whole description
    # built from that read. So the work item's updates take one lock, and the second reads what the first wrote.
    lock = "update" if isinstance(args, LinearUpdateInput) else key
    with linear_write_lock(work_item_id=work_item_id, target=lock):
        with read_transaction(db_uri=scope.db_uri) as db:
            approved = _approved(db=db, scope=scope, session_id=session_id, ask_id=ask_id, args=args, call=call)
            receipt = db.get(LinearWriteReceipt, (work_item_id, key))
            _refuse_a_second_issue(receipt)
            asked = db.get(AskRow, receipt.ask_id) if receipt is not None else None
            earlier = _binding(asked) if asked is not None and asked.linear_binding else None
        new_id = (receipt is not None and earlier is not None
                  and _needs_new_issue_id(approved=approved, earlier=earlier, provider_id=receipt.provider_id))
        approved, provider_id = reserve(fresh=new_id)
        target, draft = approved.target, approved.draft
        with LinearProvider(project=target.project, connection=target.connection, team=target.team,
                            sources=target.item.sources) as provider:
            if isinstance(args, LinearUpdateInput):
                assert approved.card.kind == "update"
                source = provider.update(args, approved.card.changes, approved.binding.description_digest)
            else:
                assert draft is not None
                description = _without_local_images(markdown=draft.description)

                def create(id: str) -> SourceLink:
                    return provider.create(id=id, parent=args.parent, priority=approved.binding.priority,
                                           title=draft.title, description=description)
                try:
                    source = create(provider_id)
                except ReservedIssueArchived:
                    source = create(reserve(fresh=True)[1])
        with work_item_lock(work_item_id):
            _record(scope=scope, session_id=session_id, key=key, source=source,
                    title=draft.title if draft is not None else None)
    return _result(source)


def _result(source: SourceLink) -> dict:
    return {"id": source.ref, "url": source.url}


def _record(*, scope: SessionScope, session_id: str, key: str, source: SourceLink, title: str | None) -> None:
    """Keep what Linear created, and give the work item its ticket, the ticket's title and the next agent in the same
    write. A title that can't show leaves the work item's own, since the ticket exists either way."""
    from cowork.factory.handoff_answers import after_linear_ticket_created
    from cowork.factory.source_titles import clean_title
    from cowork.factory.work_items import add_linear_source_in_transaction, take_ticket_title_in_transaction

    with write_transaction(db_uri=scope.db_uri) as db:
        receipt = db.get(LinearWriteReceipt, (scope.work_item_id, key))
        receipt.source = source.model_dump(mode="json")
        db.add(receipt)
        if key == "ticket":
            item = add_linear_source_in_transaction(session=db, owner_user_id=scope.user_id,
                                                    work_item_id=scope.work_item_id, source=source)
            if (shown := clean_title(title)) is not None:
                item = take_ticket_title_in_transaction(session=db, owner_user_id=scope.user_id,
                                                        work_item_id=scope.work_item_id, title=shown)
            after_linear_ticket_created(session=db, item=item, session_id=session_id)
    notifier_for(db_uri=scope.db_uri).publish()


async def write_issue(*, session_id: str, scope: SessionScope, request: QuestionRequest | None,
                      args: LinearCreateInput | LinearUpdateInput) -> dict:
    now = datetime.now(UTC)
    if request is None:
        if scope.harness != "anton":
            raise LinearRefusal("invalid_request")
        call_id, deadline = str(uuid4()), now + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS)
    else:
        call_id = request.ask_id(scope=scope, session_id=session_id)
        deadline = request.deadline(now=now, scope=scope)
    tool = LINEAR_CREATE_TOOL if isinstance(args, LinearCreateInput) else LINEAR_UPDATE_TOOL
    expires = deadline - timedelta(seconds=WRITE_ALLOWANCE_SECONDS)
    with _running(db_uri=scope.db_uri, call_id=call_id, expires=expires) as call:
        try:
            ask = await asyncio.to_thread(_admit, session_id=session_id, scope=scope, tool_name=tool,
                                          arguments=args.model_dump(), call=call)
            await _wait(db_uri=scope.db_uri, ask_id=ask.ask_id, call=call)
            return await asyncio.to_thread(_complete, session_id=session_id, scope=scope, ask_id=ask.ask_id, call=call,
                                           args=args)
        except asyncio.CancelledError:
            # The call's own task ended, as at a graceful shutdown or Anton's Stop, so nothing waits on the card.
            await asyncio.to_thread(cancel, db_uri=scope.db_uri, call_id=call_id, disconnected=True)
            raise


async def _wait(*, db_uri: str, ask_id: str, call: _Call) -> None:
    """Return once the person approved the card. Raise the refusal for every other end."""
    async with notifier_for(db_uri=db_uri).subscribe() as wake:
        while True:
            wake.clear()
            if call.cancelled.is_set():
                raise LinearRefusal("no_answer")
            if await asyncio.to_thread(_answered, db_uri=db_uri, ask_id=ask_id):
                return
            if not await wake.wait(timeout=max(0, (call.expires - datetime.now(UTC)).total_seconds())):
                # The writer lock picks the winner when the person answered just as the timer fired.
                broker = get_ask_broker(db_uri=db_uri)
                await asyncio.to_thread(broker.settle_deadlines, ask_ids=[ask_id], now=call.expires)
                if await asyncio.to_thread(_answered, db_uri=db_uri, ask_id=ask_id):
                    return
                raise LinearRefusal("no_answer")


def created_part_source(*, session: Session, work_item_id: str, label: str) -> SourceLink | None:
    """The only sub-issue that part_set can attach to this part."""
    receipt = session.get(LinearWriteReceipt, (work_item_id, f"part:{label}"))
    return SourceLink.model_validate(receipt.source) if receipt and receipt.source else None
