"""Approve each of Review's GitHub writes in Cowork, and bind the person's decision to its exact target.

After the person's Sign off, Review's Ask for reviews requests reviewers, replies to review threads and resolves them
through ``pr_request_reviewers``, ``pr_thread_reply`` and ``pr_thread_resolve``. Each call opens one Reaches other
people card that shows the write whole, on the model of the Linear writes (``cowork.factory.linear_writes``): a tab's
permission hook and the tool call share the card, the call waits on the card's stored answer, and only Allow once in
the window writes. Auto never answers the card, since ``auto_mode.auto_offer`` answers no ``reaches_people`` ask.

A GitHub reply takes no idempotency key, so a reply that GitHub took while its answer was lost could post twice. Each
reply reads the thread first and refuses, or skips the post, when the connection's account already posted the same
text there, and a reply whose answer was lost refuses with ``may_have_posted``.
"""

import asyncio
import hashlib
import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Event
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.github_pull_requests import GitHubPullRequests
from cowork.coding.integrations import (
    DeveloperAccessRefused, DeveloperConnectionUnusable, DeveloperIntegrationService, DeveloperRequestRefused,
    ProjectSourceOutOfScope,
)
from cowork.coding.project_models import CodeProject, UnresolvedReviewThread
from cowork.coding.redaction import redact_text
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import ReachesPeopleAnswer, invalid_answer
from cowork.factory.ask_broker import (
    HOLD_LOST, call_cancel_reason, get_ask_broker, record_opening_in_transaction, settle_in_transaction,
    withdraw_in_transaction,
)
from cowork.factory.ask_records import Ask, Grant, ask_from_row
from cowork.factory.connector_reads import (
    FactoryConnectorRefusal, GitHubConnectionMissing, ProjectGitHubScope, ProjectRepository,
)
from cowork.factory.contract import (
    ASK_USER_TIMEOUT_SECONDS, COWORK_MCP_SERVER, DIALOG_PROMPT_GRACE_SECONDS, PR_REQUEST_REVIEWERS_TOOL,
    PR_THREAD_REPLY_TOOL, PR_THREAD_RESOLVE_TOOL,
)
from cowork.factory.draft_prs import names_repository, own_prs, repository_visibility
from cowork.factory.handoffs import current_flow_session, hand_off_due_after_sign_off
from cowork.factory.mcp_questions import QuestionRequest, RecentCancellations
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.notifier import notifier_for
from cowork.factory.pr_provider import FactoryPRProvider
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.review_write_contracts import (
    ReviewBinding, ReviewersCard, ReviewersInput, ReviewWriteCard, ReviewWriteInput, ReviewWriteRefusal,
    ThreadReplyCard, ThreadReplyInput, ThreadResolveCard, ThreadResolveInput,
)
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_item_lock import review_write_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

#: How long before the harness's own limit a call stops waiting for the person, so an approval in the last second
#: still has this long to reach GitHub, as a Linear write has (``linear_writes.WRITE_ALLOWANCE_SECONDS``).
WRITE_ALLOWANCE_SECONDS = 30
#: Why a newer request withdrew the card, in the engine's own words.
_SUPERSEDED = "Superseded by a newer request"
_CARD: TypeAdapter[ReviewWriteCard] = TypeAdapter(ReviewWriteCard)
INPUTS: dict[str, type[ReviewWriteInput]] = {
    PR_REQUEST_REVIEWERS_TOOL: ReviewersInput, PR_THREAD_REPLY_TOOL: ThreadReplyInput,
    PR_THREAD_RESOLVE_TOOL: ThreadResolveInput,
}
#: GitHub's answers that say it read the request and refused it, so nothing was written.
_REFUSED = (DeveloperAccessRefused, DeveloperItemNotFound, DeveloperRequestRefused, DeveloperConnectionUnusable,
            ProjectSourceOutOfScope)
#: A read whose answer is malformed fails as GitHub not answering.
_UNANSWERED = (WorkspaceError, ValueError, KeyError, TypeError)
_NOT_SIGNED_OFF = (
    "not_signed_off: Ask for reviews comes after the person's Sign off. Nothing was written. Open your sign-off with"
    " step_done, and call again once they sign off."
)


def _binding(row: AskRow) -> ReviewBinding:
    return ReviewBinding.model_validate(row.review_binding)


def _bind(*, db: Session, row: AskRow, **changes: object) -> None:
    row.review_binding = _binding(row).model_copy(update=changes).model_dump(mode="json")
    db.add(row)


def _same_write(*, row: AskRow, card: ReviewWriteCard) -> bool:
    """Whether the row's card asks for the same write. A thread's line moves with new commits, and the write doesn't."""
    return _CARD.validate_python(row.review_write).model_dump(exclude={"line"}) == card.model_dump(exclude={"line"})


def _fingerprint(tool_name: str, args: ReviewWriteInput) -> str:
    return hashlib.sha256(json.dumps([tool_name, args.model_dump()], ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def _summary(card: ReviewWriteCard) -> str:
    pr = f"{card.repo}#{card.number}"
    match card:
        case ReviewersCard():
            return f"Request reviewers on {pr}"
        case ThreadReplyCard():
            return f"Reply to a review thread on {pr}"
    return f"Resolve a review thread on {pr}"


@dataclass(frozen=True)
class _Target:
    item: WorkItem
    #: The repository as the work item lists it.
    repo: str
    project: CodeProject
    binding: ProjectRepository
    connection: str


@dataclass(frozen=True)
class _Preview:
    """What a card shows from GitHub, read before the writer transaction that opens it."""

    origin: str
    connection: str
    card: ReviewWriteCard
    reply_to: int | None


@dataclass(frozen=True)
class _Call:
    """One tool call that waits for the person."""

    id: str
    expires: datetime
    cancelled: Event


def arguments_of(*, tool_name: str, arguments: dict) -> ReviewWriteInput:
    """The call's arguments. A hook brings them unread, so a bad one gets the reason the tool itself would give."""
    from cowork.factory.mcp_tools import invalid_argument_text

    try:
        return INPUTS[tool_name].model_validate(arguments)
    except ValidationError as error:
        raise ReviewWriteRefusal(invalid_argument_text(error=error)) from None


def _signed_off(*, db: Session, scope: SessionScope, item: WorkItem, session_id: str) -> bool:
    """Whether the person signed Review off and Review hasn't handed off since. Cowork never sees an Anton Review's
    Sign off (``cowork.factory.sign_off_line``), so on Anton the card alone gates the write."""
    if scope.harness == "anton":
        return True
    return hand_off_due_after_sign_off(session=db, item=item, subject_session_id=session_id)


def _target(*, db: Session, scope: SessionScope, session_id: str, args: ReviewWriteInput) -> _Target:
    """The checks of Cowork's own records: the calling Review, its Sign off, and the PR as one of the work item's."""
    if not scope.work_item_id:
        raise ReviewWriteRefusal("not_allowed")
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)
    except WorkItemNotFound:
        raise ReviewWriteRefusal("not_allowed") from None
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    if (not launch or launch.seq != scope.launch_seq or launch.work_item_id != item.id
            or item.project_id != scope.project_id or item.state != "in_progress"
            or session_id not in item.session_ids or scope.flow_agent != "review" or item.flow_step != "review"
            or current_flow_session(session=db, item=item) != session_id):
        raise ReviewWriteRefusal("not_allowed")
    if not _signed_off(db=db, scope=scope, item=item, session_id=session_id):
        raise ReviewWriteRefusal(_NOT_SIGNED_OFF)
    repository = next((row for row in item.repositories if row.repo.casefold() == args.repo.casefold()), None)
    if repository is None or args.number not in own_prs(item=item, repo=repository.repo):
        raise ReviewWriteRefusal(
            f"not_allowed: {args.repo}#{args.number} isn't one of the work item's PRs. Nothing was written."
        )
    if args.repo != repository.repo:
        raise ReviewWriteRefusal(f"invalid_argument: repo is {repository.repo}")
    try:
        project, _ = connector_read_scope_in_session(session=db, project_id=scope.project_id)
    except ValueError:
        raise ReviewWriteRefusal("not_allowed") from None
    try:
        binding, connection = ProjectGitHubScope(project=project).binding(repo=repository.repo)
    except GitHubConnectionMissing as missing:
        raise ReviewWriteRefusal(str(missing)) from None
    except FactoryConnectorRefusal:
        raise ReviewWriteRefusal("out_of_scope") from None
    return _Target(item=item, repo=repository.repo, project=project, binding=binding, connection=connection)


def _client(*, integrations: DeveloperIntegrationService, target: _Target, number: int) -> GitHubPullRequests:
    return integrations.project_pull_request(
        project=target.project, origin=target.binding.origin, repo=target.binding.repo, number=number,
        connection_name=target.connection,
    )


def _login(*, integrations: DeveloperIntegrationService, target: _Target) -> str:
    return integrations.github_login(target.project, target.connection, github_origin=target.binding.origin)


def _open_thread(*, pr: GitHubPullRequests, thread_id: str) -> UnresolvedReviewThread | None:
    """The PR's open review thread ``thread_id``, read fresh from GitHub, or None when the PR has no such open thread.
    The read asks for the threads of this PR alone, so a thread it finds belongs to the PR."""
    return next((thread for thread in pr.unresolved_threads() if thread.id == thread_id), None)


def _thread_missing() -> ReviewWriteRefusal:
    return ReviewWriteRefusal(
        "thread_not_open: the PR has no open review thread with that thread_id. Nothing was written. Read the PR again"
        " with github_pr_status, and use a thread_id from its unresolved_threads."
    )


def _posted(*, thread: UnresolvedReviewThread, login: str, body: str) -> str | None:
    """The page of the account's own comment in ``thread`` that holds ``body``, or None when it posted no such one."""
    wanted = strip_hidden_characters(text=body).strip()
    return next((comment.url for comment in thread.comments
                 if (comment.author or "").casefold() == login.casefold()
                 and strip_hidden_characters(text=comment.body).strip() == wanted), None)


def _refuse_private_names(*, integrations: DeveloperIntegrationService, target: _Target, body: str) -> None:
    """Refuse a reply on a PR that GitHub doesn't read as private when it names another of the work item's
    repositories that GitHub doesn't read as public, as a draft PR's body check does."""
    provider = FactoryPRProvider(project=target.project, integrations=integrations)
    if provider.visibility(repo=target.binding) == "private":
        return
    github = ProjectGitHubScope(project=target.project)
    for row in target.item.repositories:
        if row.repo.casefold() == target.repo.casefold() or not names_repository(text=body, repo=row.repo):
            continue
        if repository_visibility(github=github, provider=provider, repo=row.repo) != "public":
            raise ReviewWriteRefusal(
                f"invalid_argument: a reply on a public PR can't name the private repository {row.repo}. Nothing was"
                " written."
            )


def _card(*, integrations: DeveloperIntegrationService, target: _Target, args: ReviewWriteInput,
          pr: GitHubPullRequests, login: str) -> tuple[ReviewWriteCard, int | None]:
    common = {"repo": target.repo, "number": args.number, "url": pr.url, "login": login}
    if isinstance(args, ReviewersInput):
        return ReviewersCard(**common, reviewers=args.reviewers, team_reviewers=args.team_reviewers), None
    thread = _open_thread(pr=pr, thread_id=args.thread_id)
    if thread is None:
        raise _thread_missing()
    first = thread.comments[0]
    place = {"thread_id": thread.id, "path": thread.path, "line": thread.line, "thread_url": first.url}
    if isinstance(args, ThreadResolveInput):
        return ThreadResolveCard(**common, **place), None
    if (posted := _posted(thread=thread, login=login, body=args.body)) is not None:
        raise ReviewWriteRefusal(
            f"already_posted: {login} already posted this reply in the thread, at {posted}. Don't post it again."
        )
    if first.database_id is None:
        raise ReviewWriteRefusal("provider_unavailable: GitHub didn't name the thread's first comment. Call again.")
    _refuse_private_names(integrations=integrations, target=target, body=args.body)
    return ThreadReplyCard(**common, **place, body=args.body), first.database_id


def _github_refused(error: Exception, *, what: str) -> ReviewWriteRefusal:
    return ReviewWriteRefusal(f"github_refused: GitHub refused {what}, so nothing was written: {error}")


def preview_write(*, session_id: str, scope: SessionScope, tool_name: str, arguments: dict) -> _Preview:
    """Read what the card shows from GitHub, outside the broker's writer transaction: the account the write posts as,
    and for a thread, its fresh state on the PR."""
    args = arguments_of(tool_name=tool_name, arguments=arguments)
    with read_transaction(db_uri=scope.db_uri) as db:
        target = _target(db=db, scope=scope, session_id=session_id, args=args)
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        try:
            pr = _client(integrations=integrations, target=target, number=args.number)
            login = _login(integrations=integrations, target=target)
            card, reply_to = _card(integrations=integrations, target=target, args=args, pr=pr, login=login)
        except _REFUSED as refused:
            raise _github_refused(refused, what="the read of the PR") from None
        except _UNANSWERED:
            raise ReviewWriteRefusal(
                "provider_unavailable: GitHub didn't answer the read of the PR. Nothing was written. Call again."
            ) from None
    return _Preview(origin=target.binding.origin, connection=target.connection, card=card, reply_to=reply_to)


def _open(*, db: Session, target: _Target, scope: SessionScope, session_id: str, ask_id: str, tool_name: str,
          fingerprint: str, preview: _Preview, hook: bool, call: _Call | None) -> Ask:
    """The one card of this request: the open or answered one that fits it, or a new one."""
    now = datetime.now(UTC)
    card = preview.card
    rows = db.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.work_item_id == target.item.id,
                                        col(AskRow.review_binding)["fingerprint"].as_string() == fingerprint)
                   .order_by(col(AskRow.opened_seq).desc())).all()
    for row in rows:
        binding = _binding(row)
        if (binding.abandoned or row.state not in ("open", "answered") or binding.launch != scope.launch_seq
                or (binding.origin, binding.connection) != (preview.origin, preview.connection)
                or row.state == "open" and row.expires_at is not None and row.expires_at <= now):
            continue
        if row.ask_id == ask_id:
            if not _same_write(row=row, card=card):
                raise ReviewWriteRefusal("go_changed")
            return ask_from_row(row=row)
        waits_for_call = binding.hook and binding.call_id is None
        if waits_for_call and (call is not None or row.state == "open") and _same_write(row=row, card=card):
            # A hook's card stays open after the hook ends, so the tool call, or the hook of another try, takes it
            # over. The call brings its own deadline.
            if call is not None:
                _bind(db=db, row=row, call_id=call.id)
            if row.state == "open":
                row.answerable_in = ["inbox", "tab"]
                if call is not None:
                    row.expires_at, row.expiry_effect = call.expires, "no_answer"
            return ask_from_row(row=row)
        if waits_for_call:
            if call is not None and row.state == "answered":
                raise ReviewWriteRefusal("go_changed")
            # An answer to an earlier hook isn't one to this request, and neither is a card that shows other text.
            _drop_unused(db=db, row=row, reason=_SUPERSEDED)
        elif call is not None and row.state == "open":
            # Two calls cannot race to spend the same write.
            raise ReviewWriteRefusal("not_allowed: the same write already waits on its card")
    if isinstance(card, ThreadReplyCard) and redact_text(card.body) != card.body:
        raise ReviewWriteRefusal(
            "invalid_argument: body holds text that looks like a credential, which the card can't show in full. Leave"
            " it out."
        )
    name = f"mcp__{COWORK_MCP_SERVER}__{tool_name}"
    expires = call.expires if call is not None else None
    ask = Ask(ask_id=ask_id, kind="reaches_people", work_item_id=target.item.id, session_id=session_id,
              harness=scope.harness, summary=_summary(card), grant=Grant(type="mcp_tool", tool_name=name),
              review_write=card, answerable_in=["inbox", "tab"], expires_at=expires,
              expiry_effect="no_answer" if expires else None)
    opened, created = record_opening_in_transaction(db=db, ask=ask, user_id=scope.user_id, project_id=scope.project_id,
                                                   launch_seq=scope.launch_seq, source="mcp", tool_name=name)
    if not created or opened is None or opened.review_write != card or "inbox" not in opened.answerable_in:
        raise ReviewWriteRefusal("invalid_argument: the card can't show this write in full")
    row = db.get(AskRow, ask_id)
    row.review_binding = ReviewBinding(
        fingerprint=fingerprint, origin=preview.origin, connection=preview.connection, launch=scope.launch_seq,
        hook=hook, call_id=call.id if call is not None else None, reply_to=preview.reply_to,
    ).model_dump(mode="json")
    db.add(row)
    return opened


def _prepare(*, db: Session, session_id: str, scope: SessionScope, tool_name: str, arguments: dict, ask_id: str,
             preview: _Preview, hook: bool, call: _Call | None) -> Ask:
    args = arguments_of(tool_name=tool_name, arguments=arguments)
    target = _target(db=db, scope=scope, session_id=session_id, args=args)
    if (preview.origin, preview.connection) != (target.binding.origin, target.connection):
        raise ReviewWriteRefusal("go_changed")
    return _open(db=db, target=target, scope=scope, session_id=session_id, ask_id=ask_id, tool_name=tool_name,
                 fingerprint=_fingerprint(tool_name, args), preview=preview, hook=hook, call=call)


def prepare_hook(*, db: Session, session_id: str, scope: SessionScope, tool_name: str, arguments: dict, ask_id: str,
                 preview: _Preview) -> Ask:
    """Open the card while a tab's permission hook holds the call. It has no deadline until the tool call brings one."""
    return _prepare(db=db, session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments,
                    ask_id=ask_id, preview=preview, hook=True, call=None)


def answer_review(*, db: Session, row: AskRow, body: object) -> None:
    """Record the window's Allow once or Deny. Neither takes a note, and the window can't edit the write."""
    if row.kind != "reaches_people" or not row.review_binding or row.secret or "inbox" not in row.answerable_in:
        raise invalid_answer()
    try:
        answer = ReachesPeopleAnswer.model_validate(body)
    except ValidationError:
        raise invalid_answer() from None
    if answer.decision not in ("allow_once", "deny") or "note" in answer.model_fields_set:
        raise invalid_answer()
    settle_in_transaction(session=db, row=row, decision=answer.decision, source="window", answered_in="inbox")


def approves(*, row: AskRow) -> bool:
    """Whether the window's answer allows the row's write, which is the only answer a hook lets through."""
    return bool(row.review_write) and row.state == "answered" and row.answered_in == "inbox" and (
        row.decision == "allow_once")


def _drop_unused(*, db: Session, row: AskRow, reason: str) -> None:
    """Close a hook's card, or its answer, that no tool call took over, so that no later call can spend it."""
    _bind(db=db, row=row, abandoned=True)
    if row.state == "open":
        withdraw_in_transaction(session=db, row=row, reason=reason)


def drop_unused_hook_asks_in_transaction(*, db: Session, end: FactoryEventRow) -> None:
    """Close the hook cards that the agent moved past without their tool call, by the rule the Linear cards follow
    (``linear_writes.drop_unused_hook_asks_in_transaction``)."""
    started = end.kind == "turn.started"
    grace = DIALOG_PROMPT_GRACE_SECONDS if started else 0
    for row in db.exec(select(AskRow).where(
        AskRow.session_id == end.session_id, col(AskRow.state).in_(("open",) if started else ("open", "answered")),
        AskRow.opened_at <= end.at - timedelta(seconds=grace),
        col(AskRow.review_binding)["hook"].as_boolean().is_(True),
        col(AskRow.review_binding)["call_id"].as_string().is_(None),
        col(AskRow.review_binding)["abandoned"].as_boolean().is_(False),
    )).all():
        _drop_unused(db=db, row=row, reason=HOLD_LOST)


#: The running calls' cancellations, by database and call. The writer lock guards both maps.
_calls: dict[tuple[str, str], Event] = {}
#: A cancellation uses its own socket, so it can come before the call it cancels.
_cancelled_first: dict[str, RecentCancellations] = {}


@contextmanager
def _running(*, db_uri: str, call_id: str, expires: datetime) -> Iterator[_Call]:
    """Hold the call's cancellation for as long as the call runs."""
    with writer_lock(db_uri=db_uri):
        if expires <= datetime.now(UTC) or call_id in _cancelled_first.get(db_uri, ()):
            raise ReviewWriteRefusal("no_answer")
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
            row = db.exec(select(AskRow).where(col(AskRow.review_binding)["call_id"].as_string() == call_id,
                                               AskRow.state == "open")).first()
            if row is not None:
                reason = call_cancel_reason(engine=row.harness == "codex_engine", disconnected=disconnected)
                withdraw_in_transaction(session=db, row=row, reason=reason)
    notifier_for(db_uri=db_uri).publish()


def _answered(*, db_uri: str, ask_id: str) -> bool:
    """Whether the person allowed the write, or False while the card waits. Every other end refuses the call."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row is None or row.state not in ("open", "answered")
                or row.state == "answered" and row.answered_in != "inbox"):
            raise ReviewWriteRefusal("no_answer")
        if row.state == "answered" and row.decision != "allow_once":
            raise ReviewWriteRefusal("ask_denied")
        return row.state == "answered"


def _admit(*, scope: SessionScope, session_id: str, tool_name: str, arguments: dict, call: _Call) -> Ask:
    preview = preview_write(session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments)
    with write_transaction(db_uri=scope.db_uri) as db:
        if call.cancelled.is_set() or call.expires <= datetime.now(UTC):
            raise ReviewWriteRefusal("no_answer")
        ask = _prepare(db=db, session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments,
                       ask_id=call.id, preview=preview, hook=False, call=call)
    # A card the call took over changes its deadline and where it is answered, which no event carries.
    notifier_for(db_uri=scope.db_uri).publish_state_change()
    return ask


@dataclass(frozen=True)
class _Approved:
    target: _Target
    card: ReviewWriteCard
    binding: ReviewBinding


def _spend_approval(*, scope: SessionScope, session_id: str, ask_id: str, tool_name: str, args: ReviewWriteInput,
                    call: _Call) -> _Approved:
    """Check the person's approval of exactly this write against everything it was given for, and spend it, so that
    no other call writes on it."""
    with write_transaction(db_uri=scope.db_uri) as db:
        target = _target(db=db, scope=scope, session_id=session_id, args=args)
        row = db.get(AskRow, ask_id)
        if (row is None or row.user_id != scope.user_id or row.project_id != scope.project_id
                or row.session_id != session_id or row.work_item_id != target.item.id
                or row.state != "answered" or row.answered_in != "inbox" or not row.review_binding
                or call.cancelled.is_set()):
            raise ReviewWriteRefusal("no_answer")
        if row.decision != "allow_once":
            raise ReviewWriteRefusal("ask_denied")
        binding = _binding(row)
        if (binding.abandoned or binding.call_id != call.id or binding.fingerprint != _fingerprint(tool_name, args)
                or (binding.origin, binding.connection) != (target.binding.origin, target.connection)):
            raise ReviewWriteRefusal("go_changed")
        card = ask_from_row(row=row).review_write
        assert card is not None
        _bind(db=db, row=row, abandoned=True)
        return _Approved(target=target, card=card, binding=binding)


def _write(*, pr: GitHubPullRequests, approved: _Approved) -> dict:
    """Make the approved write once, after a fresh read shows its thread as the card did."""
    card = approved.card
    if isinstance(card, ReviewersCard):
        try:
            pr.request_reviewers(reviewers=card.reviewers, team_reviewers=card.team_reviewers)
        except _REFUSED as refused:
            raise _github_refused(refused, what="the reviewer request") from None
        except _UNANSWERED:
            # Asking the same reviewers again changes nothing on GitHub, so another call is safe.
            raise ReviewWriteRefusal(
                "provider_unavailable: GitHub didn't answer the reviewer request. Read the PR again with"
                " github_pr_status, and call again when the person asks."
            ) from None
        return {"url": card.url, "reviewers": card.reviewers, "team_reviewers": card.team_reviewers}
    try:
        thread = _open_thread(pr=pr, thread_id=card.thread_id)
    except _REFUSED as refused:
        raise _github_refused(refused, what="the read of the thread") from None
    except _UNANSWERED:
        raise ReviewWriteRefusal(
            "provider_unavailable: GitHub didn't answer the read of the thread. Nothing was written. Call again."
        ) from None
    if isinstance(card, ThreadResolveCard):
        if thread is None:
            return {"thread_id": card.thread_id, "resolved": True, "already_resolved": True}
        try:
            pr.resolve(card.thread_id)
        except _REFUSED as refused:
            raise _github_refused(refused, what="the resolve") from None
        except _UNANSWERED:
            # Resolving a resolved thread changes nothing, so another call is safe.
            raise ReviewWriteRefusal(
                "provider_unavailable: GitHub didn't resolve the thread. Call again when the person asks."
            ) from None
        return {"thread_id": card.thread_id, "resolved": True}
    if thread is None or approved.binding.reply_to != thread.comments[0].database_id:
        raise _thread_missing()
    if (posted := _posted(thread=thread, login=card.login, body=card.body)) is not None:
        return {"url": posted, "already_posted": True}
    assert approved.binding.reply_to is not None
    try:
        url = pr.reply(comment_id=approved.binding.reply_to, body=card.body)
    except _REFUSED as refused:
        raise _github_refused(refused, what="the reply") from None
    except _UNANSWERED:
        raise ReviewWriteRefusal(
            "may_have_posted: GitHub didn't answer the reply, so it may be on the thread already. Read the thread"
            " again with github_pr_status before you call again: a reply that is already there is refused with"
            " already_posted."
        ) from None
    return {"url": url}


def _complete(*, session_id: str, scope: SessionScope, ask_id: str, tool_name: str, args: ReviewWriteInput,
              call: _Call) -> dict:
    """Spend the approval and make the write, one write on the PR at a time."""
    assert scope.work_item_id is not None
    with review_write_lock(work_item_id=scope.work_item_id, target=f"{args.repo}#{args.number}"):
        approved = _spend_approval(scope=scope, session_id=session_id, ask_id=ask_id, tool_name=tool_name, args=args,
                                   call=call)
        target = approved.target
        with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
            try:
                pr = _client(integrations=integrations, target=target, number=args.number)
                login = _login(integrations=integrations, target=target)
            except _REFUSED as refused:
                raise _github_refused(refused, what="the read of the connection's account") from None
            except _UNANSWERED:
                raise ReviewWriteRefusal(
                    "provider_unavailable: GitHub didn't answer the read of the connection's account. Nothing was"
                    " written. Call again."
                ) from None
            if login.casefold() != approved.card.login.casefold():
                # The card named the account the write posts as, and the connection now signs in as another.
                raise ReviewWriteRefusal("go_changed: the Project's GitHub connection now posts as another account")
            return _write(pr=pr, approved=approved)


async def write_review(*, session_id: str, scope: SessionScope, request: QuestionRequest | None, tool_name: str,
                       args: ReviewWriteInput) -> dict:
    now = datetime.now(UTC)
    if request is None:
        if scope.harness != "anton":
            raise ReviewWriteRefusal("invalid_request")
        call_id, deadline = str(uuid4()), now + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS)
    else:
        call_id = request.ask_id(scope=scope, session_id=session_id)
        deadline = request.deadline(now=now, scope=scope)
    expires = deadline - timedelta(seconds=WRITE_ALLOWANCE_SECONDS)
    with _running(db_uri=scope.db_uri, call_id=call_id, expires=expires) as call:
        try:
            ask = await asyncio.to_thread(_admit, session_id=session_id, scope=scope, tool_name=tool_name,
                                          arguments=args.model_dump(), call=call)
            await _wait(db_uri=scope.db_uri, ask_id=ask.ask_id, call=call)
            return await asyncio.to_thread(_complete, session_id=session_id, scope=scope, ask_id=ask.ask_id,
                                           tool_name=tool_name, args=args, call=call)
        except asyncio.CancelledError:
            # The call's own task ended, as at a graceful shutdown or Anton's Stop, so nothing waits on the card.
            await asyncio.to_thread(cancel, db_uri=scope.db_uri, call_id=call_id, disconnected=True)
            raise


async def _wait(*, db_uri: str, ask_id: str, call: _Call) -> None:
    """Return once the person allowed the write. Raise the refusal for every other end."""
    async with notifier_for(db_uri=db_uri).subscribe() as wake:
        while True:
            wake.clear()
            if call.cancelled.is_set():
                raise ReviewWriteRefusal("no_answer")
            if await asyncio.to_thread(_answered, db_uri=db_uri, ask_id=ask_id):
                return
            if not await wake.wait(timeout=max(0, (call.expires - datetime.now(UTC)).total_seconds())):
                # The writer lock picks the winner when the person answered just as the timer fired.
                broker = get_ask_broker(db_uri=db_uri)
                await asyncio.to_thread(broker.settle_deadlines, ask_ids=[ask_id], now=call.expires)
                if await asyncio.to_thread(_answered, db_uri=db_uri, ask_id=ask_id):
                    return
                raise ReviewWriteRefusal("no_answer")
