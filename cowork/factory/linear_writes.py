"""Approve each visible Linear write in Cowork and bind the user's decision to its exact target."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import CodeProject
from cowork.coding.redaction import redact_text
from cowork.factory.ask_answers import ReachesPeopleAnswer, invalid_answer
from cowork.factory.ask_broker import record_opening_in_transaction, settle_in_transaction, withdraw_in_transaction
from cowork.factory.ask_records import Ask, Grant, ask_from_row
from cowork.factory.connector_reads import LINEAR_CONNECTION_MISSING
from cowork.factory.contract import ASK_USER_TIMEOUT_SECONDS, LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL
from cowork.factory.handoffs import approved_start_draft, current_flow_session, latest_writer_plan
from cowork.factory.linear_contracts import (
    Description, LinearCard, LinearChange, LinearCreateInput, LinearPart, LinearPartsCard, LinearRefusal,
    LinearTicketCard, LinearUpdateCard, LinearUpdateInput, TicketTitle,
)
from cowork.factory.mcp_questions import QuestionRequest, RecentCancellations
from cowork.factory.models import AskRow, LinearWriteReceipt
from cowork.factory.notifier import notifier_for
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.work_item_contracts import SourceLink, WorkItem
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


class _TicketAnswer(ReachesPeopleAnswer):
    title: TicketTitle
    description: Description


def answer_linear(*, db: Session, row: AskRow, body: object) -> None:
    """Keep the visible edits private in the ask binding; a CLI grant cannot write this answer."""
    if row.kind != "reaches_people" or not row.linear_binding or row.secret or "inbox" not in row.answerable_in:
        raise invalid_answer()
    kind = row.linear_write["kind"]
    try:
        if kind == "ticket" and isinstance(body, dict) and body.get("decision") == "allow_once":
            answer = _TicketAnswer.model_validate(body)
            if (not answer.title.strip() or redact_text(answer.title) != answer.title
                    or redact_text(answer.description) != answer.description):
                raise invalid_answer()
            row.linear_binding = {**row.linear_binding, "edited": {"title": answer.title, "description": answer.description}}
        else:
            answer = ReachesPeopleAnswer.model_validate(body)
    except ValidationError:
        raise invalid_answer() from None
    if answer.decision not in ("allow_once", "deny") or "note" in answer.model_fields_set:
        raise invalid_answer()
    decision = {"ticket": "create_ticket", "sub_issues": "create_sub_issues", "update": "update_issue"}[kind]
    settle_in_transaction(session=db, row=row, decision=decision if answer.decision == "allow_once" else "not_now",
                          source="window", answered_in="inbox")


@dataclass(frozen=True)
class _Target:
    item: WorkItem
    project: CodeProject
    connection: str
    team: str


@dataclass(frozen=True)
class _Preview:
    connection: str
    team: str
    changes: list[LinearChange]


def _target(*, db: Session, scope: SessionScope, session_id: str) -> _Target:
    if not scope.work_item_id:
        raise LinearRefusal("not_allowed")
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)
    except WorkItemNotFound:
        raise LinearRefusal("not_allowed") from None
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    if (not launch or launch.seq != scope.launch_seq or launch.work_item_id != item.id or item.project_id != scope.project_id
            or item.state != "in_progress" or session_id not in item.session_ids):
        raise LinearRefusal("not_allowed")
    project, team = connector_read_scope_in_session(session=db, project_id=scope.project_id)
    names = {conn.name for conn in project.connections if conn.provider == "linear"}
    if len(names) > 1:
        raise LinearRefusal("connection_ambiguous")
    if not names:
        raise LinearRefusal(LINEAR_CONNECTION_MISSING)
    if not team:
        raise LinearRefusal("out_of_scope")
    return _Target(item, project, names.pop(), team)


def _parent(item: WorkItem) -> str | None:
    return next((source.ref for source in item.sources if source.provider == "linear"), None)


def _authorize_update(*, target: _Target, args: LinearUpdateInput) -> None:
    allowed = {source.ref.casefold() for source in target.item.sources if source.provider == "linear"}
    allowed.update(part.ticket_ref.casefold() for part in target.item.parts if part.ticket_ref)
    if args.issue.casefold() not in allowed:
        raise LinearRefusal("not_allowed")


def preview_hook(*, session_id: str, scope: SessionScope, tool_name: str, arguments: dict) -> _Preview | None:
    """Resolve an update's before and after outside the broker's writer transaction."""
    if tool_name != LINEAR_UPDATE_TOOL:
        return None
    from cowork.factory.linear_provider import LinearProvider

    try:
        args = LinearUpdateInput.model_validate(arguments)
    except ValidationError:
        raise LinearRefusal("invalid_argument") from None
    with read_transaction(db_uri=scope.db_uri) as db:
        target = _target(db=db, scope=scope, session_id=session_id)
        _authorize_update(target=target, args=args)
    with LinearProvider(project=target.project, connection=target.connection, team=target.team,
                        sources=target.item.sources) as provider:
        changes = provider.preview(args)
    if not changes:
        raise LinearRefusal("invalid_argument")
    return _Preview(target.connection, target.team, changes)


def _create_card(*, db: Session, target: _Target, scope: SessionScope, session_id: str,
                 args: LinearCreateInput) -> LinearTicketCard:
    item = target.item
    if (scope.flow_agent != "start_work" or item.flow_step != "start_work" or item.work_kind == "general"
            or item.agent_step != "create_ticket" or _parent(item) is not None
            or current_flow_session(session=db, item=item) != session_id
            or approved_start_draft(session=db, item=item, subject_session_id=session_id) is None):
        raise LinearRefusal("not_allowed")
    return LinearTicketCard(team=target.team, priority=item.priority, title=args.title, description=args.description)


def _parts_card(*, db: Session, target: _Target, scope: SessionScope, session_id: str) -> tuple[LinearPartsCard, int]:
    from cowork.factory.launch_frame import launch_part_label

    item = target.item
    parent = _parent(item)
    if (scope.flow_agent != "build" or item.flow_step != "build" or not parent
            or launch_part_label(session=db, session_id=session_id) is not None
            or current_flow_session(session=db, item=item, same_part_as=session_id) != session_id):
        raise LinearRefusal("not_allowed")
    approval = latest_writer_plan(session=db, item=item, session_id=session_id)
    if (not approval or approval.state != "answered" or approval.decision != "approve_review_edits" or not approval.parts):
        raise LinearRefusal("not_allowed")
    # Only the approved proposal confers membership: a combine may have added unrelated Done parts.
    actual = {part.label: part for part in item.parts}
    parts = []
    for suggested in approval.parts:
        part = actual.get(suggested["label"])
        if not part or (part.behavior, part.repository_ids) != (suggested["behavior"], suggested["repository_ids"]):
            raise LinearRefusal("not_allowed")
        repositories = ", ".join(next((repo.repo for repo in item.repositories if repo.resource_id == rid), rid)
                                 for rid in part.repository_ids)
        parts.append(LinearPart(label=part.label, title=part.behavior,
                                description=f"Part {part.label} of {parent}. Repositories: {repositories}."))
    return LinearPartsCard(team=target.team, parent=parent, parts=parts), approval.opened_seq


def _fingerprint(tool_name: str, data: object) -> str:
    return hashlib.sha256(json.dumps([tool_name, data], ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def _open(*, db: Session, target: _Target, scope: SessionScope, session_id: str, ask_id: str, tool_name: str,
          card: LinearCard, fingerprint: str, hook: bool, expires: datetime | None, call_id: str | None) -> Ask:
    from cowork.factory.contract import COWORK_MCP_SERVER

    rows = db.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.work_item_id == target.item.id,
                                      col(AskRow.linear_binding).is_not(None),
                                      col(AskRow.linear_binding)["fingerprint"].as_string() == fingerprint)
                   .order_by(col(AskRow.opened_seq).desc())).all()
    group = card.kind == "sub_issues"
    for row in rows:
        binding = row.linear_binding
        if binding.get("abandoned") or (not group and row.expires_at and row.expires_at <= datetime.now(UTC)):
            continue
        if ((not group and binding["launch"] != scope.launch_seq) or binding["connection"] != target.connection
                or binding["team"] != target.team or row.state not in ("open", "answered")):
            continue
        if group or row.ask_id == ask_id or (not hook and binding["hook"] and binding.get("call_id") in (None, call_id)):
            if row.linear_write != card.model_dump(mode="json"):
                raise LinearRefusal("go_changed")
            if call_id and not group:
                row.linear_binding = {**binding, "call_id": call_id}
                db.add(row)
            return ask_from_row(row=row)
        if hook and binding["hook"] and not binding.get("call_id"):
            row.linear_binding = {**binding, "abandoned": True}
            if row.state == "open":
                withdraw_in_transaction(session=db, row=row, reason="Superseded by a newer request")
            db.add(row)
        elif not hook and row.state == "open":
            # Two tools cannot race to spend the same proposed write.
            raise LinearRefusal("not_allowed")
    name = f"mcp__{COWORK_MCP_SERVER}__{tool_name}"
    summary = {"ticket": "Create the Linear ticket", "sub_issues": "Create the Linear sub-issues",
               "update": "Update the Linear issue"}[card.kind]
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
    row.linear_binding = {"fingerprint": fingerprint, "connection": target.connection, "team": target.team,
                          "launch": scope.launch_seq, "hook": hook, "call_id": call_id, "priority": target.item.priority}
    db.add(row)
    return opened


def open_linear_parts(*, db: Session, scope: SessionScope, session_id: str) -> Ask:
    """Called after the approved split writes its parts, in the same transaction."""
    target = _target(db=db, scope=scope, session_id=session_id)
    card, opening = _parts_card(db=db, target=target, scope=scope, session_id=session_id)
    return _open(db=db, target=target, scope=scope, session_id=session_id, ask_id=str(uuid4()),
                 tool_name=LINEAR_CREATE_TOOL, card=card, fingerprint=_fingerprint(LINEAR_CREATE_TOOL, opening),
                 hook=False, expires=None, call_id=None)


def _prepare(*, db: Session, session_id: str, scope: SessionScope, tool_name: str, arguments: dict, ask_id: str,
             preview: _Preview | None, hook: bool, expires: datetime, call_id: str | None) -> Ask:
    target = _target(db=db, scope=scope, session_id=session_id)
    try:
        if tool_name == LINEAR_CREATE_TOOL:
            args = LinearCreateInput.model_validate(arguments)
            if args.parent is not None:
                card, opening = _parts_card(db=db, target=target, scope=scope, session_id=session_id)
                if args.parent != card.parent:
                    raise LinearRefusal("not_allowed")
                if args.part_label not in {part.label for part in card.parts}:
                    raise LinearRefusal("invalid_argument")
                if next(part.ticket_ref for part in target.item.parts if part.label == args.part_label):
                    raise LinearRefusal("not_allowed")
                # Only the approval writes this shared ask. Each tool and hook subscribes to that one opening.
                row = db.exec(select(AskRow).where(
                    AskRow.work_item_id == target.item.id, AskRow.session_id == session_id,
                    col(AskRow.linear_binding)["fingerprint"].as_string() == _fingerprint(LINEAR_CREATE_TOOL, opening),
                ).order_by(col(AskRow.opened_seq).desc())).first()
                if row is None or row.linear_write != card.model_dump(mode="json"):
                    raise LinearRefusal("not_allowed")
                if (row.linear_binding["connection"], row.linear_binding["team"]) != (target.connection, target.team):
                    raise LinearRefusal("go_changed")
                return ask_from_row(row=row)
            card = _create_card(db=db, target=target, scope=scope, session_id=session_id, args=args)
        elif tool_name == LINEAR_UPDATE_TOOL:
            args = LinearUpdateInput.model_validate(arguments)
            _authorize_update(target=target, args=args)
            if preview is None or (preview.team, preview.connection) != (target.team, target.connection):
                raise LinearRefusal("go_changed")
            card = LinearUpdateCard(team=target.team, issue=args.issue, changes=preview.changes)
        else:
            raise LinearRefusal("invalid_argument")
    except ValidationError:
        raise LinearRefusal("invalid_argument") from None
    return _open(db=db, target=target, scope=scope, session_id=session_id, ask_id=ask_id, tool_name=tool_name,
                 card=card, fingerprint=_fingerprint(tool_name, args.model_dump()), hook=hook, expires=expires, call_id=call_id)


def prepare_hook(*, db: Session, session_id: str, scope: SessionScope, tool_name: str, arguments: dict, ask_id: str,
                 preview: _Preview | None = None) -> Ask:
    return _prepare(db=db, session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments,
                    ask_id=ask_id, preview=preview, hook=True, call_id=None,
                    expires=datetime.now(UTC) + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS))


def abandon_hook(*, db_uri: str, ask_id: str, session_id: str) -> None:
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row and row.session_id == session_id and row.state == "open" and row.linear_binding
                and row.linear_binding["hook"] and not row.linear_binding.get("call_id")):
            withdraw_in_transaction(session=db, row=row, reason="Agent withdrew the request")
    notifier_for(db_uri=db_uri).publish()


_cancelled: dict[str, RecentCancellations] = {}


def cancel(*, db_uri: str, call_id: str) -> None:
    with writer_lock(db_uri=db_uri):
        _cancelled.setdefault(db_uri, RecentCancellations()).add(call_id)
        with write_transaction(db_uri=db_uri) as db:
            row = db.exec(select(AskRow).where(col(AskRow.linear_binding)["call_id"].as_string() == call_id,
                                               AskRow.state == "open")).first()
            if row is not None:
                withdraw_in_transaction(session=db, row=row, reason="Agent withdrew the request")
    notifier_for(db_uri=db_uri).publish()


def _state(*, db_uri: str, ask_id: str, call_id: str) -> str:
    with read_transaction(db_uri=db_uri) as db:
        if call_id in _cancelled.get(db_uri, ()):
            raise LinearRefusal("no_answer")
        row = db.get(AskRow, ask_id)
        if not row or row.state not in ("open", "answered"):
            raise LinearRefusal("no_answer")
        if row.state == "answered":
            if row.answered_in != "inbox":
                raise LinearRefusal("no_answer")
            if row.decision == "not_now":
                raise LinearRefusal("ask_denied")
        return row.state


def _admit(*, scope: SessionScope, session_id: str, tool_name: str, arguments: dict, call_id: str, expires: datetime) -> Ask:
    # Reconnect after the provider accepted an update but its reply was lost. Its original patch may no longer
    # apply to the issue; use its existing approved before/after values so the provider can reconcile the write.
    if tool_name == LINEAR_UPDATE_TOOL:
        with read_transaction(db_uri=scope.db_uri) as db:
            previous = db.exec(select(AskRow).where(
                AskRow.user_id == scope.user_id, AskRow.project_id == scope.project_id,
                AskRow.work_item_id == scope.work_item_id, AskRow.session_id == session_id,
                AskRow.state == "answered", AskRow.answered_in == "inbox", AskRow.decision == "update_issue",
                col(AskRow.linear_binding)["call_id"].as_string() == call_id,
            )).first()
            if previous and previous.linear_binding["fingerprint"] == _fingerprint(tool_name, arguments):
                if db.get(LinearWriteReceipt, (scope.work_item_id, f"update:{previous.ask_id}")):
                    return ask_from_row(row=previous)
    preview = preview_hook(session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments)
    with write_transaction(db_uri=scope.db_uri) as db:
        if call_id in _cancelled.get(scope.db_uri, ()) or expires <= datetime.now(UTC):
            raise LinearRefusal("no_answer")
        ask = _prepare(db=db, session_id=session_id, scope=scope, tool_name=tool_name, arguments=arguments, ask_id=call_id,
                       preview=preview, hook=False, call_id=call_id, expires=expires)
    notifier_for(db_uri=scope.db_uri).publish()
    return ask


def _approved(*, db: Session, scope: SessionScope, session_id: str, ask_id: str, args: LinearCreateInput | LinearUpdateInput,
              call_id: str) -> tuple[_Target, AskRow, LinearCard]:
    target = _target(db=db, scope=scope, session_id=session_id)
    row = db.get(AskRow, ask_id)
    if (row is None or row.user_id != scope.user_id or row.project_id != scope.project_id or row.session_id != session_id
            or row.work_item_id != target.item.id or row.state != "answered" or row.answered_in != "inbox"
            or not row.linear_binding or call_id in _cancelled.get(scope.db_uri, ())):
        raise LinearRefusal("no_answer")
    card = ask_from_row(row=row).linear_write
    if card is None or row.decision != {"ticket": "create_ticket", "sub_issues": "create_sub_issues",
                                        "update": "update_issue"}[card.kind]:
        raise LinearRefusal("ask_denied")
    binding = row.linear_binding
    if (binding["team"], binding["connection"]) != (target.team, target.connection):
        raise LinearRefusal("go_changed")
    if card.kind != "sub_issues" and binding.get("call_id") != call_id:
        raise LinearRefusal("go_changed")
    if isinstance(args, LinearCreateInput):
        if target.item.priority != binding["priority"]:
            raise LinearRefusal("go_changed")
        if args.parent is None:
            if card != _create_card(db=db, target=target, scope=scope, session_id=session_id, args=args):
                raise LinearRefusal("go_changed")
        else:
            parts, opening = _parts_card(db=db, target=target, scope=scope, session_id=session_id)
            if card != parts or args.parent != parts.parent or binding["fingerprint"] != _fingerprint(LINEAR_CREATE_TOOL, opening):
                raise LinearRefusal("go_changed")
    else:
        _authorize_update(target=target, args=args)
        if card.kind != "update" or card.issue != args.issue:
            raise LinearRefusal("go_changed")
    return target, row, card


def _needs_new_issue_id(*, db_uri: str, target: _Target, key: str) -> bool:
    """Whether the issue UUID reserved for ``key`` was for another connection or team than the Project's current one,
    with no issue there that this connection can read. Linear may refuse a UUID it saw elsewhere, so the create then
    needs a new one. An issue left in the earlier team refuses the create, so the work item never gets two.

    A Project holds one Linear connection, so a replaced one can no longer be asked."""
    from cowork.factory.linear_provider import LinearProvider

    with read_transaction(db_uri=db_uri) as db:
        receipt = db.get(LinearWriteReceipt, (target.item.id, key))
        earlier = db.get(AskRow, receipt.ask_id) if receipt is not None and not receipt.source else None
        if earlier is None or not earlier.linear_binding:
            return False
        connection, team = earlier.linear_binding["connection"], earlier.linear_binding["team"]
        provider_id = receipt.provider_id
    if (connection, team) == (target.connection, target.team):
        return False
    with LinearProvider(project=target.project, connection=target.connection, team=team,
                        sources=target.item.sources) as provider:
        left = provider.reserved(provider_id)
    if left is None:
        return True
    if team == target.team:
        return False  # The create takes over its own issue.
    raise LinearRefusal(f"go_changed: an earlier approval already created {left.ref} in team {team}. Archive it in Linear "
                        "to create another, or select that team in the Project again to link it.")


def _complete(*, session_id: str, scope: SessionScope, ask_id: str, call_id: str,
              args: LinearCreateInput | LinearUpdateInput) -> dict:
    from cowork.factory.linear_provider import LinearProvider
    from cowork.factory.work_items import add_linear_source_in_transaction

    assert scope.work_item_id is not None
    if isinstance(args, LinearUpdateInput):
        key = f"update:{ask_id}"
    else:
        key = f"part:{args.part_label}" if args.parent is not None else "ticket"
    with work_item_lock(scope.work_item_id):
        with read_transaction(db_uri=scope.db_uri) as db:
            target, _, _ = _approved(db=db, scope=scope, session_id=session_id, ask_id=ask_id, args=args, call_id=call_id)
        new_id = _needs_new_issue_id(db_uri=scope.db_uri, target=target, key=key)
        with write_transaction(db_uri=scope.db_uri) as db:
            target, row, card = _approved(db=db, scope=scope, session_id=session_id, ask_id=ask_id, args=args, call_id=call_id)
            receipt = db.get(LinearWriteReceipt, (target.item.id, key))
            if receipt and receipt.source:
                # Only a replay of this request may retrieve its result. A new create is a second ticket.
                if receipt.ask_id != ask_id or not isinstance(args, LinearUpdateInput):
                    raise LinearRefusal("not_allowed")
                source = SourceLink.model_validate(receipt.source)
                return {"id": source.ref, "url": source.url}
            if receipt is not None and receipt.ask_id != ask_id:
                # A new approval may correct a rejected title. The provider checks any issue already at the reserved
                # UUID against all approved fields.
                receipt.ask_id = ask_id
                if new_id:
                    receipt.provider_id = str(uuid4())
            if receipt is None:
                receipt = LinearWriteReceipt(work_item_id=target.item.id, target=key, ask_id=ask_id, provider_id=str(uuid4()))
            db.add(receipt)
            provider_id = receipt.provider_id
            if isinstance(args, LinearCreateInput):
                if card.kind == "ticket":
                    approved = row.linear_binding["edited"]
                else:
                    part = next((part for part in card.parts if part.label == args.part_label), None)
                    if part is None:
                        raise LinearRefusal("not_allowed")
                    approved = {"title": part.title, "description": part.description}
        # Reserve the provider id before sending: a response lost after Linear committed retries with that same id.
        with LinearProvider(project=target.project, connection=target.connection, team=target.team,
                            sources=target.item.sources) as provider:
            if isinstance(args, LinearUpdateInput):
                assert card.kind == "update"
                source = provider.update(args, card.changes)
            else:
                source = provider.create(id=provider_id, parent=args.parent, priority=target.item.priority, **approved)
        with write_transaction(db_uri=scope.db_uri) as db:
            receipt = db.get(LinearWriteReceipt, (target.item.id, key))
            receipt.source = source.model_dump(mode="json")
            db.add(receipt)
            if key == "ticket":
                item = add_linear_source_in_transaction(session=db, owner_user_id=scope.user_id,
                                                        work_item_id=target.item.id, source=source)
                from cowork.factory.handoff_answers import after_linear_ticket_created
                after_linear_ticket_created(session=db, item=item, session_id=session_id)
        notifier_for(db_uri=scope.db_uri).publish()
    return {"id": source.ref, "url": source.url}


async def write_issue(*, session_id: str, scope: SessionScope, request: QuestionRequest | None,
                      args: LinearCreateInput | LinearUpdateInput) -> dict:
    now = datetime.now(UTC)
    if request is None:
        if scope.harness != "anton":
            raise LinearRefusal("invalid_request")
        call_id, expires = str(uuid4()), now + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS)
    else:
        call_id = request.ask_id(scope=scope, session_id=session_id)
        expires = request.deadline(now=now, scope=scope)
    tool = LINEAR_CREATE_TOOL if isinstance(args, LinearCreateInput) else LINEAR_UPDATE_TOOL
    try:
        ask = await asyncio.to_thread(_admit, session_id=session_id, scope=scope, tool_name=tool, arguments=args.model_dump(),
                                      call_id=call_id, expires=expires)
        async with notifier_for(db_uri=scope.db_uri).subscribe() as wake:
            while True:
                wake.clear()
                state = await asyncio.to_thread(_state, db_uri=scope.db_uri, ask_id=ask.ask_id, call_id=call_id)
                if state == "answered":
                    break
                if not await wake.wait(timeout=max(0, (expires - datetime.now(UTC)).total_seconds())):
                    await asyncio.to_thread(cancel, db_uri=scope.db_uri, call_id=call_id)
                    raise LinearRefusal("no_answer")
        return await asyncio.to_thread(_complete, session_id=session_id, scope=scope, ask_id=ask.ask_id, call_id=call_id, args=args)
    except asyncio.CancelledError:
        await asyncio.to_thread(cancel, db_uri=scope.db_uri, call_id=call_id)
        raise


def created_part_source(*, session: Session, work_item_id: str, label: str) -> SourceLink | None:
    """The only sub-issue that part_set can attach to this part."""
    receipt = session.get(LinearWriteReceipt, (work_item_id, f"part:{label}"))
    return SourceLink.model_validate(receipt.source) if receipt and receipt.source else None
