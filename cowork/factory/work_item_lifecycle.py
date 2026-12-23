"""Confirm a selection once and commit its transitions together. The approved local work goes in the background
(``follow_pending_cleanup``) once the close's Undo toast is over."""

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Collection, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import NamedTuple
from uuid import uuid4

from sqlalchemy import or_
from sqlmodel import Session, col, select

from cowork.coding.skill_runtime import remove_skill_snapshot
from cowork.common.paths import desktop_coding_root
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.factory.ask_answers import hook_question_texts
from cowork.factory.ask_broker import get_ask_broker, open_waits, reopen_launch_ask, withdraw_in_transaction
from cowork.factory.ask_records import draft_pr_of, linear_kind_of
from cowork.factory.branch_worktrees import branch_operation_lock
from cowork.factory.contract import SESSION_ID_PATTERN, SessionCloseEnd
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.first_start import first_start_row
from cowork.factory.handoffs import starts_on_their_way, wrote_closing_note
from cowork.factory.inbox_new import read_waiting_line
from cowork.factory.lifecycle_contracts import (
    Action, BulkChange, Confirmation, LifecycleResult, LocalBranch, LocalFile, OpenAsk, RunningAgent, Unavailable,
)
from cowork.factory.lifecycle_receipt import (
    CleanupReceipt, FirstStart, LifecycleReceipt, ReceiptFolder, read_receipt, stored_receipt,
)
from cowork.factory.lifecycle_wake import cleanup_wake
from cowork.factory.mail import notify_coordinator_in_transaction
from cowork.factory.measurement_rollups import ensure_work_item_rollup, set_work_item_outcome
from cowork.factory.models import (
    AskRow, FactoryBranchWorktree, FactoryEventRow, FactoryLaunchCancellation, FactoryLifecycleOperation,
    FactorySendRecordRow, FactorySessionRecordRow, FactorySessionRow, FactoryWorkItemRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_state import INACTIVE_SESSION_STATES, SessionProjection
from cowork.factory.sign_off_line import agents_with_line_on_its_way
from cowork.factory.stop_commands import lifecycle_stop_capability
from cowork.factory.work_item_cleanup import CleanupInventory, apply_item, inspect_items, restore_item
from cowork.factory.work_item_close_ends import close_ends, processless_ends, undo_toast_ends
from cowork.factory.work_item_contracts import WorkItem, short_work_item_id
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.work_items import (
    WorkItemNotFound, _change_in_transaction, _dropped_from, _owned_row, _read, get_work_item, get_work_item_in_transaction,
)
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


logger = logging.getLogger(__name__)


class InvalidTransition(Exception):
    def __init__(self, state: str):
        self.state = state
        super().__init__(state)


@dataclass
class Check:
    item: WorkItem
    asks: list[AskRow]
    agents: list[SessionProjection]
    inventory: CleanupInventory | None
    cleanup_only: bool
    #: The agents at rest (``_at_rest``), which the close ends with the work item and never lists.
    finished: list[SessionProjection] = field(default_factory=list)
    #: The ids of the ``agents`` that wait on the person; the others work.
    needs_you: frozenset[str] = frozenset()


def _lifecycle_ask(ask: AskRow) -> bool:
    """The hand-off itself can go silently. Rerun is an actionable proposal even though both use next_agent."""
    return ask.kind == "next_agent" and bool(ask.handoff) and not ask.handoff.get("redo_of")


def _asks(session: Session, item: WorkItem, action: Action) -> list[AskRow]:
    # Older hook asks can name just their session. A row explicitly owned by another item stays there.
    found = session.exec(select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.state == "open",
        col(AskRow.kind).not_in(("rule_proposal", "writer_reopen")),
        or_(AskRow.work_item_id == item.id,
            col(AskRow.work_item_id).is_(None) & col(AskRow.session_id).in_(item.session_ids)),
    ).order_by(col(AskRow.ask_id))).all()
    if action == "drop":
        # A kept card waits for the user, not for an agent Drop ends, so it closes with the item.
        return [row for row in found if row.kind in ("next_agent", "kept_ask")]
    return list(found)


def _agents(session: Session, item: WorkItem) -> list[SessionProjection]:
    rows = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.user_id == item.owner_user_id, FactorySessionRow.project_id == item.project_id,
        col(FactorySessionRow.session_id).in_(item.session_ids),
    ).order_by(col(FactorySessionRow.session_id))).all()
    projections = (SessionProjection.model_validate(row.projection) for row in rows)
    return [agent for agent in projections
            if agent.work_item_id in (None, item.id) and agent.state not in INACTIVE_SESSION_STATES]


def _at_rest(session: Session, agent: SessionProjection, *, lines: Collection[str]) -> bool:
    """Whether the agent neither works nor waits on the person, so a close ends it without listing it. It sits Idle,
    and nothing starts its next turn: no wakeup, background task or cron of its own, no turn a records delete hid
    (``deleted_turn_index``), no Stop under way, no text in desktop main's queue for its launch, and no line on its
    way to it (``lines``, from ``agents_with_line_on_its_way``). No ask of its own holds it either: a relaunch leaves
    a submitted sign-off open under an Idle row (``ask_broker.submitted_sign_off``)."""
    if (agent.state != "idle" or agent.pending_wakeups or agent.background_tasks or agent.recurring_crons
            or agent.deleted_turn_index is not None or agent.stop_attempt is not None or agent.session_id in lines):
        return False
    queued = session.exec(select(FactorySendRecordRow.record_id).where(
        FactorySendRecordRow.session_id == agent.session_id, FactorySendRecordRow.state == "queued",
        FactorySendRecordRow.launch_seq == agent.launch_seq,
    ).limit(1)).first()
    return queued is None and not open_waits(session=session, session_id=agent.session_id)


def _needs_you(session: Session, agent: SessionProjection) -> bool:
    return agent.group == "needs_you" or open_waits(session=session, session_id=agent.session_id)


def _running(item_id: str, agent: SessionProjection, *, needs_you: bool) -> RunningAgent:
    return RunningAgent(work_item_id=item_id, session_id=agent.session_id, name=agent.name, harness=agent.harness,
                        launch_seq=agent.launch_seq, stop_capability=lifecycle_stop_capability(agent),
                        doing="needs_you" if needs_you else "working")


def _todo_check(*, item: WorkItem, action: Action) -> Check:
    """A to-do has no agent, ask or checkout, so its moves check nothing else: Done and Drop from a Draft, and
    Reopen, which Undo also takes, from Done or Dropped."""
    if (action in {"done", "drop"} and item.state == "draft") or (action == "reopen" and item.state in {"done", "dropped"}):
        return Check(item, [], [], None, False)
    raise InvalidTransition(item.state)


def _check(session: Session, *, item: WorkItem, action: Action, inventory: CleanupInventory | None) -> Check:
    if item.item_type == "todo":
        return _todo_check(item=item, action=action)
    if item.item_type != "work_item":
        raise InvalidTransition(item.state)
    if action == "reopen" and item.state in {"done", "dropped"}:
        return Check(item, [], [], None, False)
    dest = "done" if action == "done" else "dropped"
    if action != "reopen" and item.state == dest and item.pending_close == "cleanup":
        return Check(item, [], [], inventory, True)
    if (action == "done" and item.state == "in_progress") or (action == "drop" and item.state in {"draft", "in_progress"}):
        agents = _agents(session, item)
        lines = agents_with_line_on_its_way(db=session, owner=item.owner_user_id) if agents else {}
        finished = [agent for agent in agents if _at_rest(session, agent, lines=lines)]
        running = [agent for agent in agents if agent not in finished]
        return Check(item, _asks(session, item, action), running, inventory, False, finished,
                     frozenset(agent.session_id for agent in running if _needs_you(session, agent)))
    raise InvalidTransition(item.state)


def _findings(checks: list[Check], action: Action, selection: str) -> tuple[LifecycleResult, str]:
    result = LifecycleResult()
    facts = []
    for check in checks:
        item_id = check.item.id
        asks = [a for a in check.asks if action == "done" and not _lifecycle_ask(a)]
        result.open_asks.extend(OpenAsk(work_item_id=item_id, ask_id=a.ask_id, session_id=a.session_id, summary=a.summary,
                                        draft_pr=draft_pr_of(row=a), linear_kind=linear_kind_of(row=a),
                                        question_texts=hook_question_texts(row=a))
                                for a in asks)
        result.running_agents.extend(_running(item_id, agent, needs_you=agent.session_id in check.needs_you)
                                     for agent in check.agents)
        targets = []
        if check.inventory is not None:
            inventory = check.inventory
            result.uncommitted_files.extend(LocalFile(work_item_id=item_id, **f) for f in inventory.files)
            result.unpushed_branches.extend(LocalBranch(work_item_id=item_id, **b) for b in inventory.branches)
            result.unavailable.extend(Unavailable(work_item_id=item_id, reason=p) for p in inventory.unavailable)
            targets = [t.model_dump(mode="json", exclude={"held_by"}) for t in inventory.targets]
        facts.append((item_id, check.item.state, check.item.title, check.item.updated_at.isoformat(), check.item.pending_close, targets,
                      [(a.ask_id, a.opened_seq, a.summary) for a in asks],
                      [(a.session_id, a.name, a.harness, a.launch_seq, lifecycle_stop_capability(a)) for a in check.agents]))
    token = hashlib.sha256(json.dumps([selection, facts], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result, token


def _members(db: Session, item: WorkItem) -> Sequence[FactorySessionRecordRow]:
    return db.exec(select(FactorySessionRecordRow).where(
        FactorySessionRecordRow.work_item_id == item.id, FactorySessionRecordRow.user_id == item.owner_user_id,
        FactorySessionRecordRow.project_id == item.project_id,
        or_(col(FactorySessionRecordRow.session_id).in_(item.session_ids), col(FactorySessionRecordRow.verified_launch_item).is_(True)),
    )).all()


def _manual_outcome(db: Session, item: WorkItem, action: Action, when: datetime, members: Sequence[FactorySessionRecordRow]) -> None:
    """PR-backed outcomes already belong to the observation worker; a pending first link counts as open."""
    if item.prs:
        outcome, finished = item.outcome, item.finished_at
        if any(pr.state in {"draft", "open"} for pr in item.prs):
            outcome, finished = "open", None
        source = "pr"
    else:
        outcome = {"done": "accepted", "drop": "abandoned", "reopen": "open"}[action]
        finished = when if action == "done" else None
        source = "work_item"
    for member in members:
        if (member.outcome, member.finished_at, member.outcome_source) != (outcome, finished, source):
            member.outcome, member.finished_at, member.outcome_source = outcome, finished, source
            member.record_version += 1
    ensure_work_item_rollup(session=db, work_item_id=item.id, work_kind=item.work_kind, started_at=item.created_at,
                            sources=item.sources, awaiting_first_session=True)
    set_work_item_outcome(session=db, work_item_id=item.id, outcome=outcome, finished_at=finished,
                          closed_as_done=action == "done")


class _ReturnedCard(NamedTuple):
    """The first agent's card a Reopen opens again, and why its last launch failed, if it did."""

    ask: AskRow
    reason: str | None


def _first_agent_card(*, session: Session, row: FactoryWorkItemRow) -> _ReturnedCard | None:
    """The first agent's card that ``row``, a work item a Reopen just moved to Draft or In progress, needs back so that
    it has a Start, or None when it needs none."""
    first = read_receipt(stored=row.lifecycle_receipt).first_start
    failed = False
    if first is not None:
        ask = session.get(AskRow, first.ask_id)
        waits = ask is not None and ask.opened_seq == first.opened_seq and ask.state == "withdrawn"
    elif row.state == "draft":
        # A Start clicked just before the drop left no open ask for the receipt to name, and its go check withdrew
        # the ask, as the work item had closed.
        ask = first_start_row(session=session, owner=row.owner_user_id, work_item_id=row.id)
        waits = ask is not None and ask.state == "withdrawn"
    else:
        # A first launch that failed while the work item was closed left its go answered (``launches.fail_launch``).
        ask = session.get(AskRow, row.first_launch_id) if row.first_launch_id else None
        waits = failed = (ask is not None and ask.state == "answered" and ask.launch_session_id is not None
                          and session.get(FactoryLaunchCancellation, ask.launch_session_id) is not None)
    if (ask is None or not waits or not ask.proposal or ask.user_id != row.owner_user_id
            or ask.project_id != row.project_id or ask.work_item_id != row.id):
        return None
    return _ReturnedCard(ask, _launch_end_reason(session=session, ask=ask) if failed else ask.launch_failure_reason)


def _launch_end_reason(*, session: Session, ask: AskRow) -> str | None:
    """Why the launch of ``ask``'s go ended, as its ``session.ended`` event says."""
    ended = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.user_id == ask.user_id, FactoryEventRow.session_id == ask.launch_session_id,
        FactoryEventRow.kind == "session.ended",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    return ended.data.get("reason") if ended is not None else None


def _commit(db: Session, *, check: Check, action: Action, group: str | None, when: datetime, selection: str,
            confirmed: str | None, operation_id: str | None, keep_branches: bool) -> WorkItem:
    def change(session: Session, row: FactoryWorkItemRow) -> None:
        members = _members(session, check.item) if check.item.item_type == "work_item" else []
        if not check.cleanup_only:
            if action == "reopen":
                if row.item_type == "todo":
                    # A to-do never leaves its Draft for work in progress.
                    row.state = "draft"
                else:
                    row.state = _dropped_from(row) or "in_progress"
                returned = _first_agent_card(session=session, row=row)
                if returned is not None:
                    reopen_launch_ask(session=session, row=returned.ask, reason=returned.reason,
                                      folder=returned.ask.launch_failure_folder)
                row.closed_reason = row.undo_token = row.dropped_from = None
            else:
                if action == "drop":
                    row.dropped_from = row.state
                row.undo_token = group
                row.state = row.closed_reason = "done" if action == "done" else "dropped"
            if check.item.item_type != "todo":
                # A to-do has no agent and no cost, so it keeps no outcome rollup.
                _manual_outcome(session, check.item, action, when, members)
            if action == "reopen":
                row.lifecycle_receipt = stored_receipt(
                    receipt=LifecycleReceipt(operation_id=operation_id, selection=selection) if operation_id else None)
            else:
                row.lifecycle_receipt = stored_receipt(receipt=LifecycleReceipt(
                    selection=selection, confirmation_token=confirmed, operation_id=operation_id,
                    first_start=next((FirstStart(ask_id=a.ask_id, opened_seq=a.opened_seq) for a in check.asks
                                      if action == "drop" and (a.start_request_digest or a.ask_id == row.first_launch_id)), None),
                    folders=[ReceiptFolder(t.resource_id, t.branch, t.worktree_id)
                             for t in check.inventory.targets if t.worktree_id] if check.inventory else [],
                    launches={a.session_id: a.launch_seq for a in check.agents},
                    finished={a.session_id: a.launch_seq for a in check.finished},
                    stop_capabilities={a.session_id: lifecycle_stop_capability(a) for a in check.agents},
                    # The agents whose process the close ends, and when it closed (``work_item_close_ends``).
                    closed_at=when,
                    ends=close_ends(session=session, owner=row.owner_user_id, project_id=row.project_id,
                                    session_ids=list(check.item.session_ids)) if row.item_type == "work_item" else {},
                ))
        row.pending_close = None
        row.merge_check_due = False
        # The user's keep choice joins the grant after the token was computed, so the token stays the one shown.
        row.cleanup_consent = (check.inventory.with_kept_branches(keep=keep_branches).model_dump(mode="json")
                               if check.inventory and (check.inventory.targets or members) else None)

    result = _change_in_transaction(session=db, owner_user_id=check.item.owner_user_id, work_item_id=check.item.id, apply=change)
    if action != "reopen" and not check.cleanup_only:
        read_waiting_line(session=db, user_id=check.item.owner_user_id, work_item_id=check.item.id)
    for ask in check.asks:
        withdraw_in_transaction(session=db, row=ask, reason="withdrawn at close" if action == "done" else "work item dropped")
    return result


#: The outcome words of each action in the notice that tells the coordinator a work item closed or reopened.
_NOTICE_OUTCOMES: dict[Action, str] = {"done": "closed: Done", "drop": "closed: dropped", "reopen": "reopened"}


def _notify_coordinators(*, session: Session, items: Sequence[WorkItem], action: Action) -> None:
    """Tell the project's coordinator (``notify_coordinator_in_transaction``), in the caller's write, that each of
    ``items`` closed or reopened. The notice names only the work item's ids and the outcome, never its title."""
    outcome = _NOTICE_OUTCOMES[action]
    for item in items:
        short_id = short_work_item_id(work_item_id=item.id)
        notify_coordinator_in_transaction(
            session=session, user_id=item.owner_user_id, project_id=item.project_id,
            subject=f"Work item {short_id} {outcome}", body=f"Work item {short_id} ({item.id}) {outcome}.",
        )


def _cleanup_locked(*, db_uri: str, owner: str, item_id: str, at: datetime) -> None:
    """Run under the item's lifecycle lock; a concurrent Reopen cannot race the removal. Nothing goes while the Undo
    toast of the close that stored the consent still shows at ``at``, so an Undo finds every folder on disk."""
    with read_transaction(db_uri=db_uri) as session:
        row = _owned_row(session=session, owner_user_id=owner, work_item_id=item_id)
        consent = row.cleanup_consent
        if consent is None or row.pending_close is not None:
            return
        # A Reopen and a new close can land while this waited on the lock, so the toast is read again here.
        toast_ends = undo_toast_ends(receipt=read_receipt(stored=row.lifecycle_receipt), undo_token=row.undo_token)
        if toast_ends is not None and toast_ends > at:
            return
        approved = CleanupInventory.model_validate(consent)
        # A release for another item can also wake the worker. An item whose remaining folders
        # are all held needs no Git reads or database writes until one of its own holders releases.
        held = set(session.exec(select(FactoryBranchWorktree.resource_id, FactoryBranchWorktree.branch).where(
            FactoryBranchWorktree.work_item_id == item_id, col(FactoryBranchWorktree.holder_session_id).is_not(None),
        )).all())
        if approved.targets and all(t.key in held for t in approved.targets):
            return
        item = _read(session=session, row=row)
        members = {member.session_id: member.agent for member in _members(session, item)
                   if re.fullmatch(SESSION_ID_PATTERN, member.session_id)}
        codex_tabs = {session_id for session_id, agent in members.items() if agent == "codex_tab"}
        # Deleting records can erase the harness but keeps the work item's membership. Its UUID
        # and the desktop ownership marker still identify a copy in this item's verified checkout.
        former = {session_id for session_id in item.session_ids
                  if session_id not in members and re.fullmatch(SESSION_ID_PATTERN, session_id)}
        known_snapshots = set(members)
        if former:
            elsewhere = session.exec(select(FactorySessionRecordRow.session_id).where(
                col(FactorySessionRecordRow.session_id).in_(former),
            )).all()
            former.difference_update(elsewhere)
            for row in session.exec(select(FactorySessionRow).where(col(FactorySessionRow.session_id).in_(former))):
                if (row.user_id != owner or row.project_id != item.project_id
                        or row.projection.get("work_item_id") != item.id):
                    former.discard(row.session_id)
                else:
                    known_snapshots.add(row.session_id)
            codex_tabs.update(former)
    outcome = apply_item(db_uri=db_uri, owner=owner, work_item_id=item_id, confirmed=approved,
                         codex_tabs=frozenset(codex_tabs))
    if outcome.status == "complete":
        # Both native and hosted Library reopens hold this lock from skill pin to launch commit.
        with writer_lock(db_uri=db_uri):
            with read_transaction(db_uri=db_uri) as session:
                item_row = _owned_row(session=session, owner_user_id=owner, work_item_id=item_id)
                retained = set(read_receipt(stored=item_row.lifecycle_receipt).retained_skills)
            for session_id in (members.keys() | former) - retained:
                remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=session_id,
                                      factory_only=session_id not in known_snapshots)
    def settle(session: Session, row: FactoryWorkItemRow) -> None:
        row.cleanup_consent = None if outcome.status == "complete" else outcome.remaining.model_dump(mode="json")
        row.pending_close = "cleanup" if outcome.status in {"changed", "unavailable"} else None
    if outcome.status == "held" and consent == outcome.remaining.model_dump(mode="json"):
        return
    with write_transaction(db_uri=db_uri) as session:
        _change_in_transaction(session=session, owner_user_id=owner, work_item_id=item_id, apply=settle)
    notifier_for(db_uri=db_uri).publish()


def _selection_key(action: Action, ordered: list[str]) -> str:
    return hashlib.sha256(json.dumps([action, ordered]).encode()).hexdigest()


def _undo_until(*, rows: list[FactoryWorkItemRow], group: str | None) -> datetime | None:
    """When the Undo of the close that gave ``rows`` the Undo token ``group`` stops keeping their folders, as the
    background removal reads it for each row (``follow_pending_cleanup``). The rows of one close share its
    ``closed_at``. None when the close offers no Undo."""
    row = next((row for row in rows if group is not None and row.undo_token == group), None)
    if row is None:
        return None
    return undo_toast_ends(receipt=read_receipt(stored=row.lifecycle_receipt), undo_token=group)


def _receipt(db: Session, rows: list[FactoryWorkItemRow], ids: list[str], action: Action,
             group: str | None) -> LifecycleResult:
    """The answer of the operation that committed ``rows``, read from their stored receipts."""
    result = LifecycleResult(closed=action == "done", dropped=action == "drop", undo_token=group,
                             undo_until=_undo_until(rows=rows, group=group))
    items = {row.id: _read(session=db, row=row) for row in rows}
    result.results = [items[i] for i in ids]
    for row in rows:
        receipt = read_receipt(stored=row.lifecycle_receipt)
        for agent in _agents(db, items[row.id]):
            if agent.session_id not in receipt.launches or agent.launch_seq != receipt.launches[agent.session_id]:
                continue
            running = _running(row.id, agent, needs_you=_needs_you(db, agent))
            original = receipt.stop_capabilities.get(agent.session_id, running.stop_capability)
            accepted = receipt.requested_stops.get(agent.session_id)
            if accepted and accepted.launch_seq == agent.launch_seq:
                # The original Stop may have committed before its response was lost. Its retry
                # only acknowledges that attempt, even when the agent is now stopping.
                running.stop_capability = original
            elif original != running.stop_capability:
                running.stop_capability = None
            result.running_agents.append(running)
    return result


def _pending_matches(db: Session, rows: list[FactoryWorkItemRow], choice: Confirmation, action: Action) -> bool:
    if choice.close_handoff is not None:
        from cowork.factory.snapshot import handoff_choices

        item = _read(session=db, row=rows[0])
        starts = starts_on_their_way(session=db, owner_user_id=item.owner_user_id)
        _, current = handoff_choices(session=db, item=item, start_pending=item.id in starts)
        return current == choice.close_handoff
    pending = choice.pending
    if pending is None:
        return True
    if len(rows) != 1 or action == "reopen":
        return False
    row = rows[0]
    expected_action = "drop" if row.state == "dropped" else "done"
    if row.pending_close != pending.reason or action != expected_action:
        return False
    from cowork.factory.snapshot import _changed_seqs

    return _changed_seqs(session=db, owner_user_id=row.owner_user_id, work_item_id=row.id).get(row.id, 0) == pending.changed_seq


def _replay(db: Session, rows: list[FactoryWorkItemRow], ids: list[str], action: Action, choice: Confirmation,
            selection: str, *, reserve: bool = False) -> LifecycleResult | None:
    if not choice.operation_id:
        return LifecycleResult(kind="stale") if choice.replay_only else None
    key = (rows[0].owner_user_id, choice.operation_id)
    operation = db.get(FactoryLifecycleOperation, key)
    if operation is None:
        if not reserve:
            raise RuntimeError("lifecycle commit lost its operation reservation")
        operation = FactoryLifecycleOperation(owner_user_id=key[0], operation_id=key[1], selection=selection, kind="checking")
        db.add(operation)
    if operation.selection == selection:
        if operation.kind == "checking":
            if not choice.replay_only:
                return None
            # A delayed original request must not commit after recovery reports that it never completed.
            operation.kind = "stale"
            return LifecycleResult(kind="stale")
        receipts = [read_receipt(stored=row.lifecycle_receipt) for row in rows]
        if operation.kind == "transition" and all(r.operation_id == choice.operation_id for r in receipts):
            return _receipt(db, rows, ids, action, rows[0].undo_token)
        if operation.kind == "cleanup" and all(r.cleanup is not None and r.cleanup.operation_id == choice.operation_id
                                               for r in receipts):
            items = {row.id: _read(session=db, row=row) for row in rows}
            return LifecycleResult(kind="cleanup", closed=action == "done", dropped=action == "drop",
                                   results=[items[i] for i in ids])
    return LifecycleResult(kind="stale")


def transition(*, db_uri: str, owner: str, ids: list[str], action: Action, choice: Confirmation,
               merge_check: bool = False, undo_token: str | None = None, offers_undo: bool = True) -> LifecycleResult:
    """Close, drop or reopen the work items ``ids`` once their checks pass or the user confirms what they found.
    A close stores the user's cleanup consent and answers; the folders go later, in ``follow_pending_cleanup``. The
    check before a close reads every selected item's checkouts together (``inspect_items``).

    An agent at rest (``_at_rest``) isn't listed as running, and the close ends it with the work item
    (``work_item_close_ends``). ``offers_undo`` False stores no Undo token, for a close that no window offers an Undo
    for, as a merge check's close does, so its folders and agents wait for no toast."""
    if choice.close_handoff is not None and (
        len(ids) != 1 or action != "done" or isinstance(choice, BulkChange) or choice.pending is not None
    ):
        return LifecycleResult(kind="stale")
    ordered = sorted(ids)
    selection = _selection_key(action, ordered)
    request_scope = selection if choice.pending is None else hashlib.sha256(
        json.dumps([selection, choice.pending.model_dump()], sort_keys=True).encode()).hexdigest()
    if choice.close_handoff is not None:
        request_scope = hashlib.sha256(json.dumps([request_scope, choice.close_handoff.model_dump()],
                                                  sort_keys=True).encode()).hexdigest()
    with ExitStack() as locks:
        for item_id in ordered:
            locks.enter_context(work_item_lock(item_id))
            locks.enter_context(branch_operation_lock(db_uri=db_uri, work_item_id=item_id))
        with (write_transaction if choice.operation_id else read_transaction)(db_uri=db_uri) as db:
            rows = [_owned_row(session=db, owner_user_id=owner, work_item_id=i) for i in ordered]
            replay = _replay(db, rows, ids, action, choice, request_scope, reserve=True)
            if replay is not None:
                return replay
            if not _pending_matches(db, rows, choice, action):
                return LifecycleResult(kind="stale")
            if merge_check and not rows[0].merge_check_due:
                return LifecycleResult()
            group = rows[0].undo_token if action in {"drop", "done"} else None
            receipts = {row.id: read_receipt(stored=row.lifecycle_receipt) for row in rows}
            if undo_token is not None and any(
                row.undo_token != undo_token or receipts[row.id].selection != _selection_key(
                    "drop" if row.state == "dropped" else "done", ordered)
                for row in rows
            ):
                raise InvalidTransition("undo_expired")
            # A deferred cleanup has its own consent. Its replay reports the settled state
            # without authorizing any of the agents named by the original Close or Drop.
            cleanup_receipt = CleanupReceipt(selection=selection, confirmation_token=choice.confirmation_token,
                                             operation_id=choice.operation_id)
            if not choice.operation_id and choice.confirm and choice.confirmation_token and all(
                receipts[row.id].cleanup == cleanup_receipt for row in rows
            ):
                items = {row.id: _read(session=db, row=row) for row in rows}
                return LifecycleResult(kind="cleanup", closed=action == "done", dropped=action == "drop",
                                       results=[items[i] for i in ids])
            same_selection = action != "reopen" and all(receipts[row.id].selection == selection for row in rows)
            if len(rows) > 1 and action != "reopen" and not same_selection:
                # A terminal item may retry its own cleanup or its original group's cleanup.
                # Including it in a different bulk action would mix two independent Undo groups.
                previous = next((row for row in rows if row.pending_close == "cleanup"), None)
                if previous is not None:
                    raise InvalidTransition(previous.state)
            if same_selection and not choice.operation_id and choice.confirmation_token and all(
                receipts[row.id].confirmation_token == choice.confirmation_token for row in rows
            ):
                # The durable commit succeeded but the window may have lost its response. Report only
                # agents still on exactly the launch the user agreed to affect.
                return _receipt(db, rows, ids, action, group)
            # A mixed bulk retry rechecks only the folders that need fresh consent. Successful
            # siblings retain their state, their Undo group, and any newly arrived asks.
            active = [row for row in rows if row.pending_close == "cleanup"] if same_selection else rows
            if not active:
                raise InvalidTransition(rows[0].state)
            for row in active:
                _check(db, item=_read(session=db, row=row), action=action, inventory=None)
            active_ids = [row.id for row in active]
            item_types = {row.id: row.item_type for row in active}
            # A to-do has no checkout to inspect or clean up.
            checkouts = [row.id for row in active if row.item_type != "todo"]
            restores = {row.id: CleanupInventory.model_validate(row.cleanup_consent)
                        for row in active if action == "reopen" and row.cleanup_consent is not None}
        # A crash may leave the approved checkout in Factory's private verification directory.
        # Restore it before clearing the receipt that locates it; a collision leaves the receipt intact.
        for item_id, approved in restores.items():
            restore_item(db_uri=db_uri, owner=owner, work_item_id=item_id, confirmed=approved)
        # One pool checks every selected item's checkouts together, on this thread, which holds each item's locks.
        inventories = inspect_items(db_uri=db_uri, owner=owner, work_item_ids=checkouts) if action != "reopen" else {}
        with write_transaction(db_uri=db_uri) as db:
            current_rows = [_owned_row(session=db, owner_user_id=owner, work_item_id=i) for i in ordered]
            replay = _replay(db, current_rows, ids, action, choice, request_scope)
            if replay is not None:
                return replay
            if not _pending_matches(db, current_rows, choice, action):
                return LifecycleResult(kind="stale")
            checks = []
            for item_id in active_ids:
                row = _owned_row(session=db, owner_user_id=owner, work_item_id=item_id)
                if merge_check and not row.merge_check_due:
                    return LifecycleResult()
                if row.item_type != item_types[item_id]:
                    # Start made a to-do a work item after the first read skipped its checkouts, so this check
                    # would run with no inventory. The window reads the item again.
                    return LifecycleResult(kind="stale")
                checks.append(_check(db, item=_read(session=db, row=row), action=action, inventory=inventories.get(item_id)))
            result, token = _findings(checks, action, request_scope if choice.close_handoff else selection)
            hazards = result.open_asks or result.running_agents or result.uncommitted_files or result.unpushed_branches
            stale = choice.confirm and choice.confirmation_token != token
            prompted = any(c.cleanup_only or (action == "done" and c.item.pending_close == "merge") for c in checks)
            if result.unavailable or stale or ((hazards or prompted) and not choice.confirm):
                if merge_check:
                    # Once findings reach the window their disappearance must not stand in for the user's click.
                    def prompt(session: Session, item: FactoryWorkItemRow) -> None:
                        item.merge_check_due = False
                        item.pending_close = "merge"
                    _change_in_transaction(session=db, owner_user_id=owner, work_item_id=row.id, apply=prompt)
                result.needs_confirm = True
                result.confirmation_token = None if result.unavailable else token
                return result
            cleanup_only = all(check.cleanup_only for check in checks)
            result.kind = "cleanup" if cleanup_only else "transition"
            if choice.operation_id:
                db.get(FactoryLifecycleOperation, (owner, choice.operation_id)).kind = result.kind
            group = (uuid4().hex if action in {"drop", "done"} and not cleanup_only
                     and not merge_check and not choice.pending and offers_undo else None)
            when = datetime.now(UTC)
            result.results = [_commit(db, check=check, action=action, group=group, when=when,
                                      selection=selection, confirmed=choice.confirmation_token,
                                      operation_id=choice.operation_id, keep_branches=choice.keep_branches)
                              for check in checks]
            # A deferred cleanup's commit changes no work item's state, so it tells the coordinator nothing. A
            # replay returns its receipt (``_replay``, ``_receipt``) earlier in this function, before any commit,
            # so it never tells the coordinator twice.
            _notify_coordinators(
                session=db, items=[check.item for check in checks if not check.cleanup_only], action=action,
            )
            if cleanup_only:
                # An already settled sibling only receives this selection's replay receipt.
                # Preserve its original Drop group, state, timestamps and asks.
                for item_id in ordered:
                    row = _owned_row(session=db, owner_user_id=owner, work_item_id=item_id)
                    receipt = read_receipt(stored=row.lifecycle_receipt)
                    receipt.cleanup = cleanup_receipt
                    row.lifecycle_receipt = stored_receipt(receipt=receipt)
            result.closed, result.dropped, result.undo_token = action == "done", action == "drop", group
            result.undo_until = _undo_until(rows=[_owned_row(session=db, owner_user_id=owner, work_item_id=i)
                                                  for i in active_ids], group=group)
        released = [ask.ask_id for check in checks for ask in check.asks]
        if released:
            get_ask_broker(db_uri=db_uri).release_closed(ask_ids=released)
        notifier_for(db_uri=db_uri).publish()
        if inventories:
            # The window has its answer once the new state is saved. The background removal takes the approved
            # local work after the close's Undo toast (``follow_pending_cleanup``).
            cleanup_wake(db_uri).publish()
        result.results = [get_work_item(db_uri=db_uri, owner_user_id=owner, work_item_id=i) for i in ids]
        return result


def undo_group(*, db_uri: str, owner: str, undo_token: str) -> LifecycleResult:
    with read_transaction(db_uri=db_uri) as db:
        ids = list(db.exec(select(FactoryWorkItemRow.id).where(
            FactoryWorkItemRow.owner_user_id == owner, FactoryWorkItemRow.undo_token == undo_token,
        )).all())
    if not ids:
        raise InvalidTransition("undo_expired")
    return transition(db_uri=db_uri, owner=owner, ids=ids, action="reopen", choice=Confirmation(), undo_token=undo_token)


def close_answered(*, db_uri: str, owner: str, work_item_id: str, session_id: str) -> None:
    """Close a General work item as Done after the person's End of its Answer, once Answer wrote its answer as its
    closing note: no agent follows Answer, and its hand-off tells the person that End closes the question. An Answer
    that Run again replaced holds the Run again's ask as its newest hand-off, so its End closes nothing. No window
    shows an Undo toast for this close, so it stores no Undo token, and nothing it owes waits for a toast: the next
    background pass removes its folders, desktop main ends a hosted agent that sits Idle with it, such as the Plan
    that signed off, at once, and an engine or Anton agent, which runs no process, ends here with reason
    ``work_item_closed``. Anything else Close finds, such as an open ask, an agent in a turn or uncommitted files,
    leaves the work item open for the person's own Close. The end a close owes Answer, once the work item is Done,
    closes nothing more."""
    from cowork.factory.session_end import end_session
    with read_transaction(db_uri=db_uri) as db:
        try:
            item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=work_item_id)
        except WorkItemNotFound:
            return
        if (item.state != "in_progress" or item.flow_step != "answer"
                or not wrote_closing_note(session=db, session_id=session_id)):
            return
    transition(db_uri=db_uri, owner=owner, ids=[work_item_id], action="done", choice=Confirmation(), offers_undo=False)
    with read_transaction(db_uri=db_uri) as db:
        ending = processless_ends(session=db, item=db.get(FactoryWorkItemRow, work_item_id), at=datetime.now(UTC))
    for agent in ending:
        end_session(db_uri=db_uri, session_id=agent.session_id,
                    close=SessionCloseEnd(work_item_id=agent.work_item_id, launch_seq=agent.launch_seq))


def check_merged_item(*, db_uri: str, owner: str, work_item_id: str) -> None:
    result = transition(db_uri=db_uri, owner=owner, ids=[work_item_id], action="done", choice=Confirmation(), merge_check=True)
    if result.needs_confirm:
        notifier_for(db_uri=db_uri).publish()


def retry_cleanup(*, db_uri: str, owner: str, work_item_id: str, at: datetime) -> None:
    """Remove the item's approved local work, unless the close's Undo toast still shows at ``at``."""
    with work_item_lock(work_item_id), branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
        _cleanup_locked(db_uri=db_uri, owner=owner, item_id=work_item_id, at=at)


def _pending(db_uri: str, *, at: datetime) -> datetime | None:
    """Run the close checks and the removals due at ``at``. Answer when the earliest removal still inside its close's
    Undo toast falls due, or None when none waits on a toast."""
    owner = factory_owner_user_id()
    if not owner or tenant_scope_required() or db_uri != get_app_settings().database.uri:
        return None
    with read_transaction(db_uri=db_uri) as session:
        items = session.exec(select(
            FactoryWorkItemRow.id, FactoryWorkItemRow.merge_check_due, FactoryWorkItemRow.undo_token,
            FactoryWorkItemRow.lifecycle_receipt,
        ).where(
            FactoryWorkItemRow.owner_user_id == owner,
            or_(col(FactoryWorkItemRow.merge_check_due).is_(True),
                col(FactoryWorkItemRow.cleanup_consent).is_not(None) & col(FactoryWorkItemRow.pending_close).is_(None)),
        )).all()
    next_due: datetime | None = None
    for work_item_id, merge, undo_token, receipt in items:
        if owner != factory_owner_user_id() or db_uri != get_app_settings().database.uri or tenant_scope_required():
            return None
        try:
            # A merge check runs on an In progress item, which holds no undo token, so it never waits.
            toast_ends = undo_toast_ends(receipt=read_receipt(stored=receipt), undo_token=undo_token)
            if toast_ends is not None and toast_ends > at:
                next_due = toast_ends if next_due is None else min(next_due, toast_ends)
                continue
            if merge:
                check_merged_item(db_uri=db_uri, owner=owner, work_item_id=work_item_id)
            else:
                retry_cleanup(db_uri=db_uri, owner=owner, work_item_id=work_item_id, at=at)
        except Exception as error:
            # Disk or a checkout may be unavailable, or the item's receipt may not read. Preserve the exact consent for
            # the next pass, and go on to the other items.
            logger.warning("Factory lifecycle check for %s will retry (%s)", work_item_id, type(error).__name__)
    return next_due


async def follow_pending_cleanup(*, db_uri: str) -> None:
    """Recover interrupted close checks and clean released worktrees, including after a restart. A close's folders
    wait for its Undo toast to end (``_pending``)."""
    async with cleanup_wake(db_uri).subscribe() as wake:
        while True:
            wake.clear()
            sweep = asyncio.create_task(asyncio.to_thread(_pending, db_uri, at=datetime.now(UTC)))
            next_due = None
            try:
                next_due = await asyncio.shield(sweep)
            except asyncio.CancelledError:
                await asyncio.gather(sweep, return_exceptions=True)
                raise
            except Exception as error:
                logger.warning("Factory lifecycle checks will retry (%s)", type(error).__name__)
            # A close or a folder release wakes this at once, and a close's folders fall due when its Undo toast
            # ends. The long timeout also retries a transient I/O error.
            timeout = 600.0
            if next_due is not None:
                timeout = min(timeout, max(0.0, (next_due - datetime.now(UTC)).total_seconds()))
            await wake.wait(timeout=timeout)
