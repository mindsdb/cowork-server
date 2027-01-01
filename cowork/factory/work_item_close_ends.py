"""End a closed work item's agents once each one's note is in, or its wait is over.

A close records in the item's lifecycle receipt when it closed (``closed_at``), and each of the item's agents that
hadn't ended, with its launch (``ends``): one on Claude Code or Codex while its process still ran, and one on the
engine or Anton, which runs no process of its own, always. Desktop main reads the agents whose end is
due in each Stop batch (``stop_commands.StopBatch.ending_agents``) and ends each one through End agent's path, which
stores ``session.ended`` with ``events.CLOSE_END_REASON`` (``session_end.end_session``).

Nothing ends while the close's Undo toast shows (``undo_toast_ends``), and a close that shows no toast, such as a
merge check's, holds nothing for one. After the toast, an agent is due:

- once it is Stopped, Interrupted or Failed, when it was so at the close, or when the close asked it to stop;
- once it stops, or ``CLOSE_NOTE_WAIT`` after the close without its note, when the close asked it to stop or it
  was already stopping;
- while it is at rest, when it was at rest at the close (``agent_rest.agent_hold``). One that something started or
  holds since, such as a message the user sent while the toast showed, first does that work, and desktop main's
  poll goes on until it is at rest again;
- at once, when it couldn't stop at the close, such as an agent still starting or at Codex's trust prompt;
- once the user stops it, when the user kept it running.

A relaunch since the close, such as a Library note's reopen of the writer, is a new launch the close never ends, and
Undo reopens the item, which drops the receipt. The close of an answered Answer shows no Undo toast, so the sidecar
ends the engine and Anton agents at rest itself, at once, through End's path (``processless_ends``).
"""

from datetime import datetime, timedelta
from typing import NamedTuple

from pydantic import BaseModel
from sqlmodel import Session, col, select

from cowork.factory.contract import HOSTED_HARNESSES
from cowork.factory.dialect import json_type_of
from cowork.factory.lifecycle_receipt import LifecycleReceipt, read_receipt, stored_receipt
from cowork.factory.models import FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES

#: How long after a close its Undo keeps the work item's folders and agents. The close answers that time as
#: ``undo_until`` (``LifecycleResult``), and ``showUndo`` in cowork's
#: src/renderer/cowork/factory/inbox/WorkItemLifecycleHost.tsx closes the Undo toast a second before it, so an Undo
#: the toast offers always finds every folder.
CLOSE_UNDO_GRACE = timedelta(seconds=15)
#: How long after the close an agent the close asked to stop gets to write its note before it ends without one.
CLOSE_NOTE_WAIT = timedelta(seconds=45)
#: The states in which an agent's turn is over while its process may still run.
_ENDED_TURN_STATES = frozenset({"stopped", "interrupted", "failed"})
_CLOSED_STATES = ("done", "dropped")


def undo_toast_ends(*, receipt: LifecycleReceipt, undo_token: str | None) -> datetime | None:
    """When the Undo toast of the close that wrote ``receipt`` ends: ``CLOSE_UNDO_GRACE`` after its ``closed_at``. The
    background removal keeps the close's folders until then (``work_item_lifecycle.follow_pending_cleanup``), every
    agent's end waits for it, whatever its harness, and the close answers it as ``undo_until``. None when that close
    shows no toast: a close with no ``undo_token``, such as a merge check's close, a close from a pending prompt or the
    close of an answered Answer; a cleanup-only retry, whose receipt keeps its ``cleanup``; and a receipt with no
    ``closed_at``."""
    if undo_token is None or receipt.closed_at is None or receipt.cleanup is not None:
        return None
    return receipt.closed_at + CLOSE_UNDO_GRACE


class ClosingAgent(BaseModel):
    """An agent of a closed work item whose end is due. cowork's src/main/factory/agent-stop.ts reads these fields;
    change both sides together."""

    session_id: str
    work_item_id: str
    launch_seq: int


class OwedEnd(NamedTuple):
    """An end a close still owes one launch. ``due_at`` is None while the user keeps the agent running, and while one
    that was at rest at the close works or waits on the user again (``held``)."""

    agent: ClosingAgent
    due_at: datetime | None
    #: The end falls due once the agent is at rest again, which no other call asks for, so the poll goes on.
    held: bool = False


def close_ends(*, session: Session, owner: str, project_id: str, session_ids: list[str]) -> dict[str, int]:
    """The launch of each listed agent a close ends: the ones that haven't ended, and on Claude Code or Codex only
    with a tab that hasn't closed."""
    rows = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.user_id == owner, FactorySessionRow.project_id == project_id,
        col(FactorySessionRow.session_id).in_(session_ids),
    )).all()
    ends = {}
    for record in rows:
        row = SessionProjection.model_validate(record.projection)
        if row.launch_seq is None or row.state == "done":
            continue
        if row.harness not in HOSTED_HARNESSES or _tab_open(session=session, session_id=record.session_id, owner=owner):
            ends[record.session_id] = row.launch_seq
    return ends


def _tab_open(*, session: Session, session_id: str, owner: str) -> bool:
    tab = session.get(FactoryHostedTab, session_id)
    return tab is not None and tab.user_id == owner and tab.closed_at is None


def _owed(*, session: Session, item: FactoryWorkItemRow, session_id: str, launch_seq: int) -> OwedEnd | None:
    """The end the close of ``item`` owes ``session_id``'s launch ``launch_seq``, or None when it owes none: the
    agent ended, relaunched or left the item, or Undo reopened the item."""
    receipt = read_receipt(stored=item.lifecycle_receipt)
    record = session.get(FactorySessionRow, session_id)
    if item.state not in _CLOSED_STATES or receipt.closed_at is None or record is None:
        return None
    row = SessionProjection.model_validate(record.projection)
    if row.launch_seq != launch_seq:
        return None
    if (receipt.ends or {}).get(session_id) != launch_seq or row.state == "done" or (
            row.harness in HOSTED_HARNESSES
            and not _tab_open(session=session, session_id=session_id, owner=item.owner_user_id)):
        # The agent ended, or its process exited alone and the agent keeps its Resume.
        return None
    due = _due(session=session, item=item, receipt=receipt, closed=receipt.closed_at, row=row)
    return OwedEnd(agent=ClosingAgent(session_id=session_id, work_item_id=item.id, launch_seq=launch_seq),
                   due_at=due.at, held=due.held)


class _Due(NamedTuple):
    #: None while the user keeps the agent running, and while ``held``.
    at: datetime | None
    held: bool = False


def _due(*, session: Session, item: FactoryWorkItemRow, receipt: LifecycleReceipt, closed: datetime,
         row: SessionProjection) -> _Due:
    """When the close of ``item`` at ``closed`` ends the agent ``row``, by the rules above."""
    # The senders the check asks import the End path, which imports this module.
    from cowork.factory.agent_rest import agent_hold

    session_id, launch_seq = row.session_id, row.launch_seq
    rested = launch_seq is not None and receipt.finished.get(session_id) == launch_seq
    after_toast = undo_toast_ends(receipt=receipt, undo_token=item.undo_token) or closed
    running_at_close = launch_seq is not None and receipt.launches.get(session_id) == launch_seq
    requested = receipt.requested_stops.get(session_id)
    asked_to_stop = requested is not None and requested.launch_seq == launch_seq
    capability = receipt.stop_capabilities.get(session_id)
    hold = agent_hold(session=session, owner=item.owner_user_id, agent=row) if rested else None
    if (row.state == "stopped" or (rested and hold is None)
            or (row.state in _ENDED_TURN_STATES and (not running_at_close or asked_to_stop))):
        return _Due(at=after_toast)
    if asked_to_stop or (running_at_close and capability is None and row.stop_attempt is not None):
        return _Due(at=max(after_toast, closed + CLOSE_NOTE_WAIT))
    if running_at_close and capability is None:
        return _Due(at=after_toast)
    # The user kept it running, the close's own Stop hasn't reached the sidecar yet, or it works again.
    return _Due(at=None, held=rested)


def pod_stop_due(*, session: Session, item: FactoryWorkItemRow, session_id: str, at: datetime) -> bool:
    """Whether the pod of a closed work item's agent may stop at ``at``, by the rules above. An agent the user kept
    running, or relaunched since the close, keeps its pod until it stops.

    The receipt's ``ends`` don't count here: on Claude Code and Codex they name only agents with a tab on a desktop."""
    if item.state not in CLOSED_WORK_ITEM_STATES:
        return False
    receipt = read_receipt(stored=item.lifecycle_receipt)
    closed = receipt.closed_at or item.updated_at
    record = session.get(FactorySessionRow, session_id)
    row = None if record is None else SessionProjection.model_validate(record.projection)
    if row is None or row.state == "done":
        due = undo_toast_ends(receipt=receipt, undo_token=item.undo_token) or closed
    else:
        due = _due(session=session, item=item, receipt=receipt, closed=closed, row=row).at
    return due is not None and due <= at


def owed_end(*, session: Session, owner: str, work_item_id: str | None, session_id: str,
             launch_seq: int) -> OwedEnd | None:
    """The end a close owes this launch, read in the caller's transaction (``_owed``)."""
    if work_item_id is None:
        return None
    item = session.get(FactoryWorkItemRow, work_item_id)
    if item is None or item.owner_user_id != owner:
        return None
    return _owed(session=session, item=item, session_id=session_id, launch_seq=launch_seq)


def processless_ends(*, session: Session, item: FactoryWorkItemRow, at: datetime) -> list[ClosingAgent]:
    """The engine and Anton agents at rest at the close of ``item`` whose end is due at ``at``. The sidecar can end
    them itself, since they run no process of their own. Desktop main ends a hosted agent together with its process
    (``ending_agents``)."""
    ending = []
    for session_id, launch_seq in sorted(read_receipt(stored=item.lifecycle_receipt).finished.items()):
        record = session.get(FactorySessionRow, session_id)
        if record is None or SessionProjection.model_validate(record.projection).harness in HOSTED_HARNESSES:
            continue
        owed = _owed(session=session, item=item, session_id=session_id, launch_seq=launch_seq)
        if owed is not None and owed.due_at is not None and owed.due_at <= at:
            ending.append(owed.agent)
    return ending


def ending_agents(*, session: Session, owner: str, at: datetime) -> tuple[list[ClosingAgent], bool]:
    """The closed items' agents whose end is due at ``at``, and whether another end falls due later without the
    user, which keeps desktop main's ready poll going."""
    items = session.exec(select(FactoryWorkItemRow).where(
        FactoryWorkItemRow.owner_user_id == owner, col(FactoryWorkItemRow.state).in_(_CLOSED_STATES),
        json_type_of(session, col(FactoryWorkItemRow.lifecycle_receipt), "ends") == "object",
    ).order_by(col(FactoryWorkItemRow.id)))
    due: list[ClosingAgent] = []
    later = False
    for item in items:
        for session_id, launch_seq in sorted((read_receipt(stored=item.lifecycle_receipt).ends or {}).items()):
            owed = _owed(session=session, item=item, session_id=session_id, launch_seq=launch_seq)
            if owed is None:
                continue
            if owed.due_at is not None and owed.due_at <= at:
                due.append(owed.agent)
            elif owed.due_at is not None or owed.held:
                later = True
    return due, later


def settle_in_transaction(*, session: Session, owner: str, work_item_id: str | None, session_id: str) -> None:
    """Drop the session from its closed item's owed ends once it ended, so ``ending_agents`` reads it no more."""
    if work_item_id is None:
        return
    item = session.get(FactoryWorkItemRow, work_item_id)
    if item is None or item.owner_user_id != owner:
        return
    receipt = read_receipt(stored=item.lifecycle_receipt)
    if receipt.ends is None or session_id not in receipt.ends:
        return
    receipt.ends = {key: seq for key, seq in receipt.ends.items() if key != session_id} or None
    item.lifecycle_receipt = stored_receipt(receipt=receipt)
    session.add(item)
