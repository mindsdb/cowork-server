"""What still holds an Idle agent: a turn that something will start, or a step only the person can take.

A close lists an agent that something holds and ends one at rest without listing it
(``cowork.factory.work_item_lifecycle``). Each sender owns the rule for its own due turn, so this module asks each
one and keeps no copy: the answer lines (``sign_off_line.line_hold``), a Codex engine writer's approved plan
(``engine_plan_go.build_turn_due``), an Anton agent's line (``anton_ticket_line.line_due``) and Library notes
(``tray_joins.notes_on_their_way``).
"""

from collections.abc import Collection
from datetime import UTC, datetime

from sqlalchemy import and_, false, or_
from sqlmodel import Session, col, select

from cowork.factory.anton_ticket_line import line_due
from cowork.factory.ask_broker import open_waits
from cowork.factory.engine_plan_go import build_turn_due
from cowork.factory.lifecycle_contracts import AgentDoing
from cowork.factory.models import FactoryEventRow, FactorySendRecordRow
from cowork.factory.session_state import SessionProjection, SessionRow
from cowork.factory.sign_off_line import line_hold
from cowork.factory.tray_joins import SUBMIT_CHECK, notes_on_their_way


def agent_hold(*, session: Session, owner: str, agent: SessionProjection) -> AgentDoing | None:
    """What ``owner``'s open ``agent`` still does, read in the caller's transaction, or None for one at rest.

    ``needs_you`` waits on the person: its state says so, an ask of its own is open (a relaunch leaves a submitted
    sign-off open under an Idle row, ``ask_broker.submitted_sign_off``), or its page offers Continue, for a step that
    a quit or crash cut (``SessionProjection.awaits_continue``) or an answer's line that never reached it. ``working``
    is every other agent that isn't Idle, and an Idle one whose next turn comes without the person: a wakeup,
    background task or cron of its own, a turn a records delete hid (``deleted_turn_index``), a Stop under way, text
    on its way to its launch (``texts_on_their_way``), or a turn one of the senders above still owes it."""
    if (agent.group == "needs_you" or agent.awaits_continue
            or open_waits(session=session, session_id=agent.session_id)):
        return "needs_you"
    if (agent.state != "idle" or agent.pending_wakeups or agent.background_tasks or agent.recurring_crons
            or turn_due(session=session, owner=owner, agent=agent)):
        return "working"
    return line_hold(db=session, owner=owner, session_id=agent.session_id)


def turn_due(*, session: Session, owner: str, agent: SessionProjection) -> bool:
    """Whether Cowork still owes ``owner``'s ``agent`` between turns a turn or a Stop, read in the caller's transaction:
    a turn a records delete hid, a Stop under way, text on its way, an approved plan's turn, an Anton line or Library
    notes. The agent's own tasks, and the line of an answer (``sign_off_line.line_hold``), are the caller's to read."""
    return bool(
        agent.deleted_turn_index is not None or agent.stop_attempt is not None
        or texts_on_their_way(session=session, agents=[agent])
        or build_turn_due(db=session, session_id=agent.session_id)
        or line_due(db=session, owner=owner, session_id=agent.session_id)
        or notes_on_their_way(session=session, owner=owner, session_id=agent.session_id)
    )


def picks_restart_due(*, session: Session, owner: str, agent: SessionProjection) -> bool:
    """Whether the window may start ``owner``'s Claude Code ``agent`` again now for the picks it saved while the
    agent's process ran on others (``SessionRow.runs_on``), read in the caller's transaction.

    The start again ends that process, so it waits for whatever the end would cut: a turn, an open ask, a wakeup,
    background task or cron, a Stop under way, and text or notes that Cowork typed and no turn took yet. What still
    waits in desktop main's queue doesn't hold it, since the queue keeps that for the next process, whose picks it
    should run on. Neither does an offered Continue, which the relaunch keeps. Text the user left unsent in the
    Terminal is desktop main's to check."""
    return (
        agent.runs_on is not None and agent.state == "idle"
        and not (agent.pending_wakeups or agent.background_tasks or agent.recurring_crons)
        and agent.deleted_turn_index is None and agent.stop_attempt is None
        and not open_waits(session=session, session_id=agent.session_id)
        and not texts_on_their_way(session=session, agents=[agent], queued=False)
        and not notes_on_their_way(session=session, owner=owner, session_id=agent.session_id, queued=False)
    )


def texts_on_their_way(*, session: Session, agents: Collection[SessionRow], queued: bool = True) -> set[str]:
    """The session ids of the ``agents`` whose latest launch still gets a turn from text of Cowork's: desktop main holds
    the text in its queue, unless ``queued`` leaves that out, or typed it less than ``SUBMIT_CHECK`` ago and no turn
    started since. One read for all."""
    launches = {agent.session_id: agent.launch_seq for agent in agents}
    if not launches:
        return set()
    record = FactorySendRecordRow
    turn_since = select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == record.session_id, FactoryEventRow.kind == "turn.started",
        col(FactoryEventRow.at) >= col(record.written_at),
    ).correlate(record).exists()
    found = session.exec(select(record.session_id, record.launch_seq).where(
        col(record.session_id).in_(launches), or_(record.state == "queued" if queued else false(), and_(
            record.state == "written", col(record.written_at) >= datetime.now(UTC) - SUBMIT_CHECK, ~turn_since)),
    )).all()
    return {session_id for session_id, launch_seq in found if launches[session_id] == launch_seq}
