"""What still holds an Idle agent: a turn that something will start, or a step only the person can take.

A close lists an agent that something holds and ends one at rest without listing it
(``cowork.factory.work_item_lifecycle``). Each sender owns the rule for its own due turn, so this module asks each
one and keeps no copy: the answer lines (``sign_off_line.line_hold``), a Codex engine writer's approved plan
(``engine_plan_go.build_turn_due``), an Anton agent's line (``anton_ticket_line.line_due``) and Library notes
(``tray_joins.notes_on_their_way``).
"""

from sqlmodel import Session, col, select

from cowork.factory.anton_ticket_line import line_due
from cowork.factory.ask_broker import open_waits
from cowork.factory.engine_plan_go import build_turn_due
from cowork.factory.lifecycle_contracts import AgentDoing
from cowork.factory.models import FactorySendRecordRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.sign_off_line import line_hold
from cowork.factory.tray_joins import notes_on_their_way


def agent_hold(*, session: Session, owner: str, agent: SessionProjection) -> AgentDoing | None:
    """What ``owner``'s open ``agent`` still does, read in the caller's transaction, or None for one at rest.

    ``needs_you`` waits on the person: its state says so, an ask of its own is open (a relaunch leaves a submitted
    sign-off open under an Idle row, ``ask_broker.submitted_sign_off``), or its page offers Continue, for a step that
    a quit or crash cut (``SessionProjection.awaits_continue``) or an answer's line that never reached it. ``working``
    is every other agent that isn't Idle, and an Idle one whose next turn comes without the person: a wakeup,
    background task or cron of its own, a turn a records delete hid (``deleted_turn_index``), a Stop under way, text
    in desktop main's queue for its launch, or a turn one of the senders above still owes it."""
    if (agent.group == "needs_you" or agent.awaits_continue
            or open_waits(session=session, session_id=agent.session_id)):
        return "needs_you"
    if (agent.state != "idle" or agent.pending_wakeups or agent.background_tasks or agent.recurring_crons
            or agent.deleted_turn_index is not None or agent.stop_attempt is not None
            or _text_queued(session=session, agent=agent)
            or build_turn_due(db=session, session_id=agent.session_id)
            or line_due(db=session, owner=owner, session_id=agent.session_id)
            or notes_on_their_way(session=session, owner=owner, session_id=agent.session_id)):
        return "working"
    return line_hold(db=session, owner=owner, session_id=agent.session_id)


def _text_queued(*, session: Session, agent: SessionProjection) -> bool:
    """Whether desktop main's queue holds text for the agent's launch."""
    return session.exec(select(FactorySendRecordRow.record_id).where(
        FactorySendRecordRow.session_id == agent.session_id, FactorySendRecordRow.state == "queued",
        col(FactorySendRecordRow.launch_seq) == agent.launch_seq,
    ).limit(1)).first() is not None
