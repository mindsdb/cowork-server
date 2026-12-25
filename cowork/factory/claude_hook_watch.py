"""Event-time policy history and the intervals in which polling actually took over from hooks."""

from datetime import datetime

from sqlmodel import Session, col, select

from cowork.factory.dialect import conflict_target, insert_for
from cowork.factory.models import ClaudeHookPolicy, ClaudeHookWindow, FactoryEventRow
from cowork.factory.otlp_observations import Observation, hook_lock_cause


def remember_policy(*, session: Session, launch: FactoryEventRow, observation: Observation) -> bool:
    cause = None if observation.settings_truncated else hook_lock_cause(settings=observation.attributes)
    stmt = insert_for(session, ClaudeHookPolicy).values(
        session_id=launch.session_id, launch_seq=launch.seq, at=observation.at,
        event_sequence=observation.settings_sequence if observation.settings_sequence is not None else -1, cause=cause,
    )
    result = session.execute(stmt.on_conflict_do_update(
        index_elements=conflict_target(session, ClaudeHookPolicy.__table__, "session_id", "launch_seq", "at"),
        set_={"cause": stmt.excluded.cause, "event_sequence": stmt.excluded.event_sequence},
        where=stmt.excluded.event_sequence > ClaudeHookPolicy.event_sequence,
    ).returning(ClaudeHookPolicy.event_sequence))
    return result.scalar_one_or_none() is not None


def policy_at(*, session: Session, launch: FactoryEventRow, at: datetime) -> ClaudeHookPolicy | None:
    return session.exec(select(ClaudeHookPolicy).where(
        ClaudeHookPolicy.session_id == launch.session_id, ClaudeHookPolicy.launch_seq == launch.seq,
        ClaudeHookPolicy.at <= at,
    ).order_by(col(ClaudeHookPolicy.at).desc()).limit(1).execution_options(populate_existing=True)).first()


def open_window(*, session: Session, session_id: str) -> ClaudeHookWindow | None:
    return session.exec(select(ClaudeHookWindow).where(
        ClaudeHookWindow.session_id == session_id, col(ClaudeHookWindow.ended_at).is_(None),
    ).order_by(col(ClaudeHookWindow.launch_seq).desc(), col(ClaudeHookWindow.began_at).desc()).limit(1)).first()
