"""Find an indexed turn boundary in the durable event journal, including across an upgrade."""

from datetime import datetime
from typing import Literal

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory.events import Stopped, TurnEnded, TurnStarted
from cowork.factory.models import FactoryEventRow, MeasurementClock, PendingMeasurement


#: An event's turn index, spelled as ``ix_factory_event_turn_boundary`` spells it so SQLite can use that index.
_TURN_INDEX = sa.literal_column("json_extract(data, '$.turn_index')")
_ENDS = ("turn.ended", "stopped")


def _key(session_id: str, turn_index: int, kind: str):
    return (
        FactoryEventRow.session_id == session_id,
        col(FactoryEventRow.kind).in_(_ENDS) if kind == "turn.ended" else FactoryEventRow.kind == kind,
        _TURN_INDEX == turn_index,
    )


def last_turn_index(*, db: Session, session_id: str) -> int | None:
    """The highest turn index any source stored for the session. Turn indexes span its launches."""
    journal = db.exec(select(sa.func.max(_TURN_INDEX)).where(
        FactoryEventRow.session_id == session_id, col(FactoryEventRow.kind).in_(("turn.started", "turn.ended")),
    )).one()
    # A Codex /compact can own a measured turn with no user-prompt journal entry.
    measured = db.exec(select(sa.func.max(MeasurementClock.turn_index)).where(
        MeasurementClock.session_id == session_id,
    )).one()
    return max(journal or 0, measured or 0) if journal is not None or measured is not None else None


def recorded_stop(session: Session, session_id: str, turn_index: int) -> datetime | None:
    return session.exec(select(FactoryEventRow.at).where(
        *_key(session_id, turn_index, "turn.ended"),
    ).order_by((FactoryEventRow.kind == "stopped").desc(), FactoryEventRow.at, FactoryEventRow.seq).limit(1)).first()


def recorded_boundary(
    session: Session, session_id: str, turn_index: int, kind: Literal["turn.started", "turn.ended"],
    *, after_seq: int = 0, source: str | None = None,
) -> int | None:
    """The seq of the turn's first boundary of this kind stored after ``after_seq``, from ``source`` when it
    names one. A ``stopped`` event counts as the turn's end."""
    query = select(FactoryEventRow.seq).where(*_key(session_id, turn_index, kind), FactoryEventRow.seq > after_seq)
    if source is not None:
        query = query.where(FactoryEventRow.source == source)
    return session.exec(query.order_by(FactoryEventRow.seq).limit(1)).first()


def turn_opener(session: Session, start: FactoryEventRow, *, after_seq: int, source: str | None = None) -> FactoryEventRow:
    """The ``turn.started`` that opened ``start``'s turn: ``start`` itself, unless it is another Claude Code session's
    message that came while the turn ran. Such a message stores a start under the running turn's index
    (``claude_hook_adapter``), and the turn stays with the first start stored after ``after_seq``, from ``source``
    when it names one."""
    if start.session_id is None or start.data.get("opened_by") != "peer_message":
        return start
    first = recorded_boundary(session, start.session_id, start.data["turn_index"], "turn.started", after_seq=after_seq, source=source)
    return session.get(FactoryEventRow, first) or start


def anton_turn_ask_ids(session: Session, clock: MeasurementClock) -> set[str]:
    """The questions and approvals opened by this Anton response, including its write approvals."""
    start_id = session.exec(select(FactoryEventRow.source_event_id).where(
        *_key(clock.session_id, clock.turn_index, "turn.started"), FactoryEventRow.source == "anton_stream",
    ).order_by(FactoryEventRow.seq).limit(1)).first()
    if not start_id or not start_id.endswith(":turn"):
        return set()
    # The stream writes <run_id>:turn and <run_id>:ask:<digest>. A workflow signoff or a
    # next-agent approval can remain open through unrelated responses on this same session.
    prefix = start_id.removesuffix(":turn") + ":ask:"
    return set(session.exec(select(col(FactoryEventRow.data)["ask_id"].as_string()).where(
        FactoryEventRow.session_id == clock.session_id, FactoryEventRow.source == "anton_stream",
        FactoryEventRow.kind == "ask.opened", FactoryEventRow.at >= clock.began_at,
        FactoryEventRow.at <= clock.observed_at, col(FactoryEventRow.source_event_id).startswith(prefix, autoescape=True),
    )))


def open_turns_below(session: Session, session_id: str, *, after_seq: int, below: int) -> list[int]:
    """The turn indexes under ``below`` whose start was stored after ``after_seq`` and whose end no source stored."""
    ended = select(_TURN_INDEX).where(
        FactoryEventRow.session_id == session_id, col(FactoryEventRow.kind).in_(_ENDS), _TURN_INDEX.is_not(None),
    )
    return list(session.exec(select(_TURN_INDEX).distinct().where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started", FactoryEventRow.seq > after_seq,
        _TURN_INDEX < below, _TURN_INDEX.not_in(ended),
    ).order_by(_TURN_INDEX)).all())


def boundary_event(session: Session, session_id: str, turn_index: int, kind: Literal["turn.started", "turn.ended"]):
    row = session.exec(select(FactoryEventRow).where(*_key(session_id, turn_index, kind))
                       .order_by((FactoryEventRow.kind == "stopped").desc(), FactoryEventRow.at, FactoryEventRow.seq).limit(1)).first()
    if row is None:
        return None
    values = dict(
        user_id=row.user_id, project_id=row.project_id, session_id=session_id, harness=row.harness,
        harness_session_id=row.harness_session_id, source=row.source, at=row.at,
    )
    # Reconstruct only typed boundary facts. Stored prompt/reply previews may have been cut or redacted.
    if kind == "turn.started":
        return TurnStarted(**values, data={"turn_index": turn_index, "opened_by": row.data["opened_by"]})
    if row.kind == "stopped":
        return Stopped(**values, data=row.data)
    return TurnEnded(**values, data={
        "turn_index": turn_index, "reason": row.data["reason"], "background_tasks": row.data.get("background_tasks"),
    })


def _activity_event():
    return sa.or_(FactoryEventRow.kind != "adapter.degraded", col(FactoryEventRow.source).not_in(("agent_view", "otel")))


def observations(session: Session, session_id: str, turn_index: int, began: datetime, ended: datetime):
    """Replay only timing fields; prompts, answers and tool output need never be read."""
    events = sa.select(
        FactoryEventRow.at.label("at"), FactoryEventRow.kind,
        sa.func.json_extract(FactoryEventRow.data, "$.ask_id"),
        sa.func.json_extract(FactoryEventRow.data, "$.kind"),
        sa.func.json_extract(FactoryEventRow.data, "$.trigger"),
    ).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.at >= began, FactoryEventRow.at <= ended, _activity_event(),
    )
    pending = sa.select(PendingMeasurement.began_at.label("at"), sa.literal("usage.request"),
                        sa.null(), sa.null(), sa.null()).where(
        PendingMeasurement.session_id == session_id, PendingMeasurement.turn_index == turn_index,
        PendingMeasurement.began_at > began, PendingMeasurement.began_at < ended,
    )
    return session.execute(events.union_all(pending).order_by("at"))


def latest_observation(session: Session, session_id: str, turn_index: int, began: datetime) -> datetime:
    """Both lookups stop at the newest indexed observation, including usage still pending."""
    event = session.exec(select(FactoryEventRow.at).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.at > began, _activity_event(),
    ).order_by(col(FactoryEventRow.at).desc()).limit(1)).first()
    request = session.exec(select(PendingMeasurement.began_at).where(
        PendingMeasurement.session_id == session_id, PendingMeasurement.turn_index == turn_index,
        PendingMeasurement.began_at > began,
    ).order_by(col(PendingMeasurement.began_at).desc()).limit(1)).first()
    return max(began, event or began, request or began)
