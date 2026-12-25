"""Order pending observations by their original deadline, preserving already assigned seconds."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import Select, func, or_, update
from sqlmodel import Session, col, select

from cowork.factory import measurement_intervals as intervals
from cowork.factory import measurement_timing as timing
from cowork.factory.measurement_boundaries import recorded_stop
from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.models import (
    FactoryConversationRecordRow, FactoryEventRow, FactoryRequestRecordRow, FactorySessionRecordRow,
    MeasurementClock, PendingMeasurement,
)
from cowork.factory.records import _current_conversation

Settle = Callable[[Session, RequestInput, float], None]

logger = logging.getLogger(__name__)
RETRY_DELAY = timedelta(seconds=1)
REPEATED_FAILURE_DELAY = timedelta(minutes=1)


@dataclass
class QueueResult:
    stored: int = 0
    earlier_deadline: bool = False
    error: Exception | None = None
    admitted: bool = False


def usage_event_id(request: RequestInput) -> str | None:
    """Make a producer's observation id unique for each genuine provider attempt."""
    if request.anton_attempt_id is not None:
        return f"anton-attempt:{request.anton_attempt_id}"
    if request.source_event_id is None:
        return None
    if request.attempt is None and not request.source_event_id.startswith("usage.request:"):
        return request.source_event_id
    return "usage.request:" + json.dumps([request.source_event_id, request.attempt], separators=(",", ":"))


def _duplicate(session: Session, request: RequestInput) -> bool:
    identity = (request.session_id, request.request_id, request.attempt or 0)
    if session.get(FactoryRequestRecordRow, identity) is not None or session.get(PendingMeasurement, identity) is not None:
        return True
    event_id = usage_event_id(request)
    if event_id is None:
        return False
    # A previous version wrote the producer id verbatim. Its recorded attempt
    # distinguishes a replay from a second attempt carrying the same producer id.
    ids = (event_id, request.source_event_id)
    events = session.exec(select(FactoryEventRow.kind, FactoryEventRow.data, FactoryEventRow.source_event_id).where(
        FactoryEventRow.session_id == request.session_id, FactoryEventRow.source == request.event_source,
        col(FactoryEventRow.source_event_id).in_(ids),
    )).all()
    for kind, data, key in events:
        if kind != "usage.request":
            if key == event_id:
                raise ValueError("request source event ID already belongs to a different event")
            continue
        if data.get("attempt") == request.attempt:
            return True
    attempts = session.exec(select(PendingMeasurement.attempt_key).where(
        PendingMeasurement.session_id == request.session_id, PendingMeasurement.source == request.event_source,
        col(PendingMeasurement.source_event_id).in_(ids),
    )).all()
    return identity[2] in attempts


def _anton_attempt(session: Session, request: RequestInput) -> RequestInput | None:
    """Deduplicate a dispatch, then assign its provider reply ID an unused slot under the writer lock."""
    event_id = usage_event_id(request)
    pending, event, recorded = PendingMeasurement, FactoryEventRow, FactoryRequestRecordRow
    seen = select(pending.source_event_id).where(
        pending.session_id == request.session_id, pending.source == request.event_source,
        pending.source_event_id == event_id,
    ).union_all(select(event.source_event_id).where(
        event.session_id == request.session_id, event.source == request.event_source,
        event.source_event_id == event_id,
    )).limit(1)
    if session.scalar(seen) is not None:
        return None

    # Keep the upstream ID in the record even across providers and turns. Both tables use
    # (session_id, request_id, attempt_key) as their primary key and settlement moves the row atomically.
    slots = select(pending.attempt_key).where(
        pending.session_id == request.session_id, pending.request_id == request.request_id,
    ).union_all(select(recorded.attempt_key).where(
        recorded.session_id == request.session_id, recorded.request_id == request.request_id,
    )).subquery()
    last = session.scalar(select(func.max(slots.c.attempt_key)))
    return request if last is None else request.model_copy(update={"attempt": last + 1})


def resolve_conversation(session: Session, request: RequestInput, clock: MeasurementClock | None,
                         owner: FactorySessionRecordRow, *, legacy: bool = False) -> RequestInput:
    """Resolve the turn before charging the conversation. Older pending rows defaulted to index one."""
    index = request.conversation_index
    if clock is not None:
        if index is not None and index != clock.conversation_index and not legacy:
            raise ValueError("request conversation does not match its recorded turn")
        index = clock.conversation_index
    if index is not None:
        conversation = session.get(FactoryConversationRecordRow, (request.session_id, index))
    else:
        conversation = session.exec(select(FactoryConversationRecordRow).where(
            FactoryConversationRecordRow.session_id == request.session_id, col(FactoryConversationRecordRow.codex_usage_only).is_(False),
            FactoryConversationRecordRow.started_at <= request.began_at,
            or_(col(FactoryConversationRecordRow.ended_at).is_(None), FactoryConversationRecordRow.ended_at >= request.began_at),
        ).order_by(col(FactoryConversationRecordRow.index).desc()).limit(1)).first()
    if conversation is None:
        # The first observation can precede both SessionStart and a turn hook.
        # A later SessionStart will reuse this same initial conversation.
        first = session.exec(select(FactoryConversationRecordRow).where(
            FactoryConversationRecordRow.session_id == request.session_id, col(FactoryConversationRecordRow.codex_usage_only).is_(False),
        ).order_by(FactoryConversationRecordRow.index).limit(1)).first()
        if index not in (None, 1) or (first is not None and request.began_at >= first.started_at):
            raise ValueError("no recorded conversation matches this request")
        conversation = first or _current_conversation(session=session, record=owner, at=min(owner.started_at, request.began_at),
                                                      harness_session_id=request.harness_session_id)
    harness_id = clock.harness_session_id if clock and clock.harness_session_id else conversation.harness_session_id
    if request.harness_session_id is not None and harness_id is not None and request.harness_session_id != harness_id:
        raise ValueError("request harness session does not match its recorded conversation")
    return request.model_copy(update={"conversation_index": conversation.index,
                                      "harness_session_id": request.harness_session_id or harness_id})


def next_due(*, session: Session) -> datetime | None:
    return session.exec(select(PendingMeasurement.due_at).where(col(PendingMeasurement.due_at).is_not(None)).order_by(
        col(PendingMeasurement.due_at),
    ).limit(1)).first()


def _finish(session: Session, row: PendingMeasurement, until: datetime, now: datetime,
            settle: Settle, result: QueueResult) -> None:
    """Reserve the claim before materializing the event so a failed attempt keeps only its own seconds."""
    try:
        seconds = row.reserved_seconds
        if seconds is None:
            with session.begin_nested():
                seconds = intervals.claim(session, row, until)
                row.reserved_seconds = seconds
                session.flush()
        with session.begin_nested():
            settle(session, RequestInput.model_validate(row.payload), seconds)
            session.delete(row)
            session.flush()
    except Exception as exc:
        row.claim_until = until
        delay = RETRY_DELAY if row.retry_at is None else REPEATED_FAILURE_DELAY
        row.retry_at = now + delay
        row.due_at = row.retry_at
        result.error = exc
        logger.warning("Factory request settlement deferred", extra={
            "session_id": row.session_id, "request_id": row.request_id,
            "attempt": row.attempt_key, "error_type": type(exc).__name__,
        })
    else:
        result.stored += 1


def settle_due(*, session: Session, now: datetime, settle: Settle, limit: int = 100,
               deferred_sessions: Select | None = None) -> QueueResult:
    due = select(PendingMeasurement).where(col(PendingMeasurement.due_at) <= now)
    if deferred_sessions is not None:
        due = due.where(col(PendingMeasurement.session_id).not_in(deferred_sessions))
    rows = session.exec(due.order_by(
        col(PendingMeasurement.due_at), PendingMeasurement.priority, PendingMeasurement.began_at,
    ).limit(limit)).all()
    result = QueueResult()
    for row in rows:
        assert row.due_at is not None
        _finish(session, row, row.claim_until or row.due_at - timing.SETTLE_DELAY, now, settle, result)
    return result


def _late_request(session: Session, incoming: PendingMeasurement, ended: datetime, now: datetime,
                  settle: Settle, result: QueueResult) -> None:
    # Do at most one older settlement during admission. The worker drains the
    # rest by priority. A later observation cannot split an earlier call's claim.
    turn = (PendingMeasurement.session_id == incoming.session_id, PendingMeasurement.turn_index == incoming.turn_index)
    last_priority = session.exec(select(PendingMeasurement.priority).where(*turn).order_by(
        col(PendingMeasurement.priority).desc(),
    ).limit(1)).first()
    incoming.priority = (last_priority or 0) + 1
    older = session.exec(select(PendingMeasurement).where(*turn).order_by(
        PendingMeasurement.priority, PendingMeasurement.began_at,
    ).limit(2)).all()
    session.add(incoming)
    if older:
        first = older[0]
        if first.due_at is not None and first.due_at <= now:
            _finish(session, first, first.claim_until or ended, now, settle, result)
    if len(older) < 2 and (not older or result.stored or older[0].reserved_seconds is not None):
        _finish(session, incoming, ended, now, settle, result)


def _insert_held_boundary(session: Session, incoming: PendingMeasurement, following: datetime) -> datetime:
    """An earlier custom request can split two other calls still waiting for SubagentStart."""
    group = (PendingMeasurement.session_id == incoming.session_id, PendingMeasurement.turn_index == incoming.turn_index,
             PendingMeasurement.agent_key == incoming.agent_key, PendingMeasurement.priority == 0,
             col(PendingMeasurement.retry_at).is_(None), col(PendingMeasurement.reserved_seconds).is_(None))
    session.execute(update(PendingMeasurement).where(
        *group, PendingMeasurement.began_at < incoming.began_at, col(PendingMeasurement.claim_until) > incoming.began_at,
    ).values(claim_until=incoming.began_at))
    successor = session.scalar(select(PendingMeasurement.began_at).where(
        *group, PendingMeasurement.began_at > incoming.began_at, PendingMeasurement.began_at < following,
    ).order_by(PendingMeasurement.began_at).limit(1))
    return successor or following


def submit_request(*, session: Session, owner: FactorySessionRecordRow, request: RequestInput,
                   now: datetime, settle: Settle, completed_at: datetime | None = None) -> QueueResult:
    result = QueueResult()
    if request.anton_attempt_id is not None:
        attempt = _anton_attempt(session, request)
        if attempt is None:
            return result
        request = attempt
    elif _duplicate(session, request):
        return result
    result.admitted = True
    if request.turn_index is None:
        # The Codex receiver has reconciled this observation through its deadline.
        # It identifies a conversation but cannot establish any foreground interval.
        settle(session, request, 0)
        return QueueResult(stored=1, admitted=True)
    clock = session.get(MeasurementClock, (request.session_id, request.turn_index))
    request = resolve_conversation(session, request, clock, owner)
    if clock is None:
        ended = recorded_stop(session, request.session_id, request.turn_index) or owner.ended_at
    else:
        if completed_at is None:
            intervals.advance(session, clock, request.began_at)
        else:
            times = (completed_at,) if request.began_at == completed_at else (request.began_at, completed_at)
            timing.observe_claude_activity(session, clock, times, now)
        ended = clock.ended_at
    due = ended + timing.SETTLE_DELAY if ended is not None else None
    agent = request.agent_id or request.workflow_run_id or ""
    agent_key = "session" if request.maker == "session" else f"{request.maker}:{agent}"
    incoming = PendingMeasurement(
        session_id=request.session_id, request_id=request.request_id, attempt_key=request.attempt or 0,
        turn_index=request.turn_index, agent_key=agent_key, source=request.event_source, source_event_id=usage_event_id(request),
        began_at=request.began_at, due_at=due, payload=request.model_dump(mode="json"),
    )
    earliest = next_due(session=session) if due is not None else None
    if due is not None and due <= now:
        assert ended is not None
        _late_request(session, incoming, ended, now, settle, result)
    else:
        previous = session.exec(select(PendingMeasurement).where(
            PendingMeasurement.session_id == request.session_id, PendingMeasurement.agent_key == agent_key,
            PendingMeasurement.priority == 0, col(PendingMeasurement.claim_until).is_(None),
        ).order_by(col(PendingMeasurement.began_at).desc()).limit(1)).first()
        session.add(incoming)
        if previous is not None:
            first, following = (incoming, previous) if incoming.began_at < previous.began_at else (previous, incoming)
            # SubagentStart identifies every pending request in the group. Settling
            # the first one early would freeze “custom” and split the agent's run.
            awaiting_type = (owner.agent == "claude_code" and first.source == "otel"
                             and first.payload.get("agent_id") and first.payload.get("agent_type") == "custom")
            boundary = following.began_at
            if first.due_at is not None:
                boundary = min(boundary, first.due_at - timing.SETTLE_DELAY)
            if awaiting_type:
                first.claim_until = _insert_held_boundary(session, incoming, boundary) if first is incoming else boundary
            else:
                _finish(session, first, boundary, now, settle, result)
    result.earlier_deadline = (due is not None and (earliest is None or due < earliest)) or result.error is not None
    return result
