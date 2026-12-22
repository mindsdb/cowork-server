"""Settle local usage in the transaction that appends the priced request event."""

import asyncio
import heapq
import logging
import threading
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy import func
from sqlalchemy.orm import defer
from sqlmodel import Session, col, select

from cowork.factory import measurement_intervals as intervals
from cowork.factory import measurement_queue as queue
from cowork.factory import measurement_rollups as rollups
from cowork.factory import measurement_timing as timing
from cowork.factory.dialect import bound_db_uri
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import FactoryEvent, UsageRequest
from cowork.factory.measurement_contracts import Effort, RequestInput, RequestSpeed, TurnRecord
from cowork.factory.measurement_tools import observe_tool
from cowork.factory.models import (
    STREAM_ROW_ID,
    FactoryEventRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryStreamState,
    FactoryTurnRecordDataRow,
    MeasurementClock,
    PendingMeasurement,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.prices import price_at_settlement
from cowork.factory.tray_turns import LaunchTurns, Place, launch_of
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)


@dataclass(frozen=True, order=True)
class _SilenceCheck:
    """One Claude Code turn's check: when its request records are due, the
    turn's end plus ``coverage.NOTHING_ARRIVING_AFTER``, and its session."""

    due: datetime
    session_id: str


#: Per database, the Claude Code turns the settle worker checks once their
#: request records are due, as a heap. A turn that ran to its end, or that the
#: user interrupted after a request, with no request record by then turns its
#: session's telemetry state ``off_nothing_arriving``, which no event marks, so
#: the worker publishes a state change. An interrupted turn with no request
#: record is passed over (``coverage._nothing_arriving``). The heap lives in
#: memory, so the worker seeds it at its start from the turns whose checks a
#: restart lost (``_seed_silence_checks``).
_silence_checks: dict[str, list[_SilenceCheck]] = defaultdict(list)
_silence_lock = threading.Lock()


def _session_record(*, session: Session, session_id: str) -> FactorySessionRecordRow:
    owner = session.get(FactorySessionRecordRow, session_id, options=[defer(FactorySessionRecordRow.models)])
    if owner is None:
        raise ValueError("request must belong to a recorded Factory session")
    return owner


def _settle(session: Session, request: RequestInput, working_seconds: float) -> None:
    owner = _session_record(session=session, session_id=request.session_id)
    clock = session.get(MeasurementClock, (request.session_id, request.turn_index)) if request.turn_index is not None else None
    request = queue.resolve_conversation(session, request, clock, owner, legacy=True)
    pricing = request.pricing_request()
    price, provider, served_model = price_at_settlement(session=session, request=pricing)
    if request.claude_proxy == "served" or (request.source == "anton" and request.route == "mindshub"):
        request = request.model_copy(update={"provider": provider})
    record = request.settled(working_seconds=working_seconds, price=price)
    event = UsageRequest(
        user_id=owner.user_id, project_id=owner.project_id,
        work_item_id=rollups.measurement_work_item_id(session=session, session_id=request.session_id),
        session_id=owner.session_id, harness=owner.agent, harness_session_id=request.harness_session_id,
        source=request.event_source, source_event_id=queue.usage_event_id(request), prompt_id=request.prompt_id,
        at=request.began_at, data=record,
    )

    def store(db: Session, _: FactoryEventRow) -> None:
        db.add(FactoryRequestRecordRow(
            **record.model_dump(), attempt_key=record.attempt or 0, served_model=served_model,
        ))
        rollups.add_request(session=db, request=record)
        if (record.source == "anton" and record.payer == "mindshub" and record.gateway_session_id == record.session_id
                and record.model != "jev" and owner.anton_mindshub_used):
            # A background response may settle after the dispatch-triggered gateway read already finished.
            from cowork.factory.mindshub_reads import mark_read_due

            mark_read_due(session=db, session_id=record.session_id)

    result = append_in_transaction(session=session, event=event, records=store)
    if not result.stored:
        raise ValueError("request source event ID already belongs to a different event")


def _close_turn(session: Session, turn: TurnRecord) -> None:
    session.add(FactoryTurnRecordDataRow(**turn.model_dump()))
    rollups.add_turn(session=session, turn=turn)
    owner = session.get(FactorySessionRecordRow, turn.session_id, options=[defer(FactorySessionRecordRow.models)])
    if owner is not None and owner.agent == "claude_code":
        _check_silence_after(session=session, turn=turn)


def _check_silence_after(*, session: Session, turn: TurnRecord) -> None:
    """Have the settle worker check ``turn``'s session once its request records
    are due, after the closing transaction commits."""
    from cowork.factory.coverage import NOTHING_ARRIVING_AFTER

    # The password stays in, so on PostgreSQL the key names the store the worker reads, as on SQLite.
    db_uri = bound_db_uri(session)
    check = _SilenceCheck(due=turn.ended_at + NOTHING_ARRIVING_AFTER, session_id=turn.session_id)

    def schedule(_: Session) -> None:
        with _silence_lock:
            heapq.heappush(_silence_checks[db_uri], check)
        notifier_for(db_uri=db_uri).publish_deadline()

    sa.event.listen(session, "after_commit", schedule, once=True)


def _seed_silence_checks(*, db_uri: str, now: datetime) -> None:
    """Queue a check for each Claude Code turn whose request records fall due
    after ``now``, since a restart lost those checks. A turn already due turned
    its state before the start, and each window reads that state when it
    reconnects."""
    from cowork.factory.coverage import NOTHING_ARRIVING_AFTER

    turn, record = FactoryTurnRecordDataRow, FactorySessionRecordRow
    with read_transaction(db_uri=db_uri) as session:
        rows = session.execute(
            sa.select(col(turn.session_id), col(turn.ended_at))
            .join(record, col(record.session_id) == col(turn.session_id))
            .where(record.agent == "claude_code", col(turn.ended_at) > now - NOTHING_ARRIVING_AFTER)
        ).all()
    with _silence_lock:
        for session_id, ended_at in rows:
            heapq.heappush(_silence_checks[db_uri],
                           _SilenceCheck(due=ended_at + NOTHING_ARRIVING_AFTER, session_id=session_id))


def _next_silence_check(*, db_uri: str) -> datetime | None:
    with _silence_lock:
        checks = _silence_checks[db_uri]
        return checks[0].due if checks else None


def publish_silent_turns(*, db_uri: str, now: datetime) -> None:
    """Publish a state change when a session whose turn's request records fell
    due by ``now`` reads ``off_nothing_arriving``, so each open window reads its
    Agents row and today's total again."""
    from cowork.factory.coverage import telemetry_states

    with _silence_lock:
        checks = _silence_checks[db_uri]
        due = set()
        while checks and checks[0].due <= now:
            due.add(heapq.heappop(checks).session_id)
    if not due:
        return
    with read_transaction(db_uri=db_uri) as session:
        states = telemetry_states(session=session, session_ids=due, now=now)
    if "off_nothing_arriving" in states.values():
        notifier_for(db_uri=db_uri).publish_state_change()


def close_compaction_clock(session: Session, *, launch: FactoryEventRow, conversation: str,
                           turn_index: int, at: datetime) -> None:
    """Finish the manual command's clock without emitting a Stop into the user-facing hook journal."""
    from cowork.factory.events import TurnEnded, TurnEndedData

    event = TurnEnded(user_id=launch.user_id, session_id=launch.session_id, work_item_id=launch.work_item_id,
                      project_id=launch.project_id, harness="codex_tab", harness_session_id=conversation,
                      source="hook", at=at, data=TurnEndedData(turn_index=turn_index, reason="stop"))
    timing.observe_event(session=session, event=event, at=at, close_turn=_close_turn)


def _background(session: Session, session_id: str, seconds: float) -> None:
    rollups.add_background(session=session, session_id=session_id, seconds=seconds)


def _ended_together(*, session: Session, event: FactoryEvent, row: FactoryEventRow) -> frozenset[int]:
    """The turns a Claude Code hook's turn end, stored as ``row``, ends:
    besides its own, the turns that share its prompt id and that a tool step
    folded into it, and the prompts of a drained turn (``tray_turns``). Only
    read while more than one of the writer's turn clocks is open."""
    if event.harness != "claude_code" or event.source != "hook" or event.kind not in {"turn.ended", "failed"}:
        return frozenset()
    open_clocks = session.exec(select(func.count()).select_from(MeasurementClock).where(
        MeasurementClock.session_id == event.session_id, col(MeasurementClock.ended_at).is_(None),
    )).one()
    launch = launch_of(session=session, session_id=row.session_id, seq=row.seq) if open_clocks > 1 else None
    if launch is None:
        return frozenset()
    return LaunchTurns(session=session, launch=launch).ended_at(place=Place(at=row.at, seq=row.seq))


def observe_measurement_event(*, session: Session, event: FactoryEvent, row: FactoryEventRow) -> None:
    """Project session events inside their caller's write lock, including broker-generated asks."""
    if event.session_id is None or event.kind in {
        "usage.request", "pr.state", "ci.state", "tray_send.changed", "send_record.changed",
    }:
        return
    if session.get(FactorySessionRecordRow, event.session_id, options=[defer(FactorySessionRecordRow.models)]) is None:
        return
    if event.kind == "session.launching":
        rollups.ensure_session_rollups(session=session, session_id=event.session_id)
    index = timing.observe_event(
        session=session, event=event, at=row.at, close_turn=_close_turn, add_background=_background,
        ended_together=_ended_together(session=session, event=event, row=row),
    )
    if event.kind == "tool.used" and index is not None:
        observe_tool(session=session, event=event, turn_index=index)
    if event.harness == "claude_code" and event.kind in {
        "session.launching", "turn.started", "turn.ended", "stopped", "subagent.started", "mail.wake_observed",
        "failed", "interrupted", "session.ended",
    }:
        from cowork.factory.otlp_store import reconcile_turn

        reconcile_turn(session=session, row=row)
    if event.kind == "session.ended" or (event.kind == "session.launching" and event.source == "launcher"):
        rollups.record_session_took(session=session, session_id=event.session_id, ended=event.kind == "session.ended")


def record_request_in_transaction(*, session: Session, request: RequestInput, now: datetime,
                                  completed_at: datetime | None = None) -> queue.QueueResult:
    """Use the caller's transaction for both attribution and admission to the settlement queue."""
    owner = _session_record(session=session, session_id=request.session_id)
    result = queue.submit_request(session=session, owner=owner, request=request, now=now, settle=_settle,
                                  completed_at=completed_at)
    if (result.admitted and owner.anton_mindshub_used and request.source == "anton" and request.route == "mindshub"
            and request.gateway_session_id == request.session_id and request.model != "jev"):
        # Invalidates a comparison that already took a snapshot, including while this receipt is pending.
        from cowork.factory.mindshub_reads import mark_read_due

        mark_read_due(session=session, session_id=request.session_id)
    return result


def enrich_codex_request(*, session: Session, session_id: str, request_id: str, attempt: int | None,
                         effort: Effort | None, speed: RequestSpeed | None) -> bool:
    """Pair a completion while the measured attempt is still pending under the writer lock."""
    pending = session.get(PendingMeasurement, (session_id, request_id, attempt or 0))
    if pending is None or pending.payload.get("route") != "codex_own_sign_in":
        return False
    pending.payload = {**pending.payload, "effort": effort, "speed": speed}
    return True


def record_request(*, db_uri: str, request: RequestInput, now: datetime | None = None) -> None:
    """Accept one attempt from a request source. A repeated delivery is idempotent."""
    with write_transaction(db_uri=db_uri) as session:
        result = record_request_in_transaction(session=session, request=request, now=now or datetime.now(UTC))
    if result.stored:
        notifier_for(db_uri=db_uri).publish()
    elif result.earlier_deadline:
        notifier_for(db_uri=db_uri).publish_deadline()


def flush_due_requests(*, db_uri: str, now: datetime | None = None, raise_on_failure: bool = True) -> int:
    """Commit one bounded batch. Persisted deadlines survive a sidecar restart."""
    from cowork.factory.otlp_store import drain_due_observations

    through = now or datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        stream = session.get(FactoryStreamState, STREAM_ROW_ID)
        before_seq = stream.last_seq
        # A backlog delays only its own tab's settlement and idle-span expiry.
        deferred = drain_due_observations(session, through)
        result = queue.settle_due(session=session, now=through, settle=_settle, deferred_sessions=deferred)
        intervals.expire_idle_spans(session, through, deferred)
        changed = stream.last_seq != before_seq
    if changed:
        notifier_for(db_uri=db_uri).publish()
    if result.error is not None and not result.stored and raise_on_failure:
        raise result.error
    return result.stored


def _next_deadline(*, db_uri: str) -> datetime | None:
    from cowork.factory.otlp_store import min_deadline, next_observation_deadline

    with read_transaction(db_uri=db_uri) as session:
        return min_deadline(queue.next_due(session=session), next_observation_deadline(session),
                            intervals.next_idle_expiry(session), _next_silence_check(db_uri=db_uri))


async def settle_pending_requests(*, db_uri: str) -> None:
    async with notifier_for(db_uri=db_uri).subscribe(deadlines=True) as wake:
        try:
            await asyncio.to_thread(_seed_silence_checks, db_uri=db_uri, now=datetime.now(UTC))
        except Exception:
            logger.exception("Factory silence checks could not be read at the start")
        while True:
            wake.clear()
            try:
                due = await asyncio.to_thread(_next_deadline, db_uri=db_uri)
                delay = (due - datetime.now(UTC)).total_seconds() if due else 60.0
                if delay <= 0:
                    await asyncio.to_thread(flush_due_requests, db_uri=db_uri, raise_on_failure=False)
                    await asyncio.to_thread(publish_silent_turns, db_uri=db_uri, now=datetime.now(UTC))
                else:
                    await wake.wait(timeout=min(delay, 60.0))
            except Exception:
                logger.exception("Factory request settlement failed; retrying in five seconds")
                await asyncio.sleep(5)
