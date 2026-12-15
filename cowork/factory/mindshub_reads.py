"""Read each MindsHub-served agent's MindsHub total after each turn end, and whenever it stops, hands off or ends.

A trigger marks the agent's session due in the same write that records the
trigger (``mark_read_due``, or ``mark_work_item_reads_due`` for every agent
of a work item), so the mark commits with it and outlives a sidecar restart.
The triggers are:

- each turn end, so an agent that hands off and then sits idle, or one whose
  hand-off is answered before its last reply ends, is read after that reply
  (``cowork.factory.event_stream._append``);
- the session entering ``stopped``, ``done``, ``failed`` or ``interrupted``:
  End agent, Stop, Stop now, a process exit, and a turn that a quit or a
  crash interrupted; and each ``session.ended``, ``failed`` or
  ``interrupted`` event, which covers a harness whose events no session row
  projects, such as Anton (``cowork.factory.event_stream._append``);
- a hand-off ask for the agent (``cowork.factory.handoffs._open``);
- the work item's PR outcome turning ``merged`` or ``abandoned``
  (``cowork.factory.pr_records._project``);
- the work item moving to ``done``, ``dropped`` or ``combined``
  (``cowork.factory.work_items._changed``).

When the worker starts, ``mark_unread_activity_due`` also marks every
session whose latest activity no completed read covered, such as an agent
that stopped while Cowork was quit.

One worker, ``read_due_totals``, reads the marked sessions one at a time,
``READ_DELAY`` after their latest mark, so the several triggers of one stop
make one read and no two reads of a session overlap. Each stored read
overwrites the last (``cowork.factory.mindshub_usage.store_mindshub_total``),
so a resumed agent's total keeps counting. A read stores only while the mark
it read is still the live one, so a mark that lands during the read, or a
records delete (``number_past_deleted_mark``), leaves it nothing to store.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import NamedTuple
from uuid import uuid4

import sqlalchemy as sa

from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.coding.anthropic_access import desktop_access
from cowork.common.settings.app_settings import caller_inference_origin
from cowork.factory.claude_proxy_usage import payer_periods
from cowork.factory.events import LaunchPick, LaunchMode
from cowork.factory.mindshub_usage import (
    AntonUsageCounts,
    InferenceCredential,
    MindshubSessionUsage,
    MindshubTotal,
    MindshubUsageUnavailable,
    StoreOutcome,
    anton_local_counts,
    anton_usage_for_dispatches,
    clear_incomplete_mindshub_total,
    engine_inference_credential,
    engine_langfuse_ids,
    mindshub_total_missing,
    keep_previous_total,
    read_mindshub_total,
    read_mindshub_sessions,
    store_mindshub_total,
)
from cowork.factory.models import (
    FactoryAntonGatewayDispatch, FactoryClaudeUsagePeriod, FactoryMindshubRead, FactorySessionRecordRow, MeasurementClock,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
_ANTON_COMPARISON = "factory_anton_usage_comparison"

#: How long a read waits after its latest mark. MindsHub prices a request
#: only once its usage report reaches auth, and a stop often comes with a
#: second trigger a moment later.
READ_DELAY = timedelta(seconds=30)
#: The wait before the first retry of a read; each later retry doubles it.
RETRY_DELAY = timedelta(seconds=30)
#: Reads per mark, counting every try since the mark, before a failing read
#: gives up until ``mark_unread_activity_due`` marks it again at the next start.
MAX_ATTEMPTS = 6
#: Reads per mark, counting every try since the mark, before a read that left
#: requests missing or unpriced, or kept a priced total, stops trying. MindsHub's answer
#: doesn't say whether a price is late or missing, so a few tries cover a late
#: usage report without retrying a model that has no price every 30 seconds.
#: The activity then stays uncovered, so the next start reads it again.
UNPRICED_ATTEMPTS = 3
#: The longest the worker sleeps with nothing due, or while no MindsHub key is set.
IDLE_WAIT_S = 60.0
#: The worker's wait after its start sweep or a read raised, before it tries again.
ERROR_WAIT_S = 5.0


class UsageTarget(NamedTuple):
    """A snapshot of where this harness sent requests and which session ids it used."""

    ids: list[str]
    credential: InferenceCredential | None
    period_id: str | None = None
    saved_key_digest: str | None = None


@dataclass(frozen=True)
class MindshubSource:
    """How to tell that MindsHub served an agent, and the Langfuse ids its requests carried."""

    served: Callable[[FactorySessionRecordRow], bool]
    target: Callable[[Session, FactoryMindshubRead], UsageTarget | None]


def _launch_mode(*, record: FactorySessionRecordRow) -> LaunchMode | None:
    # Triggers run inside their event's write, so a launch this version can't
    # parse counts as not MindsHub-served rather than failing that write. The
    # warning repeats at each of that agent's turn ends and at each start's sweep.
    try:
        return LaunchPick.model_validate(record.launch).launched.launch_mode
    except ValidationError:
        logger.warning("factory_mindshub_launch_unreadable", extra={"session_id": record.session_id})
        return None


def _engine_target(session: Session, mark: FactoryMindshubRead) -> UsageTarget | None:
    credential = engine_inference_credential()
    if credential is None:
        return None
    return UsageTarget(engine_langfuse_ids(session=session, session_id=mark.session_id), credential)


def _anton_target(session: Session, mark: FactoryMindshubRead) -> UsageTarget | None:
    credential = engine_inference_credential()
    return UsageTarget([mark.session_id], credential) if credential else None


def mark_anton_mindshub_source(*, session: Session, session_id: str, trace_id: str | None = None) -> None:
    """Remember the funding route at dispatch, even when no usage ever reaches the sink."""
    record = session.get(FactorySessionRecordRow, session_id)
    if record is not None and record.agent == "anton":
        record.anton_mindshub_used = True
        if record.anton_usage_after is not None:
            # Uniqueness comes from the SDK's fresh dispatch ID, never a shared parent trace.
            if trace_id is None:
                record.anton_uncorrelated_dispatch = True
                clear_incomplete_mindshub_total(session=session, session_id=session_id)
            elif session.get(FactoryAntonGatewayDispatch, (session_id, trace_id)) is None:
                session.add(FactoryAntonGatewayDispatch(session_id=session_id, trace_id=trace_id))
        # A tagged background call can start after the foreground turn has already ended.
        _mark(session=session, session_id=session_id, now=datetime.now(UTC))


def _claude_target(session: Session, mark: FactoryMindshubRead) -> UsageTarget | None:
    if mark.claude_proxy_account is None:
        return UsageTarget([], None)
    generation = desktop_access.generation
    identity = desktop_access.identity
    credential = desktop_access.billing_credential()
    if identity is None or credential is None or desktop_access.generation != generation:
        return None
    origin = caller_inference_origin().rstrip("/")
    period = session.exec(payer_periods(
        session_id=mark.session_id, identity=identity, origin=origin, key_digest=credential.saved_key_digest,
        credential_fingerprint=credential.fingerprint,
    ).where(FactoryClaudeUsagePeriod.needs_read,
            col(FactoryClaudeUsagePeriod.exhausted_seq).is_distinct_from(mark.mark_seq),
    )).first()
    if period is None:
        pending = session.exec(select(FactoryClaudeUsagePeriod.gateway_id).where(
            FactoryClaudeUsagePeriod.session_id == mark.session_id, FactoryClaudeUsagePeriod.needs_read,
        )).first()
        return None if pending else UsageTarget([], None)
    return UsageTarget([period.gateway_id], InferenceCredential(minds_url=origin, api_key=credential.value),
                       period.gateway_id, credential.saved_key_digest)


#: Each MindsHub-served harness, by ``FactorySessionRecordRow.agent``. Codex
#: engine agents always run on MindsHub. A Claude Code tab does on the
#: "Claude · MindsHub" launch only. Anton can use a different payer on each call.
MINDSHUB_SOURCES: dict[str, MindshubSource] = {
    "anton": MindshubSource(served=lambda record: record.anton_mindshub_used, target=_anton_target),
    "codex_engine": MindshubSource(served=lambda record: True, target=_engine_target),
    "claude_code": MindshubSource(served=lambda record: _launch_mode(record=record) == "mindshub", target=_claude_target),
}


def _source(*, record: FactorySessionRecordRow | None) -> MindshubSource | None:
    if record is None:
        return None
    source = MINDSHUB_SOURCES.get(record.agent)
    return source if source is not None and source.served(record) else None


def _mark(*, session: Session, session_id: str, now: datetime) -> None:
    mark = session.get(FactoryMindshubRead, session_id)
    if mark is None:
        mark = FactoryMindshubRead(session_id=session_id)
        session.add(mark)
    if mark.claude_usage_id:
        period = session.get(FactoryClaudeUsagePeriod, mark.claude_usage_id)
        if period is not None:
            period.needs_read = True
    mark.due_at = now + READ_DELAY
    mark.mark_seq += 1
    mark.attempts = 0


def mark_read_due(*, session: Session, session_id: str, now: datetime | None = None) -> bool:
    """Mark one session's MindsHub total due, in the caller's write. False when MindsHub didn't serve it."""
    if _source(record=session.get(FactorySessionRecordRow, session_id)) is None:
        return False
    _mark(session=session, session_id=session_id, now=now or datetime.now(UTC))
    return True


def mark_work_item_reads_due(*, session: Session, work_item_id: str, now: datetime | None = None) -> int:
    """Mark every MindsHub-served session of a work item due, in the caller's write. Returns how many."""
    at = now or datetime.now(UTC)
    records = session.exec(
        select(FactorySessionRecordRow).where(FactorySessionRecordRow.work_item_id == work_item_id)
    ).all()
    marked = 0
    for record in records:
        if _source(record=record) is not None:
            _mark(session=session, session_id=record.session_id, now=at)
            marked += 1
    return marked


def number_past_deleted_mark(*, session: Session, session_id: str, deleted_mark_seq: int) -> None:
    """Give a reseeded session record a mark numbered past the one a records delete took, in the delete's write.

    A read on the wire holds its mark's number, and it stores its total and
    clears the mark only while that number is the live one
    (``read_next_due``). The delete takes the mark with the session record
    and seeds an empty record (``cowork.factory.records_delete``), so a row
    numbered from 0 again would let a later mark take the read's number, and
    that read would store the deleted requests' total on the seeded run
    rollup. Numbered past the deleted mark, the row and every later mark keep
    such a read from storing. The row holds no read due, so the agent's next
    trigger, or the next start's sweep, marks it.
    """
    record = session.get(FactorySessionRecordRow, session_id)
    usage_id = str(uuid4()) if record is not None and record.agent == "claude_code" else None
    session.add(FactoryMindshubRead(session_id=session_id, mark_seq=deleted_mark_seq + 1, claude_usage_id=usage_id))


def _unread(*, record: FactorySessionRecordRow, mark: FactoryMindshubRead | None) -> bool:
    if _source(record=record) is None:
        return False
    return mark is None or (mark.due_at is None and mark.read_activity_at != record.last_activity_at)


def mark_unread_activity_due(*, db_uri: str, now: datetime | None = None) -> int:
    """Mark each MindsHub-served session whose latest activity no completed read covered. Returns how many.

    A read covers the activity it saw when it gets an answer for every id
    with every request priced, finds no id to read, or finds no run rollup.
    An answer of 404 for every id covers it only once a total is stored,
    since the read's key may belong to another organization than the
    agent's. A read that failed (``MAX_ATTEMPTS``), or that left requests
    unpriced or kept a priced total (``UNPRICED_ATTEMPTS``), leaves the
    activity uncovered once its tries run out, so the next start tries again.
    A session already due keeps its mark.
    """
    at = now or datetime.now(UTC)

    def candidates(session: Session) -> list[str]:
        rows = session.exec(
            select(FactorySessionRecordRow, FactoryMindshubRead)
            .join(FactoryMindshubRead, col(FactoryMindshubRead.session_id) == col(FactorySessionRecordRow.session_id),
                  isouter=True)
            .where(col(FactorySessionRecordRow.agent).in_(list(MINDSHUB_SOURCES)))
        ).all()
        return [record.session_id for record, mark in rows if _unread(record=record, mark=mark)]

    with read_transaction(db_uri=db_uri) as session:
        found = candidates(session)
    if not found:
        return 0
    marked = 0
    with write_transaction(db_uri=db_uri) as session:
        for session_id in found:
            # Read again under the writer's lock: a trigger may have marked it since.
            record = session.get(FactorySessionRecordRow, session_id)
            if record is not None and _unread(record=record, mark=session.get(FactoryMindshubRead, session_id)):
                _mark(session=session, session_id=session_id, now=at)
                marked += 1
    return marked


class NextRead(NamedTuple):
    """How long the worker may sleep, and whether a Factory commit wakes it sooner."""

    wait_s: float
    #: False while no MindsHub key is set: no Factory commit brings the key.
    wake_on_commit: bool = True


class _DueRead(NamedTuple):
    session_id: str
    mark_seq: int
    activity_at: datetime
    #: None when MindsHub didn't serve the session, so there is nothing to read,
    #: and when the ids lookup raised, which counts as a failed try.
    ids: list[str] | None
    anton: bool
    partial_history: bool
    trace_ids: frozenset[str] | None


class _ReadResult(NamedTuple):
    total: MindshubTotal | None
    #: Every failure counts as one try.
    failed: bool
    anton_usage: MindshubSessionUsage | None = None


def _retry_at(*, attempts: int, limit: int, now: datetime) -> datetime | None:
    return now + RETRY_DELAY * 2 ** (attempts - 1) if attempts < limit else None


def _read(*, due: _DueRead, credential: InferenceCredential | None) -> _ReadResult:
    """The read's total, and whether it failed."""
    if not due.ids:
        return _ReadResult(total=None, failed=False)
    try:
        if credential is None:
            raise MindshubUsageUnavailable("no MindsHub key")
        if due.anton:
            reads = read_mindshub_sessions(minds_url=credential.minds_url, langfuse_ids=due.ids, api_key=credential.api_key)
            if not reads:
                return _ReadResult(total=None, failed=False)
            usage = reads[0]
            if due.trace_ids is not None:
                usage = anton_usage_for_dispatches(usage=usage, trace_ids=due.trace_ids)
            return _ReadResult(total=MindshubTotal.from_reads(reads=[usage], retain_included=True), failed=False, anton_usage=usage)
        total = read_mindshub_total(minds_url=credential.minds_url, langfuse_ids=due.ids, api_key=credential.api_key)
        return _ReadResult(total=total, failed=False)
    except MindshubUsageUnavailable as error:
        logger.warning("factory_mindshub_usage_unavailable", extra={"session_id": due.session_id, "reason": str(error)})
    except Exception:
        logger.exception("factory_mindshub_read_failed", extra={"session_id": due.session_id})
    return _ReadResult(total=None, failed=True)


class _AntonComparison(NamedTuple):
    outcome: str
    counts: dict
    short: bool = False


def _compare_anton(*, due: _DueRead, local: AntonUsageCounts | None,
                   usage: MindshubSessionUsage | None) -> _AntonComparison:
    """Compare the two snapshots before taking the writer lock to validate their mark."""
    if usage is None:
        return _AntonComparison("unavailable", {}, short=bool(due.ids))
    if usage.truncated:
        return _AntonComparison("truncated", {})
    if local is None:
        return _AntonComparison("turn_in_progress", {})

    # A gateway ID is a trace or database ID. It does not identify a local provider reply.
    comparable = [r for r in usage.requests if r.model != "jev"]
    remote_count = len(comparable)
    paid = (sum(r.input_tokens for r in comparable), sum(r.output_tokens for r in comparable),
            sum(r.cached_input_tokens for r in comparable), sum(r.cache_write_tokens for r in comparable))
    if due.partial_history and local.requests <= remote_count:
        coverage = "partial_local_history"
    elif local.requests != remote_count:
        coverage = "count_difference"
    elif local.unknown_requests:
        coverage = "local_usage_unknown"
    elif usage.included_requests or any(r.included for r in comparable):
        coverage = "covered"
    elif usage.unpriced_requests or any(r.estimated_cost_usd is None for r in comparable):
        coverage = "estimate_unavailable"
    elif local.token_counts == paid:
        coverage = "paid_tokens_match"
    elif all(gateway <= factory for gateway, factory in zip(paid, local.token_counts, strict=True)):
        # A priced row can report paid tokens for only part of a request. The API has no partial-coverage flag.
        coverage = "possibly_partially_covered"
    else:
        coverage = "paid_tokens_differ"
    return _AntonComparison(coverage, {
        "local_requests": local.requests, "gateway_requests": remote_count,
        "local_tokens": local.token_counts, "gateway_paid_tokens": paid,
        "included_requests": usage.included_requests, "unpriced_requests": usage.unpriced_requests,
        "unknown_local": local.unknown_requests,
    }, short=local.requests > remote_count)


def _settle(*, mark: FactoryMindshubRead, due: _DueRead, total: MindshubTotal | None,
            outcome: StoreOutcome | None, failed: bool, uncovered: bool, now: datetime, short: bool = False) -> None:
    """Clear the mark after a completed read, or set its next try.

    ``uncovered`` is a completed read that still leaves the activity for the
    next start, such as a 404 for every id while no total is stored.
    """
    if failed:
        limit = MAX_ATTEMPTS
    elif short or outcome == "kept" or (total is not None and total.unpriced_requests > 0):
        limit = UNPRICED_ATTEMPTS
    else:
        mark.due_at = None
        mark.attempts = 0
        mark.read_activity_at = None if uncovered else due.activity_at
        return
    mark.attempts += 1
    mark.due_at = _retry_at(attempts=mark.attempts, limit=limit, now=now)
    if mark.due_at is None:
        # Out of tries: leave the activity uncovered, so the next start's
        # mark_unread_activity_due marks it again. MindsHub can price a
        # request after the tries end, and a failure can pass.
        mark.read_activity_at = None


def _store_period(period: FactoryClaudeUsagePeriod, total: MindshubTotal) -> StoreOutcome:
    if keep_previous_total(period.usd_micros, period.unpriced_requests, total):
        return "kept"
    period.covered = True
    period.usd_micros = total.usd_micros
    period.unpriced_requests = total.unpriced_requests
    period.truncated = total.truncated
    return "stored"


def _finish_period_read(session: Session, mark: FactoryMindshubRead, *, now: datetime, publish: bool) -> None:
    periods = session.exec(select(FactoryClaudeUsagePeriod).where(
        FactoryClaudeUsagePeriod.session_id == mark.session_id,
    )).all()
    # A waiting payer stays pending even when another payer supplied a complete estimate.
    # No partial sum is presented as a whole-run number.
    if publish:
        if any(not p.covered for p in periods):
            clear_incomplete_mindshub_total(session=session, session_id=mark.session_id)
        else:
            amounts = [p.usd_micros for p in periods if p.usd_micros is not None]
            try:
                total = MindshubTotal(usd_micros=sum(amounts) if amounts else None,
                                      unpriced_requests=sum(p.unpriced_requests or 0 for p in periods),
                                      truncated=any(p.truncated for p in periods))
            except ValidationError:
                # Each subtotal fits SQLite on its own. Their sum may not.
                logger.warning("factory_mindshub_aggregate_too_large", extra={"session_id": mark.session_id})
                clear_incomplete_mindshub_total(session=session, session_id=mark.session_id)
                mark.read_activity_at = None
            else:
                store_mindshub_total(session=session, session_id=mark.session_id, total=total, from_payer_subtotals=True)
    if mark.due_at is None and any(p.needs_read for p in periods):
        mark.read_activity_at = None
        if any(p.needs_read and p.exhausted_seq != mark.mark_seq for p in periods):
            mark.due_at = now
            mark.attempts = 0


def read_next_due(*, db_uri: str, now: datetime | None = None) -> NextRead:
    """Read the earliest due session's MindsHub total and store it.

    Returns 0 after a read. A session waiting on its payer yields to another
    due session. When every due session needs a credential, the answer's
    ``wake_on_commit`` is False. A failing read gets up to ``MAX_ATTEMPTS``
    tries per mark. A read that leaves requests unpriced, or whose figures
    ``store_mindshub_total`` kept, gets up to ``UNPRICED_ATTEMPTS`` tries per
    mark. Both limits count every try since the mark. The read stores its
    total and settles its mark only while its mark is still the live one, in
    the same write: a newer mark that lands during the read keeps the session
    due for the newer mark's read, and a records delete during the read leaves
    no mark with the read's number (``number_past_deleted_mark``).
    """
    at = now or datetime.now(UTC)
    next_wait = None
    with read_transaction(db_uri=db_uri) as session:
        queue = session.exec(
            select(FactoryMindshubRead, FactorySessionRecordRow)
            .outerjoin(FactorySessionRecordRow, FactorySessionRecordRow.session_id == FactoryMindshubRead.session_id)
            .where(col(FactoryMindshubRead.due_at).is_not(None))
            .order_by(col(FactoryMindshubRead.due_at))
            .execution_options(yield_per=16)
        )
        blocked: list[tuple[str, int]] = []
        for mark, record in queue:
            if mark.due_at > at:
                next_wait = NextRead(min((mark.due_at - at).total_seconds(), IDLE_WAIT_S))
                break
            source = _source(record=record)
            lookup_failed = False
            try:
                target = (source.target(session, mark) if source and not record.anton_uncorrelated_dispatch
                          else UsageTarget([], None))
            except Exception:
                logger.exception("factory_mindshub_ids_failed", extra={"session_id": mark.session_id})
                lookup_failed = True
                target = UsageTarget([], None)
            if target is None:
                # Waiting for this payer must not hold up the other sessions in the queue.
                blocked.append((mark.session_id, mark.mark_seq))
                continue
            credential = target.credential
            due = _DueRead(
                session_id=mark.session_id, mark_seq=mark.mark_seq,
                activity_at=record.last_activity_at if record is not None else at, ids=target.ids,
                anton=record is not None and record.agent == "anton" and record.anton_mindshub_used,
                partial_history=record is not None and record.anton_partial_history,
                trace_ids=(frozenset(session.exec(select(FactoryAntonGatewayDispatch.trace_id).where(
                    FactoryAntonGatewayDispatch.session_id == mark.session_id,
                ))) if target.ids and record is not None and record.anton_usage_after is not None else None),
            )
            break
        else:
            return NextRead(IDLE_WAIT_S, wake_on_commit=not blocked)
    if blocked:
        # Move the blocked prefix once, so each ready session does not traverse it again.
        with write_transaction(db_uri=db_uri) as session:
            key = sa.tuple_(FactoryMindshubRead.session_id, FactoryMindshubRead.mark_seq)
            for group in batched(blocked, 250):
                session.execute(sa.update(FactoryMindshubRead).where(
                    key.in_(group), col(FactoryMindshubRead.due_at) <= at,
                ).values(due_at=at + timedelta(seconds=IDLE_WAIT_S)).execution_options(synchronize_session=False))
    if next_wait is not None:
        return next_wait
    result = _read(due=due, credential=credential)
    total, failed = result.total, result.failed or lookup_failed
    retry_from = now or datetime.now(UTC)
    local = None
    if due.anton and result.anton_usage is not None and not result.anton_usage.truncated:
        with read_transaction(db_uri=db_uri) as reader:
            open_turn = reader.scalar(select(MeasurementClock.turn_index).where(
                MeasurementClock.session_id == due.session_id, col(MeasurementClock.ended_at).is_(None),
            ).limit(1))
            if open_turn is None:
                local = anton_local_counts(session=reader, session_id=due.session_id)
    comparison = _compare_anton(due=due, local=local, usage=result.anton_usage) if due.anton else None
    outcome: StoreOutcome | None = None
    with write_transaction(db_uri=db_uri) as session:
        mark = session.get(FactoryMindshubRead, due.session_id)
        if mark is None or mark.mark_seq != due.mark_seq:
            # A newer mark landed during the read, and its own read follows, or
            # a records delete took the mark with the figures the read summed.
            return NextRead(0.0)
        short = comparison is not None and comparison.short
        if comparison is not None:
            level = logging.WARNING if comparison.outcome == "count_difference" else logging.INFO
            logger.log(level, "Anton session usage comparison", extra={
                "event": _ANTON_COMPARISON, "session_id": due.session_id, "outcome": comparison.outcome, **comparison.counts,
            })
        period = session.get(FactoryClaudeUsagePeriod, target.period_id) if target.period_id else None
        if period is not None and period.legacy_digest:
            period.legacy_digest = False
            period.key_digest = target.saved_key_digest
            if mark.claude_usage_id == period.gateway_id:
                mark.claude_proxy_key_digest = target.saved_key_digest
        if total is not None:
            outcome = (_store_period(period, total) if period is not None else
                       store_mindshub_total(session=session, session_id=due.session_id, total=total, short_read=short))
        uncovered = not failed and total is None and bool(due.ids) and (
            period is not None or mindshub_total_missing(session=session, session_id=due.session_id)
        )
        _settle(mark=mark, due=due, total=total, outcome=outcome, failed=failed, uncovered=uncovered,
                now=retry_from, short=short)
        if period is not None:
            period.needs_read = mark.due_at is not None or mark.read_activity_at is None
            period.exhausted_seq = mark.mark_seq if period.needs_read and mark.due_at is None else None
            _finish_period_read(session, mark, now=retry_from, publish=total is not None and outcome != "kept")
    return NextRead(0.0)


async def read_due_totals(*, db_uri: str) -> None:
    """Mark unread activity once, then read marked sessions until canceled.

    A trigger's ``notifier_for(...).publish()`` wakes the worker. A mark that
    comes with no publish, such as a PR outcome with no new PR event, is seen
    within ``IDLE_WAIT_S``. While no MindsHub key is set the worker sleeps
    the full ``IDLE_WAIT_S`` whatever commits, since a key push is no Factory
    commit, so reads resume within that long of the key's arrival. A start
    sweep that fails, such as one that waited too long for the write lock, is
    retried after ``ERROR_WAIT_S``, as a read that raises is.
    """
    swept = False
    async with notifier_for(db_uri=db_uri).subscribe() as wake:
        while True:
            wake.clear()
            try:
                if not swept:
                    await asyncio.to_thread(mark_unread_activity_due, db_uri=db_uri)
                    swept = True
                next_read = await asyncio.to_thread(read_next_due, db_uri=db_uri)
                if next_read.wait_s > 0 and next_read.wake_on_commit:
                    await wake.wait(timeout=next_read.wait_s)
                elif next_read.wait_s > 0:
                    await asyncio.sleep(next_read.wait_s)
            except Exception:
                logger.exception("Factory MindsHub worker failed; retrying in five seconds")
                await asyncio.sleep(ERROR_WAIT_S)
