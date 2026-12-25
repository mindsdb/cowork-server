"""Wake the Agents list when a running Codex tab has waited a batch interval for request telemetry."""

import asyncio
import logging
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory.dialect import bound_db_uri
from cowork.factory.epoch import writable_stream
from cowork.factory.models import FactoryCodexObservation, FactoryCodexTelemetryGap
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
TELEMETRY_INTERVAL = timedelta(seconds=30)


def observe_hook(*, session: Session, session_id: str, launch_seq: int, at: datetime) -> None:
    """Start the timer on the first unmatched request. Frequent hooks must not postpone it."""
    gap = session.get(FactoryCodexTelemetryGap, session_id)
    if gap is not None and gap.launch_seq >= launch_seq:
        return
    due_at = at + TELEMETRY_INTERVAL
    if gap is None:
        session.add(FactoryCodexTelemetryGap(session_id=session_id, launch_seq=launch_seq, due_at=due_at))
    else:
        gap.launch_seq = launch_seq
        gap.due_at = due_at
        gap.fired = False
    notifier = notifier_for(db_uri=bound_db_uri(session))
    sa.event.listen(session, "after_commit", lambda _: notifier.publish_deadline(), once=True)


def observe_match(*, session: Session, session_id: str, launch_seq: int, at: datetime, hook_at: datetime | None = None) -> None:
    """A matched request proves telemetry is arriving on this launch."""
    gap = session.get(FactoryCodexTelemetryGap, session_id)
    if gap is None or gap.launch_seq != launch_seq:
        return
    row = FactoryCodexObservation
    scope = (row.session_id == session_id, row.launch_seq == launch_seq, row.source == "hook")
    last_match = session.scalar(select(sa.func.max(row.at)).where(*scope, col(row.matched).is_(True)))
    boundary = max(last_match, hook_at) if last_match and hook_at else last_match or hook_at or at
    outstanding = session.scalar(select(sa.func.min(row.at)).where(*scope, col(row.matched).is_(False), row.at > boundary))
    if gap.fired or gap.due_at <= at:
        notifier = notifier_for(db_uri=bound_db_uri(session))
        sa.event.listen(session, "after_commit", lambda _: notifier.publish_state_change(), once=True)
    if outstanding is None:
        session.delete(gap)
    else:
        # A later request still has no telemetry, so the gap waits on it again, as a new hook's gap does.
        gap.due_at = outstanding + TELEMETRY_INTERVAL
        gap.fired = False
    # A telemetry batch can recover this gap and start another before it commits.
    session.flush()


def gap_expired(gap: FactoryCodexTelemetryGap, *, launch_seq: int | None, now: datetime) -> bool:
    """Whether ``gap`` is an expired, unrecovered telemetry gap of the launch ``launch_seq`` at ``now``. A gap
    expires at its ``due_at`` whether or not its timer has fired yet, and never before it, so a read at an earlier
    moment finds no warning."""
    return gap.launch_seq == launch_seq and gap.due_at <= now


def missing_telemetry(*, session: Session, launches: Mapping[str, int | None], now: datetime) -> set[str]:
    """Codex sessions whose specified launch has an expired, unrecovered telemetry gap."""
    if not launches:
        return set()
    gaps = session.exec(select(FactoryCodexTelemetryGap).where(
        col(FactoryCodexTelemetryGap.session_id).in_(launches), col(FactoryCodexTelemetryGap.due_at) <= now,
    ))
    return {gap.session_id for gap in gaps if gap_expired(gap, launch_seq=launches[gap.session_id], now=now)}


def _next_deadline(*, db_uri: str) -> datetime | None:
    from cowork.factory import codex_measurements

    with read_transaction(db_uri=db_uri) as session:
        gap_due = session.scalar(select(sa.func.min(FactoryCodexTelemetryGap.due_at)).where(
            sa.not_(col(FactoryCodexTelemetryGap.fired)),
        ))
        observation_due = codex_measurements.next_due(session=session)
    return min((due for due in (gap_due, observation_due) if due is not None), default=None)


def expire_due(*, db_uri: str, now: datetime) -> None:
    from cowork.factory import codex_measurements

    with write_transaction(db_uri=db_uri) as session:
        stream = writable_stream(session=session)
        previous_seq = stream.last_seq
        codex_measurements.drain_due(session=session, now=now)
        appended = previous_seq != stream.last_seq
        # A fired gap keeps its due_at, the moment its warning began.
        expired = session.execute(sa.update(FactoryCodexTelemetryGap).where(
            sa.not_(col(FactoryCodexTelemetryGap.fired)), col(FactoryCodexTelemetryGap.due_at) <= now,
        ).values(fired=True)).rowcount
    notifier = notifier_for(db_uri=db_uri)
    if appended:
        notifier.publish()
    if expired:
        notifier.publish_state_change()


async def watch_codex_measurements(*, db_uri: str) -> None:
    async with notifier_for(db_uri=db_uri).subscribe(deadlines=True) as wake:
        while True:
            wake.clear()
            try:
                due = await asyncio.to_thread(_next_deadline, db_uri=db_uri)
                now = datetime.now(UTC)
                if due is not None and due <= now:
                    await asyncio.to_thread(expire_due, db_uri=db_uri, now=now)
                else:
                    await wake.wait(timeout=(due - now).total_seconds() if due is not None else 60)
            except Exception:
                logger.exception("Could not settle Codex measurements")
                await asyncio.sleep(5)
