"""Wake the Agents list when a running Codex tab has waited a batch interval for request telemetry."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory.models import STREAM_ROW_ID, FactoryCodexTelemetryGap, FactoryStreamState
from cowork.factory.notifier import notifier_for
from cowork.factory.session_state import SessionRow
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
    notifier = notifier_for(db_uri=str(session.get_bind().engine.url))
    sa.event.listen(session, "after_commit", lambda _: notifier.publish_deadline(), once=True)


def observe_match(*, session: Session, session_id: str, launch_seq: int, at: datetime) -> None:
    """A matched request proves telemetry is arriving on this launch."""
    gap = session.get(FactoryCodexTelemetryGap, session_id)
    if gap is None or gap.launch_seq != launch_seq:
        return
    if gap.due_at is None or gap.due_at <= at:
        notifier = notifier_for(db_uri=str(session.get_bind().engine.url))
        sa.event.listen(session, "after_commit", lambda _: notifier.publish_state_change(), once=True)
    session.delete(gap)
    # A telemetry batch can recover this gap and start another before it commits.
    session.flush()


def missing_telemetry(*, session: Session, rows: Sequence[SessionRow], now: datetime) -> set[str]:
    launches = {row.session_id: row.launch_seq for row in rows if row.harness == "codex_tab"}
    if not launches:
        return set()
    gaps = session.exec(select(FactoryCodexTelemetryGap).where(
        col(FactoryCodexTelemetryGap.session_id).in_(launches),
        sa.or_(col(FactoryCodexTelemetryGap.due_at).is_(None), col(FactoryCodexTelemetryGap.due_at) <= now),
    ))
    return {gap.session_id for gap in gaps if gap.launch_seq == launches[gap.session_id]}


def _next_deadline(*, db_uri: str) -> datetime | None:
    from cowork.factory import codex_measurements

    with read_transaction(db_uri=db_uri) as session:
        gap_due = session.scalar(select(sa.func.min(FactoryCodexTelemetryGap.due_at)))
        observation_due = codex_measurements.next_due(session=session)
    return min((due for due in (gap_due, observation_due) if due is not None), default=None)


def expire_due(*, db_uri: str, now: datetime) -> None:
    from cowork.factory import codex_measurements

    with write_transaction(db_uri=db_uri) as session:
        stream = session.get(FactoryStreamState, STREAM_ROW_ID)
        previous_seq = stream.last_seq
        codex_measurements.drain_due(session=session, now=now)
        appended = previous_seq != stream.last_seq
        expired = session.execute(sa.update(FactoryCodexTelemetryGap).where(
            col(FactoryCodexTelemetryGap.due_at) <= now,
        ).values(due_at=None)).rowcount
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
