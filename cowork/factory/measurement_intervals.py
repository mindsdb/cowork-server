"""Track turn activity intervals separately from immutable request claims."""

from datetime import datetime

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory.measurement_boundaries import anton_turn_ask_ids
from cowork.factory.models import (
    FactoryRequestRecordRow, MeasurementAskWindow, MeasurementClock, MeasurementGap,
    PendingMeasurement, UnclaimedWork,
)


IDLE_SECONDS = 15 * 60


def record_gap(*, session: Session, session_id: str, start: datetime, end: datetime) -> None:
    """Record or extend a loss interval. The turn view also applies it to already closed turns."""
    if end < start:
        return
    gap = session.get(MeasurementGap, (session_id, start))
    if gap is None:
        session.add(MeasurementGap(session_id=session_id, began_at=start, ended_at=end))
    elif gap.ended_at < end:
        gap.ended_at = end


def _spans(clock: MeasurementClock):
    return select(UnclaimedWork).where(
        UnclaimedWork.session_id == clock.session_id, UnclaimedWork.turn_index == clock.turn_index,
    )


def _account(clock: MeasurementClock, span: UnclaimedWork, seconds: float) -> None:
    if span.waiting:
        clock.waiting += seconds
    elif span.idle:
        clock.idle += seconds
    else:
        clock.working += seconds


def _split(session: Session, span: UnclaimedWork, at: datetime) -> UnclaimedWork:
    """Keep [start, at) on the original row and return the new [at, end) row."""
    tail = UnclaimedWork(
        session_id=span.session_id, turn_index=span.turn_index, began_at=at, ended_at=span.ended_at,
        waiting=span.waiting, idle=span.idle, claimed=span.claimed, idle_expires_at=span.idle_expires_at,
    )
    span.ended_at = at
    session.add(tail)
    return tail


def observe_past(session: Session, clock: MeasurementClock, at: datetime) -> None:
    # An original silence has its own row. Adjacent working spans may be
    # coalesced: adding a timestamp inside one can never make any gap longer.
    if at <= clock.began_at or at >= clock.observed_at:
        return
    gap = session.exec(_spans(clock).where(
        UnclaimedWork.began_at < at, UnclaimedWork.ended_at > at, col(UnclaimedWork.idle).is_(True),
    ).order_by(col(UnclaimedWork.began_at).desc()).limit(1)).first()
    if gap is None:
        return
    for span in (gap, _split(session, gap, at)):
        seconds = (span.ended_at - span.began_at).total_seconds()
        if seconds < IDLE_SECONDS:
            _account(clock, span, -seconds)
            span.idle = False
            span.idle_expires_at = None
            _account(clock, span, seconds)


def advance(session: Session, clock: MeasurementClock, at: datetime) -> None:
    if clock.ended_at is not None:
        return
    if at <= clock.observed_at:
        observe_past(session, clock, at)
        return
    start = clock.observed_at
    seconds = (at - start).total_seconds()
    waiting = bool(clock.open_asks)
    idle = seconds >= IDLE_SECONDS
    previous = session.exec(_spans(clock).where(UnclaimedWork.ended_at == start)).first()
    if previous is not None and previous.waiting == waiting and not previous.claimed and not previous.idle and not idle:
        previous.ended_at = at
        span = previous
    else:
        span = UnclaimedWork(
            session_id=clock.session_id, turn_index=clock.turn_index, began_at=start, ended_at=at,
            waiting=waiting, idle=idle,
        )
        session.add(span)
    _account(clock, span, seconds)
    clock.observed_at = at


def correct_wait(session: Session, clock: MeasurementClock, since: datetime) -> None:
    """Use the union of known ask windows even after a request has claimed its seconds."""
    through = clock.observed_at
    since = max(since, clock.began_at)
    windows = session.exec(select(MeasurementAskWindow).where(
        MeasurementAskWindow.session_id == clock.session_id, col(MeasurementAskWindow.began_at) <= through,
        sa.or_(col(MeasurementAskWindow.resolved_at).is_(None), col(MeasurementAskWindow.resolved_at) > since),
    )).all()
    if windows and clock.source == "anton":
        own = anton_turn_ask_ids(session, clock)
        windows = [window for window in windows if window.ask_id in own]
    clock.open_asks = [w.ask_id for w in windows if w.resolved_at is None or w.resolved_at > through]
    if since >= through:
        return
    boundaries = sorted({since} | {
        at for window in windows for at in (window.began_at, window.resolved_at)
        if at is not None and since <= at <= through
    })
    for span in session.exec(_spans(clock).where(
        UnclaimedWork.ended_at > since, UnclaimedWork.began_at < through,
    )).all():
        parts = [span]
        for at in boundaries:
            if parts[-1].began_at < at < parts[-1].ended_at:
                parts.append(_split(session, parts[-1], at))
        for part in parts:
            if part.began_at < since:
                continue
            waiting = any(w.began_at <= part.began_at and (w.resolved_at is None or part.began_at < w.resolved_at)
                          for w in windows)
            if part.waiting != waiting:
                seconds = (part.ended_at - part.began_at).total_seconds()
                _account(clock, part, -seconds)
                part.waiting = waiting
                _account(clock, part, seconds)


def claim(session: Session, pending: PendingMeasurement, until: datetime) -> float:
    began = pending.began_at
    for table in (PendingMeasurement, FactoryRequestRecordRow):
        query = select(table.began_at).where(
            table.session_id == pending.session_id, table.turn_index == pending.turn_index,
            table.began_at > began, table.began_at < until,
        )
        if table is PendingMeasurement:
            query = query.where(PendingMeasurement.priority <= pending.priority)
        later = session.exec(query.order_by(table.began_at).limit(1)).first()
        if later is not None:
            until = later
    if until <= began:
        return 0.0
    clock = session.get(MeasurementClock, (pending.session_id, pending.turn_index))
    if clock is None:
        return 0.0
    spans = session.exec(_spans(clock).where(
        UnclaimedWork.ended_at > began, UnclaimedWork.began_at < until,
        col(UnclaimedWork.idle).is_(False), col(UnclaimedWork.waiting).is_(False), col(UnclaimedWork.claimed).is_(False),
    )).all()
    seconds = 0.0
    for span in spans:
        left = max(began, span.began_at)
        right = min(until, span.ended_at)
        seconds += (right - left).total_seconds()
        if clock.ended_at is not None:
            # Only the two unclaimed remainders survive a post-close settlement.
            if right < span.ended_at:
                _split(session, span, right)
            if span.began_at == left:
                session.delete(span)
            else:
                span.ended_at = left
            continue
        if span.began_at < began:
            span = _split(session, span, began)
        if until < span.ended_at:
            _split(session, span, until)
        # Keep a continuous stretch of credited work as one row. A delayed
        # human wait may split it, but closing a long uninterrupted turn
        # need not scan/delete one temporary row per settled request.
        previous = session.exec(_spans(clock).where(
            UnclaimedWork.ended_at == span.began_at, col(UnclaimedWork.claimed).is_(True),
            col(UnclaimedWork.waiting).is_(False), col(UnclaimedWork.idle).is_(False),
        )).first()
        if previous is None:
            span.claimed = True
        else:
            previous.ended_at = span.ended_at
            session.delete(span)
    return seconds


def finish_intervals(session: Session, clock: MeasurementClock, ended: datetime, *,
                     idle_expires_at: datetime | None = None) -> bool:
    """Clip later observations and report whether immutable request credits agree with the turn."""
    advance(session, clock, ended)
    consistent = True
    if ended < clock.observed_at:
        for span in session.exec(_spans(clock).where(UnclaimedWork.ended_at > ended)).all():
            seconds = (span.ended_at - max(span.began_at, ended)).total_seconds()
            _account(clock, span, -seconds)
            if span.claimed:
                consistent = False
            if span.began_at >= ended:
                session.delete(span)
            else:
                span.ended_at = ended
        clock.observed_at = ended

    inconsistent = session.exec(_spans(clock).where(
        col(UnclaimedWork.claimed).is_(True),
        sa.or_(col(UnclaimedWork.waiting).is_(True), col(UnclaimedWork.idle).is_(True)),
    ).limit(1)).first()
    turn = (UnclaimedWork.session_id == clock.session_id, UnclaimedWork.turn_index == clock.turn_index)
    discard = col(UnclaimedWork.waiting).is_(True) | col(UnclaimedWork.claimed).is_(True)
    if idle_expires_at is None or clock.idle == 0:
        discard |= col(UnclaimedWork.idle).is_(True)
    else:
        # An export received during the settlement window can still split an idle gap into work.
        session.execute(sa.update(UnclaimedWork).where(*turn, col(UnclaimedWork.idle).is_(True)).values(
            idle_expires_at=idle_expires_at,
        ))
    session.execute(sa.delete(UnclaimedWork).where(*turn, discard))
    return consistent and inconsistent is None


def next_idle_expiry(session: Session) -> datetime | None:
    expiry = col(UnclaimedWork.idle_expires_at)
    return session.scalar(select(expiry).where(expiry.is_not(None)).order_by(expiry).limit(1))


def expire_idle_spans(session: Session, now: datetime, deferred_sessions: sa.Select | None = None) -> None:
    """Release one batch of expired idle spans under the settlement worker's write lock."""
    table = UnclaimedWork.__table__
    keys = tuple(table.primary_key.columns)
    due = sa.select(*keys).where(table.c.idle_expires_at <= now)
    if deferred_sessions is not None:
        due = due.where(table.c.session_id.not_in(deferred_sessions))
    due = due.order_by(table.c.idle_expires_at).limit(128)
    session.execute(sa.delete(table).where(sa.tuple_(*keys).in_(due)))
