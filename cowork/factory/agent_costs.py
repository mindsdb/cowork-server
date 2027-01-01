"""Each agent's cost and working time, and the signed-in owner's totals since
the sidecar's local midnight, read in the snapshot's transaction.

Each part is one query over all agents, never one per agent.
"""

from collections.abc import Collection
from datetime import UTC, date, datetime, time

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.coverage import first_launches, telemetry_readings
from cowork.factory.models import FactoryRequestRecordRow, FactorySessionRecordRow, MeasurementClock
from cowork.factory.schemas import SessionCost, TodayTotals
from cowork.factory.session_state import SessionRow


def local_day(moment: datetime) -> date:
    """The sidecar's local date of ``moment``."""
    return moment.astimezone().date()


def day_start(day: date) -> datetime:
    """The start of the sidecar's local ``day``, in UTC.

    The naive midnight takes the offset the local zone has at that moment, so
    a day that starts or ends daylight saving time starts at its own midnight.
    """
    return datetime.combine(day, time()).astimezone(UTC)


def local_midnight(*, now: datetime) -> datetime:
    """The start of ``now``'s day on the sidecar's clock, in UTC."""
    return day_start(local_day(now))


def _served_by(*, session: Session) -> dict[str, list[str]]:
    """Each agent's failover models, in the order they first answered.

    The request writer names a request's failover once, as the request settles
    (``prices.failover_model``), so only the rows that hold one count, and a
    later catalog changes none of them.
    """
    record = FactoryRequestRecordRow
    first_answered: dict[str, list[tuple[datetime, str]]] = {}
    for session_id, served, began in session.exec(
        select(record.session_id, record.served_model, sa.func.min(record.began_at))
        .where(col(record.served_model).is_not(None))
        .group_by(record.session_id, record.served_model)
    ):
        first_answered.setdefault(session_id, []).append((began, served))
    return {
        session_id: [served for _, served in sorted(models)]
        for session_id, models in first_answered.items()
    }


def read_session_costs(
    *, session: Session, rows: list[SessionRow], owner_user_id: str | None, now: datetime,
) -> list[SessionCost]:
    """The cost of each of ``rows``' agents that ``owner_user_id`` launched and
    that has a run rollup, which every session record gets at its launch. As
    with ``read_today``, another owner's agents carry none, and without an
    owner no agent does.

    An agent's cost is unavailable while its telemetry reading at ``now`` says
    so (``coverage.TelemetryReading.cost_unavailable``), or while its row's
    ``watch_codes`` hold ``cost_unavailable``."""
    if owner_user_id is None:
        return []
    runs, record = tables.runs, FactorySessionRecordRow
    totals = {
        total.session_id: total
        for total in session.execute(
            sa.select(
                runs.c.session_id, runs.c.usd_priced, runs.c.unpriced_requests, runs.c.usd_list,
                runs.c.working_seconds,
            )
            .select_from(runs)
            .join(record, col(record.session_id) == runs.c.session_id)
            .where(record.user_id == owner_user_id)
        ).all()
    }
    served_by = _served_by(session=session)
    readings = telemetry_readings(session=session, session_ids=list(totals), now=now)
    costs = []
    for row in rows:
        total = totals.get(row.session_id)
        if total is None:
            continue
        reading = readings.get(row.session_id)
        costs.append(SessionCost(
            session_id=row.session_id, usd_priced=total.usd_priced, unpriced_requests=total.unpriced_requests,
            usd_list=total.usd_list, working_seconds=total.working_seconds,
            served_by=served_by.get(row.session_id, []),
            cost_unavailable=(reading is not None and reading.cost_unavailable) or "cost_unavailable" in row.watch_codes,
        ))
    return costs


def read_today(
    *, session: Session, owner_user_id: str | None, since: datetime, unavailable: Collection[str],
) -> TodayTotals:
    """The owner's agents' cost by each request's start, and their working
    time by each turn's start, from ``since`` on.

    The run rollup credits working time to a turn as a whole: its requests'
    seconds while it runs, which the turn clock replaces when it closes. So a
    turn counts here whole, on the day it began, and when all of an agent's
    turns began after ``since`` its time here equals its ``working_seconds``
    in ``session_costs``. A turn with no clock holds no working time
    (``measurement_intervals.claim`` credits none), so the join drops nothing.
    ``unavailable`` names ``read_session_costs``' agents whose cost is
    unavailable. ``agents_without_cost`` counts those active from ``since`` on:
    a first launch, a turn that ended then or is still running, or a request
    that began then. An agent ended before ``since`` adds no spend to the
    total, so the total doesn't name it.
    """
    if owner_user_id is None:
        return TodayTotals(since=since)
    request, record = FactoryRequestRecordRow, FactorySessionRecordRow
    usd_priced, requests, priced = session.exec(
        select(sa.func.coalesce(sa.func.sum(request.usd_list), 0), sa.func.count(), sa.func.count(request.usd_list))
        .select_from(request)
        .join(record, col(record.session_id) == col(request.session_id))
        .where(record.user_id == owner_user_id, col(request.began_at) >= since)
    ).one()
    turns, clock = tables.turns, MeasurementClock
    working = session.execute(
        sa.select(sa.func.coalesce(sa.func.sum(turns.c.working_seconds), 0.0))
        .select_from(turns)
        .join(clock, (col(clock.session_id) == turns.c.session_id) & (col(clock.turn_index) == turns.c.turn_index))
        .join(record, col(record.session_id) == turns.c.session_id)
        .where(record.user_id == owner_user_id, col(clock.began_at) >= since)
    ).scalar_one()
    # PostgreSQL's sum of a bigint is numeric, which its driver reads as Decimal.
    return TodayTotals(
        since=since, usd_priced=int(usd_priced), unpriced_requests=requests - priced, working_seconds=working,
        agents_without_cost=_active_since(session=session, session_ids=unavailable, since=since),
    )


def _active_since(*, session: Session, session_ids: Collection[str], since: datetime) -> int:
    """The count of ``session_ids`` with a first launch, a turn or a request from ``since`` on."""
    ids = sorted(session_ids)
    if not ids:
        return 0
    request, clock = FactoryRequestRecordRow, MeasurementClock
    launched = first_launches(session_ids=ids).subquery()
    active = sa.union(
        sa.select(launched.c.session_id).where(launched.c.at >= since),
        sa.select(col(clock.session_id)).where(
            col(clock.session_id).in_(ids), sa.or_(col(clock.ended_at).is_(None), col(clock.ended_at) >= since),
        ),
        sa.select(col(request.session_id)).where(col(request.session_id).in_(ids), col(request.began_at) >= since),
    ).subquery()
    return session.execute(sa.select(sa.func.count()).select_from(active)).scalar_one()
