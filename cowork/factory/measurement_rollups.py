"""Increment each affected measurement total inside the transaction that accepts its input."""

from datetime import datetime
from typing import Any

import sqlalchemy as sa
from anton.core.mcp.names import parse_namespaced_tool_name
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.orm import defer
from sqlmodel import Session, col

from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.dialect import conflict_target, greatest, insert_for, inserted_rows, on_postgresql
from cowork.factory.measurement_contracts import (
    Estimate,
    InterventionKind,
    RequestRecord,
    RunRollup,
    Slice,
    SubagentUse,
    Tokens,
    TurnRecord,
    TurnRollup,
    WorkItemRollup,
    estimate_ratio,
)
from cowork.factory.models import (
    FactoryCodexObservation,
    FactoryConversationRecordRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordDataRow,
    FactoryTurnRecordRow,
    FactoryWorkItemMember,
    FactoryWorkItemRow,
    MeasurementClock,
    PendingMeasurement,
)
from cowork.factory.work_item_contracts import SourceLink


def _one(session, table, **key):
    return session.execute(sa.select(table).filter_by(**key)).mappings().one_or_none()


def _increment(session, table, key, *, counts=None, values=None):
    fields = {name: table.c[name] + delta for name, delta in (counts or {}).items()}
    session.execute(sa.update(table).filter_by(**key).values(**fields, **(values or {})))


def update_work_item_rollup(*, session: Session, work_item_id: str, counts=None, values=None) -> None:
    """Change a work item's rollup and save its cost line in the same write.

    Every write to ``factory_work_item_rollups`` comes through here, so a closed
    work item's saved line keeps up with its records
    (``tests/factory/test_work_item_cost.py`` fails on any other write site).
    """
    # Imported here: work_item_cost reads the rollup through this module.
    from cowork.factory.work_item_cost import save_cost_line

    _increment(session, tables.items, {"work_item_id": work_item_id}, counts=counts, values=values)
    save_cost_line(session=session, work_item_id=work_item_id)


def _plus(left, right):
    """Add named counters without modifying a JSON object held by the ORM."""
    return {name: left.get(name, 0) + right.get(name, 0) for name in left.keys() | right.keys()}


def ensure_work_item_rollup(*, session: Session, work_item_id: str, work_kind: str | None, started_at: datetime,
                            sources: list[SourceLink] | None = None, awaiting_first_session: bool = False) -> None:
    """A dropped draft can have a terminal outcome before its first agent starts."""
    from cowork.factory.records import source_ref_without_title

    refs = [source_ref_without_title(source=source).model_dump() for source in sources or []]
    session.execute(
        insert_for(session, tables.items).values(work_item_id=work_item_id, started_at=started_at, work_kind=work_kind,
                                    source_refs=refs, awaiting_first_session=awaiting_first_session)
        .on_conflict_do_nothing()
    )


def ensure_session_rollups(*, session: Session, session_id: str) -> None:
    """Initialize totals even for a new session with no measured turns."""
    from cowork.factory.records import _joined_work_item, source_ref_without_title

    record = session.get(FactorySessionRecordRow, session_id)
    if record is None:
        raise ValueError("measurement requires a Factory session record")
    # A hosted handoff's checked go is recorded before the PTY spawns and joins the item.
    item = (session.get(FactoryWorkItemRow, record.work_item_id) if record.verified_launch_item and record.work_item_id
            else _joined_work_item(session=session, session_id=session_id, work_item_id=record.work_item_id))
    if item is not None and (item.owner_user_id != record.user_id or item.project_id != record.project_id):
        item = None
    created = inserted_rows(
        session,
        insert_for(session, tables.runs)
        .values(
            session_id=session_id,
            work_item_id=record.work_item_id if item is not None else None,
            work_kind=record.work_kind,
            interventions=record.interventions,
        )
        .on_conflict_do_nothing(),
    )
    if not created or item is None:
        return

    sources = [
        source_ref_without_title(source=SourceLink.model_validate(source)).model_dump()
        for source in item.sources
    ]
    key = {"work_item_id": record.work_item_id}
    ensure_work_item_rollup(session=session, work_item_id=item.id, work_kind=item.work_kind, started_at=record.started_at)
    totals = _one(session, tables.items, **key)
    update_work_item_rollup(
        session=session,
        work_item_id=record.work_item_id,
        counts={"redos": int(record.redo_of is not None)},
        values={
            "work_kind": item.work_kind,
            "source_refs": sources,
            "started_at": record.started_at if totals.awaiting_first_session else min(record.started_at, totals.started_at),
            "awaiting_first_session": False,
            "interventions": _plus(totals.interventions, record.interventions),
        },
    )


def rebuild_work_item_rollup(*, session: Session, work_item_id: str, deleted_run: bool = True) -> None:
    """Recount a work item's totals and its item slices from the run rollups it still has.

    A records delete calls this once per work item, after it removed the
    item's runs (``records_delete._delete_sessions``). Each counter is the
    sum over the item's remaining runs, as the increments made it, so
    ``usd_priced`` and ``unpriced_requests`` stay exact to the micro-USD.
    ``outcome`` and ``finished_at`` stay as stored. The PR
    projection and the work item lifecycle write them, independent of which runs survive.
    The first surviving estimate replaces a deleted estimate in the ratio.
    Took sums the surviving runs' contributions frozen at Close. With no
    such contribution left the snapshot becomes unavailable.
    The totals go in last, through
    ``update_work_item_rollup``, so a closed item's cost line is saved again
    from the recounted rollup.

    The upgrade's backfill recounts the same totals and slices for an item it
    attributed wrongly (``alembic/measurement_backfill._rebuild_item_contributions``),
    so a new item counter goes into both.
    """
    item = _one(session, tables.items, work_item_id=work_item_id)
    if item is None:
        return
    runs, record = tables.runs, FactorySessionRecordRow
    history = tables.estimates
    first_in_run = (sa.select(history.c.value).where(history.c.session_id == runs.c.session_id)
                    .order_by(history.c.id).limit(1).scalar_subquery())
    contributors = session.execute(
        sa.select(
            runs.c.working_seconds, runs.c.work_item_close_seconds, runs.c.waiting_on_person_seconds,
            runs.c.usd_priced, runs.c.unpriced_requests,
            runs.c.interventions, runs.c.findings, first_in_run.label("first_estimate"), record.redo_of, record.started_at,
        )
        .join(record, col(record.session_id) == runs.c.session_id)
        .where(runs.c.work_item_id == work_item_id)
    ).all()
    interventions: dict[str, int] = {}
    findings: dict[str, int] = {}
    reports = 0
    for run in contributors:
        interventions = _plus(interventions, run.interventions)
        if run.findings is not None:
            reports += 1
            findings = _plus(findings, run.findings)
    values: dict[str, Any] = {
        "working_seconds": sum(run.working_seconds for run in contributors),
        "waiting_on_person_seconds": sum(run.waiting_on_person_seconds for run in contributors),
        "usd_priced": sum(run.usd_priced for run in contributors),
        "unpriced_requests": sum(run.unpriced_requests for run in contributors),
        "redos": sum(run.redo_of is not None for run in contributors),
        "interventions": interventions,
        "findings": findings if reports else None,
        "finding_reports": reports,
    }
    if contributors:
        values["started_at"] = min(run.started_at for run in contributors)
        values["awaiting_first_session"] = False
    took = item.took_hours
    if deleted_run and took is not None:
        # NULL includes reseeded runs, runs attached after Close, and older
        # snapshots whose per-run contributions were never recorded.
        frozen = [run.work_item_close_seconds for run in contributors if run.work_item_close_seconds is not None]
        took = sum(frozen) / 3600 if frozen else None
        values["took_hours"] = took
    first_estimates = [run.first_estimate for run in contributors if run.first_estimate is not None]
    first = Estimate.model_validate(item.first_estimate) if item.first_estimate else None
    if item.first_estimate not in first_estimates:
        first = min((Estimate.model_validate(raw) for raw in first_estimates),
                    key=lambda estimate: (estimate.at, estimate.session_id), default=None)
        values["first_estimate"] = first.model_dump(mode="json") if first else None
    values["estimate_ratio"] = _ratio(session, work_item_id, first, took)

    slices = tables.slices
    session.execute(sa.delete(slices).filter_by(**_scope("item", work_item_id)))
    run_slice = slices.alias("run_slice")
    dimensions = ["maker", "model", "effort"]
    # The generated usd_list follows from the copied counters and is never written.
    counters = _slice_counters()
    totals = (
        sa.select(
            sa.literal("item"), sa.literal(work_item_id), sa.literal(-1),
            *(run_slice.c[name] for name in dimensions),
            *(sa.func.sum(run_slice.c[name]) for name in counters),
        )
        .select_from(run_slice.join(runs, runs.c.session_id == run_slice.c.scope_id))
        .where(run_slice.c.scope == "run", run_slice.c.turn_index == -1, runs.c.work_item_id == work_item_id)
        .group_by(*(run_slice.c[name] for name in dimensions))
    )
    session.execute(sa.insert(slices).from_select(["scope", "scope_id", "turn_index", *dimensions, *counters], totals))
    update_work_item_rollup(session=session, work_item_id=work_item_id, values=values)


def _slice_counters() -> list[str]:
    return [column.name for column in tables.slices.c if not column.primary_key and column.computed is None]


def attach_run_to_work_item(*, session: Session, session_id: str, item: FactoryWorkItemRow) -> None:
    """Credit only this previously unassigned run, including the slices measured before it joined."""
    runs, slices = tables.runs, tables.slices
    counters = ("working_seconds", "waiting_on_person_seconds", "usd_priced", "unpriced_requests")
    run = session.execute(
        sa.update(runs).where(runs.c.session_id == session_id, runs.c.work_item_id.is_(None))
        .values(work_item_id=item.id).returning(*(runs.c[key] for key in counters), runs.c.interventions, runs.c.findings)
    ).mappings().one_or_none()
    if run is None:
        return
    record = session.get(FactorySessionRecordRow, session_id)
    ensure_work_item_rollup(session=session, work_item_id=item.id, work_kind=item.work_kind, started_at=record.started_at,
                            sources=[SourceLink.model_validate(raw) for raw in item.sources], awaiting_first_session=True)
    totals = _one(session, tables.items, work_item_id=item.id)
    counts = {key: run[key] for key in counters}
    counts["redos"] = int(record.redo_of is not None)
    values: dict[str, Any] = {
        "started_at": record.started_at if totals.awaiting_first_session else min(record.started_at, totals.started_at),
        "awaiting_first_session": False,
        "interventions": _plus(totals.interventions, run.interventions),
    }
    if run.findings is not None:
        counts["finding_reports"] = 1
        values["findings"] = _plus(totals.findings or {}, run.findings)
    if totals.first_estimate is None:
        values["first_estimate"] = session.scalar(sa.select(tables.estimates.c.value).filter_by(session_id=session_id)
                                                 .order_by(tables.estimates.c.id).limit(1))
        if values["first_estimate"] is not None:
            values["estimate_ratio"] = _ratio(
                session, item.id, Estimate.model_validate(values["first_estimate"]), totals.took_hours)

    slice_counts = _slice_counters()
    dimensions = ("maker", "model", "effort")
    source = sa.select(sa.literal("item"), sa.literal(item.id), slices.c.turn_index,
                       *(slices.c[name] for name in (*dimensions, *slice_counts))).filter_by(**_scope("run", session_id))
    copied = insert_for(session, slices).from_select(["scope", "scope_id", "turn_index", *dimensions, *slice_counts], source)
    session.execute(copied.on_conflict_do_update(
        index_elements=conflict_target(session, slices, *slices.primary_key.columns.keys()),
        set_={name: slices.c[name] + copied.excluded[name] for name in slice_counts},
    ))
    update_work_item_rollup(session=session, work_item_id=item.id, counts=counts, values=values)


def recover_unassigned_runs(*, db_uri: str) -> None:
    """Reattach runs whose hosted launch created the run before its approved membership was visible."""
    from cowork.factory.write_path import startup_sessions

    runs, record = tables.runs, FactorySessionRecordRow
    member = FactoryWorkItemMember
    item = FactoryWorkItemRow
    joined = sa.select(member.id).where(
        member.session_id == record.session_id, member.work_item_id == record.work_item_id,
    ).correlate(record).exists()
    with startup_sessions(db_uri=db_uri) as (_, session), session.begin():
        repaired = set(session.scalars(
            sa.update(runs).where(
                runs.c.work_item_id.is_(None), runs.c.session_id == record.session_id,
                record.work_item_id == item.id, record.user_id == item.owner_user_id, record.project_id == item.project_id,
                sa.or_(record.verified_launch_item, joined),
            ).values(work_item_id=record.work_item_id).returning(runs.c.work_item_id)
        ))
        for item_id in repaired:
            row = session.get(item, item_id)
            ensure_work_item_rollup(session=session, work_item_id=item_id, work_kind=row.work_kind, started_at=row.created_at,
                                    sources=[SourceLink.model_validate(raw) for raw in row.sources])
            # All runs are attached before rebuilding a closed item's saved cost line once.
            rebuild_work_item_rollup(session=session, work_item_id=item_id, deleted_run=False)


def _ensure_turn(session: Session, session_id: str, turn_index: int):
    key = {"session_id": session_id, "turn_index": turn_index}
    session.execute(insert_for(session, tables.turns).values(**key).on_conflict_do_nothing())
    return _one(session, tables.turns, **key)


def _context(session: Session, session_id: str):
    run = _one(session, tables.runs, session_id=session_id)
    if run is None:
        ensure_session_rollups(session=session, session_id=session_id)
        run = _one(session, tables.runs, session_id=session_id)
    return run


def measurement_work_item_id(*, session: Session, session_id: str) -> str | None:
    return session.scalar(sa.select(tables.runs.c.work_item_id).where(tables.runs.c.session_id == session_id))


def sub_session_hours(*, session: Session, work_item_id: str) -> float:
    """The part of the closed work item's Took that its sub-sessions ran, which no estimate covered."""
    runs, records = tables.runs, FactorySessionRecordRow.__table__
    seconds = session.scalar(
        sa.select(sa.func.sum(runs.c.work_item_close_seconds))
        .select_from(runs.join(records, records.c.session_id == runs.c.session_id))
        .where(runs.c.work_item_id == work_item_id, records.c.flow_agent == "sub_session"))
    return (seconds or 0.0) / 3600


def _ratio(session: Session, work_item_id: str, first: Estimate | None, took: float | None) -> float | None:
    if first is None:
        return None
    if took is not None:
        took = max(0.0, took - sub_session_hours(session=session, work_item_id=work_item_id))
    return estimate_ratio(basis=first.basis, high_hours=first.high_hours, took_hours=took)


def _measured_run_seconds(session: Session):
    """Working time through the latest clock observation, including open turns."""
    runs, turns, clocks = tables.runs, tables.turns, MeasurementClock.__table__
    open_turns = clocks.outerjoin(turns, sa.and_(
        clocks.c.session_id == turns.c.session_id, clocks.c.turn_index == turns.c.turn_index,
    ))
    # A late ask can reclassify already-credited work as waiting, so the
    # correction can be negative, just as it is when the turn ends.
    correction = (
        sa.select(sa.func.sum(clocks.c.working - sa.func.coalesce(turns.c.working_seconds, 0)))
        .select_from(open_turns).where(clocks.c.session_id == runs.c.session_id, clocks.c.ended_at.is_(None))
        .correlate(runs).scalar_subquery()
    )
    return greatest(session, 0, runs.c.working_seconds + sa.func.coalesce(correction, 0))


def _freeze_close_seconds(session: Session, work_item_id: str) -> float:
    runs = tables.runs
    seconds = _measured_run_seconds(session)
    frozen = session.scalars(sa.update(runs).where(runs.c.work_item_id == work_item_id)
                             .values(work_item_close_seconds=seconds).returning(runs.c.work_item_close_seconds))
    return sum(frozen, 0.0)


def set_work_item_outcome(
    *, session: Session, work_item_id: str, outcome: str | None, finished_at: datetime | None,
    closed_as_done: bool | None = None,
) -> None:
    """Snapshot Took on Close and clear it on Reopen. PR observations change only the outcome."""
    values: dict[str, Any] = {"outcome": outcome, "finished_at": finished_at}
    if closed_as_done is not None:
        row = _one(session, tables.items, work_item_id=work_item_id)
        took = None
        if closed_as_done:
            took = _freeze_close_seconds(session, work_item_id) / 3600
        else:
            session.execute(sa.update(tables.runs).filter_by(work_item_id=work_item_id)
                            .values(work_item_close_seconds=None))
        first = Estimate.model_validate(row.first_estimate) if row.first_estimate else None
        values.update(took_hours=took, estimate_ratio=_ratio(session, work_item_id, first, took))
    update_work_item_rollup(session=session, work_item_id=work_item_id, values=values)


def record_session_took(*, session: Session, session_id: str, ended: bool) -> None:
    """Freeze the first end after the run's last turn settles. A relaunch reopens the same run."""
    run = tables.runs
    session.execute(
        sa.update(run).where(run.c.session_id == session_id)
        .values(took_hours=sa.func.coalesce(run.c.took_hours, run.c.working_hours) if ended else None)
    )


def _accumulate_groups(session: Session, table, keys: list[dict], counters: dict):
    """Use the dimension's composite primary key for the same upsert on every request."""
    statement = insert_for(session, table)
    statement = statement.on_conflict_do_update(
        index_elements=conflict_target(session, table, *table.primary_key.columns.keys()),
        set_={name: table.c[name] + statement.excluded[name] for name in counters},
    )
    session.execute(statement, [{**key, **counters} for key in keys])


def _scope(scope: str, owner: str, turn_index: int = -1) -> dict:
    return {"scope": scope, "scope_id": owner, "turn_index": turn_index}


def _add_slices(session: Session, request: RequestRecord, item_id: str | None, cost: dict):
    scopes = [_scope("run", request.session_id)]
    if request.turn_index is not None:
        scopes.append(_scope("turn", request.session_id, request.turn_index))
    if item_id is not None:
        scopes.append(_scope("item", item_id))
    dims = dict(maker=request.maker, model=request.model, effort=request.effort or "")
    _accumulate_groups(
        session,
        tables.slices,
        [{**scope, **dims} for scope in scopes],
        {
            **request.tokens.model_dump(),
            **cost,
            "requests": 1,
            "errors": int(request.status == "error"),
            "working_seconds": request.working_seconds,
        },
    )
    if request.maker != "subagent":
        return
    group = dict(
        session_id=request.session_id,
        agent_type=request.agent_type or "unknown",
        model=request.model,
        effort=request.effort or "",
    )
    first = 0
    if request.agent_id is not None:
        first = inserted_rows(
            session,
            insert_for(session, tables.subagent_ids)
            .values(
                **group,
                agent_id=request.agent_id,
            )
            .on_conflict_do_nothing(),
        )
    _accumulate_groups(
        session,
        tables.subagents,
        [group],
        {
            **request.tokens.model_dump(),
            **cost,
            "requests": 1,
            "runs": first,
        },
    )


def _record_model_use(session: Session, record: FactorySessionRecordRow, request: RequestRecord) -> None:
    """Refresh the public model list only when a new pair or an earlier first use changes it."""
    pairs = tables.model_first_use
    observe = insert_for(session, pairs).values(
        session_id=request.session_id, model=request.model, effort=request.effort or "", began_at=request.began_at,
    )
    connection = session.connection()
    changed = inserted_rows(connection, observe.on_conflict_do_update(
        index_elements=conflict_target(session, pairs, *pairs.primary_key.columns.keys()),
        set_={"began_at": observe.excluded.began_at},
        where=observe.excluded.began_at < pairs.c.began_at,
    ))
    models = _model_list(session, request.session_id)
    # A repeat skips the ordered subquery while the statement count stays fixed.
    records = FactorySessionRecordRow.__table__
    connection.execute(sa.update(records).where(
        records.c.session_id == request.session_id, sa.literal(changed) != 0,
    ).values(models=models))
    if changed:
        session.expire(record, ["models"])


def _model_list(session: Session, session_id: str):
    """The session's model and effort pairs as a JSON array, in first-use order.

    SQLite breaks a tie on ``began_at`` by insertion order (``rowid``).
    PostgreSQL has no ``rowid``, so it breaks the tie by model and effort, and
    it orders inside ``jsonb_agg``, since a subquery's order does not reach an
    aggregate there.
    """
    pairs = tables.model_first_use
    if on_postgresql(session):
        pair = sa.func.jsonb_build_object("model", pairs.c.model, "effort", sa.func.nullif(pairs.c.effort, ""))
        aggregated = sa.func.jsonb_agg(aggregate_order_by(pair, pairs.c.began_at, pairs.c.model, pairs.c.effort))
        return (sa.select(sa.func.coalesce(aggregated, sa.text("'[]'::jsonb")))
                .where(pairs.c.session_id == session_id).scalar_subquery())
    ordered = (
        sa.select(pairs.c.model, pairs.c.effort)
        .where(pairs.c.session_id == session_id)
        .order_by(pairs.c.began_at, sa.literal_column("rowid"))
        .subquery()
    )
    return sa.select(sa.func.json_group_array(sa.func.json_object(
        "model", ordered.c.model, "effort", sa.func.nullif(ordered.c.effort, ""),
    ))).scalar_subquery()


def add_request(*, session: Session, request: RequestRecord) -> None:
    """Apply one newly settled request to the session and each affected dimension."""
    run = _context(session, request.session_id)
    cost = {"usd_priced": request.usd_list or 0, "unpriced_requests": int(request.usd_list is None)}
    _add_slices(session, request, run.work_item_id, cost)
    seconds = 0
    if request.turn_index is not None:
        turn = _ensure_turn(session, request.session_id, request.turn_index)
        # After close, the clock already credited all its work, including the unsettled tail.
        seconds = 0 if turn.closed else request.working_seconds
        _increment(session, tables.turns, {"session_id": request.session_id, "turn_index": request.turn_index},
                   counts={"working_seconds": seconds})
    _increment(
        session,
        tables.runs,
        {"session_id": request.session_id},
        counts={
            **cost,
            "working_seconds": seconds,
            "background_seconds": request.working_seconds if request.maker != "session" else 0,
        },
    )
    record = session.get(FactorySessionRecordRow, request.session_id, options=[defer(FactorySessionRecordRow.models)])
    _sync_findings(session, run, record)
    _record_model_use(session, record, request)
    record.working_seconds += seconds
    record.usd_unpriced_requests += cost["unpriced_requests"]
    record.usd_list = None if record.usd_unpriced_requests else run.usd_priced + cost["usd_priced"]
    record.record_version += 1
    if run.work_item_id is not None:
        # After the model list, which a "harness default" line reads.
        update_work_item_rollup(
            session=session, work_item_id=run.work_item_id, counts={**cost, "working_seconds": seconds},
        )
    conversation = FactoryConversationRecordRow.__table__
    session.execute(
        sa.update(conversation)
        .filter_by(
            session_id=request.session_id,
            index=request.conversation_index,
        )
        .values(
            input_tokens=conversation.c.input_tokens + request.tokens.input_total,
            usd_list=conversation.c.usd_list + request.usd_list,
            usd_priced=conversation.c.usd_priced + cost["usd_priced"],
            unpriced_requests=conversation.c.unpriced_requests + cost["unpriced_requests"],
            unattributed_requests=conversation.c.unattributed_requests + int(request.turn_index is None),
            record_version=conversation.c.record_version + 1,
        )
    )


def add_turn(*, session: Session, turn: TurnRecord, vendor_turn_usd: int | None = None) -> None:
    """Replace the open turn's provisional credit with the final clock exactly once."""
    run = _context(session, turn.session_id)
    totals = _ensure_turn(session, turn.session_id, turn.turn_index)
    if totals.closed:
        return
    delta = turn.working_seconds - totals.working_seconds
    counts = {"working_seconds": delta, "waiting_on_person_seconds": turn.waiting_on_person_seconds}
    _increment(
        session,
        tables.runs,
        {"session_id": turn.session_id},
        counts={
            **counts,
            "idle_gap_seconds": turn.idle_gap_seconds,
            "turns": 1,
        },
        values={"compactions": _plus(run.compactions, turn.compactions.model_dump())},
    )
    _increment(
        session,
        tables.turns,
        {"session_id": turn.session_id, "turn_index": turn.turn_index},
        values={
            "working_seconds": turn.working_seconds,
            "closed": True,
            "vendor_turn_usd": totals.vendor_turn_usd if vendor_turn_usd is None else vendor_turn_usd,
        },
    )
    if run.work_item_id is not None:
        update_work_item_rollup(session=session, work_item_id=run.work_item_id, counts=counts)
    record = session.get(FactorySessionRecordRow, turn.session_id)
    _sync_findings(session, run, record)
    record.working_seconds += delta
    record.record_version += 1


def record_vendor_turn_cost(*, session: Session, session_id: str, turn_index: int, micro_usd: int) -> bool:
    """Record the cross-check for an observed Codex turn, before or after it closes."""
    if not 0 <= micro_usd <= (1 << 63) - 1:
        raise ValueError("vendor turn cost exceeds the storage range")
    key = (session_id, turn_index)
    if session.get(MeasurementClock, key) is None and session.get(FactoryTurnRecordDataRow, key) is None:
        return False
    turn = _ensure_turn(session, session_id, turn_index)
    if turn.vendor_turn_usd is None:
        _increment(session, tables.turns, {"session_id": session_id, "turn_index": turn_index},
                   values={"vendor_turn_usd": micro_usd})
    return True


def credit_closed_work(session: Session, clock: MeasurementClock, seconds: float) -> None:
    """Reclassify idle time after a buffered Claude export identifies activity inside a closed turn."""
    session_key = {"session_id": clock.session_id}
    _increment(session, tables.turns, {**session_key, "turn_index": clock.turn_index}, counts={"working_seconds": seconds})
    _increment(session, tables.runs, session_key, counts={"working_seconds": seconds, "idle_gap_seconds": -seconds})
    work_item_id = measurement_work_item_id(session=session, session_id=clock.session_id)
    if work_item_id is not None:
        update_work_item_rollup(session=session, work_item_id=work_item_id, counts={"working_seconds": seconds})
    record = session.get(FactorySessionRecordRow, clock.session_id, options=[defer(FactorySessionRecordRow.models)])
    record.working_seconds += seconds
    record.record_version += 1


def sync_session_findings(*, session: Session, record: FactorySessionRecordRow) -> None:
    """Publish the accepted Review report to its rollups in the handoff's transaction."""
    _sync_findings(session, _context(session, record.session_id), record)


def _sync_findings(session, run, record: FactorySessionRecordRow) -> None:
    """Replace this session's contribution when a review or verify step reports findings."""
    if run.findings == record.findings:
        return
    _increment(session, tables.runs, {"session_id": record.session_id}, values={"findings": record.findings})
    if run.work_item_id is None:
        return
    key = {"work_item_id": run.work_item_id}
    item = _one(session, tables.items, **key)
    removed = {name: -n for name, n in (run.findings or {}).items()}
    findings = _plus(_plus(item.findings or {}, removed), record.findings or {})
    reports = item.finding_reports + int(record.findings is not None) - int(run.findings is not None)
    update_work_item_rollup(
        session=session, work_item_id=run.work_item_id,
        values={"findings": findings if reports else None, "finding_reports": reports},
    )


def add_background(*, session: Session, session_id: str, seconds: float) -> None:
    _context(session, session_id)
    _increment(session, tables.runs, {"session_id": session_id}, counts={"background_seconds": seconds})


def tool_counter_name(name: str) -> str:
    """Collapse a harness or registered connector tool name before keeping a counter."""
    return "mcp" if name.startswith(("mcp__", "mcp.")) or parse_namespaced_tool_name(name=name) else name


def adjust_tool(*, session: Session, session_id: str, turn_index: int, name: str,
                count: int, failures: int | None) -> None:
    run = _context(session, session_id)
    turn = _ensure_turn(session, session_id, turn_index)
    for table, row, key in (
        (tables.turns, turn, {"session_id": session_id, "turn_index": turn_index}),
        (tables.runs, run, {"session_id": session_id}),
    ):
        calls = dict(row.tool_calls)
        calls[name] = calls.get(name, 0) + count
        if not calls[name]:
            del calls[name]
        total_failures = row.tool_failures if failures is None else (row.tool_failures or 0) + failures
        _increment(session, table, key, values={"tool_calls": calls, "tool_failures": total_failures})


def add_tool(*, session: Session, session_id: str, turn_index: int, name: str, failed: bool | None) -> None:
    adjust_tool(session=session, session_id=session_id, turn_index=turn_index, name=tool_counter_name(name),
                count=1, failures=int(failed) if failed is not None else None)


def add_intervention(*, session: Session, session_id: str, kind: InterventionKind) -> None:
    run = _context(session, session_id)
    _increment(
        session,
        tables.runs,
        {"session_id": session_id},
        values={"interventions": _plus(run.interventions, {kind: 1})},
    )
    if run.work_item_id is not None:
        key = {"work_item_id": run.work_item_id}
        item = _one(session, tables.items, **key)
        update_work_item_rollup(
            session=session, work_item_id=run.work_item_id, values={"interventions": _plus(item.interventions, {kind: 1})},
        )


def _fields(model, row) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key in model.model_fields}


def _dimension(model, row):
    values = _fields(model, row)
    values["tokens"] = Tokens(**_fields(Tokens, row))
    values["effort"] = row.effort or None
    return model(**values)


def _slices(session: Session, scope: dict) -> list[Slice]:
    query = (
        sa.select(tables.slices)
        .filter_by(**scope)
        .order_by(tables.slices.c.maker, tables.slices.c.model, tables.slices.c.effort)
    )
    return [_dimension(Slice, row) for row in session.execute(query).mappings()]


def _unattributed_during(*, session: Session, turn: FactoryTurnRecordRow) -> bool:
    """An unattributed attempt could account for some of the vendor's estimate only if its times overlap."""
    request = FactoryRequestRecordRow
    candidates = sa.select(request.began_at, request.latency_ms).where(
        request.session_id == turn.session_id, request.conversation_index == turn.conversation_index,
        col(request.turn_index).is_(None), request.began_at <= turn.ended_at,
        sa.or_(request.began_at >= turn.began_at, request.latency_ms > 0),
    )
    for began, latency_ms in session.execute(candidates):
        if (turn.began_at - began).total_seconds() * 1000 <= (latency_ms or 0):
            return True
    return False


def get_turn_rollup(*, session: Session, session_id: str, turn_index: int) -> TurnRollup | None:
    key = {"session_id": session_id, "turn_index": turn_index}
    row = _one(session, tables.turns, **key)
    clock = session.get(MeasurementClock, (session_id, turn_index))
    if row is None and clock is None:
        return None
    slices = _slices(session, _scope("turn", session_id, turn_index))
    working = clock.working if clock is not None else row.working_seconds
    totals = TurnRollup(
        **_fields(TurnRollup, row or key), slices=slices,
        unattributed_working_seconds=max(0.0, working - sum(part.working_seconds for part in slices)),
    )
    if totals.vendor_turn_usd is None or not slices or any(part.unpriced_requests for part in slices):
        return totals
    # The view includes gaps reported after the turn closed.
    turn = session.get(FactoryTurnRecordRow, (session_id, turn_index))
    if turn is None or not turn.complete:
        return totals
    conversation = session.get(FactoryConversationRecordRow, (session_id, turn.conversation_index))
    if conversation is None or (conversation.unattributed_requests and _unattributed_during(session=session, turn=turn)):
        return totals
    pending = session.scalar(sa.select(sa.exists().where(
        PendingMeasurement.session_id == session_id, PendingMeasurement.turn_index == turn_index,
    )))
    # An OTLP completion or a hook held by the Codex receiver can still be charged when it reaches its deadline.
    observing = session.scalar(sa.select(sa.exists().where(
        FactoryCodexObservation.session_id == session_id, col(FactoryCodexObservation.due_at).is_not(None),
        col(FactoryCodexObservation.at).between(turn.began_at, turn.ended_at),
    )))
    if pending or observing:
        return totals
    gap = totals.vendor_turn_usd - sum(part.usd_priced for part in slices)
    # Round-half-up per request versus round-half-up on their sum, in integer micro-USD.
    # A failed attempt with zero usage is exactly free and contributes no rounding uncertainty.
    request = FactoryRequestRecordRow
    token_lanes = ("input_uncached", "cache_read", "cache_write_5m", "cache_write_1h", "cache_write_unsplit", "output")
    contributing = session.scalar(sa.select(sa.func.count()).select_from(request).where(
        request.session_id == session_id, request.turn_index == turn_index,
        sa.or_(*(col(request.tokens)[lane].as_integer() > 0 for lane in token_lanes)),
    )) or 0
    tolerance = contributing // 2
    return totals.model_copy(update={
        "vendor_gap_usd": gap, "vendor_tolerance_usd": tolerance, "vendor_comparison_passed": abs(gap) <= tolerance,
    })


def get_run_rollup(*, session: Session, session_id: str) -> RunRollup | None:
    row = _one(session, tables.runs, session_id=session_id)
    if row is None:
        return None
    groups = (
        sa.select(tables.subagents)
        .filter_by(session_id=session_id)
        .order_by(tables.subagents.c.agent_type, tables.subagents.c.model, tables.subagents.c.effort)
    )
    return RunRollup(
        **_fields(RunRollup, row),
        estimates=list(session.scalars(sa.select(tables.estimates.c.value).filter_by(session_id=session_id)
                                      .order_by(tables.estimates.c.id))),
        slices=_slices(session, _scope("run", session_id)),
        subagents=[_dimension(SubagentUse, group) for group in session.execute(groups).mappings()],
    )


def get_work_item_rollup(*, session: Session, work_item_id: str) -> WorkItemRollup | None:
    row = _one(session, tables.items, work_item_id=work_item_id)
    if row is None:
        return None
    runs = tables.runs
    sessions = sa.select(runs.c.session_id).filter_by(work_item_id=work_item_id).order_by(runs.c.session_id)
    values = _fields(WorkItemRollup, row)
    if row.took_hours is None:
        session_ids = list(session.scalars(sessions))
    else:
        # Close and the live cost line use the same clock. Leave provisional
        # request counters intact so settlement can replace them exactly once.
        measured = session.execute(sessions.add_columns(_measured_run_seconds(session))).all()
        values["working_hours"] = sum(seconds for _, seconds in measured) / 3600
        session_ids = [session_id for session_id, _ in measured]
    return WorkItemRollup(
        **values,
        slices=_slices(session, _scope("item", work_item_id)),
        session_ids=session_ids,
    )
