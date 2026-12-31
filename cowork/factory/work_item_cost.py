"""Each work item's cost line: built from its records, saved on its rollup once its outcome is set.

``build_cost_line`` is the one place that turns records into a line. The save
and the read both call it, so a saved line and a rebuilt one never differ.
Every write to a work item's rollup goes through
``cowork.factory.measurement_rollups.update_work_item_rollup``, which saves the
line again, and ``cowork.factory.mindshub_usage.store_mindshub_total`` saves it
after a run's MindsHub figures change. An open work item's line is built when
it is read.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime

import sqlalchemy as sa
from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.cost_line_contracts import (
    HARNESS_DEFAULT,
    SAVED_OUTCOMES,
    CoordinatorSpend,
    CostLines,
    FirstEstimate,
    MindshubFigures,
    ModelBasis,
    PullRequestRef,
    ServedSpend,
    TicketRef,
    WorkItemCost,
    cost_line_key,
)
from cowork.factory.dialect import in_byte_order, on_postgresql
from cowork.factory.events import LaunchPick, ModelEffort
from cowork.factory.measurement_contracts import Tokens
from cowork.factory.measurement_rollups import get_work_item_rollup, sub_session_hours
from cowork.factory.models import (
    FactoryPullRequestRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordDataRow,
    FactoryWorkItemRow,
)
from cowork.factory.prices import CONCEALED_TIERS
from cowork.factory.work_item_contracts import SourceLink

#: Turn sources whose requests arrive by telemetry, so a turn with none is missing them.
TELEMETRY_TURN_SOURCES = ("hook", "agent_view")


def _session_records(session: Session, work_item_id: str) -> list[FactorySessionRecordRow]:
    ids = sa.select(tables.runs.c.session_id).where(tables.runs.c.work_item_id == work_item_id)
    return list(session.exec(
        select(FactorySessionRecordRow)
        .where(col(FactorySessionRecordRow.session_id).in_(ids))
        .order_by(FactorySessionRecordRow.started_at, FactorySessionRecordRow.session_id)
    ))


def _line_key(*, session: Session, records: list[FactorySessionRecordRow], work_item_id: str) -> str:
    """The key of the work item's first session. A work item with no session
    record keeps the key its saved line already has. With no saved line, it
    takes the item's ``line_key``, which the UUID revision set from the ID of
    a work item made before it, so that item's line keeps one key after its
    saved line clears. Only a later work item is keyed by its own ID."""
    if records:
        return cost_line_key(records[0].session_id)
    saved = session.scalar(
        sa.select(tables.items.c.cost_line["key"].as_string())
        .where(tables.items.c.work_item_id == work_item_id)
    )
    if saved is not None:
        return saved
    work = session.get(FactoryWorkItemRow, work_item_id)
    if work is not None and work.line_key is not None:
        return work.line_key
    return cost_line_key(work_item_id)


def _request_rows(session: Session, session_ids: list[str]) -> list[sa.Row]:
    requests = FactoryRequestRecordRow
    return list(session.exec(
        select(requests.session_id, requests.model, requests.served_model, requests.usd_list, requests.tokens)
        .where(col(requests.session_id).in_(session_ids))
    ))


def _served(rows: list[sa.Row]) -> tuple[list[ServedSpend], int]:
    """Spend by the model that answered, and the spend on concealed tiers and Jev."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    concealed = 0
    for row in rows:
        counts = Tokens(**row.tokens)
        group = totals[row.served_model or row.model]
        group[0] += row.usd_list or 0
        group[1] += int(row.usd_list is None)
        group[2] += counts.input_total + counts.output + counts.image_output
        if row.model in CONCEALED_TIERS:
            concealed += row.usd_list or 0
    served = [
        ServedSpend(model=model, usd_priced=usd, unpriced_requests=unpriced, tokens=tokens)
        for model, (usd, unpriced, tokens) in sorted(totals.items())
    ]
    return served, concealed


def _other_models(rows: list[sa.Row], *, redo_sessions: set[str], own: set[str | None]) -> dict[str, int]:
    """Priced spend by the model a MindsHub failover answered with, or a redo session's model, besides the line's own."""
    totals: dict[str, int] = defaultdict(int)
    for row in rows:
        other = row.served_model or (row.model if row.session_id in redo_sessions else None)
        if other is not None and other not in own:
            totals[other] += row.usd_list or 0
    return {model: usd for model, usd in sorted(totals.items()) if usd}


def telemetry_missing_turns(*, session: Session, session_ids: list[str]) -> int:
    """Claude Code and Codex tab turns that no request record reached."""
    turns = FactoryTurnRecordDataRow
    requests = FactoryRequestRecordRow
    reached = (
        sa.select(requests.session_id)
        .where(requests.session_id == turns.session_id, requests.turn_index == turns.turn_index)
        .exists()
    )
    return session.scalar(
        sa.select(sa.func.count()).select_from(turns).where(
            col(turns.session_id).in_(session_ids), col(turns.source).in_(TELEMETRY_TURN_SOURCES), ~reached,
        )
    ) or 0


def _launched_model(record: FactorySessionRecordRow) -> str | None:
    """The model the agent launched on; None when it kept the harness's default.

    The save runs inside other writes, so a launch this version can't parse
    reads as the harness's default rather than failing that write.
    """
    try:
        return LaunchPick.model_validate(record.launch).launched.model
    except ValidationError:
        return None


def _attributed_model(
    *, kind: str | None, records: list[FactorySessionRecordRow], served: list[ServedSpend],
) -> tuple[str | None, ModelBasis, list[str]]:
    agent: ModelBasis = "debug" if kind == "debug" else "build"
    first = next((record for record in records if record.flow_agent == agent), None)
    if first is not None:
        launched = _launched_model(first)
        if launched is not None:
            return launched, agent, []
        served_models = [ModelEffort.model_validate(use).model for use in first.models]
        return HARNESS_DEFAULT, agent, list(dict.fromkeys(served_models))
    if any(part.usd_priced for part in served):
        return max(served, key=lambda part: (part.usd_priced, part.model)).model, "most_spend", []
    if any(part.tokens for part in served):
        return max(served, key=lambda part: (part.tokens, part.model)).model, "most_tokens", []
    return None, "none", []


def _mindshub(runs: list[sa.Row]) -> MindshubFigures:
    read = [run for run in runs if run.mindshub_unpriced_requests is not None]
    totals = [run.usd_mindshub_total for run in read if run.usd_mindshub_total is not None]
    return MindshubFigures(
        usd_total=sum(totals) if totals else None,
        sessions=len(read),
        truncated_sessions=sum(1 for run in read if run.mindshub_truncated),
        unpriced_requests=sum(run.mindshub_unpriced_requests for run in read),
        usd_priced_same_sessions=sum(run.usd_priced for run in read if run.usd_mindshub_total is not None),
    )


def _prs(session: Session, work_item_id: str) -> list[PullRequestRef]:
    """The work item's PRs. The save runs inside other writes, so a PR whose
    repo isn't a GitHub ``owner/name`` is left out rather than failing that
    write. A Project's GitHub reads name no other repo.

    SQLite orders ``repo`` by its NOCASE collation, which folds ASCII case and
    compares bytes. PostgreSQL orders ``lower(repo)`` in the "C" collation,
    which gives the same order for a GitHub name."""
    repo = col(FactoryPullRequestRow.repo)
    rows = session.exec(
        select(FactoryPullRequestRow)
        .where(FactoryPullRequestRow.work_item_id == work_item_id, col(FactoryPullRequestRow.superseded_by).is_(None))
        .order_by(repo if not on_postgresql(session) else in_byte_order(sa.func.lower(repo)), FactoryPullRequestRow.number)
    )
    prs = []
    for row in rows:
        try:
            prs.append(PullRequestRef(repo=row.repo, number=row.number, merged_at=row.merged_at))
        except ValidationError:
            continue
    return prs


def _tickets(sources: list[SourceLink]) -> list[TicketRef]:
    """The work item's ticket refs. As with its PRs, a ref that isn't a Linear
    identifier or a GitHub ``owner/name#number`` is left out rather than
    failing the write. The Start box and a to-do write no other ref."""
    tickets = []
    for source in sources:
        try:
            tickets.append(TicketRef(provider=source.provider, ref=source.ref))
        except ValidationError:
            continue
    return tickets


def build_cost_line(*, session: Session, work_item_id: str) -> WorkItemCost | None:
    """The work item's line from its records now, or None when it has no rollup."""
    rollup = get_work_item_rollup(session=session, work_item_id=work_item_id)
    if rollup is None:
        return None
    work = session.get(FactoryWorkItemRow, work_item_id)
    kind = work.work_kind if work is not None else rollup.work_kind
    runs = list(session.execute(sa.select(tables.runs).where(tables.runs.c.work_item_id == work_item_id)))
    records = _session_records(session, work_item_id)
    session_ids = [run.session_id for run in runs]
    requests = _request_rows(session, session_ids)
    served, concealed = _served(requests)
    model, basis, default_served = _attributed_model(kind=kind, records=records, served=served)
    own = set(default_served) if model == HARNESS_DEFAULT else {model}
    redo_sessions = {record.session_id for record in records if record.redo_of is not None}
    estimate = rollup.first_estimate
    combined_into = work.combined_into if work is not None else None
    return WorkItemCost(
        key=_line_key(session=session, records=records, work_item_id=work_item_id),
        work_item_id=work_item_id,
        kind=kind,
        model=model,
        model_basis=basis,
        default_served=default_served,
        outcome=rollup.outcome,
        combined_into=_line_key(
            session=session, records=_session_records(session, combined_into), work_item_id=combined_into,
        ) if combined_into else None,
        started_at=rollup.started_at,
        finished_at=rollup.finished_at,
        tickets=_tickets(rollup.source_refs),
        prs=_prs(session, work_item_id),
        sessions=len(runs),
        usd_priced=rollup.usd_priced,
        unpriced_requests=rollup.unpriced_requests,
        telemetry_missing_turns=telemetry_missing_turns(session=session, session_ids=session_ids),
        served=served,
        other_models=_other_models(requests, redo_sessions=redo_sessions, own=own),
        usd_concealed=concealed,
        mindshub=_mindshub(runs),
        working_hours=rollup.working_hours,
        interventions=rollup.interventions,
        reverted=rollup.reverted,
        first_estimate=FirstEstimate(
            low_hours=estimate.low_hours, high_hours=estimate.high_hours, basis=estimate.basis,
        ) if estimate else None,
        took_hours=rollup.took_hours,
        sub_session_hours=sub_session_hours(session=session, work_item_id=work_item_id),
    )


def save_cost_line(*, session: Session, work_item_id: str | None) -> None:
    """Save the line of a work item whose outcome is set, in the caller's write.

    A work item with no outcome, or an open one, keeps no saved line. Late
    input reaches a closed work item rarely, so the rebuild runs only then;
    for an open one this is one indexed read.
    """
    if work_item_id is None:
        return
    current = session.execute(
        sa.select(tables.items.c.outcome, tables.items.c.cost_line).where(tables.items.c.work_item_id == work_item_id)
    ).first()
    if current is None:
        return
    if current.outcome not in SAVED_OUTCOMES:
        if current.cost_line is not None:
            session.execute(
                sa.update(tables.items).where(tables.items.c.work_item_id == work_item_id).values(cost_line=None)
            )
        return
    line = build_cost_line(session=session, work_item_id=work_item_id)
    session.execute(
        sa.update(tables.items)
        .where(tables.items.c.work_item_id == work_item_id)
        .values(cost_line=line.model_dump(mode="json"))
    )


def _in_window(column, since: datetime | None, until: datetime | None) -> list:
    bounds = []
    if since is not None:
        bounds.append(column >= since)
    if until is not None:
        bounds.append(column < until)
    return bounds


def coordinator_spend(
    *, session: Session, since: datetime | None, until: datetime | None, owner_user_id: str | None = None,
) -> list[CoordinatorSpend]:
    """Each coordinator session's spend whose start falls in the window; only
    ``owner_user_id``'s coordinators when one is given."""
    records = FactorySessionRecordRow
    owner = [] if owner_user_id is None else [records.user_id == owner_user_id]
    rows = session.execute(
        sa.select(records.session_id, records.started_at, tables.runs.c.usd_priced, tables.runs.c.unpriced_requests)
        .join(tables.runs, tables.runs.c.session_id == records.session_id)
        .where(records.flow_agent == "coordinator", *owner, *_in_window(col(records.started_at), since, until))
        .order_by(records.started_at, records.session_id)
    )
    return [
        CoordinatorSpend(key=cost_line_key(row.session_id), started_at=row.started_at,
                         usd_priced=row.usd_priced, unpriced_requests=row.unpriced_requests)
        for row in rows
    ]


def read_cost_lines(
    *, session: Session, since: datetime | None = None, until: datetime | None = None,
    owner_user_id: str | None = None,
) -> CostLines:
    """Every work item's line whose ``started_at`` falls in the window: saved, else built now.

    With ``owner_user_id``, only that account's lines and coordinators, as its
    usage summary holds them: a work item counts when its work item row names
    that owner. A rollup whose work item row is gone names no owner, so only
    the whole store's read lists it."""
    exported_at = datetime.now(UTC)
    owner = [] if owner_user_id is None else [tables.items.c.work_item_id.in_(
        sa.select(FactoryWorkItemRow.id).where(FactoryWorkItemRow.owner_user_id == owner_user_id)
    )]
    rows = session.execute(
        sa.select(tables.items.c.work_item_id, tables.items.c.cost_line)
        .where(*owner, *_in_window(tables.items.c.started_at, since, until))
        .order_by(tables.items.c.started_at, tables.items.c.work_item_id)
    )
    lines = [
        WorkItemCost.model_validate(row.cost_line) if row.cost_line is not None
        else build_cost_line(session=session, work_item_id=row.work_item_id)
        for row in rows
    ]
    return CostLines(
        exported_at=exported_at, since=since, until=until, lines=lines,
        coordinators=coordinator_spend(session=session, since=since, until=until, owner_user_id=owner_user_id),
    )
