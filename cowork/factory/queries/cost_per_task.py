"""Cost per finished work item, by kind of work and model, over saved cost lines.

Every function here reads ``WorkItemCost`` lines only, so the same rows come
from one store's records or from lines pooled from several files.
No view groups by person.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta

from cowork.factory.cost_line_contracts import CoordinatorSpend, CostLines, MindshubFigures, ServedSpend, WorkItemCost
from cowork.factory.queries.contracts import (
    CostPerTaskRow,
    EstimateRow,
    ServedModelRow,
    UnassignedSpend,
    WorkItemIds,
)

#: A follow-up starts within this long after a merge on an earlier work item's PR.
FOLLOW_UP_WINDOW = timedelta(days=7)


def _in_window(at: datetime, since: datetime | None, until: datetime | None) -> bool:
    return (since is None or at >= since) and (until is None or at < until)


def pool(files: Iterable[CostLines], *, since: datetime | None = None, until: datetime | None = None) -> CostLines:
    """One set of lines from several files, each work item and coordinator counted once.

    A later file from the same store holds the same work items again, with
    what changed since, so each key keeps its line from the newest file.
    """
    ordered = sorted(files, key=lambda file: file.exported_at)
    if not ordered:
        raise ValueError("pooling needs at least one file of cost lines")
    lines: dict[str, WorkItemCost] = {}
    coordinators: dict[str, CoordinatorSpend] = {}
    for file in ordered:
        lines.update((line.key, line) for line in file.lines)
        coordinators.update((spend.key, spend) for spend in file.coordinators)
    return CostLines(
        exported_at=ordered[-1].exported_at, since=since, until=until,
        lines=[line for line in lines.values() if _in_window(line.started_at, since, until)],
        coordinators=[spend for spend in coordinators.values() if _in_window(spend.started_at, since, until)],
    )


def _merge_served(parts: Iterable[ServedSpend]) -> list[ServedSpend]:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for part in parts:
        total = totals[part.model]
        total[0] += part.usd_priced
        total[1] += part.unpriced_requests
        total[2] += part.tokens
    return [
        ServedSpend(model=model, usd_priced=usd, unpriced_requests=unpriced, tokens=tokens)
        for model, (usd, unpriced, tokens) in sorted(totals.items())
    ]


def _sum_mindshub(figures: Sequence[MindshubFigures]) -> MindshubFigures:
    totals = [figure.usd_total for figure in figures if figure.usd_total is not None]
    return MindshubFigures(
        usd_total=sum(totals) if totals else None,
        sessions=sum(figure.sessions for figure in figures),
        truncated_sessions=sum(figure.truncated_sessions for figure in figures),
        unpriced_requests=sum(figure.unpriced_requests for figure in figures),
        usd_priced_same_sessions=sum(figure.usd_priced_same_sessions for figure in figures),
    )


def _absorb(target: WorkItemCost, joined: Sequence[WorkItemCost]) -> WorkItemCost:
    """``target`` with the spend and work of the work items that joined it."""
    if not joined:
        return target
    every = [target, *joined]
    interventions: Counter[str] = Counter()
    other_models: Counter[str] = Counter()
    for line in every:
        interventions.update(line.interventions)
        other_models.update(line.other_models)
    return target.model_copy(update={
        "sessions": sum(line.sessions for line in every),
        "usd_priced": sum(line.usd_priced for line in every),
        "unpriced_requests": sum(line.unpriced_requests for line in every),
        "telemetry_missing_turns": sum(line.telemetry_missing_turns for line in every),
        "served": _merge_served(part for line in every for part in line.served),
        "other_models": dict(sorted(other_models.items())),
        "usd_concealed": sum(line.usd_concealed for line in every),
        "mindshub": _sum_mindshub([line.mindshub for line in every]),
        "working_hours": sum(line.working_hours for line in every),
        "interventions": dict(interventions),
    })


def counted_lines(lines: Sequence[WorkItemCost]) -> list[WorkItemCost]:
    """The work items that count: each ``combined`` one folded into the one it joined.

    A combined work item whose target is outside the lines counts nowhere,
    since its work belongs to that target.
    """
    by_key = {line.key: line for line in lines}

    def target_of(line: WorkItemCost) -> str | None:
        seen = {line.key}
        while line.outcome == "combined":
            if line.combined_into is None or line.combined_into in seen or line.combined_into not in by_key:
                return None
            seen.add(line.combined_into)
            line = by_key[line.combined_into]
        return line.key

    joined: dict[str, list[WorkItemCost]] = defaultdict(list)
    for line in lines:
        if line.outcome == "combined" and (target := target_of(line)) is not None:
            joined[target].append(line)
    return [_absorb(line, joined[line.key]) for line in lines if line.outcome != "combined"]


def follow_ups(lines: Sequence[WorkItemCost]) -> Counter[str]:
    """How many follow-ups each work item has, by its key.

    A follow-up shares a ticket with an earlier work item and starts within
    seven days after a merge on one of that work item's PRs.
    """
    by_ticket: dict[tuple[str, str], list[WorkItemCost]] = defaultdict(list)
    for line in lines:
        for ticket in line.tickets:
            by_ticket[(ticket.provider, ticket.ref.casefold())].append(line)
    counts: Counter[str] = Counter()
    for line in lines:
        earlier = {
            other.key: other
            for ticket in line.tickets
            for other in by_ticket[(ticket.provider, ticket.ref.casefold())]
            if other.key != line.key and other.started_at < line.started_at
        }
        for other in earlier.values():
            if any(
                pr.merged_at is not None and pr.merged_at <= line.started_at <= pr.merged_at + FOLLOW_UP_WINDOW
                for pr in other.prs
            ):
                counts[other.key] += 1
    return counts


def _row(items: list[WorkItemCost], follow_up_counts: Counter[str]) -> CostPerTaskRow:
    first = items[0]
    priced = [line for line in items if line.fully_priced]
    finished_priced = sum(1 for line in priced if line.outcome == "merged")
    mindshub = _sum_mindshub([line.mindshub for line in items])
    with_total = [line.mindshub for line in items if line.mindshub.usd_total is not None]
    interventions: Counter[str] = Counter()
    other_models: Counter[str] = Counter()
    for line in items:
        interventions.update(line.interventions)
        other_models.update(line.other_models)
    outcomes = Counter(line.outcome for line in items)
    return CostPerTaskRow(
        kind=first.kind,
        model=first.model,
        default_served=list(dict.fromkeys(model for line in items for model in line.default_served)),
        work_items=len(items),
        finished=outcomes["merged"],
        accepted=outcomes["accepted"],
        abandoned=outcomes["abandoned"],
        open=outcomes["open"] + outcomes[None],
        usd_priced=sum(line.usd_priced for line in items),
        usd_per_finished=round(sum(line.usd_priced for line in priced) / finished_priced) if finished_priced else None,
        unpriced_requests=sum(line.unpriced_requests for line in items),
        left_out=len(items) - len(priced),
        telemetry_missing=sum(1 for line in items if line.telemetry_missing_turns),
        working_hours=sum(line.working_hours for line in items),
        interventions=dict(interventions),
        other_models=dict(sorted(other_models.items())),
        usd_mindshub_total=mindshub.usd_total,
        mindshub_floor=mindshub.truncated_sessions > 0,
        mindshub_truncated_sessions=mindshub.truncated_sessions,
        mindshub_unpriced_requests=mindshub.unpriced_requests,
        usd_mindshub_minus_priced=(
            sum(figure.usd_total for figure in with_total) - sum(figure.usd_priced_same_sessions for figure in with_total)
            if with_total else None
        ),
        usd_concealed=sum(line.usd_concealed for line in items),
        reverts=sum(1 for line in items if line.reverted),
        follow_ups=sum(follow_up_counts[line.key] for line in items),
        items=[
            WorkItemIds(work_item_id=line.work_item_id, outcome=line.outcome, tickets=line.tickets, prs=line.prs)
            for line in items
        ],
    )


def _sort_key(kind: str | None, model: str | None) -> tuple[str, str]:
    return kind or "", model or ""


def cost_per_task(lines: Sequence[WorkItemCost]) -> list[CostPerTaskRow]:
    """One row per kind of work and attributed model."""
    counted = counted_lines(lines)
    follow_up_counts = follow_ups(counted)
    groups: dict[tuple[str | None, str | None], list[WorkItemCost]] = defaultdict(list)
    for line in counted:
        groups[(line.kind, line.model)].append(line)
    return [_row(groups[key], follow_up_counts) for key in sorted(groups, key=lambda key: _sort_key(*key))]


def by_served_model(lines: Sequence[WorkItemCost]) -> list[ServedModelRow]:
    """The same work items' spend, grouped by the model that served it."""
    counted = counted_lines(lines)
    follow_up_counts = follow_ups(counted)
    rows: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
    for line in counted:
        for part in line.served:
            row = rows[part.model]
            row[0] += 1
            row[1] += int(line.outcome == "merged")
            row[2] += part.usd_priced
            row[3] += part.unpriced_requests
            row[4] += part.tokens
            row[5] += int(bool(line.reverted))
            row[6] += follow_up_counts[line.key]
    return [
        ServedModelRow(model=model, work_items=items, finished=finished, usd_priced=usd,
                       unpriced_requests=unpriced, tokens=tokens, reverts=reverts, follow_ups=later)
        for model, (items, finished, usd, unpriced, tokens, reverts, later) in sorted(rows.items())
    ]


def estimates(lines: Sequence[WorkItemCost]) -> list[EstimateRow]:
    """Each work item with a first estimate: its hours, its Took and, for a build estimate, their ratio."""
    return [
        EstimateRow(
            work_item_id=line.work_item_id, kind=line.kind, model=line.model,
            low_hours=line.first_estimate.low_hours, high_hours=line.first_estimate.high_hours,
            basis=line.first_estimate.basis, took_hours=line.took_hours, estimate_ratio=line.estimate_ratio,
        )
        for line in counted_lines(lines)
        if line.first_estimate is not None
    ]


def unassigned(coordinators: Sequence[CoordinatorSpend]) -> UnassignedSpend:
    return UnassignedSpend(
        sessions=len(coordinators),
        usd_priced=sum(spend.usd_priced for spend in coordinators),
        unpriced_requests=sum(spend.unpriced_requests for spend in coordinators),
    )
