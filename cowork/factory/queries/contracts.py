"""The typed rows the cost-per-task reads build from cost lines.

The lines themselves live in ``cowork.factory.cost_line_contracts``. No row
has a per-user field. Money is integer micro-USD.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt

from cowork.factory.cost_line_contracts import Outcome, PullRequestRef, TicketRef
from cowork.factory.measurement_contracts import Duration, EstimateBasis, InterventionKind
from cowork.factory.work_item_contracts import WorkKind


class _Fields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WorkItemIds(_Fields):
    work_item_id: str
    outcome: Outcome | None
    tickets: list[TicketRef]
    prs: list[PullRequestRef]


class CostPerTaskRow(_Fields):
    """One kind of work and model in the cost-per-task view."""

    kind: WorkKind | None
    model: str | None
    default_served: list[str]
    work_items: NonNegativeInt
    finished: NonNegativeInt
    accepted: NonNegativeInt
    abandoned: NonNegativeInt
    open: NonNegativeInt
    usd_priced: NonNegativeInt
    #: The fully priced work items' spend over how many of them merged; None with no such finish.
    usd_per_finished: NonNegativeInt | None
    unpriced_requests: NonNegativeInt
    left_out: NonNegativeInt
    telemetry_missing: NonNegativeInt
    working_hours: Duration
    interventions: dict[InterventionKind, NonNegativeInt]
    #: Spend by model that a MindsHub failover's answering model or a redo session's model served.
    other_models: dict[str, NonNegativeInt]
    usd_mindshub_total: NonNegativeInt | None
    mindshub_floor: bool
    mindshub_truncated_sessions: NonNegativeInt
    mindshub_unpriced_requests: NonNegativeInt
    #: MindsHub's paid estimate minus Factory list prices for all payers and calls in those sessions.
    usd_mindshub_minus_priced: int | None
    usd_concealed: NonNegativeInt
    reverts: NonNegativeInt
    follow_ups: NonNegativeInt
    items: list[WorkItemIds]


class ServedModelRow(_Fields):
    """The same work items' spend, grouped by the model that served it.

    A work item counts in every served model's row, with its revert and its follow-ups.
    """

    model: str
    work_items: NonNegativeInt
    finished: NonNegativeInt
    usd_priced: NonNegativeInt
    unpriced_requests: NonNegativeInt
    tokens: NonNegativeInt
    reverts: NonNegativeInt
    follow_ups: NonNegativeInt


class EstimateRow(_Fields):
    work_item_id: str
    kind: WorkKind | None
    model: str | None
    low_hours: Duration
    high_hours: Duration
    basis: EstimateBasis
    took_hours: Duration | None
    estimate_ratio: NonNegativeFloat | None


class UnassignedSpend(_Fields):
    """The window's spend in no work item: the coordinators'."""

    sessions: NonNegativeInt
    usd_priced: NonNegativeInt
    unpriced_requests: NonNegativeInt
