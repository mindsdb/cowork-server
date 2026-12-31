"""Each work item's typed cost line, and the file of lines that a store exports.

A cost line holds ids, kinds, models and counts only: no title, description,
ticket text, prompt, branch name, user id or session id. Its keys, work item
id, ticket refs and PR repos take only the shapes their producers write, so
the schema refuses text in them. Its ``model`` is the model its Build or
Debug agent launched on (the person's pick) or ``harness default``, or, when
no such agent ran, the served model with the most spend or tokens
(``model_basis`` says which). Its served and other models are the names the
harness or the proxy reported, kept as they were recorded, since a recorded
request's model may be any provider's spelling. Money is integer micro-USD.
``cowork.factory.work_item_cost`` builds and saves the lines, and
``cowork.factory.queries`` reads them.
"""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID, uuid5

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, StringConstraints

from cowork.factory.measurement_contracts import Duration, EstimateBasis, InterventionKind, estimate_ratio
from cowork.factory.work_item_contracts import GITHUB_REPOSITORY_PATTERN, WORK_ITEM_ID_TEXT_PATTERN, WorkKind

#: The line's model when the attributed agent kept its harness's own default.
HARNESS_DEFAULT = "harness default"

#: Outcomes after which a work item's cost line is saved on its rollup.
SAVED_OUTCOMES = frozenset({"merged", "accepted", "abandoned", "combined"})

Outcome = Literal["merged", "accepted", "abandoned", "open", "combined"]

#: How a line's model was chosen: the first Build agent's launch, the first
#: Debug agent's launch on a Debug work item, the model that served most of the
#: priced spend, the one that served most tokens, or none when nothing ran.
ModelBasis = Literal["build", "debug", "most_spend", "most_tokens", "none"]

#: Keys a line by its session without carrying the session id itself.
_KEY_NAMESPACE = UUID("5eed379c-32a6-4fbc-8c97-d255190f3652")


def cost_line_key(record_id: str) -> str:
    """The opaque key of the line for a session id (or a work item id).

    Every store mints its own session UUIDs, so a key never repeats across
    stores, and the same session always gives the same key.
    """
    return str(uuid5(_KEY_NAMESPACE, record_id))


#: ``cost_line_key``'s UUID version 5, in canonical lowercase form.
CostLineKey = Annotated[
    str, StringConstraints(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"),
]
#: A Linear issue's identifier, such as ``ENG-1``, as the Start box's link and
#: a to-do's lookup read it, or a GitHub issue or PR as ``owner/name#number``,
#: as the Start box reads its link (``start_box._source``).
TicketRefText = Annotated[
    str, StringConstraints(pattern=r"^(?:[A-Za-z][A-Za-z0-9]*-[0-9]+|[A-Za-z0-9-]+/[A-Za-z0-9_.-]+#[1-9][0-9]*)$"),
]


class _Fields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TicketRef(_Fields):
    provider: Literal["linear", "github"]
    ref: TicketRefText


class PullRequestRef(_Fields):
    repo: Annotated[str, StringConstraints(pattern=GITHUB_REPOSITORY_PATTERN)]
    number: int
    merged_at: AwareDatetime | None = None


class ServedSpend(_Fields):
    """What one served model answered for a work item."""

    model: str
    usd_priced: NonNegativeInt = 0
    unpriced_requests: NonNegativeInt = 0
    tokens: NonNegativeInt = 0


class FirstEstimate(_Fields):
    low_hours: Duration
    high_hours: Duration
    basis: EstimateBasis


class MindshubFigures(_Fields):
    """MindsHub's own figures for the work item's MindsHub-served sessions.

    ``usd_total`` is None when no session has a MindsHub read, as for a
    key-paid Anton agent or an agent on the user's own Claude sign-in.
    """

    usd_total: NonNegativeInt | None = None
    sessions: NonNegativeInt = 0
    truncated_sessions: NonNegativeInt = 0
    unpriced_requests: NonNegativeInt = 0
    #: Factory list prices for every call in the same sessions, including key-paid and untagged calls.
    usd_priced_same_sessions: NonNegativeInt = 0


class WorkItemCost(_Fields):
    """One work item's cost line, saved on its rollup once its outcome is set."""

    schema_version: Literal[1] = 1
    #: ``cost_line_key`` of the work item's first session id, so lines pooled
    #: from several files count each work item once. A work item with no
    #: session record keeps the key its saved line has. With no saved line it
    #: takes the work item's ``line_key``, which the UUID revision set from the
    #: old ``wi_<n>`` ID of a work item made before it, and otherwise
    #: ``cost_line_key`` of its ID (``work_item_cost._line_key``).
    key: CostLineKey
    work_item_id: Annotated[str, StringConstraints(pattern=WORK_ITEM_ID_TEXT_PATTERN)]
    kind: WorkKind | None
    model: str | None
    model_basis: ModelBasis
    #: The models a "harness default" agent was served, in first-use order.
    default_served: list[str] = Field(default_factory=list)
    outcome: Outcome | None
    #: The key of the work item this one joined, when its outcome is ``combined``.
    combined_into: CostLineKey | None = None
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    tickets: list[TicketRef] = Field(default_factory=list)
    prs: list[PullRequestRef] = Field(default_factory=list)
    sessions: NonNegativeInt
    usd_priced: NonNegativeInt
    unpriced_requests: NonNegativeInt
    #: Claude Code or Codex tab turns with no request record.
    telemetry_missing_turns: NonNegativeInt
    served: list[ServedSpend] = Field(default_factory=list)
    #: Priced spend by model that a model other than the line's own served:
    #: the answering model after a MindsHub failover, or a redo session's model.
    other_models: dict[str, NonNegativeInt] = Field(default_factory=dict)
    #: Spend on MindsHub's concealed tiers and Jev, which price a tier, not a model.
    usd_concealed: NonNegativeInt = 0
    mindshub: MindshubFigures = Field(default_factory=MindshubFigures)
    working_hours: Duration = 0
    interventions: dict[InterventionKind, NonNegativeInt] = Field(default_factory=dict)
    reverted: bool | None = None
    first_estimate: FirstEstimate | None = None
    took_hours: Duration | None = None
    #: The part of ``took_hours`` the work item's sub-sessions ran, which its estimate didn't cover.
    sub_session_hours: Duration = 0

    @property
    def fully_priced(self) -> bool:
        return self.unpriced_requests == 0 and self.telemetry_missing_turns == 0

    @property
    def estimate_ratio(self) -> float | None:
        estimate = self.first_estimate
        if estimate is None:
            return None
        return estimate_ratio(basis=estimate.basis, high_hours=estimate.high_hours,
                              took_hours=None if self.took_hours is None else max(0.0, self.took_hours - self.sub_session_hours))


class CoordinatorSpend(_Fields):
    """One coordinator session's spend, which belongs to no work item."""

    #: ``cost_line_key`` of the coordinator's session id.
    key: CostLineKey
    started_at: AwareDatetime
    usd_priced: NonNegativeInt
    unpriced_requests: NonNegativeInt


class CostLines(_Fields):
    """What ``work-items`` prints and a usage summary file carries under ``cost_lines``."""

    schema_version: Literal[1] = 1
    #: When the store was read. Pooling keeps each work item's line from the newest file.
    exported_at: AwareDatetime
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    lines: list[WorkItemCost]
    coordinators: list[CoordinatorSpend]
