"""Typed Factory measurements shared by the event stream, pricing and local records."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    AliasChoices,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    field_validator,
    model_validator,
)

from cowork.coding.contracts import ReasoningEffort as Effort
from cowork.factory.work_item_contracts import NonemptyText, SourceLink, WorkKind

if TYPE_CHECKING:
    from cowork.factory.prices import PricingRequest, RequestPrice

#: Where a turn's bounds came from, as the turn record stores it.
TurnSource = Literal["hook", "engine", "anton", "agent_view"]

#: Who made a request: the session itself, one of its subagents, or a workflow.
Maker = Literal["session", "subagent", "workflow"]
ProxyMiss = Literal["served_unknown", "not_proxied"]
ClaudeProxyOutcome = Literal["served", "error"] | ProxyMiss
CoverageUnpricedReason = Literal[
    "no_row", "price_ambiguous", "fast_tier", "tier_unknown", "served_unknown", "not_proxied",
]
UnpricedReason = CoverageUnpricedReason | Literal["usage_unknown", "cost_out_of_range"]
RecordedUnpricedReason = UnpricedReason | Literal["unknown"]

#: What a request was for: the main conversation, a subagent, a compaction, or anything else.
QuerySource = Literal["main", "subagent", "compaction", "other"]
AntonPayer = Literal["mindshub", "provider_key"]
PriceRoute = Literal["mindshub", "claude_own_sign_in", "codex_own_sign_in", "provider_key"]
RequestStatus = Literal["ok", "error", "canceled"]
RequestSpeed = Literal["normal", "fast"]

#: Who wrote a Factory event, and who opened an ask.
#: Mirrored in cowork's src/shared/factory-contract.ts as EVENT_SOURCES.
EventSource = Literal[
    "hook", "agent_view", "otel", "engine", "anton_stream", "window", "mcp",
    "launcher", "pr_worker", "mod", "sidecar",
]
InterventionKind = Literal[
    "approval", "answer", "correction", "redirect", "interrupt", "stop", "resume",
    "end", "model_change", "effort_change",
]
SQLITE_MAX = (1 << 63) - 1
Count = Annotated[int, Field(ge=0, le=SQLITE_MAX)]
PositiveIndex = Annotated[int, Field(gt=0, le=SQLITE_MAX)]
Duration = Annotated[float, Field(ge=0, allow_inf_nan=False)]
TurnOpener = Literal["user", "mail", "peer_message", "task_notification", "resume", "wrap_up", "start_line"]
#: The openers of a turn whose prompt Claude Code submitted by itself: another Claude Code session's message, and the
#: notice of a finished background task, a scheduled wakeup or a cron. Such a turn is never the user's act.
UNATTENDED_OPENERS: frozenset[TurnOpener] = frozenset({"peer_message", "task_notification"})
#: What an estimate covers: the build after a go, or the work that remains.
EstimateBasis = Literal["build_after_go", "remaining"]


class _Fields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _Versioned(_Fields):
    schema_version: Literal[1] = 1


class FindingCounts(BaseModel):
    """A review or verify step's own findings."""

    model_config = ConfigDict(frozen=True)

    raised: NonNegativeInt
    confirmed: NonNegativeInt
    refuted: NonNegativeInt


class PullRequestId(BaseModel):
    model_config = ConfigDict(frozen=True)

    repo: str
    number: int


class Tokens(_Fields):
    """Input lanes are disjoint. The provider's output already includes reasoning."""

    input_uncached: Count = 0
    cache_read: Count = 0
    cache_write_5m: Count = 0
    cache_write_1h: Count = 0
    cache_write_unsplit: Count = 0
    output: Count = 0
    reasoning_output: Count = 0
    # Image calls report text and image separately. Older records contain text lanes only.
    image_input: Count = Field(default=0, exclude_if=lambda value: value == 0)
    image_output: Count = Field(default=0, exclude_if=lambda value: value == 0)

    @model_validator(mode="after")
    def _input_fits(self) -> Self:
        if self.input_total > SQLITE_MAX:
            raise ValueError("input token total exceeds the storage range")
        return self

    @property
    def cache_writes(self) -> int:
        return self.cache_write_5m + self.cache_write_1h + self.cache_write_unsplit

    @property
    def input_total(self) -> int:
        return self.input_uncached + self.cache_read + self.cache_writes + self.image_input


class _TurnIdentity(_Versioned):
    session_id: NonemptyText
    harness_session_id: str | None = None
    conversation_index: PositiveIndex = 1
    turn_index: Count


class _RequestFields(_TurnIdentity):
    #: A Codex completion may establish usage for a conversation without identifying a user turn.
    turn_index: Count | None
    request_id: NonemptyText
    kind: Literal["sampling", "foreground_compaction"] | None = Field(default=None, exclude_if=lambda v: v is None)
    maker: Maker = "session"
    agent_id: str | None = None
    parent_agent_id: str | None = None
    agent_type: str | None = None
    workflow_run_id: str | None = None
    query_source: QuerySource | None = None
    skill: str | None = None
    model: NonemptyText
    requested_model: str | None = None
    provider: str | None = None
    anton_role: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # Only the id actually sent to MindsHub qualifies a request for comparison with that session.
    gateway_session_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    usage_known: bool = Field(default=True, exclude_if=lambda value: value)
    effort: Effort | None = None
    speed: RequestSpeed | None = None
    began_at: AwareDatetime
    latency_ms: Count | None = None
    status: RequestStatus = "ok"
    status_code: Annotated[int, Field(ge=-SQLITE_MAX - 1, le=SQLITE_MAX)] | None = None
    attempt: PositiveIndex | None = Field(default=None, validation_alias=AliasChoices("attempt", "attempt_number"))
    tokens: Tokens = Field(default_factory=Tokens)
    search_calls: Count = 0
    source: Literal["otel", "hook", "engine", "anton"]


class RequestRecord(_RequestFields):
    """A settled attempt with its original price and attributed foreground time."""

    working_seconds: Duration
    payer: AntonPayer | None = Field(default=None, exclude_if=lambda value: value is None)
    usd_list: Count | None
    price_source: Literal["vendor_estimate", "mindshub_catalog", "provider_page", "unpriced"]
    price_source_url: str | None = Field(default=None, exclude_if=lambda v: v is None)
    price_effective_from: date | None = Field(default=None, exclude_if=lambda v: v is None)
    unpriced_reason: UnpricedReason | None = None


class RequestInput(_RequestFields):
    """Observed request, including pricing and envelope inputs used only at settlement."""

    conversation_index: PositiveIndex | None = None
    route: PriceRoute
    cost_usd: Annotated[Decimal, Field(ge=0, le=Decimal("9223372036854.775807"), allow_inf_nan=False)] | None = None
    # Only the hosted Claude receiver supplies this evidence. It survives deferred settlement.
    claude_proxy: ClaudeProxyOutcome | None = Field(default=None, exclude_if=lambda value: value is None)
    source_event_id: str | None = None
    # The SDK's dispatch identity is stable on replay, even if a provider reuses its own request_id.
    anton_attempt_id: NonemptyText | None = Field(default=None, exclude_if=lambda value: value is None)
    prompt_id: str | None = None

    @model_validator(mode="after")
    def _turn_attribution(self) -> Self:
        if self.turn_index is None and self.route != "codex_own_sign_in":
            raise ValueError("only a Codex tab can report usage outside an identified turn")
        if self.anton_attempt_id is not None and self.source != "anton":
            raise ValueError("only an Anton receipt carries an Anton dispatch identity")
        return self

    @field_validator("source", mode="before")
    @classmethod
    def _record_source(cls, value: object) -> object:
        return "anton" if value == "anton_stream" else value

    @property
    def event_source(self) -> EventSource:
        return "anton_stream" if self.source == "anton" else self.source

    def pricing_request(self) -> PricingRequest:
        from cowork.factory.prices import PricingRequest

        served = None if self.source == "anton" and self.model == "unknown" else self.model
        return PricingRequest(
            route=self.route, model=served, requested_model=self.requested_model, tokens=self.tokens,
            cost_usd=self.cost_usd, speed=self.speed, effort=self.effort, search_calls=self.search_calls,
            claude_proxy=self.claude_proxy, status=self.status, provider=self.provider, usage_known=self.usage_known,
        )

    def settled(self, *, working_seconds: float, price: RequestPrice) -> RequestRecord:
        fields = self.model_dump(exclude={
            "route", "cost_usd", "source_event_id", "anton_attempt_id", "prompt_id", "claude_proxy",
        })
        if self.source == "anton" and self.route in ("mindshub", "provider_key"):
            fields["payer"] = self.route
        return RequestRecord(**fields, working_seconds=working_seconds, **price.model_dump())


class Compactions(_Fields):
    auto: NonNegativeInt = 0
    manual: NonNegativeInt = 0
    unknown: NonNegativeInt = 0


class TurnRecord(_TurnIdentity):
    # A standalone /compact has measured boundaries but opens no user prompt in Chat.
    opened_by: TurnOpener | Literal["compaction"]
    began_at: AwareDatetime
    ended_at: AwareDatetime
    working_seconds: Duration
    waiting_on_person_seconds: Duration
    idle_gap_seconds: Duration
    interrupted: bool = False
    source: TurnSource
    complete: bool = True
    compactions: Compactions = Field(default_factory=Compactions)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.ended_at < self.began_at:
            raise ValueError("a turn must end at or after its start")
        return self


class _PriceTotals(_Fields):
    usd_priced: NonNegativeInt = 0
    unpriced_requests: NonNegativeInt = 0
    usd_list: NonNegativeInt | None = 0


class Slice(_PriceTotals):
    maker: Maker
    model: str
    effort: Effort | None = None
    requests: NonNegativeInt = 0
    errors: NonNegativeInt = 0
    tokens: Tokens = Field(default_factory=Tokens)
    working_seconds: Duration = 0


class TurnRollup(_Versioned):
    session_id: str
    turn_index: NonNegativeInt
    slices: list[Slice] = Field(default_factory=list)
    unattributed_working_seconds: Duration = 0
    tool_calls: dict[str, NonNegativeInt] = Field(default_factory=dict)
    tool_failures: NonNegativeInt | None = None
    vendor_turn_usd: NonNegativeInt | None = None
    #: Signed vendor estimate minus the sum of priced requests, both in micro-USD.
    vendor_gap_usd: int | None = None
    vendor_tolerance_usd: NonNegativeInt | None = None
    vendor_comparison_passed: bool | None = None


class SubagentUse(_PriceTotals):
    agent_type: str
    model: str
    effort: Effort | None = None
    runs: NonNegativeInt = 0
    requests: NonNegativeInt = 0
    tokens: Tokens = Field(default_factory=Tokens)


class Estimate(_Versioned):
    session_id: str
    work_item_id: str | None = None
    low_hours: Duration
    high_hours: Duration
    basis: EstimateBasis
    by: Literal["agent", "user"]
    model: str | None = None
    effort: Effort | None = None
    at: AwareDatetime


def estimate_ratio(*, basis: EstimateBasis, high_hours: float, took_hours: float | None) -> float | None:
    """Took over the high estimate, set only for an estimate of the build after a go."""
    if basis != "build_after_go" or took_hours is None or not high_hours:
        return None
    ratio = took_hours / high_hours
    return ratio if isfinite(ratio) else None


class _Rollup(_Versioned, _PriceTotals):
    work_kind: WorkKind | None = None
    working_hours: Duration = 0
    waiting_on_person_hours: Duration = 0
    slices: list[Slice] = Field(default_factory=list)
    interventions: dict[InterventionKind, NonNegativeInt] = Field(default_factory=dict)
    took_hours: Duration | None = None


class RunRollup(_Rollup):
    session_id: str
    idle_gap_hours: Duration = 0
    background_hours: Duration = 0
    turns: NonNegativeInt = 0
    usd_mindshub_total: NonNegativeInt | None = None
    mindshub_unpriced_requests: NonNegativeInt | None = None
    mindshub_included_requests: NonNegativeInt | None = Field(default=None, exclude_if=lambda value: value is None)
    mindshub_truncated: bool = False
    estimates: list[Estimate] = Field(default_factory=list)
    compactions: Compactions = Field(default_factory=Compactions)
    subagents: list[SubagentUse] = Field(default_factory=list)
    tool_calls: dict[str, NonNegativeInt] = Field(default_factory=dict)
    tool_failures: NonNegativeInt | None = None


class WorkItemRollup(_Rollup):
    work_item_id: str
    source_refs: list[SourceLink] = Field(default_factory=list)
    prs: list[PullRequestId] = Field(default_factory=list)
    outcome: Literal["merged", "accepted", "abandoned", "open", "combined"] | None = None
    finished_at: AwareDatetime | None = None
    started_at: AwareDatetime
    session_ids: list[str] = Field(default_factory=list)
    first_estimate: Estimate | None = None
    estimate_ratio: Duration | None = None
    redos: NonNegativeInt = 0
    review_rounds: NonNegativeInt = 0
    first_pass_reviews: NonNegativeInt = 0
    ci_failed_runs: NonNegativeInt | None = None
    reverted: bool | None = None
    findings: FindingCounts | None = None
