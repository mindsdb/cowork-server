"""The usage summary: every local day's counts of one person's Factory records,
and each work item's cost line, in one typed file the person sends by choice.

The summary holds counts, times, versions and the cost lines alone. None of
the summary's own fields takes free text: each count's key is a literal, a
hook kind is one of the hook events' names or ``other``, and a version must
look like a version, so no prompt, reply, title, branch, path, session id or
user id can reach the file. The hook times are the person's own, per harness
and kind. A repository and a ticket show only inside a cost
line. Its keys, work item id, ticket refs and PR repos are constrained to the
shapes their producers write (``cost_line_contracts``). Its ``model`` is the
model its Build or Debug agent launched on (the person's pick), ``harness
default``, or the served model with the most spend or tokens, and its served
and other models are the names the harness or the proxy reported.

A day is the server's local calendar day on both databases: ``read_usage_summary``
sets PostgreSQL's ``TimeZone`` to it. Each read is set-based, never one
per session or per day: SQL groups the records by session and local day, and
one read of the telemetry states takes every day's agents at once, so a day's
count of agents with telemetry off reads the same states Factory health shows.
A day's count of agents with no request records reads the request records
alone, not the telemetry states, and Factory health shows no figure it must
match.
"""

import io
import itertools
import json
import math
import operator
import os
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, get_args

import sqlalchemy as sa
import tzlocal
from pydantic import AwareDatetime, BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt, StringConstraints
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import aliased
from sqlalchemy.sql.functions import FunctionElement
from sqlmodel import Session, col

from cowork.factory.agent_costs import day_start, local_day
from cowork.factory.ask_records import Harness
from cowork.factory.contract import HostedHarness
from cowork.factory.cost_line_contracts import CostLines
from cowork.factory.dialect import json_array_elements, on_postgresql
from cowork.factory.coverage import (
    ENGINEER_PATHS,
    TELEMETRY_OFF,
    RequestTally,
    SessionKey,
    SessionMoment,
    first_launches,
    owned_sessions,
    telemetry_states_at,
)
from cowork.factory.events import MemoryLevel
from cowork.factory.measurement_contracts import AntonPayer, RecordedUnpricedReason
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryHookTimingRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordRow,
    MeasurementClock,
    PendingMeasurement,
)
from cowork.factory.schemas import (
    FACTORY_API_MARKER_MAX_CHARS,
    FACTORY_API_MARKER_PATTERN,
    FACTORY_COMMIT_PATTERN,
    EngineerHarness,
    LaunchPath,
    Maker,
    TelemetryState,
)

#: A version as each source writes it, in ASCII digits with no word-shaped
#: tail: a CalVer of up to six parts, such as the app's ``2.26.12.14.1``; a
#: Python release or pre-release, such as Anton's ``2.26.12.15.1rc2``; a
#: hatch-vcs dev build, such as the sidecar's
#: ``0.26.12.10.1rc11.dev302+g4ce9ed78f.d20261214``; a ``git describe`` build,
#: such as the app's ``2.26.12.14.1-817-ge6a0d15f8``; and a CLI's
#: ``0.170.0-alpha.3``.
VERSION_PATTERN = (
    r"^[0-9]{1,6}(?:\.[0-9]{1,6}){0,5}(?:(?:a|b|rc)[0-9]{1,4})?(?:\.post[0-9]{1,6})?(?:\.dev[0-9]{1,6})?"
    r"(?:\+g[0-9a-f]{7,40}(?:\.d[0-9]{8})?)?"
    r"(?:-(?:alpha|beta|rc|canary|nightly)(?:\.[0-9]{1,4})?|-[0-9]{1,6}-g[0-9a-f]{7,40})?$"
)
Version = Annotated[str, StringConstraints(pattern=VERSION_PATTERN)]
#: The hook events' names, Claude Code's (``hook_inputs.ClaudeHook``) and a
#: Codex tab's (``codex_hook_inputs.CodexHook``), and ``other`` for a stored
#: kind that is neither.
HookKind = Literal[
    "Elicitation", "Interrupt", "Notification", "PermissionRequest", "PostCompact", "PostModelRequest",
    "PostModelSwitch", "PostToolUse", "PostToolUseFailure", "PreCompact", "PreModelRequest", "PreToolUse",
    "SessionEnd", "SessionStart", "Stop", "StopFailure", "SubagentStart", "SubagentStop", "UserPromptSubmit",
    "other",
]
_HOOK_KINDS: frozenset[str] = frozenset(get_args(HookKind))
OTHER_HOOK_KIND: HookKind = "other"
#: The sidecar checkout's commit, as ``FactoryVersion.commit`` carries it.
Commit = Annotated[str, StringConstraints(pattern=FACTORY_COMMIT_PATTERN)]
ApiMarker = Annotated[
    str, StringConstraints(pattern=FACTORY_API_MARKER_PATTERN, max_length=FACTORY_API_MARKER_MAX_CHARS),
]

#: The ``adapter.degraded`` reasons that mean the agent's hooks aren't trusted.
UNTRUSTED_HOOK_REASONS = ("trust_declined", "trust_step")
RuleDecision = Literal["save", "edit", "drop", "undo"]


def accepted_version(value: str | None) -> str | None:
    """``value`` when it looks like a version, else None: the file never
    carries what a caller sent in its place."""
    return value if value is not None and re.fullmatch(VERSION_PATTERN, value) else None


class _Fields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SummaryVersions(_Fields):
    """The versions Factory health's readout shows, with no branch name."""

    #: The installed cowork-server, as ``/health``'s ``server_version`` reads
    #: it, or None when it's missing or doesn't look like a version.
    server: Version | None
    #: The sidecar checkout's commit, or None outside a checkout.
    server_commit: Commit | None
    #: ``factory_api_digest`` of ``api_markers``.
    api_digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{12}$")]
    api_markers: list[ApiMarker]
    #: The installed anton-agent, as ``/health``'s ``anton_version`` reads it,
    #: or None when it's missing or doesn't look like a version.
    anton: Version | None
    #: The ones only the window reads, kept when each looks like a version.
    app: Version | None
    claude: Version | None
    codex: Version | None


class PathDay(_Fields):
    """One launch path's agents and records on one day."""

    launch_path: LaunchPath
    #: Agents first launched that day (``coverage.first_launches``: a restore,
    #: a Resume, a reopen or a trust step's Start again starts no new agent),
    #: with a turn, running or closed, a request record or a request waiting
    #: to settle that began that day, or that waited on Cowork's hooks being
    #: trusted that day.
    agents: NonNegativeInt
    #: Of ``agents``, those whose telemetry state at the day's end, or at the
    #: export for today, is off or not arriving (``coverage.TELEMETRY_OFF``).
    telemetry_off: NonNegativeInt
    #: Of ``agents``, those that waited on Cowork's hooks being trusted that
    #: day, such as a Codex tab that a restore held at its trust step.
    untrusted_hooks: NonNegativeInt
    #: Of ``agents``, those with no request, settled or waiting to settle,
    #: that began that day or belongs to a turn, running or closed, that began
    #: that day. A turn that runs past midnight counts its requests on both
    #: days.
    no_request_records: NonNegativeInt
    #: Turns that began that day: complete ones, those of them with a request
    #: record, and incomplete ones apart.
    turns: NonNegativeInt
    turns_with_requests: NonNegativeInt
    incomplete_turns: NonNegativeInt
    #: Requests that began that day.
    requests_by_maker: dict[Maker, NonNegativeInt]
    priced_requests: NonNegativeInt
    #: All observed price reasons, including those with no desktop Health bucket.
    unpriced_requests_by_reason: dict[RecordedUnpricedReason, NonNegativeInt]
    anton_requests_by_payer: dict[AntonPayer, NonNegativeInt]


class HarnessDay(_Fields):
    """One harness's agents on one day, with Codex counted once and per path."""

    harness: EngineerHarness
    agents: NonNegativeInt
    per_path: dict[LaunchPath, NonNegativeInt]


class RuleCardCounts(_Fields):
    #: The items on the rule cards that opened that day. A proposal of an item
    #: already on its turn's card adds none.
    proposals: NonNegativeInt
    #: The items saved, edited or dropped that day, each by its own click.
    saves: NonNegativeInt
    edits: NonNegativeInt
    drops: NonNegativeInt
    #: The saved or edited items an Undo took back that day, one per item, as
    #: the saves, edits and drops count, so an Undo of a card with two saved
    #: items counts two. They count apart: an undo never takes a save or an
    #: edit back from its own count.
    undos: NonNegativeInt
    #: Proposals Autopilot saved that day with no card (``memory.proposed``
    #: result ``saved``), apart from ``saves``.
    autosaves: NonNegativeInt
    #: The median, over the cards first answered that day, of the wait from a
    #: card's opening to its first save, edit or drop: one wait per card,
    #: however many items it holds.
    median_answer_seconds: NonNegativeFloat | None


class RuleCardDay(_Fields):
    """One day's rule cards: the agents' proposals, and Anton's lessons (the
    items whose ``learned_by_anton`` is true) apart. No writer marks an item
    ``learned_by_anton`` yet (``rule_proposals`` opens every item with it
    false), so ``anton_lessons`` holds zeros until Anton proposes its
    lessons on a card."""

    cards: RuleCardCounts
    #: ``cards.proposals`` by the harness of the agent whose card it is.
    proposals_by_harness: dict[Harness, NonNegativeInt]
    anton_lessons: RuleCardCounts


class NextAgentDay(_Fields):
    """One day's answered next-agent asks, by where each came from and the
    memory level its card showed. A card that a Resume's note continues
    (``AskRow.note_continuation``) counts nowhere: its go repeats the level of
    the card it continues."""

    #: A hand-off's next-agent asks, answered that day.
    answered_by_level: dict[MemoryLevel, NonNegativeInt]
    #: Of those, the ones whose Start recorded a go, so an agent started. An
    #: ended card's Start counts as an answer and not as a Start: it opens the
    #: next agent's card, whose own Start starts that agent. So does a go that
    #: the go check withdrew, such as one on an item closed before the launch.
    starts_by_level: dict[MemoryLevel, NonNegativeInt]
    #: A coordinator's proposals of a later agent (``session_propose``),
    #: answered that day. A proposal that a hand-off's Start answered with it
    #: counts once, as that hand-off's answer, while the hand-off's go names
    #: it.
    coordinator_proposals_answered_by_level: dict[MemoryLevel, NonNegativeInt]
    #: Of those, the ones whose Start recorded a go.
    coordinator_proposal_starts_by_level: dict[MemoryLevel, NonNegativeInt]
    #: The Start box's first agents started that day.
    start_box_starts_by_level: dict[MemoryLevel, NonNegativeInt]
    #: The coordinators a Project's Start started that day.
    coordinator_starts_by_level: dict[MemoryLevel, NonNegativeInt]
    #: Every Start above that day at warning or critical.
    starts_under_pressure: NonNegativeInt
    #: Next-agent asks answered that day, a Start box's Start included, whose
    #: answer carried no memory level, so no count above holds them: a window
    #: that read no level, or the work item page's Start that settles an
    #: ended card.
    answered_without_level: NonNegativeInt


class HookTimes(_Fields):
    """One harness's hooks of one kind on one day, and their handling time in
    milliseconds: from each hook's receipt to its stored commit, including its
    wait behind the session's earlier hooks and the store's lock, and before any
    wait for a person (``FactoryHookTimingRow.handling_ms``). A Codex
    SessionStart's time also holds the build of its memory."""

    hooks: NonNegativeInt
    p50_ms: NonNegativeFloat
    p95_ms: NonNegativeFloat


class SummaryDay(_Fields):
    date: date
    paths: list[PathDay]
    harnesses: list[HarnessDay]
    rule_cards: RuleCardDay
    next_agent_asks: NextAgentDay
    #: Cowork projects whose Library file watcher stopped at its file limit.
    library_watchers_stopped: NonNegativeInt
    #: The person's hooks that day, by the harness that sent them and then by kind.
    hook_times: dict[HostedHarness, dict[HookKind, HookTimes]]


class UsageSummary(_Fields):
    """The file's one JSON member. ``cost_lines`` is what ``work-items --json``
    prints, so ``cost-per-task --lines`` reads the file as saved."""

    schema_version: Literal[1] = 1
    exported_at: AwareDatetime
    #: The sidecar's offset from UTC at the export, in minutes.
    utc_offset_minutes: int
    versions: SummaryVersions
    #: Every local day from the first with a record through the export's day,
    #: oldest first. A day with no record holds zero counts.
    days: list[SummaryDay]
    cost_lines: CostLines


class _LocalDate(FunctionElement[str]):
    """A timestamp column's day as ``YYYY-MM-DD`` text, which each dialect
    compiles its own way, so a query that holds it needs no session."""

    type = sa.String()
    inherit_cache = True
    #: The anonymous label's stem, ``date_1`` as SQLite's ``date()`` gave it.
    name = "date"


@compiles(_LocalDate)
def _local_date_on_sqlite(element: _LocalDate, compiler: Any, **kw: Any) -> str:
    """The store keeps naive UTC text (``models.UTCDateTime``), which SQLite's
    ``localtime`` turns into the sidecar's own zone."""
    (column,) = element.clauses
    return compiler.process(sa.func.date(sa.func.substr(column, 1, 19), "localtime"), **kw)


@compiles(_LocalDate, "postgresql")
def _local_date_on_postgresql(element: _LocalDate, compiler: Any, **kw: Any) -> str:
    """PostgreSQL keeps a ``timestamptz``, which ``to_char`` reads in the
    transaction's ``TimeZone``, and ``read_usage_summary`` sets that to the
    sidecar's own zone. The constant is literal text, so a GROUP BY repeats the
    select's expression exactly."""
    (column,) = element.clauses
    return f"to_char({compiler.process(column, **kw)}, 'YYYY-MM-DD')"


def _local_date(column: Any) -> sa.ColumnElement[str]:
    """``column``'s local date in SQL, as ``agent_costs.local_day`` reads it, in
    ISO text on either database."""
    return _LocalDate(column)


@dataclass
class _PathCounts:
    agents: set[str] = field(default_factory=set)
    with_requests: set[str] = field(default_factory=set)
    untrusted: set[str] = field(default_factory=set)
    turns: int = 0
    turns_with_requests: int = 0
    incomplete_turns: int = 0
    requests: RequestTally = field(default_factory=RequestTally)


def _path_counts(
    *, session: Session, user_id: str, sessions: dict[str, SessionKey],
) -> dict[date, dict[LaunchPath, _PathCounts]]:
    """Each day's agents, turns and requests per launch path, which SQL groups
    by session and local day."""
    days: dict[date, dict[LaunchPath, _PathCounts]] = defaultdict(lambda: defaultdict(_PathCounts))
    record, turn, clock, request, pending, event = (
        FactorySessionRecordRow, FactoryTurnRecordRow, MeasurementClock, FactoryRequestRecordRow,
        PendingMeasurement, FactoryEventRow,
    )
    owned = sa.select(record.session_id).where(record.user_id == user_id)

    def counts(day: date | str, session_id: str) -> _PathCounts:
        group = days[day if isinstance(day, date) else date.fromisoformat(day)][sessions[session_id].launch_path]
        group.agents.add(session_id)
        return group

    for session_id, at in session.execute(first_launches(session_ids=owned)):
        counts(local_day(at), session_id)

    # A later launch starts no agent, so an agent that a restore or a reopen held at Cowork's hooks being trusted
    # counts on the day it waited.
    waited = _local_date(col(event.at))
    for session_id, day in session.execute(
        sa.select(col(event.session_id), waited).where(
            col(event.session_id).in_(owned),
            sa.or_(
                event.kind == "session.trust_pending",
                sa.and_(event.kind == "adapter.degraded",
                        col(event.data)["reason"].as_string().in_(UNTRUSTED_HOOK_REASONS)),
            ),
        ).distinct()
    ):
        counts(day, session_id).untrusted.add(session_id)

    began = _local_date(col(turn.began_at))
    complete = col(turn.complete)
    has_request = sa.exists().where(
        col(request.session_id) == col(turn.session_id), col(request.turn_index) == col(turn.turn_index),
    )
    for session_id, day, turns, with_requests, incomplete in session.execute(
        sa.select(
            col(turn.session_id), began,
            sa.func.sum(sa.case((complete, 1), else_=0)),
            sa.func.sum(sa.case((sa.and_(complete, has_request), 1), else_=0)),
            sa.func.sum(sa.case((complete, 0), else_=1)),
        )
        .where(col(turn.session_id).in_(owned))
        .group_by(col(turn.session_id), began)
    ):
        group = counts(day, session_id)
        group.turns += turns
        group.turns_with_requests += with_requests
        group.incomplete_turns += incomplete

    # The turn records hold closed turns alone, and a turn's clock holds every turn, so a turn still running at the
    # export marks the day it began too.
    began = _local_date(col(clock.began_at))
    arrived = sa.or_(
        sa.exists().where(
            col(request.session_id) == col(clock.session_id), col(request.turn_index) == col(clock.turn_index),
        ),
        sa.exists().where(
            col(pending.session_id) == col(clock.session_id), col(pending.turn_index) == col(clock.turn_index),
        ),
    )
    for session_id, day, any_arrived in session.execute(
        sa.select(col(clock.session_id), began, sa.func.max(sa.case((arrived, 1), else_=0)))
        .where(col(clock.session_id).in_(owned))
        .group_by(col(clock.session_id), began)
    ):
        group = counts(day, session_id)
        if any_arrived:
            group.with_requests.add(session_id)

    began = _local_date(col(request.began_at))
    priced = col(request.usd_list).is_not(None)
    for session_id, day, maker, payer, is_priced, reason, requests in session.execute(
        sa.select(col(request.session_id), began, col(request.maker), col(request.payer), priced, col(request.unpriced_reason),
                  sa.func.count())
        .where(col(request.session_id).in_(owned))
        .group_by(col(request.session_id), began, col(request.maker), col(request.payer), priced, col(request.unpriced_reason))
    ):
        group = counts(day, session_id)
        group.with_requests.add(session_id)
        group.requests.add(agent=sessions[session_id].agent, maker=maker, priced=is_priced, reason=reason,
                           payer=payer, requests=requests)

    began = _local_date(col(pending.began_at))
    for session_id, day in session.execute(
        sa.select(col(pending.session_id), began).where(col(pending.session_id).in_(owned)).distinct()
    ):
        counts(day, session_id).with_requests.add(session_id)
    return days


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


@dataclass
class _RuleCounts:
    proposals: int = 0
    decisions: Counter[str] = field(default_factory=Counter)
    autosaves: int = 0
    waits: list[float] = field(default_factory=list)

    def model(self) -> RuleCardCounts:
        return RuleCardCounts(
            proposals=self.proposals, saves=self.decisions["save"], edits=self.decisions["edit"],
            drops=self.decisions["drop"], undos=self.decisions["undo"], autosaves=self.autosaves,
            median_answer_seconds=_median(self.waits),
        )


def _rule_cards(*, session: Session, user_id: str) -> dict[date, RuleCardDay]:
    """Each day's rule cards. The proposals are the items on the cards that
    opened that day, so a proposal of an item already on its turn's draft adds
    none (``rule_proposals._join_card``). An item counts as Anton's lesson when
    its ``learned_by_anton`` is true, and its decisions do too, since the
    decision writer stamps their ``origin`` from the item
    (``rule_decisions._decision_event``)."""
    ask, event = AskRow, FactoryEventRow
    cards: dict[date, _RuleCounts] = defaultdict(_RuleCounts)
    anton: dict[date, _RuleCounts] = defaultdict(_RuleCounts)
    by_harness: dict[date, Counter[str]] = defaultdict(Counter)

    def counts(day: date | str, learned_by_anton: bool) -> _RuleCounts:
        day = day if isinstance(day, date) else date.fromisoformat(day)
        return anton[day] if learned_by_anton else cards[day]

    item = json_array_elements(session, col(ask.rules))
    if on_postgresql(session):
        learned = sa.func.coalesce(item.c.value["learned_by_anton"].as_boolean(), sa.false())
    else:
        learned = sa.func.coalesce(sa.func.json_extract(item.c.value, "$.learned_by_anton"), 0) == 1
    opened = _local_date(col(ask.opened_at))
    for day, harness, is_anton, items in session.execute(
        sa.select(opened, col(ask.harness), learned, sa.func.count())
        .select_from(ask).join(item, sa.true())
        .where(ask.user_id == user_id, ask.kind == "rule_proposal")
        .group_by(opened, col(ask.harness), learned)
    ):
        counts(day, is_anton).proposals += items
        if not is_anton and harness is not None:
            by_harness[date.fromisoformat(day)][harness] += items

    data = col(event.data)
    from_anton = data["origin"].as_string() == "learned_by_anton"
    decision = data["decision"].as_string()
    at = _local_date(col(event.at))
    for day, is_anton, decided, clicks in session.execute(
        sa.select(at, from_anton, decision, sa.func.count())
        .where(event.user_id == user_id, event.kind == "memory.decision")
        .group_by(at, from_anton, decision)
    ):
        counts(day, is_anton).decisions[decided] += clicks
    for day, is_anton, saved in session.execute(
        sa.select(at, from_anton, sa.func.count())
        .where(event.user_id == user_id, event.kind == "memory.proposed", data["result"].as_string() == "saved")
        .group_by(at, from_anton)
    ):
        counts(day, is_anton).autosaves += saved
    # A card's first answer has its shortest wait, since every wait runs from the card's opening.
    ask_id = data["ask_id"].as_string()
    for is_anton, first_at, waited in session.execute(
        sa.select(from_anton, sa.func.min(col(event.at)), sa.func.min(data["waited_seconds"].as_float()))
        .where(event.user_id == user_id, event.kind == "memory.decision", decision != "undo",
               data["waited_seconds"].as_float().is_not(None))
        .group_by(ask_id, from_anton)
    ):
        counts(local_day(first_at), is_anton).waits.append(waited)
    return {
        day: RuleCardDay(cards=cards[day].model(), proposals_by_harness=dict(by_harness[day]),
                         anton_lessons=anton[day].model())
        for day in set(cards) | set(anton)
    }


@dataclass
class _AskCounts:
    """One day's answered next-agent asks by origin (``_next_agent_asks``) and memory level."""

    answered: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    starts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    without_level: int = 0

    def model(self) -> NextAgentDay:
        return NextAgentDay(
            answered_by_level=dict(self.answered["handoff"]), starts_by_level=dict(self.starts["handoff"]),
            coordinator_proposals_answered_by_level=dict(self.answered["coordinator_proposal"]),
            coordinator_proposal_starts_by_level=dict(self.starts["coordinator_proposal"]),
            start_box_starts_by_level=dict(self.starts["start_box"]),
            coordinator_starts_by_level=dict(self.starts["coordinator_start"]),
            starts_under_pressure=sum(
                starts[level] for starts in self.starts.values() for level in ("warning", "critical")
            ),
            answered_without_level=self.without_level,
        )


def _next_agent_asks(*, session: Session, user_id: str) -> dict[date, NextAgentDay]:
    """Each answer stores the level its card showed before it settles: a
    Start's go (``go_records.record_go_in_transaction``), and a Not now or an
    ended card's answer (``handoff_answers``, ``start_box.answer_first_proposal``).

    An ask's origin: a hand-off's ask holds ``handoff``; the Start box's first
    agent and a Project's coordinator Start hold ``start_request_digest``,
    told apart by the proposal's ``flow_agent``, and count their Starts alone;
    a coordinator's proposal names its ``proposed_by_session_id``. A
    coordinator's proposal that a hand-off's Start answered with it
    (``AskRow.go_proposal_ask_id``) counts once, as that hand-off's answer.

    A sub-session's start is no next agent's, so it counts nowhere here.

    A Start counts as one only when it recorded a go, as every Start that
    starts an agent does. An ended card's Start records none: it opens the
    next agent's card, whose own Start starts that agent. A hand-off's or a
    coordinator proposal's go that the go check withdrew, such as one on an
    item that closed before the launch, counts as an answer at its level and
    not as a Start: the withdrawal keeps the ask's answer time and level and
    clears its decision (``ask_broker.finish_in_transaction``). A Start box's
    or a Project's coordinator Start that the go check withdrew counts
    nowhere, since those count only their Starts."""
    ask = AskRow
    linking = aliased(AskRow)
    linked = sa.select(col(linking.go_proposal_ask_id)).where(col(linking.go_proposal_ask_id).is_not(None))
    proposal = col(ask.proposal)
    origin = sa.case(
        (col(ask.note_continuation).is_not(None), "note"),
        (sa.and_(col(ask.start_request_digest).is_not(None), proposal["flow_agent"].as_string() == "coordinator"),
         "coordinator_start"),
        (proposal["flow_agent"].as_string() == "sub_session", "sub_session"),
        (col(ask.start_request_digest).is_not(None), "start_box"),
        (sa.and_(col(ask.handoff).is_(None), proposal["proposed_by_session_id"].as_string().is_not(None)),
         "coordinator_proposal"),
        else_="handoff",
    )
    started = sa.and_(col(ask.decision) == "start", col(ask.go_recorded_at).is_not(None))
    answered = _local_date(col(ask.answered_at))
    days: dict[date, _AskCounts] = defaultdict(_AskCounts)
    for day, came_from, is_start, level, asks in session.execute(
        sa.select(answered, origin, started, col(ask.memory_level), sa.func.count())
        .where(ask.user_id == user_id, ask.kind == "next_agent", col(ask.answered_at).is_not(None),
               col(ask.ask_id).not_in(linked))
        .group_by(answered, origin, started, col(ask.memory_level))
    ):
        if came_from in ("note", "sub_session") or (came_from in ("start_box", "coordinator_start") and not is_start):
            continue
        counts = days[date.fromisoformat(day)]
        if level is None:
            counts.without_level += asks
            continue
        counts.answered[came_from][level] += asks
        if is_start:
            counts.starts[came_from][level] += asks
    return {day: counts.model() for day, counts in days.items()}


def _watchers_stopped(*, session: Session, user_id: str) -> dict[date, int]:
    event = FactoryEventRow
    day = _local_date(col(event.at))
    return {
        date.fromisoformat(at): projects
        for at, projects in session.execute(
            sa.select(day, sa.func.count(sa.distinct(col(event.data)["project_id"].as_string())))
            .where(event.kind == "library.watcher_stopped", event.user_id == user_id)
            .group_by(day)
        )
    }


def percentile(values: Sequence[float], p: float) -> float:
    """The ``p``th percentile, 0 to 100, of ``values``, interpolated linearly
    between the two closest ranks, as ``statistics.quantiles`` with
    ``method="inclusive"`` cuts them. Raises ``ValueError`` for no values."""
    if not values:
        raise ValueError("a percentile needs at least one value")
    if not 0 <= p <= 100:
        raise ValueError("a percentile is between 0 and 100")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


#: How many hook times one fetch from the store holds.
HOOK_TIMES_PER_FETCH = 10_000


def hook_times_query(*, user_id: str) -> sa.Select[Any]:
    """``user_id``'s hook times, each with its local day, harness and kind, a
    kind outside ``HookKind`` read as ``other``. The owner's index
    (``ix_factory_hook_timings_user_received_at``) finds the rows, and SQL sorts
    them into one run per day, harness and kind, each in ascending order."""
    timing = FactoryHookTimingRow
    day = _local_date(col(timing.received_at))
    kind = sa.case((col(timing.kind).in_(sorted(_HOOK_KINDS)), col(timing.kind)), else_=OTHER_HOOK_KIND)
    return (
        sa.select(day, col(timing.harness), kind, col(timing.handling_ms))
        .where(col(timing.user_id) == user_id)
        .order_by(day, col(timing.harness), kind, col(timing.handling_ms))
    )


def _hook_times(*, session: Session, user_id: str) -> dict[date, dict[str, dict[str, HookTimes]]]:
    """``user_id``'s hook times per local day, harness and kind. The read
    holds one run's times at a time (``hook_times_query``), and each
    percentile's sort finds them in order."""
    rows = session.execute(hook_times_query(user_id=user_id).execution_options(yield_per=HOOK_TIMES_PER_FETCH))
    times: dict[date, dict[str, dict[str, HookTimes]]] = defaultdict(lambda: defaultdict(dict))
    for (on, harness, name), run in itertools.groupby(rows, key=operator.itemgetter(0, 1, 2)):
        ordered = [handling_ms for *_, handling_ms in run]
        times[date.fromisoformat(on)][harness][name] = HookTimes(
            hooks=len(ordered), p50_ms=percentile(ordered, 50), p95_ms=percentile(ordered, 95),
        )
    return times


def _harnesses(paths: Iterable[PathDay]) -> list[HarnessDay]:
    agents = {path.launch_path: path.agents for path in paths}
    return [
        HarnessDay(harness=harness, agents=sum(agents.get(path, 0) for path in per),
                   per_path={path: agents.get(path, 0) for path in per})
        for harness, per in ENGINEER_PATHS.items()
    ]


def _day_end(day: date, *, now: datetime) -> datetime:
    """The moment a day's telemetry states are read at: its end, or ``now`` for today."""
    return min(day_start(day + timedelta(days=1)), now)


def _path_days(
    *, counts: dict[LaunchPath, _PathCounts], states: Mapping[SessionMoment, TelemetryState], end: datetime,
) -> list[PathDay]:
    """One day's paths, with each agent's telemetry state at ``end``, the day's end."""
    return [
        PathDay(
            launch_path=path, agents=len(group.agents),
            telemetry_off=sum(states.get(SessionMoment(session_id=agent, at=end)) in TELEMETRY_OFF
                              for agent in group.agents),
            untrusted_hooks=len(group.untrusted),
            no_request_records=len(group.agents - group.with_requests),
            turns=group.turns, turns_with_requests=group.turns_with_requests, incomplete_turns=group.incomplete_turns,
            requests_by_maker=dict(group.requests.by_maker), priced_requests=group.requests.priced,
            unpriced_requests_by_reason=dict(group.requests.unpriced_by_reason),
            anton_requests_by_payer=dict(group.requests.anton_by_payer),
        )
        for path, group in sorted(counts.items())
    ]


def _every_day(*, recorded: set[date], now: datetime) -> list[date]:
    """Every day from the first of ``recorded`` through ``now``'s, or none when nothing is recorded."""
    if not recorded:
        return []
    first, last = min(recorded), max(*recorded, local_day(now))
    return [first + timedelta(days=offset) for offset in range((last - first).days + 1)]


def read_usage_summary(
    *, session: Session, user_id: str, now: datetime, versions: SummaryVersions, cost_lines: CostLines,
) -> UsageSummary:
    """``user_id``'s summary of every local day from the first with a record
    through ``now``'s."""
    if on_postgresql(session):
        # The SQL's days are the sidecar's local days, as Python's are (``_local_date``).
        # tzlocal reads TZ once per process, so a TZ set since then is read here first.
        zone = os.environ.get("TZ", "").removeprefix(":") or tzlocal.get_localzone_name()
        session.execute(sa.text("SELECT set_config('TimeZone', :zone, true)"), {"zone": zone})
    sessions = owned_sessions(session=session, user_id=user_id)
    paths = _path_counts(session=session, user_id=user_id, sessions=sessions)
    # One read takes every day's agents' states, each at its own day's end.
    states = telemetry_states_at(session=session, moments=[
        SessionMoment(session_id=agent, at=_day_end(day, now=now))
        for day, groups in paths.items() for group in groups.values() for agent in group.agents
    ])
    rules = _rule_cards(session=session, user_id=user_id)
    asks = _next_agent_asks(session=session, user_id=user_id)
    watchers = _watchers_stopped(session=session, user_id=user_id)
    hooks = _hook_times(session=session, user_id=user_id)
    no_rules = RuleCardCounts(
        proposals=0, saves=0, edits=0, drops=0, undos=0, autosaves=0, median_answer_seconds=None,
    )
    days = []
    for day in _every_day(recorded=set(paths) | set(rules) | set(asks) | set(watchers) | set(hooks), now=now):
        path_days = _path_days(counts=paths.get(day, {}), states=states, end=_day_end(day, now=now))
        days.append(SummaryDay(
            date=day, paths=path_days, harnesses=_harnesses(path_days),
            rule_cards=rules.get(day) or RuleCardDay(cards=no_rules, proposals_by_harness={}, anton_lessons=no_rules),
            next_agent_asks=asks.get(day) or _AskCounts().model(),
            library_watchers_stopped=watchers.get(day, 0), hook_times=hooks.get(day, {}),
        ))
    offset = now.astimezone().utcoffset() or timedelta()
    return UsageSummary(
        exported_at=now, utc_offset_minutes=int(offset.total_seconds() // 60), versions=versions, days=days,
        cost_lines=cost_lines,
    )


def summary_file_stem(*, now: datetime) -> str:
    return f"factory-usage-summary-{local_day(now).isoformat()}"


def usage_summary_zip(summary: UsageSummary) -> bytes:
    """The .zip that holds the summary as its one JSON file."""
    stem = summary_file_stem(now=summary.exported_at)
    body = json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=False).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{stem}.json", body)
    return buffer.getvalue()
