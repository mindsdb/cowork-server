"""The usage summary: every local day's counts of one person's Factory records,
and each work item's cost line, in one typed file the person sends by choice.

The summary holds counts, times, versions and the cost lines alone. No field
takes free text: each count's key is a literal, a hook kind must look like a
hook event's name, and a window's version must look like a version, so no
prompt, reply, title, branch, path, session id or user id can reach the file.
A repository and a ticket show only inside a cost line, which
``work_item_cost`` builds without text of its own.

A day is the sidecar's local calendar day. Each read is set-based, never one
per session; the telemetry states run once per day, so a day's count of agents
with telemetry off reads the same states Factory health shows.
"""

import io
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Literal

import sqlalchemy as sa
from pydantic import AwareDatetime, BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt, StringConstraints
from sqlmodel import Session, col

from cowork.factory.ask_records import Harness
from cowork.factory.cost_line_contracts import CostLines
from cowork.factory.coverage import ENGINEER_PATHS, TELEMETRY_OFF, launch_path, telemetry_states
from cowork.factory.events import MemoryLevel
from cowork.factory.hook_timings import percentile
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryHookTimingRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordRow,
)
from cowork.factory.prices import UnpricedReason
from cowork.factory.schemas import AntonPayer, EngineerHarness, LaunchPath, Maker

#: The usage summary route, under the factory router.
FACTORY_USAGE_SUMMARY_PATH = "/usage-summary"

#: A version the window read: digits and dots, with an optional pre-release
#: or build tail, such as ``2.1.322`` or ``0.170.0-alpha.3``.
VERSION_PATTERN = r"^\d{1,6}(\.\d{1,6}){0,3}([-+][0-9A-Za-z.]{1,24})?$"
Version = Annotated[str, StringConstraints(pattern=VERSION_PATTERN)]
#: A hook event's name, such as ``PreToolUse``. Anything else counts as ``other``.
HOOK_KIND_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,47}$"
HookKind = Annotated[str, StringConstraints(pattern=HOOK_KIND_PATTERN)]
OTHER_HOOK_KIND = "other"
#: A full or short commit SHA.
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{7,64}$")]
ApiMarker = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]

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

    #: The sidecar checkout's commit, or None outside a checkout.
    server_commit: Commit | None
    #: ``factory_api_digest`` of ``api_markers``.
    api_digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{12}$")]
    api_markers: list[ApiMarker]
    #: The installed anton-agent, or None when it's missing or too old.
    anton: Version | None
    #: The ones only the window reads, kept when each looks like a version.
    app: Version | None
    claude: Version | None
    codex: Version | None


class PathDay(_Fields):
    """One launch path's agents and records on one day."""

    launch_path: LaunchPath
    #: Agents launched that day, or with a turn that began that day.
    agents: NonNegativeInt
    #: Of ``agents``, those whose telemetry state at the day's end, or at the
    #: export for today, is off or not arriving (``coverage.TELEMETRY_OFF``).
    telemetry_off: NonNegativeInt
    #: Of ``agents``, those that waited on Cowork's hooks being trusted that day.
    untrusted_hooks: NonNegativeInt
    #: Of ``agents``, those with no request record that began that day.
    no_request_records: NonNegativeInt
    #: Turns that began that day: complete ones, those of them with a request
    #: record, and incomplete ones apart.
    turns: NonNegativeInt
    turns_with_requests: NonNegativeInt
    incomplete_turns: NonNegativeInt
    #: Requests that began that day.
    requests_by_maker: dict[Maker, NonNegativeInt]
    priced_requests: NonNegativeInt
    unpriced_requests_by_reason: dict[UnpricedReason, NonNegativeInt]
    anton_requests_by_payer: dict[AntonPayer, NonNegativeInt]


class HarnessDay(_Fields):
    """One harness's agents on one day, with Codex counted once and per path."""

    harness: EngineerHarness
    agents: NonNegativeInt
    per_path: dict[LaunchPath, NonNegativeInt]


class RuleCardCounts(_Fields):
    #: Rule items that went onto a card (``memory.proposed`` result ``pending``).
    proposals: NonNegativeInt
    saves: NonNegativeInt
    edits: NonNegativeInt
    drops: NonNegativeInt
    undos: NonNegativeInt
    #: The median wait from a card's opening to its save, edit or drop.
    median_answer_seconds: NonNegativeFloat | None


class RuleCardDay(_Fields):
    """One day's rule cards: the agents' proposals, and Anton's lessons apart."""

    cards: RuleCardCounts
    proposals_by_harness: dict[Harness, NonNegativeInt]
    anton_lessons: RuleCardCounts


class NextAgentDay(_Fields):
    """One day's answered next-agent asks, by the memory level each showed."""

    #: A hand-off's next-agent asks, answered that day.
    answered_by_level: dict[MemoryLevel, NonNegativeInt]
    #: Of those, the ones answered Start.
    starts_by_level: dict[MemoryLevel, NonNegativeInt]
    #: The Start box's first agents started that day.
    start_box_starts_by_level: dict[MemoryLevel, NonNegativeInt]
    #: Every Start that day, hand-off or Start box, at warning or critical.
    starts_under_pressure: NonNegativeInt


class HookTimes(_Fields):
    """One hook kind's handling time on one day, in milliseconds."""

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
    hook_times: dict[HookKind, HookTimes]


class UsageSummary(_Fields):
    """The file's one JSON member. ``cost_lines`` is what ``work-items --json``
    prints, so ``cost-per-task --lines`` reads the file as saved."""

    schema_version: Literal[1] = 1
    exported_at: AwareDatetime
    #: The sidecar's offset from UTC at the export, in minutes.
    utc_offset_minutes: int
    versions: SummaryVersions
    #: Every local day with a record, oldest first.
    days: list[SummaryDay]
    cost_lines: CostLines


def local_day(moment: datetime) -> date:
    return moment.astimezone().date()


def _day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time()).astimezone(UTC)
    return start, datetime.combine(day + timedelta(days=1), time()).astimezone(UTC)


@dataclass
class _PathCounts:
    agents: set[str] = field(default_factory=set)
    turns: int = 0
    turns_with_requests: int = 0
    incomplete_turns: int = 0
    with_requests: set[str] = field(default_factory=set)
    requests_by_maker: Counter[str] = field(default_factory=Counter)
    priced_requests: int = 0
    unpriced_requests_by_reason: Counter[str] = field(default_factory=Counter)
    anton_requests_by_payer: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class _Agent:
    agent: Harness
    launch_path: LaunchPath


def _agents(*, session: Session, user_id: str) -> dict[str, _Agent]:
    record = FactorySessionRecordRow
    return {
        row.session_id: _Agent(agent=row.agent, launch_path=launch_path(agent=row.agent, launch=row.launch))
        for row in session.execute(
            sa.select(record.session_id, record.agent, record.launch).where(record.user_id == user_id)
        )
    }


def _path_counts(
    *, session: Session, user_id: str, agents: dict[str, _Agent],
) -> dict[date, dict[LaunchPath, _PathCounts]]:
    days: dict[date, dict[LaunchPath, _PathCounts]] = defaultdict(lambda: defaultdict(_PathCounts))
    event, record, turn, request = FactoryEventRow, FactorySessionRecordRow, FactoryTurnRecordRow, FactoryRequestRecordRow

    for session_id, at in session.execute(
        sa.select(col(event.session_id), col(event.at))
        .where(event.kind == "session.launching", event.source == "launcher", event.user_id == user_id,
               col(event.session_id).in_(sa.select(record.session_id).where(record.user_id == user_id)))
    ):
        days[local_day(at)][agents[session_id].launch_path].agents.add(session_id)

    has_request = sa.exists().where(
        col(request.session_id) == col(turn.session_id), col(request.turn_index) == col(turn.turn_index),
    )
    for session_id, began_at, complete, with_requests in session.execute(
        sa.select(col(turn.session_id), col(turn.began_at), col(turn.complete), has_request)
        .join(record, col(record.session_id) == col(turn.session_id))
        .where(record.user_id == user_id)
    ):
        counts = days[local_day(began_at)][agents[session_id].launch_path]
        counts.agents.add(session_id)
        if not complete:
            counts.incomplete_turns += 1
            continue
        counts.turns += 1
        counts.turns_with_requests += bool(with_requests)

    for session_id, began_at, maker, usd_list, reason in session.execute(
        sa.select(col(request.session_id), col(request.began_at), col(request.maker), col(request.usd_list),
                  col(request.unpriced_reason))
        .join(record, col(record.session_id) == col(request.session_id))
        .where(record.user_id == user_id)
    ):
        owner = agents[session_id]
        counts = days[local_day(began_at)][owner.launch_path]
        counts.with_requests.add(session_id)
        counts.requests_by_maker[maker] += 1
        if usd_list is None:
            counts.unpriced_requests_by_reason[reason] += 1
        else:
            counts.priced_requests += 1
        if owner.agent == "anton":
            # An Anton launch records no MindsHub-or-key choice: every Anton agent runs on MindsHub today.
            counts.anton_requests_by_payer["mindshub"] += 1
    return days


def _untrusted(*, session: Session, user_id: str) -> dict[date, set[str]]:
    event = FactoryEventRow
    days: dict[date, set[str]] = defaultdict(set)
    for session_id, at in session.execute(
        sa.select(col(event.session_id), col(event.at)).where(
            event.user_id == user_id, col(event.session_id).is_not(None),
            sa.or_(
                event.kind == "session.trust_pending",
                sa.and_(event.kind == "adapter.degraded",
                        col(event.data)["reason"].as_string().in_(UNTRUSTED_HOOK_REASONS)),
            ),
        )
    ):
        days[local_day(at)].add(session_id)
    return days


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


@dataclass
class _RuleCounts:
    proposals: int = 0
    decisions: Counter[str] = field(default_factory=Counter)
    waits: list[float] = field(default_factory=list)

    def model(self) -> RuleCardCounts:
        return RuleCardCounts(
            proposals=self.proposals, saves=self.decisions["save"], edits=self.decisions["edit"],
            drops=self.decisions["drop"], undos=self.decisions["undo"], median_answer_seconds=_median(self.waits),
        )


def _rule_cards(*, session: Session, user_id: str) -> dict[date, RuleCardDay]:
    event = FactoryEventRow
    cards: dict[date, _RuleCounts] = defaultdict(_RuleCounts)
    anton: dict[date, _RuleCounts] = defaultdict(_RuleCounts)
    by_harness: dict[date, Counter[str]] = defaultdict(Counter)
    data = col(event.data)
    for kind, at, harness, origin, result, decision, waited in session.execute(
        sa.select(
            col(event.kind), col(event.at), col(event.harness), data["origin"].as_string(), data["result"].as_string(),
            data["decision"].as_string(), data["waited_seconds"].as_float(),
        ).where(event.user_id == user_id, col(event.kind).in_(("memory.proposed", "memory.decision")))
    ):
        day = local_day(at)
        counts = anton[day] if origin == "learned_by_anton" else cards[day]
        if kind == "memory.proposed":
            if result == "pending":
                counts.proposals += 1
                if origin != "learned_by_anton" and harness is not None:
                    by_harness[day][harness] += 1
            continue
        counts.decisions[decision] += 1
        if decision != "undo" and waited is not None:
            counts.waits.append(waited)
    return {
        day: RuleCardDay(cards=cards[day].model(), proposals_by_harness=dict(by_harness[day]),
                         anton_lessons=anton[day].model())
        for day in set(cards) | set(anton)
    }


@dataclass
class _AskCounts:
    answered: Counter[str] = field(default_factory=Counter)
    starts: Counter[str] = field(default_factory=Counter)
    start_box: Counter[str] = field(default_factory=Counter)


def _next_agent_asks(*, session: Session, user_id: str) -> dict[date, NextAgentDay]:
    ask = AskRow
    days: dict[date, _AskCounts] = defaultdict(_AskCounts)
    for answered_at, level, decision, from_start_box in session.execute(
        sa.select(col(ask.answered_at), col(ask.memory_level), col(ask.decision),
                  col(ask.start_request_digest).is_not(None))
        .where(ask.user_id == user_id, ask.kind == "next_agent", col(ask.answered_at).is_not(None),
               col(ask.memory_level).is_not(None))
    ):
        counts = days[local_day(answered_at)]
        if from_start_box:
            if decision == "start":
                counts.start_box[level] += 1
            continue
        counts.answered[level] += 1
        if decision == "start":
            counts.starts[level] += 1
    return {
        day: NextAgentDay(
            answered_by_level=dict(counts.answered), starts_by_level=dict(counts.starts),
            start_box_starts_by_level=dict(counts.start_box),
            starts_under_pressure=sum(
                counts.starts[level] + counts.start_box[level] for level in ("warning", "critical")
            ),
        )
        for day, counts in days.items()
    }


def _watchers_stopped(*, session: Session, user_id: str) -> dict[date, int]:
    event = FactoryEventRow
    projects: dict[date, set[str]] = defaultdict(set)
    for at, project_id in session.execute(
        sa.select(col(event.at), col(event.data)["project_id"].as_string())
        .where(event.kind == "library.watcher_stopped", event.user_id == user_id)
    ):
        projects[local_day(at)].add(project_id)
    return {day: len(ids) for day, ids in projects.items()}


def _hook_times(*, session: Session) -> dict[date, dict[str, HookTimes]]:
    """The hook timings carry no session or user: every hook this laptop's sidecar answered."""
    timing = FactoryHookTimingRow
    samples: dict[date, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for received_at, kind, handling_ms in session.execute(
        sa.select(col(timing.received_at), col(timing.kind), col(timing.handling_ms))
    ):
        name = kind if re.fullmatch(HOOK_KIND_PATTERN, kind) else OTHER_HOOK_KIND
        samples[local_day(received_at)][name].append(handling_ms)
    return {
        day: {
            kind: HookTimes(hooks=len(values), p50_ms=percentile(values, 50), p95_ms=percentile(values, 95))
            for kind, values in sorted(kinds.items())
        }
        for day, kinds in samples.items()
    }


def _harnesses(paths: Iterable[PathDay]) -> list[HarnessDay]:
    agents = {path.launch_path: path.agents for path in paths}
    return [
        HarnessDay(harness=harness, agents=sum(agents.get(path, 0) for path in per),
                   per_path={path: agents.get(path, 0) for path in per})
        for harness, per in ENGINEER_PATHS.items()
    ]


def _path_days(
    *, session: Session, day: date, counts: dict[LaunchPath, _PathCounts], untrusted: Collection[str], now: datetime,
) -> list[PathDay]:
    """One day's paths. The telemetry states run as of the day's end, or now for today."""
    ids = set().union(*(path.agents for path in counts.values()))
    states = telemetry_states(session=session, session_ids=ids, now=min(_day_bounds(day)[1], now))
    return [
        PathDay(
            launch_path=path, agents=len(group.agents),
            telemetry_off=sum(states.get(agent) in TELEMETRY_OFF for agent in group.agents),
            untrusted_hooks=len(group.agents & set(untrusted)),
            no_request_records=len(group.agents - group.with_requests),
            turns=group.turns, turns_with_requests=group.turns_with_requests, incomplete_turns=group.incomplete_turns,
            requests_by_maker=dict(group.requests_by_maker), priced_requests=group.priced_requests,
            unpriced_requests_by_reason=dict(group.unpriced_requests_by_reason),
            anton_requests_by_payer=dict(group.anton_requests_by_payer),
        )
        for path, group in sorted(counts.items())
    ]


def read_usage_summary(
    *, session: Session, user_id: str, now: datetime, versions: SummaryVersions, cost_lines: CostLines,
) -> UsageSummary:
    """``user_id``'s summary of every local day up to ``now``. The hook times
    count every hook the sidecar answered, since they carry no user."""
    agents = _agents(session=session, user_id=user_id)
    paths = _path_counts(session=session, user_id=user_id, agents=agents)
    untrusted = _untrusted(session=session, user_id=user_id)
    rules = _rule_cards(session=session, user_id=user_id)
    asks = _next_agent_asks(session=session, user_id=user_id)
    watchers = _watchers_stopped(session=session, user_id=user_id)
    hooks = _hook_times(session=session)
    no_rules = RuleCardCounts(proposals=0, saves=0, edits=0, drops=0, undos=0, median_answer_seconds=None)
    days = []
    for day in sorted(set(paths) | set(rules) | set(asks) | set(watchers) | set(hooks)):
        path_days = _path_days(session=session, day=day, counts=paths.get(day, {}), untrusted=untrusted.get(day, ()),
                               now=now)
        days.append(SummaryDay(
            date=day, paths=path_days, harnesses=_harnesses(path_days),
            rule_cards=rules.get(day) or RuleCardDay(cards=no_rules, proposals_by_harness={}, anton_lessons=no_rules),
            next_agent_asks=asks.get(day) or NextAgentDay(
                answered_by_level={}, starts_by_level={}, start_box_starts_by_level={}, starts_under_pressure=0,
            ),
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
