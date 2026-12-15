"""What Cowork sees of each agent: the coverage query Factory health shows,
each open session's share of turns with a hook event, and each session's
telemetry state, which the Agents list's cost and the usage summary read too.

Each part is a few set-based queries, never one per session.
"""

from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import batched
from typing import Any

import sqlalchemy as sa
from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.factory.ask_records import Harness
from cowork.factory.codex_health import gap_expired
from cowork.factory.events import LaunchPick
from cowork.factory.models import (
    FactoryCodexTelemetryGap,
    FactoryEventRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordRow,
    MeasurementClock,
    PendingMeasurement,
    UTCDateTime,
)
from cowork.factory.prices import UnpricedReason
from cowork.factory.schemas import (
    AntonPayer,
    CountedUnpricedReason,
    CoverageGroup,
    EngineerCount,
    EngineerHarness,
    FactoryCoverage,
    LaunchPath,
    SessionCoverage,
    TelemetryState,
)
# The open-launch query takes a project; Factory health reads every project of the signed-in account.
from cowork.factory.session_launches import _open_launches

#: How long a request record may take to reach a turn after the turn ends:
#: the request writer settles a turn's requests this long after its end
#: (``measurement_timing.SETTLE_DELAY``). A Claude Code turn that ended longer
#: ago with no request record, settled or waiting, reads ``off_nothing_arriving``.
NOTHING_ARRIVING_AFTER = timedelta(seconds=30)

#: The telemetry states whose agents' requests can be missing from the
#: records: the coverage route shows them, and the usage summary counts them as
#: telemetry off. Which of them hide an agent's cost on the Agents list is
#: ``TelemetryReading.cost_unavailable``'s rule.
TELEMETRY_OFF: frozenset[TelemetryState] = frozenset({"off_user_exporter", "off_nothing_arriving", "codex_not_arriving"})

#: The launch paths each harness counts its engineers over.
ENGINEER_PATHS: dict[EngineerHarness, tuple[LaunchPath, ...]] = {
    "claude_code": ("claude_own_login", "claude_mindshub"),
    "codex": ("codex_tab", "codex_engine"),
    "anton": ("anton",),
}

#: The most session moments one read of the newest turns binds. Each takes
#: four SQL parameters, so a long history stays under SQLite's limit.
_MOMENTS_PER_READ = 200


_UNPRICED_REASON: TypeAdapter[UnpricedReason] = TypeAdapter(UnpricedReason)


def counted_unpriced_reason(reason: str | None) -> CountedUnpricedReason:
    """A stored ``unpriced_reason`` as the coverage groups and the usage
    summary count it: the reason itself when the pricing gives it, else
    ``unknown``. A NULL reason, which a rollback through ``c6835d42ea91``
    leaves on its proxy misses, reads ``unknown`` too, so no stored row can
    fail either body."""
    try:
        return _UNPRICED_REASON.validate_python(reason)
    except ValidationError:
        return "unknown"


def anton_payer(agent: Harness) -> AntonPayer | None:
    """Who pays for an agent's requests when it is an Anton agent, else None.
    An Anton launch records no MindsHub-or-key choice, so every Anton agent's
    requests count under ``mindshub`` until key-paid calls are recorded."""
    return "mindshub" if agent == "anton" else None


@dataclass
class RequestTally:
    """Requests as the coverage groups and the usage summary's days count them:
    by maker, priced, unpriced by ``counted_unpriced_reason``, and an Anton
    agent's by ``anton_payer``. Both read through ``add``, so their counts can't
    drift apart."""

    by_maker: Counter[str] = field(default_factory=Counter)
    priced: int = 0
    unpriced_by_reason: Counter[str] = field(default_factory=Counter)
    anton_by_payer: Counter[str] = field(default_factory=Counter)

    def add(self, *, agent: Harness, maker: str, priced: bool, reason: str | None, requests: int) -> None:
        """Count ``requests`` of ``agent``'s by ``maker``. ``priced`` is whether
        they have a list price (``usd_list`` set); ``reason`` is their stored
        ``unpriced_reason``."""
        self.by_maker[maker] += requests
        if priced:
            self.priced += requests
        else:
            self.unpriced_by_reason[counted_unpriced_reason(reason)] += requests
        payer = anton_payer(agent)
        if payer is not None:
            self.anton_by_payer[payer] += requests


def launch_path(*, agent: Harness, launch: dict[str, Any]) -> LaunchPath:
    """The launch path of a session record's ``agent`` and ``launch``.

    A Claude Code launch with no ``launch_mode`` ran on the user's own sign-in,
    as a resume reads it (``session_launches.hosted_launch_mode``): the
    MindsHub path always records its mode.
    """
    if agent != "claude_code":
        return agent
    mode = LaunchPick.model_validate(launch).launched.launch_mode
    return "claude_mindshub" if mode == "mindshub" else "claude_own_login"


@dataclass(frozen=True)
class SessionKey:
    """What the coverage groups and the usage summary's days read of one session record."""

    agent: Harness
    launch_path: LaunchPath
    harness_version: str | None
    user_id: str


def owned_sessions(*, session: Session, user_id: str) -> dict[str, SessionKey]:
    """Each of ``user_id``'s session records by its session id."""
    record = FactorySessionRecordRow
    return {
        row.session_id: SessionKey(
            agent=row.agent, launch_path=launch_path(agent=row.agent, launch=row.launch),
            harness_version=row.harness_version, user_id=row.user_id,
        )
        for row in session.execute(
            sa.select(record.session_id, record.agent, record.launch, record.harness_version, record.user_id)
            .where(record.user_id == user_id)
        )
    }


def first_launches(*, session_ids: Collection[str] | sa.Select) -> sa.Select:
    """The first launcher launch of each of ``session_ids`` (a collection or a
    select of them), as ``session_id`` and ``at``.

    A later launch of the same session, such as desktop main's restore at
    Cowork's start, a Resume, a reopen or a Codex tab's Start again after its
    trust step, starts no new agent. So a count of the agents launched in a
    span counts each agent's first launch alone.
    """
    event = FactoryEventRow
    first = (
        sa.select(sa.func.min(col(event.seq)))
        .where(col(event.session_id).in_(session_ids), event.kind == "session.launching", event.source == "launcher")
        .group_by(col(event.session_id))
    )
    return sa.select(col(event.session_id), col(event.at)).where(col(event.seq).in_(first))


@dataclass(frozen=True)
class SessionMoment:
    """One session at one moment, whose telemetry state ``telemetry_states_at`` reads."""

    session_id: str
    at: datetime


@dataclass(frozen=True)
class TelemetryReading:
    """A session's telemetry state at one moment, and whether the Agents list
    reads its cost as unavailable then."""

    state: TelemetryState
    #: True when the agent's launch left Cowork's telemetry out
    #: (``off_user_exporter``, or ``codex_not_arriving`` on a Codex tab's
    #: ``user_exporter`` launch), or when no request record reached its
    #: launch's newest turn (``off_nothing_arriving``). A Codex tab whose
    #: telemetry stopped arriving on Cowork's own exporter reads
    #: ``codex_not_arriving`` but keeps its settled spend in view, beside its
    #: row's ``codex_telemetry_missing`` warning.
    cost_unavailable: bool


@dataclass(frozen=True)
class _Launch:
    seq: int
    at: datetime
    harness: str | None
    telemetry: str | None


@dataclass(frozen=True)
class _LaunchedMoment:
    """A Claude Code session's moment, with the time of its newest launch by then."""

    moment: SessionMoment
    launched_at: datetime


def telemetry_states_at(
    *, session: Session, moments: Collection[SessionMoment],
) -> dict[SessionMoment, TelemetryState]:
    """The telemetry state of each moment's session at that moment, as
    ``telemetry_readings_at`` reads it; a session with no launch by then has none."""
    return {moment: reading.state for moment, reading in telemetry_readings_at(session=session, moments=moments).items()}


def telemetry_readings_at(
    *, session: Session, moments: Collection[SessionMoment],
) -> dict[SessionMoment, TelemetryReading]:
    """The telemetry reading of each moment's session at that moment; a session
    with no launch by then has none.

    The session's newest launcher launch at or before the moment, the one with
    the highest ``seq``, decides, as the OTLP receiver reads the newest launch.
    A Claude Code session reads ``off_user_exporter`` when that launch recorded
    ``telemetry`` ``user_exporter``, else ``off_nothing_arriving`` when that
    launch's newest turn that ended over ``NOTHING_ARRIVING_AFTER`` before the
    moment has no request record, settled or waiting (``_nothing_arriving``),
    else ``on``. A Codex tab reads
    ``codex_not_arriving`` when that launch recorded ``user_exporter``, since
    Codex then sends Cowork no telemetry, or when a request its hooks saw on
    that launch still had no telemetry by the moment
    (``codex_health.gap_expired``), else ``on``. Code
    mode's Codex engine and Anton read ``not_used``: their requests reach the
    records through Cowork's proxy and Anton's sink.

    The coverage route, the Agents list's ``cost_unavailable``, today's count of
    agents with no cost and the usage summary's days all read here, so the
    route and the file can't disagree on a state. It reads the launches, the
    Codex gaps and the newest turns once for all the moments.
    """
    if not moments:
        return {}
    event, gap_row = FactoryEventRow, FactoryCodexTelemetryGap
    session_ids = sorted({moment.session_id for moment in moments})
    launches: dict[str, list[_Launch]] = defaultdict(list)
    for session_id, seq, at, harness, telemetry in session.execute(
        sa.select(col(event.session_id), col(event.seq), col(event.at), col(event.harness),
                  col(event.data)["telemetry"].as_string())
        .where(col(event.session_id).in_(session_ids), event.kind == "session.launching", event.source == "launcher")
        .order_by(col(event.seq))
    ):
        launches[session_id].append(_Launch(seq=seq, at=at, harness=harness, telemetry=telemetry))
    gaps = {
        gap.session_id: gap for gap in session.exec(select(gap_row).where(col(gap_row.session_id).in_(session_ids)))
    }
    readings: dict[SessionMoment, TelemetryReading] = {}
    claude_on: list[_LaunchedMoment] = []
    for moment in moments:
        newest = next((launch for launch in reversed(launches[moment.session_id]) if launch.at <= moment.at), None)
        if newest is None:
            continue
        exporter = newest.telemetry == "user_exporter"
        match newest.harness:
            case "claude_code" if exporter:
                readings[moment] = TelemetryReading(state="off_user_exporter", cost_unavailable=True)
            case "claude_code":
                readings[moment] = TelemetryReading(state="on", cost_unavailable=False)
                claude_on.append(_LaunchedMoment(moment=moment, launched_at=newest.at))
            case "codex_tab":
                gap = gaps.get(moment.session_id)
                missing = gap is not None and gap_expired(gap, launch_seq=newest.seq, now=moment.at)
                readings[moment] = TelemetryReading(
                    state="codex_not_arriving" if exporter or missing else "on", cost_unavailable=exporter,
                )
            case _:
                readings[moment] = TelemetryReading(state="not_used", cost_unavailable=False)
    for moment in _nothing_arriving(session=session, moments=claude_on):
        readings[moment] = TelemetryReading(state="off_nothing_arriving", cost_unavailable=True)
    return readings


def telemetry_states(*, session: Session, session_ids: Collection[str], now: datetime) -> dict[str, TelemetryState]:
    """Each launched session's telemetry state at ``now``, as
    ``telemetry_readings_at`` reads it; a session with no launch has none."""
    return {
        session_id: reading.state
        for session_id, reading in telemetry_readings(session=session, session_ids=session_ids, now=now).items()
    }


def telemetry_readings(
    *, session: Session, session_ids: Collection[str], now: datetime,
) -> dict[str, TelemetryReading]:
    """Each launched session's telemetry reading at ``now``; a session with no launch has none."""
    readings = telemetry_readings_at(
        session=session, moments=[SessionMoment(session_id=session_id, at=now) for session_id in session_ids],
    )
    return {moment.session_id: reading for moment, reading in readings.items()}


def _nothing_arriving(*, session: Session, moments: list[_LaunchedMoment]) -> set[SessionMoment]:
    """Of ``moments``, those at which the newest turn of the session's launch
    that ended over ``NOTHING_ARRIVING_AFTER`` earlier has no request record,
    settled or waiting to settle.

    Only the launch's own turns count, those that began at or after it, so a
    relaunch on Cowork's telemetry reads ``on`` until one of its own turns goes
    silent. A launch closes the clocks of the session's earlier turns
    (``measurement_timing.observe_event``), so no turn spans two launches.

    A turn the user interrupted with no request record is passed over: an
    interrupt in a turn's first seconds often comes before the harness sends
    any request, so that turn says nothing about the telemetry.

    Each read joins the turns to a list of the moments asked, so each moment
    finds its own newest turn, and only that turn's requests are looked up.
    """
    turn, request, pending = FactoryTurnRecordRow, FactoryRequestRecordRow, PendingMeasurement
    silent: set[SessionMoment] = set()
    for chunk in batched(moments, _MOMENTS_PER_READ):
        rows = [
            (i, launched.moment.session_id, launched.moment.at - NOTHING_ARRIVING_AFTER, launched.launched_at)
            for i, launched in enumerate(chunk)
        ]
        asked = sa.values(
            sa.column("i", sa.Integer), sa.column("session_id", sa.String), sa.column("ended_before", UTCDateTime),
            sa.column("launched_at", UTCDateTime), name="asked",
        ).data(rows).cte("asked")
        turn_recorded = sa.exists().where(
            col(request.session_id) == col(turn.session_id), col(request.turn_index) == col(turn.turn_index),
        ).correlate(turn)
        turn_waiting = sa.exists().where(
            col(pending.session_id) == col(turn.session_id), col(pending.turn_index) == col(turn.turn_index),
        ).correlate(turn)
        newest = (
            sa.select(asked.c.i, asked.c.session_id, sa.func.max(col(turn.turn_index)).label("turn_index"))
            .join(turn, sa.and_(
                col(turn.session_id) == asked.c.session_id, col(turn.began_at) >= asked.c.launched_at,
                col(turn.ended_at) < asked.c.ended_before,
                sa.or_(sa.not_(col(turn.interrupted)), turn_recorded, turn_waiting),
            ))
            .group_by(asked.c.i, asked.c.session_id)
            .subquery()
        )
        recorded = sa.exists().where(
            col(request.session_id) == newest.c.session_id, col(request.turn_index) == newest.c.turn_index,
        )
        waiting = sa.exists().where(
            col(pending.session_id) == newest.c.session_id, col(pending.turn_index) == newest.c.turn_index,
        )
        silent.update(
            chunk[i].moment for i in session.execute(sa.select(newest.c.i).where(~recorded, ~waiting)).scalars()
        )
    return silent


@dataclass
class _GroupCounts:
    turns: int = 0
    turns_with_requests: int = 0
    incomplete_turns: int = 0
    requests: RequestTally = field(default_factory=RequestTally)


@dataclass(frozen=True)
class _GroupKey:
    """One coverage group: a session's key and a turn source."""

    session: SessionKey
    source: str

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.session.agent, self.session.launch_path, self.session.harness_version or "",
                self.session.user_id, self.source)


def read_factory_coverage(*, session: Session, user_id: str, now: datetime) -> FactoryCoverage:
    """The coverage of ``user_id``'s records, as of ``now``.

    The groups and the engineers count every session record of the user, and
    the sessions list each of the user's open launches, in every project. The
    groups keep ``user_id``, a per-person cut that finds whose telemetry is
    missing; another account's records on this laptop show to no one but it.

    A request counts under its turn's source: the turn record's, or, while
    its turn still runs, the turn's open clock's, so a running turn's settled
    requests count as the usage summary counts them. A request with no turn,
    such as a Codex observation the receiver settled with none, has no turn
    source, so it counts in no group; the usage summary's days count it.
    """
    record, turn, request, clock = (
        FactorySessionRecordRow, FactoryTurnRecordRow, FactoryRequestRecordRow, MeasurementClock,
    )
    sessions = owned_sessions(session=session, user_id=user_id)
    counts: dict[_GroupKey, _GroupCounts] = defaultdict(_GroupCounts)

    complete = col(turn.complete)
    has_request = sa.exists().where(
        col(request.session_id) == col(turn.session_id), col(request.turn_index) == col(turn.turn_index),
    )
    for session_id, source, turns, with_requests, incomplete in session.execute(
        sa.select(
            col(turn.session_id), col(turn.source),
            sa.func.sum(sa.case((complete, 1), else_=0)),
            sa.func.sum(sa.case((sa.and_(complete, has_request), 1), else_=0)),
            sa.func.sum(sa.case((complete, 0), else_=1)),
        )
        .join(record, col(record.session_id) == col(turn.session_id))
        .where(record.user_id == user_id)
        .group_by(col(turn.session_id), col(turn.source))
    ):
        group = counts[_GroupKey(session=sessions[session_id], source=source)]
        group.turns += turns
        group.turns_with_requests += with_requests
        group.incomplete_turns += incomplete

    priced = col(request.usd_list).is_not(None)
    source = sa.func.coalesce(col(turn.source), col(clock.source))
    for session_id, turn_source, maker, is_priced, reason, requests in session.execute(
        sa.select(col(request.session_id), source, col(request.maker), priced, col(request.unpriced_reason),
                  sa.func.count())
        .select_from(request)
        .outerjoin(turn, sa.and_(
            col(turn.session_id) == col(request.session_id), col(turn.turn_index) == col(request.turn_index),
        ))
        .outerjoin(clock, sa.and_(
            col(clock.session_id) == col(request.session_id), col(clock.turn_index) == col(request.turn_index),
        ))
        .join(record, col(record.session_id) == col(request.session_id))
        .where(record.user_id == user_id, source.is_not(None))
        .group_by(col(request.session_id), source, col(request.maker), priced, col(request.unpriced_reason))
    ):
        key = sessions[session_id]
        group = counts[_GroupKey(session=key, source=turn_source)]
        group.requests.add(agent=key.agent, maker=maker, priced=is_priced, reason=reason, requests=requests)

    groups = [
        CoverageGroup(
            agent=key.session.agent, launch_path=key.session.launch_path,
            harness_version=key.session.harness_version, user_id=key.session.user_id, source=key.source,
            turns=counts[key].turns, turns_with_requests=counts[key].turns_with_requests,
            incomplete_turns=counts[key].incomplete_turns,
            requests_by_maker=dict(counts[key].requests.by_maker), priced_requests=counts[key].requests.priced,
            unpriced_requests_by_reason=dict(counts[key].requests.unpriced_by_reason),
            anton_requests_by_payer=dict(counts[key].requests.anton_by_payer),
        )
        for key in sorted(counts, key=_GroupKey.sort_key)
    ]
    return FactoryCoverage(
        groups=groups, engineers=_engineers(sessions=sessions.values()),
        sessions=_open_sessions(session=session, user_id=user_id, now=now),
    )


def _engineers(*, sessions: Collection[SessionKey]) -> list[EngineerCount]:
    """The users with a session record on each harness, and on each of its launch paths."""
    users: dict[LaunchPath, set[str]] = defaultdict(set)
    for key in sessions:
        users[key.launch_path].add(key.user_id)
    return [
        EngineerCount(
            harness=harness, engineers=len(set().union(*(users[path] for path in paths))),
            per_path={path: len(users[path]) for path in paths},
        )
        for harness, paths in ENGINEER_PATHS.items()
    ]


def _open_sessions(*, session: Session, user_id: str, now: datetime) -> list[SessionCoverage]:
    """Each of the user's open sessions, with its share of turns that have a
    hook event and its telemetry state.

    A hook event is one the hook adapters stored (source ``hook``, as
    ``claude_hook_adapter`` and ``codex_hook_adapter`` write them) whose
    ``turn_index`` names the turn. The share counts every turn the records
    hold for the session, complete or not. The turns that have a hook event
    are read once for all the open sessions, never once per turn.

    Each session's state is read at ``now``, or at its open launch's time
    when that is later, as after a clock step back or a launch that commits
    after the route read its clock, so every open session has a state.
    """
    event, turn = FactoryEventRow, FactoryTurnRecordRow
    launched: dict[str, datetime] = {}
    for session_id, at in session.execute(
        _open_launches().where(event.user_id == user_id, col(event.session_id).is_not(None))
        .with_only_columns(col(event.session_id), col(event.at))
    ):
        launched[session_id] = max(at, launched.get(session_id, at))
    open_ids = sorted(launched)
    if not open_ids:
        return []
    hooked = (
        sa.select(col(event.session_id).label("session_id"),
                  sa.func.json_extract(col(event.data), "$.turn_index").label("turn_index"))
        .where(col(event.session_id).in_(open_ids), event.source == "hook")
        .distinct()
        .subquery()
    )
    shares = {
        session_id: with_hook / turns
        for session_id, turns, with_hook in session.execute(
            sa.select(col(turn.session_id), sa.func.count(), sa.func.count(hooked.c.turn_index))
            .outerjoin(hooked, sa.and_(
                hooked.c.session_id == col(turn.session_id), hooked.c.turn_index == col(turn.turn_index),
            ))
            .where(col(turn.session_id).in_(open_ids))
            .group_by(col(turn.session_id))
        )
    }
    # The open launch is each session's newest, so the state is the one the Agents list and the usage summary read.
    moments = {session_id: SessionMoment(session_id=session_id, at=max(now, at)) for session_id, at in launched.items()}
    states = telemetry_states_at(session=session, moments=moments.values())
    return [
        SessionCoverage(
            session_id=session_id, hook_turn_share=shares.get(session_id), telemetry=states[moments[session_id]],
        )
        for session_id in open_ids
    ]
