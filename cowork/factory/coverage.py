"""What Cowork sees of each agent: the coverage query Factory health shows,
each open session's share of turns with a hook event, and each session's
telemetry state, which the Agents list's cost reads too.

Each part is a few set-based queries, never one per session.
"""

from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, get_args

import sqlalchemy as sa
from sqlmodel import Session, col

from cowork.factory.ask_records import Harness
from cowork.factory.codex_health import missing_telemetry
from cowork.factory.events import LaunchPick
from cowork.factory.measurement_contracts import CoverageUnpricedReason
from cowork.factory.models import (
    FactoryEventRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordRow,
    PendingMeasurement,
)
from cowork.factory.schemas import (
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
#: records: the Agents list reads their cost as unavailable, and the usage
#: summary counts them as telemetry off.
TELEMETRY_OFF: frozenset[TelemetryState] = frozenset({"off_user_exporter", "off_nothing_arriving", "codex_not_arriving"})
_COVERAGE_REASONS = frozenset(get_args(CoverageUnpricedReason))

#: The launch paths each harness counts its engineers over.
ENGINEER_PATHS: dict[EngineerHarness, tuple[LaunchPath, ...]] = {
    "claude_code": ("claude_own_login", "claude_mindshub"),
    "codex": ("codex_tab", "codex_engine"),
    "anton": ("anton",),
}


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


def telemetry_states(*, session: Session, session_ids: Collection[str], now: datetime) -> dict[str, TelemetryState]:
    """Each launched session's telemetry state at ``now``; a session with no
    launch has none.

    A Claude Code session reads ``off_user_exporter`` when any of its launches
    recorded ``telemetry`` ``user_exporter``, else ``off_nothing_arriving`` when
    its newest turn that ended over ``NOTHING_ARRIVING_AFTER`` earlier has no
    request record, else ``on``. A Codex tab reads ``codex_not_arriving`` when
    any of its launches recorded ``user_exporter``, since Codex then sends
    Cowork no telemetry, else ``on``. Code mode's Codex engine and Anton read
    ``not_used``: their requests reach the records through Cowork's proxy and
    Anton's sink.
    """
    if not session_ids:
        return {}
    event = FactoryEventRow
    user_exporter = sa.func.max(sa.case((col(event.data)["telemetry"].as_string() == "user_exporter", 1), else_=0))
    launches = session.execute(
        sa.select(col(event.session_id), sa.func.max(col(event.harness)), user_exporter)
        .where(col(event.session_id).in_(session_ids), event.kind == "session.launching", event.source == "launcher")
        .group_by(col(event.session_id))
    ).all()
    states: dict[str, TelemetryState] = {}
    claude_on: list[str] = []
    for session_id, harness, exporter in launches:
        match harness:
            case "claude_code" if exporter:
                states[session_id] = "off_user_exporter"
            case "claude_code":
                states[session_id] = "on"
                claude_on.append(session_id)
            case "codex_tab":
                states[session_id] = "codex_not_arriving" if exporter else "on"
            case _:
                states[session_id] = "not_used"
    for session_id in _nothing_arriving(session=session, session_ids=claude_on, now=now):
        states[session_id] = "off_nothing_arriving"
    return states


def _nothing_arriving(*, session: Session, session_ids: list[str], now: datetime) -> list[str]:
    """Of ``session_ids``, those whose newest turn that ended over
    ``NOTHING_ARRIVING_AFTER`` before ``now`` has no request record, settled or
    waiting to settle."""
    if not session_ids:
        return []
    turn, request, pending = FactoryTurnRecordRow, FactoryRequestRecordRow, PendingMeasurement
    newest = (
        sa.select(col(turn.session_id).label("session_id"), sa.func.max(col(turn.turn_index)).label("turn_index"))
        .where(col(turn.session_id).in_(session_ids), col(turn.ended_at) < now - NOTHING_ARRIVING_AFTER)
        .group_by(col(turn.session_id))
        .subquery()
    )
    recorded = sa.exists().where(
        col(request.session_id) == newest.c.session_id, col(request.turn_index) == newest.c.turn_index,
    )
    waiting = sa.exists().where(
        col(pending.session_id) == newest.c.session_id, col(pending.turn_index) == newest.c.turn_index,
    )
    return list(session.execute(sa.select(newest.c.session_id).where(~recorded, ~waiting)).scalars())


@dataclass
class _GroupCounts:
    turns: int = 0
    turns_with_requests: int = 0
    incomplete_turns: int = 0
    requests_by_maker: Counter[str] = field(default_factory=Counter)
    priced_requests: int = 0
    unpriced_requests_by_reason: Counter[str] = field(default_factory=Counter)
    anton_requests_by_payer: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class _SessionKey:
    agent: Harness
    launch_path: LaunchPath
    harness_version: str | None
    user_id: str


def read_factory_coverage(*, session: Session, user_id: str, now: datetime) -> FactoryCoverage:
    """The coverage of ``user_id``'s records, as of ``now``.

    The groups and the engineers count every session record of the user, and
    the sessions list each of the user's open launches, in every project. The
    groups keep ``user_id``, a per-person cut that finds whose telemetry is
    missing; another account's records on this laptop show to no one but it.
    """
    record, turn, request = FactorySessionRecordRow, FactoryTurnRecordRow, FactoryRequestRecordRow
    sessions = {
        row.session_id: _SessionKey(
            agent=row.agent, launch_path=launch_path(agent=row.agent, launch=row.launch),
            harness_version=row.harness_version, user_id=row.user_id,
        )
        for row in session.execute(
            sa.select(record.session_id, record.agent, record.launch, record.harness_version, record.user_id)
            .where(record.user_id == user_id)
        )
    }
    counts: dict[tuple[_SessionKey, str], _GroupCounts] = defaultdict(_GroupCounts)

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
        group = counts[sessions[session_id], source]
        group.turns += turns
        group.turns_with_requests += with_requests
        group.incomplete_turns += incomplete

    unpriced = col(request.usd_list).is_(None)
    for session_id, source, maker, payer, is_unpriced, reason, requests in session.execute(
        sa.select(
            col(request.session_id), col(turn.source), col(request.maker), col(request.payer),
            unpriced, col(request.unpriced_reason), sa.func.count(),
        )
        .join(turn, sa.and_(
            col(turn.session_id) == col(request.session_id), col(turn.turn_index) == col(request.turn_index),
        ))
        .join(record, col(record.session_id) == col(request.session_id))
        .where(record.user_id == user_id)
        .group_by(col(request.session_id), col(turn.source), col(request.maker), col(request.payer),
                  unpriced, col(request.unpriced_reason))
    ):
        key = sessions[session_id]
        group = counts[key, source]
        group.requests_by_maker[maker] += requests
        # The shipping Health client checks a closed set of breakdown keys. All receipts
        # count above. The daily export carries all recorded reasons and payers.
        if is_unpriced and reason in _COVERAGE_REASONS:
            group.unpriced_requests_by_reason[reason] += requests
        elif not is_unpriced:
            group.priced_requests += requests
        if key.agent == "anton" and payer == "mindshub":
            group.anton_requests_by_payer[payer] += requests

    groups = [
        CoverageGroup(
            agent=key.agent, launch_path=key.launch_path, harness_version=key.harness_version, user_id=key.user_id,
            source=source, turns=group.turns, turns_with_requests=group.turns_with_requests,
            incomplete_turns=group.incomplete_turns, requests_by_maker=dict(group.requests_by_maker),
            priced_requests=group.priced_requests,
            unpriced_requests_by_reason=dict(group.unpriced_requests_by_reason),
            anton_requests_by_payer=dict(group.anton_requests_by_payer),
        )
        for (key, source), group in sorted(
            counts.items(),
            key=lambda item: (item[0][0].agent, item[0][0].launch_path, item[0][0].harness_version or "",
                              item[0][0].user_id, item[0][1]),
        )
    ]
    return FactoryCoverage(
        groups=groups, engineers=_engineers(sessions=sessions.values()),
        sessions=_open_sessions(session=session, user_id=user_id, now=now),
    )


def _engineers(*, sessions: Collection[_SessionKey]) -> list[EngineerCount]:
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
    hold for the session, complete or not.
    """
    event, turn = FactoryEventRow, FactoryTurnRecordRow
    launches = session.execute(
        _open_launches().where(event.user_id == user_id, col(event.session_id).is_not(None)).with_only_columns(
            col(event.session_id), col(event.seq), col(event.harness), col(event.data)["telemetry"].as_string().label("exporter"),
        )
    ).all()
    open_ids = sorted(launch.session_id for launch in launches)
    if not open_ids:
        return []
    hooked = sa.exists().where(
        col(event.session_id) == col(turn.session_id), event.source == "hook",
        sa.func.json_extract(col(event.data), "$.turn_index") == col(turn.turn_index),
    )
    shares = {
        session_id: with_hook / turns
        for session_id, turns, with_hook in session.execute(
            sa.select(col(turn.session_id), sa.func.count(), sa.func.sum(sa.case((hooked, 1), else_=0)))
            .where(col(turn.session_id).in_(open_ids))
            .group_by(col(turn.session_id))
        )
    }
    # Factory health reports the open tab's current exporter and hook/telemetry pairing.
    # Cost and daily usage keep the coverage of earlier launches in their own totals.
    tabs = {launch.session_id: launch.seq for launch in launches if launch.harness == "codex_tab"}
    missing = missing_telemetry(session=session, launches=tabs, now=now)
    states = telemetry_states(session=session, session_ids=[session_id for session_id in open_ids if session_id not in tabs], now=now)
    for launch in launches:
        if launch.session_id in tabs:
            unavailable = launch.exporter == "user_exporter" or launch.session_id in missing
            states[launch.session_id] = "codex_not_arriving" if unavailable else "on"
    return [
        SessionCoverage(session_id=session_id, hook_turn_share=shares.get(session_id), telemetry=states[session_id])
        for session_id in open_ids
    ]
