"""The coverage query, each session's telemetry state, and the read-only
coverage route that Factory health reads."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import suppress
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory import measurement_writer
from cowork.factory.coverage import NOTHING_ARRIVING_AFTER, launch_path, read_factory_coverage, telemetry_states
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import Tokens
from cowork.factory.measurement_writer import publish_silent_turns, settle_pending_requests
from cowork.factory.models import FACTORY_METADATA, FactoryRequestRecordRow, FactoryTurnRecordDataRow
from cowork.factory.notifier import StreamNotifier, notifier_for
from cowork.factory.records import launch_pick, record_request
from cowork.factory.schemas import FACTORY_COVERAGE_PATH, CoverageGroup, EngineerCount, FactoryCoverage
from cowork.factory.snapshot import _read_snapshot
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import TOKEN
from tests.factory.test_agent_costs import _request, _turn
from tests.factory.test_session_records import OWNER, _append, _session_started, _turn_ended, _turn_started

START = datetime(2026, 11, 2, 9, tzinfo=UTC)
NOW = START + timedelta(hours=1)


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def project(factory_work_item_project) -> str:
    return factory_work_item_project


def _launch(*, store, project: str, session_id: str, harness: str = "claude_code", launch_mode: str | None = None,
            user_id: str = OWNER, at: datetime = START, **data) -> None:
    """A launch that writes the agent's session record and leaves its launch open."""
    pick = ev.HarnessPick(harness=harness, mode="manual", launch_mode=launch_mode)
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=user_id, project_id=project, session_id=session_id, harness=harness, source="launcher", at=at,
        harness_session_id=session_id if harness == "anton" else None,
        data=ev.SessionLaunchingData(
            name=f"agent-{session_id}", flow_agent="start_work", mode="manual",
            launch=launch_pick(launched=pick), started_by="user", **data,
        ),
    ))


def _turn_row(*, store, session_id: str, index: int, source: str = "hook", complete: bool = True,
              ended: datetime = START + timedelta(minutes=1), interrupted: bool = False) -> None:
    """A closed turn written straight into the turn facts, with no events."""
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryTurnRecordDataRow(
            session_id=session_id, conversation_index=1, turn_index=index, schema_version=1, opened_by="user",
            began_at=ended - timedelta(seconds=20), ended_at=ended, working_seconds=20, waiting_on_person_seconds=0,
            idle_gap_seconds=0, interrupted=interrupted, source=source, complete=complete, compactions={},
        ))


def _request_row(*, store, session_id: str, request_id: str, turn: int, maker: str = "session",
                 usd: int | None = 100, reason: str | None = None, payer: str | None = None) -> None:
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryRequestRecordRow(
            session_id=session_id, conversation_index=1, turn_index=turn, schema_version=1, request_id=request_id,
            attempt_key=0, maker=maker, model="some-model", began_at=START, status="ok",
            tokens=Tokens(output=1).model_dump(), search_calls=0, source="otel", working_seconds=1, usd_list=usd,
            price_source="unpriced" if usd is None else "mindshub_catalog", unpriced_reason=reason, payer=payer,
        ))


def _coverage(store, *, now: datetime = NOW, user_id: str = OWNER) -> FactoryCoverage:
    with read_transaction(db_uri=store.db_uri) as session:
        return read_factory_coverage(session=session, user_id=user_id, now=now)


def _sessions(coverage: FactoryCoverage) -> dict[str, tuple[float | None, str]]:
    return {row.session_id: (row.hook_turn_share, row.telemetry) for row in coverage.sessions}


@pytest.mark.parametrize(("agent", "launched", "path"), [
    ("claude_code", ev.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login"), "claude_own_login"),
    ("claude_code", ev.HarnessPick(harness="claude_code", mode="manual", launch_mode="mindshub"), "claude_mindshub"),
    # A launch that recorded no mode ran on the user's own sign-in.
    ("claude_code", ev.HarnessPick(harness="claude_code", mode="manual"), "claude_own_login"),
    ("codex_tab", ev.HarnessPick(harness="codex_tab", mode="manual"), "codex_tab"),
    ("codex_engine", ev.HarnessPick(harness="codex_engine", mode="manual"), "codex_engine"),
    ("anton", ev.HarnessPick(harness="anton", mode="manual"), "anton"),
])
def test_each_launch_reads_as_its_launch_path(agent, launched, path):
    assert launch_path(agent=agent, launch=launch_pick(launched=launched).model_dump(mode="json")) == path


def test_a_user_exporter_launch_shows_its_hook_turns_with_no_requests(store, project):
    """The exporter agent's turns count under source ``hook`` at 0% with
    requests, and the agent on Cowork's telemetry at 100% for its turns that
    ended over 30 seconds earlier."""
    _launch(store=store, project=project, session_id="exporter", telemetry="user_exporter", harness_version="2.1.310")
    _launch(store=store, project=project, session_id="cowork", telemetry="cowork", harness_version="2.1.322")
    for index in (0, 1):
        began = START + timedelta(minutes=1 + index)
        _turn(store=store, project=project, session_id="exporter", index=index, began=began, requests=[])
        _turn(store=store, project=project, session_id="cowork", index=index, began=began, requests=[
            _request(session_id="cowork", request_id=f"r{index}", turn=index, at=began + timedelta(seconds=1),
                     cost="0.01"),
        ])

    coverage = _coverage(store)

    by_version = {group.harness_version: group for group in coverage.groups}
    assert by_version["2.1.310"] == CoverageGroup(
        agent="claude_code", launch_path="claude_own_login", harness_version="2.1.310", user_id=OWNER, source="hook",
        turns=2, turns_with_requests=0, incomplete_turns=0,
    )
    assert by_version["2.1.322"] == CoverageGroup(
        agent="claude_code", launch_path="claude_own_login", harness_version="2.1.322", user_id=OWNER, source="hook",
        turns=2, turns_with_requests=2, incomplete_turns=0, requests_by_maker={"session": 2}, priced_requests=2,
    )
    assert _sessions(coverage) == {"exporter": (1.0, "off_user_exporter"), "cowork": (1.0, "on")}


@pytest.mark.parametrize(("after_end", "state", "unavailable"), [
    (NOTHING_ARRIVING_AFTER + timedelta(seconds=1), "off_nothing_arriving", True),
    (timedelta(seconds=10), "on", False),
])
def test_a_turn_with_no_request_past_the_bound_reads_nothing_arriving(store, project, after_end, state, unavailable):
    """The newest turn that ended over 30 seconds earlier decides: a later turn
    still inside the bound doesn't count yet. The agent's cost reads unavailable
    in the snapshot while nothing arrives, and today's total counts it."""
    _launch(store=store, project=project, session_id="agent", telemetry="cowork")
    _turn(store=store, project=project, session_id="agent", index=0, began=START + timedelta(minutes=1), requests=[
        _request(session_id="agent", request_id="r", turn=0, at=START + timedelta(minutes=1, seconds=1), cost="0.01"),
    ])
    began = START + timedelta(minutes=5)
    _turn(store=store, project=project, session_id="agent", index=1, began=began, seconds=20, requests=[])
    now = began + timedelta(seconds=20) + after_end

    assert _sessions(_coverage(store, now=now))["agent"] == (1.0, state)
    snapshot = _read_snapshot(db_uri=store.db_uri, now=now, owner_user_id=OWNER)
    cost, = snapshot.session_costs
    assert cost.cost_unavailable is unavailable
    assert snapshot.today.agents_without_cost == int(unavailable)


def test_a_turn_the_user_interrupted_before_any_request_says_nothing_about_the_telemetry(store, project):
    """An interrupt in a turn's first seconds often comes before any request, so
    the newest turn that ran to its end, or holds a request, decides."""
    for session_id in ("first", "later", "silent", "interrupted_with_request"):
        _launch(store=store, project=project, session_id=session_id, telemetry="cowork")
    _turn_row(store=store, session_id="first", index=0, interrupted=True)
    _turn_row(store=store, session_id="later", index=0)
    _request_row(store=store, session_id="later", request_id="later-r", turn=0)
    _turn_row(store=store, session_id="later", index=1, ended=START + timedelta(minutes=2), interrupted=True)
    _turn_row(store=store, session_id="silent", index=0)
    _turn_row(store=store, session_id="silent", index=1, ended=START + timedelta(minutes=2), interrupted=True)
    _turn_row(store=store, session_id="interrupted_with_request", index=0)
    _turn_row(store=store, session_id="interrupted_with_request", index=1, ended=START + timedelta(minutes=2),
              interrupted=True)
    _request_row(store=store, session_id="interrupted_with_request", request_id="interrupted-r", turn=1)

    assert {session_id: state for session_id, (_, state) in _sessions(_coverage(store)).items()} == {
        "first": "on", "later": "on", "silent": "off_nothing_arriving", "interrupted_with_request": "on",
    }


def test_a_relaunch_on_cowork_telemetry_reads_on_until_one_of_its_own_turns_goes_silent(store, project):
    """The exporter launch's turn sent its requests to the person's own exporter, so it says nothing about Cowork's
    telemetry after a relaunch on it: only the newest launch's own turns decide."""
    _launch(store=store, project=project, session_id="agent", telemetry="user_exporter")
    _turn(store=store, project=project, session_id="agent", index=0, began=START + timedelta(seconds=5), requests=[])
    relaunched = START + timedelta(minutes=5)
    _launch(store=store, project=project, session_id="agent", telemetry="cowork", at=relaunched)
    # The relaunched agent's hooks arrive, so only its telemetry can make its cost unavailable.
    _append(store=store, event=_session_started(project=project, session_id="agent",
                                                at=relaunched + timedelta(seconds=1), harness_id="agent"))
    later = relaunched + timedelta(minutes=10)

    assert _sessions(_coverage(store, now=later))["agent"] == (1.0, "on")
    cost, = _read_snapshot(db_uri=store.db_uri, now=later, owner_user_id=OWNER).session_costs
    assert not cost.cost_unavailable
    _turn(store=store, project=project, session_id="agent", index=1, began=later, requests=[])
    silent = later + timedelta(seconds=20) + NOTHING_ARRIVING_AFTER + timedelta(seconds=1)
    assert _sessions(_coverage(store, now=silent))["agent"] == (1.0, "off_nothing_arriving")


def test_an_open_launch_stamped_after_now_reads_at_its_launch(store, project):
    """A clock step back, or a launch that commits after the route read its clock, leaves an open launch later than
    ``now``: the session reads at its launch, so it still has a state."""
    _launch(store=store, project=project, session_id="agent", telemetry="cowork", at=START + timedelta(seconds=30))
    _launch(store=store, project=project, session_id="exporter", telemetry="user_exporter",
            at=START + timedelta(seconds=30))

    assert _sessions(_coverage(store, now=START)) == {"agent": (None, "on"), "exporter": (None, "off_user_exporter")}


def test_a_request_waiting_to_settle_counts_as_arrived(store, project):
    _launch(store=store, project=project, session_id="agent", telemetry="cowork")
    began = START + timedelta(minutes=1)
    _append(store=store, event=_turn_started(project=project, session_id="agent", index=0, at=began))
    record_request(db_uri=store.db_uri, request=_request(
        session_id="agent", request_id="pending", turn=0, at=began + timedelta(seconds=1), cost="0.01",
    ), now=began + timedelta(seconds=1))
    ended = began + timedelta(seconds=20)
    _append(store=store, event=_turn_ended(project=project, session_id="agent", index=0, at=ended))

    assert store.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(0,)]
    assert _sessions(_coverage(store, now=ended + timedelta(minutes=5)))["agent"] == (1.0, "on")


async def test_the_settle_worker_publishes_the_state_once_a_turns_requests_are_overdue(store, project):
    """No event marks the moment a Claude Code turn's requests are overdue, so the settle worker wakes then and asks
    every open window to read the snapshot again."""
    _launch(store=store, project=project, session_id="agent", telemetry="cowork")
    ended = datetime.now(UTC) - NOTHING_ARRIVING_AFTER - timedelta(seconds=1)
    async with notifier_for(db_uri=store.db_uri).subscribe() as wake:
        wake.take_state_change()
        _turn(store=store, project=project, session_id="agent", index=0, began=ended - timedelta(seconds=20),
              requests=[])
        wake.clear()
        worker = asyncio.create_task(settle_pending_requests(db_uri=store.db_uri))
        try:
            # The worker's own flush may wake the stream first, with no state change.
            async with asyncio.timeout(3):
                while not wake.take_state_change():
                    wake.clear()
                    await wake.wait(timeout=3)
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
    assert _sessions(_coverage(store, now=datetime.now(UTC)))["agent"] == (1.0, "off_nothing_arriving")


async def test_the_settle_worker_checks_at_its_start_the_turns_whose_requests_a_restart_left_due(
    store, project, monkeypatch,
):
    """The checks live in memory, so a restart loses them: the worker reads at its start the Claude Code turns whose
    requests fall due later, and publishes the state once they are overdue."""
    _launch(store=store, project=project, session_id="agent", telemetry="cowork")
    started = datetime.now(UTC)
    ended = started - NOTHING_ARRIVING_AFTER + timedelta(seconds=2)
    # The worker starts at ``started``, 2 s before the turn's requests are due. The seed reads its own clock, so a
    # runner slower than 2 s to reach it would find the turn already due and skip it, and nothing would publish.
    seed = measurement_writer._seed_silence_checks
    monkeypatch.setattr(measurement_writer, "_seed_silence_checks",
                        lambda *, db_uri, now: seed(db_uri=db_uri, now=started))
    async with notifier_for(db_uri=store.db_uri).subscribe() as wake:
        _turn(store=store, project=project, session_id="agent", index=0, began=ended - timedelta(seconds=20),
              requests=[])
        # The restart loses the check the turn's close queued.
        monkeypatch.setattr(measurement_writer, "_silence_checks", defaultdict(list))
        wake.take_state_change()
        wake.clear()
        worker = asyncio.create_task(settle_pending_requests(db_uri=store.db_uri))
        try:
            async with asyncio.timeout(10):
                while not wake.take_state_change():
                    wake.clear()
                    await wake.wait(timeout=10)
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
    assert _sessions(_coverage(store, now=datetime.now(UTC)))["agent"] == (1.0, "off_nothing_arriving")


def test_a_turn_whose_request_arrived_publishes_no_state_change(store, project, monkeypatch):
    published = []
    monkeypatch.setattr(StreamNotifier, "publish_state_change", lambda self: published.append(1))
    _launch(store=store, project=project, session_id="agent", telemetry="cowork")
    began = datetime.now(UTC) - timedelta(minutes=1)
    _turn(store=store, project=project, session_id="agent", index=0, began=began, requests=[
        _request(session_id="agent", request_id="r", turn=0, at=began + timedelta(seconds=1), cost="0.01"),
    ])

    publish_silent_turns(db_uri=store.db_uri, now=datetime.now(UTC))

    assert published == []


def test_codex_tabs_read_their_telemetry_and_the_other_harnesses_read_not_used(store, project):
    _launch(store=store, project=project, session_id="tab-own", harness="codex_tab", telemetry="user_exporter")
    _launch(store=store, project=project, session_id="tab", harness="codex_tab", telemetry="cowork")
    _launch(store=store, project=project, session_id="engine", harness="codex_engine")
    _launch(store=store, project=project, session_id="anton", harness="anton")
    _turn_row(store=store, session_id="engine", index=0, source="engine")

    coverage = _coverage(store)

    assert _sessions(coverage) == {
        "tab-own": (None, "codex_not_arriving"), "tab": (None, "on"),
        "engine": (0.0, "not_used"), "anton": (None, "not_used"),
    }
    with read_transaction(db_uri=store.db_uri) as session:
        assert telemetry_states(session=session, session_ids=["tab", "engine", "unknown"], now=NOW) == {
            "tab": "on", "engine": "not_used",
        }
    # A relaunch on Cowork's telemetry reads on everywhere: the newest launch decides.
    _launch(store=store, project=project, session_id="tab-own", harness="codex_tab", telemetry="cowork")
    assert _sessions(_coverage(store))["tab-own"] == (None, "on")
    with read_transaction(db_uri=store.db_uri) as session:
        assert telemetry_states(session=session, session_ids=["tab-own"], now=NOW) == {"tab-own": "on"}


def test_the_groups_count_incomplete_turns_apart_and_requests_by_maker_price_and_payer(store, project):
    _launch(store=store, project=project, session_id="build", launch_mode="own_login", harness_version="2.1.322")
    _turn_row(store=store, session_id="build", index=0)
    _turn_row(store=store, session_id="build", index=1)
    _turn_row(store=store, session_id="build", index=2, complete=False)
    _request_row(store=store, session_id="build", request_id="a", turn=0)
    _request_row(store=store, session_id="build", request_id="b", turn=0)
    _request_row(store=store, session_id="build", request_id="sub", turn=0, maker="subagent")
    _request_row(store=store, session_id="build", request_id="flow", turn=2, maker="workflow", usd=None,
                 reason="fast_tier")
    # Every engine request lacks a catalog row: full coverage, all unpriced.
    _launch(store=store, project=project, session_id="engine", harness="codex_engine", harness_version="0.173.0")
    for index in (0, 1):
        _turn_row(store=store, session_id="engine", index=index, source="engine")
        _request_row(store=store, session_id="engine", request_id=f"e{index}", turn=index, usd=None, reason="no_row")
    _launch(store=store, project=project, session_id="anton", harness="anton")
    _turn_row(store=store, session_id="anton", index=0, source="anton")
    _request_row(store=store, session_id="anton", request_id="x", turn=0, payer="mindshub")
    _request_row(store=store, session_id="anton", request_id="y", turn=0, payer="provider_key",
                 usd=None, reason="usage_unknown")
    _request_row(store=store, session_id="anton", request_id="legacy", turn=0)

    coverage = _coverage(store)

    assert coverage.groups == [
        CoverageGroup(
            agent="anton", launch_path="anton", user_id=OWNER, source="anton", turns=1, turns_with_requests=1,
            incomplete_turns=0, requests_by_maker={"session": 3}, priced_requests=2,
            unpriced_requests_by_reason={}, anton_requests_by_payer={"mindshub": 1},
        ),
        CoverageGroup(
            agent="claude_code", launch_path="claude_own_login", harness_version="2.1.322", user_id=OWNER,
            source="hook", turns=2, turns_with_requests=1, incomplete_turns=1,
            requests_by_maker={"session": 2, "subagent": 1, "workflow": 1}, priced_requests=3,
            unpriced_requests_by_reason={"fast_tier": 1},
        ),
        CoverageGroup(
            agent="codex_engine", launch_path="codex_engine", harness_version="0.173.0", user_id=OWNER,
            source="engine", turns=2, turns_with_requests=2, incomplete_turns=0, requests_by_maker={"session": 2},
            unpriced_requests_by_reason={"no_row": 2},
        ),
    ]
    # Written straight into the records, no turn has a hook event.
    assert _sessions(coverage)["build"] == (0.0, "on")


def test_engineers_count_per_harness_with_codex_split_per_path(store, project):
    _launch(store=store, project=project, session_id="own", launch_mode="own_login")
    _launch(store=store, project=project, session_id="hub", launch_mode="mindshub")
    _launch(store=store, project=project, session_id="engine", harness="codex_engine")
    _launch(store=store, project=project, session_id="engine-2", harness="codex_engine")
    # Another account's records on the laptop stay out of the signed-in account's coverage.
    _launch(store=store, project=project, session_id="theirs", harness="codex_tab", user_id="someone")
    _turn_row(store=store, session_id="theirs", index=0)

    coverage = _coverage(store)

    assert coverage.engineers == [
        EngineerCount(harness="claude_code", engineers=1, per_path={"claude_own_login": 1, "claude_mindshub": 1}),
        EngineerCount(harness="codex", engineers=1, per_path={"codex_tab": 0, "codex_engine": 1}),
        EngineerCount(harness="anton", engineers=0, per_path={"anton": 0}),
    ]
    assert coverage.groups == []
    assert "theirs" not in _sessions(coverage)
    assert [group.user_id for group in _coverage(store, user_id="someone").groups] == ["someone"]


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    get_app_settings.cache_clear()
    desktop = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    desktop.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield desktop
    finally:
        desktop.close()


def _row_counts(store) -> dict[str, int]:
    """Each factory table's row count."""
    return {table: store.rows(sql=f'SELECT COUNT(*) FROM "{table}"')[0][0] for table in FACTORY_METADATA.tables}


def test_the_route_answers_the_coverage_and_writes_nothing(client, store, project):
    _launch(store=store, project=project, session_id="agent", telemetry="cowork", harness_version="2.1.322")
    _turn(store=store, project=project, session_id="agent", index=0, began=START + timedelta(minutes=1), requests=[
        _request(session_id="agent", request_id="r", turn=0, at=START + timedelta(minutes=1, seconds=1), cost="0.01"),
    ])
    before = _row_counts(store)

    response = client.get("/api/v1/factory" + FACTORY_COVERAGE_PATH)

    assert response.status_code == 200, response.text
    coverage = FactoryCoverage.model_validate(response.json())
    group, = coverage.groups
    assert (group.agent, group.launch_path, group.turns, group.turns_with_requests) == (
        "claude_code", "claude_own_login", 1, 1,
    )
    assert _sessions(coverage) == {"agent": (1.0, "on")}
    assert _row_counts(store) == before


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_the_route_takes_only_a_get(client, store, project, method):
    _launch(store=store, project=project, session_id="agent", telemetry="cowork", harness_version="2.1.322")
    before = _row_counts(store)

    response = getattr(client, method)("/api/v1/factory" + FACTORY_COVERAGE_PATH)

    assert response.status_code == 405, response.text
    assert _row_counts(store) == before


def test_the_route_asks_for_the_bearer(client):
    del client.headers["Authorization"]

    assert client.get("/api/v1/factory" + FACTORY_COVERAGE_PATH).status_code == 401


def test_the_route_asks_for_a_signed_in_account(client, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")

    assert client.get("/api/v1/factory" + FACTORY_COVERAGE_PATH).status_code == 401


def test_an_unpriced_reason_the_pricing_never_gives_counts_as_unknown(client, store, project):
    """A rollback through c6835d42ea91 leaves a proxy miss with no reason, and a later build may store one this
    build doesn't know. The route counts both as ``unknown`` rather than failing the body."""
    _launch(store=store, project=project, session_id="agent", harness_version="2.1.322")
    _turn_row(store=store, session_id="agent", index=0)
    _request_row(store=store, session_id="agent", request_id="null", turn=0, usd=None, reason=None)
    _request_row(store=store, session_id="agent", request_id="newer", turn=0, usd=None, reason="a_later_reason")
    _request_row(store=store, session_id="agent", request_id="known", turn=0, usd=None, reason="no_row")

    response = client.get("/api/v1/factory" + FACTORY_COVERAGE_PATH)

    assert response.status_code == 200, response.text
    group, = FactoryCoverage.model_validate(response.json()).groups
    assert group.unpriced_requests_by_reason == {"unknown": 2, "no_row": 1}
