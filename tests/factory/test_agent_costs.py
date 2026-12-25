"""Each agent's cost and the owner's totals for today, in the factory snapshot,
written through the real request writer."""

from __future__ import annotations

import asyncio
import os
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory.agent_costs import local_midnight
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.notifier import notifier_for
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import current_prices, import_prices
from cowork.factory.prices import requested_entry
from cowork.factory.records import launch_pick, record_request
from cowork.factory.snapshot import _read_snapshot
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import TOKEN
from tests.factory.test_session_records import (
    OWNER,
    _append,
    _envelope,
    _launch,
    _pick,
    _turn_ended,
    _turn_started,
)

#: The sidecar's zone in these tests. US daylight saving time ends on
#: 1 November 2026, so that day's midnight is at UTC-4 and the next at UTC-5.
ZONE = "America/New_York"
#: 10:00 on 2 November in ``ZONE``; its local midnight is 05:00 UTC.
NOW = datetime(2026, 11, 2, 15, tzinfo=UTC)
MIDNIGHT = datetime(2026, 11, 2, 5, tzinfo=UTC)
SETTLED = timedelta(seconds=31)


@pytest.fixture
def local_zone():
    previous = os.environ.get("TZ")
    os.environ["TZ"] = ZONE
    time.tzset()
    yield
    if previous is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = previous
    time.tzset()


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def project(factory_work_item_project) -> str:
    return factory_work_item_project


def _request(*, session_id: str, request_id: str, turn: int, at: datetime, cost: str | None,
             model: str = "claude-sonnet-5-5", route: str = "claude_own_sign_in", **fields) -> RequestInput:
    """A request priced at ``cost`` USD, as Claude Code reports it; with no
    ``cost``, the catalog prices it on the MindsHub route and nothing does on Claude's."""
    return RequestInput(
        session_id=session_id, request_id=request_id, turn_index=turn, model=model, source="otel", route=route,
        cost_usd=cost, began_at=at, tokens={"input_uncached": 100, "output": 10}, **fields,
    )


def _launch_as(*, store, project: str, session_id: str, user_id: str, at: datetime) -> None:
    _append(store=store, event=ev.SessionLaunching(
        user_id=user_id, project_id=project, session_id=session_id, harness="claude_code", source="launcher", at=at,
        data=ev.SessionLaunchingData(
            name=f"agent-{session_id}", flow_agent="start_work", mode="manual",
            launch=launch_pick(launched=_pick()), started_by="user",
        ),
    ))


def _turn(*, store, project: str, session_id: str, index: int, began: datetime, requests: list[RequestInput],
          seconds: float = 20, user_id: str = OWNER) -> None:
    """One turn of ``seconds`` with ``requests`` inside it, settled through the request writer."""
    started = _turn_started(project=project, session_id=session_id, index=index, at=began)
    _append(store=store, event=started.model_copy(update={"user_id": user_id}))
    for request in requests:
        record_request(db_uri=store.db_uri, request=request, now=request.began_at)
    ended_at = began + timedelta(seconds=seconds)
    ended = _turn_ended(project=project, session_id=session_id, index=index, at=ended_at)
    _append(store=store, event=ended.model_copy(update={"user_id": user_id}))
    flush_due_requests(db_uri=store.db_uri, now=ended_at + SETTLED)


def _micros(*costs: str) -> int:
    return int(sum(Decimal(cost) for cost in costs) * 1_000_000)


def _costs(state) -> dict[str, dict]:
    return {cost.session_id: cost.model_dump() for cost in state.session_costs}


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


def _state(client) -> dict:
    response = client.get("/api/v1/factory/state")
    assert response.status_code == 200, response.text
    return response.json()


def test_the_cost_sums_every_request_and_keeps_counting_after_a_clear(client, store, project):
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    first_costs = ("0.0123", "0.0456", "0.0789")
    second_costs = ("0.25", "0.001")
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=began, telemetry="cowork")
    _append(store=store, event=ev.SessionStarted(
        **_envelope(project=project, session_id="agent", harness_session_id="first"), source="hook", at=began,
        data=ev.SessionStartedData(cwd="/tmp/worktree"),
    ))
    _turn(store=store, project=project, session_id="agent", index=0, began=began + timedelta(seconds=1), requests=[
        _request(session_id="agent", request_id=f"first-{n}", turn=0, at=began + timedelta(seconds=2 + n), cost=cost)
        for n, cost in enumerate(first_costs)
    ])
    before_clear, = _state(client)["session_costs"]
    _append(store=store, event=ev.ConversationStarted(
        **_envelope(project=project, session_id="agent", harness_session_id="second"), source="hook",
        at=began + timedelta(minutes=1),
        data=ev.ConversationStartedData(opened_by="clear", previous_harness_session_id="first"),
    ))
    after_clear = _state(client)
    _turn(store=store, project=project, session_id="agent", index=1, began=began + timedelta(minutes=2), requests=[
        _request(session_id="agent", request_id=f"second-{n}", turn=1, at=began + timedelta(minutes=2, seconds=1 + n),
                 cost=cost)
        for n, cost in enumerate(second_costs)
    ])
    state = _state(client)

    row, = state["sessions"]
    cost, = state["session_costs"]
    assert row["conversation_count"] == 2
    assert after_clear["session_costs"] == [before_clear]
    assert before_clear["usd_priced"] == _micros(*first_costs)
    assert abs(cost["usd_priced"] - _micros(*first_costs, *second_costs)) <= 10_000
    assert cost == {
        "session_id": "agent", "usd_priced": cost["usd_priced"], "unpriced_requests": 0,
        "usd_list": cost["usd_priced"], "working_seconds": 40.0, "served_by": [], "cost_unavailable": False,
    }
    # The second conversation's own total starts again; the agent's never does.
    by_conversation = store.rows(sql='SELECT "index", usd_list FROM factory_conversation_records ORDER BY "index"')
    assert by_conversation == [(1, _micros(*first_costs)), (2, _micros(*second_costs))]
    assert store.rows(sql="SELECT SUM(usd_list) FROM factory_request_records") == [(cost["usd_priced"],)]
    assert state["today"]["since"].endswith("Z")
    assert set(state["today"]) == {"since", "usd_priced", "unpriced_requests", "working_seconds", "agents_without_cost"}


def test_an_unpriced_request_leaves_the_list_price_unknown_and_is_counted(client, store, project):
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=began)
    _turn(store=store, project=project, session_id="agent", index=0, began=began, requests=[
        _request(session_id="agent", request_id="priced", turn=0, at=began + timedelta(seconds=1), cost="0.01"),
        _request(session_id="agent", request_id="unpriced", turn=0, at=began + timedelta(seconds=2), cost=None),
    ])

    cost, = _state(client)["session_costs"]

    assert (cost["usd_priced"], cost["unpriced_requests"], cost["usd_list"]) == (10_000, 1, None)


def test_served_by_names_failover_models_once_in_the_order_they_first_answered(store, project):
    with write_transaction(db_uri=store.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    for session_id in ("failed-over", "steady"):
        _launch(store=store, project=project, session_id=session_id, work_item_id=None, at=began)

    def mindshub(session_id: str, request_id: str, second: int, requested: str, served: str) -> RequestInput:
        return _request(session_id=session_id, request_id=request_id, turn=0, at=began + timedelta(seconds=second),
                        cost=None, route="mindshub", requested_model=requested, model=served)

    _turn(store=store, project=project, session_id="failed-over", index=0, began=began, requests=[
        # Each alias's own model answers: no failover, though the names differ.
        mindshub("failed-over", "own", 1, "sonnet", "claude-sonnet-5-5"),
        mindshub("failed-over", "spelling", 2, "opus-5.5", "claude-opus-5-5"),
        mindshub("failed-over", "sol", 3, "gpt-sol-6-1", "gpt-6.1-sol"),
        mindshub("failed-over", "gpt", 4, "sonnet", "gpt-6-astra"),
        mindshub("failed-over", "gemini", 5, "gpt", "gemini-3.1-pro-preview"),
        mindshub("failed-over", "gpt-again", 6, "sonnet", "gpt-6-astra"),
        # An alias the catalog doesn't hold can't say which model it names.
        mindshub("failed-over", "retired", 7, "sonnet-3", "claude-3-sonnet"),
    ])
    _turn(store=store, project=project, session_id="steady", index=0, began=began, requests=[
        mindshub("steady", "own", 1, "haiku", "claude-haiku-5-5"),
        mindshub("steady", "tier", 2, "mindshub_air", "mindshub_air"),
    ])

    costs = _costs(_read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER))

    assert costs["failed-over"]["served_by"] == ["gpt-6-astra", "gemini-3.1-pro-preview"]
    assert costs["steady"]["served_by"] == []
    assert costs["failed-over"]["usd_priced"] > 0 and costs["steady"]["usd_priced"] > 0


def test_served_by_keeps_the_catalog_in_force_when_each_request_settled(store, project):
    """A later catalog that maps "sonnet" to another model changes no agent's
    "served by": the alias's own model stays unmarked, and a real failover keeps
    its mark though the new catalog names that model for the alias."""
    entries = load_snapshot()
    with write_transaction(db_uri=store.db_uri) as session:
        import_prices(session=session, entries=entries, effective_from=SNAPSHOT_DATE)
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    for session_id, served in (("steady", "claude-sonnet-5-5"), ("failed-over", "gpt-6-astra")):
        _launch(store=store, project=project, session_id=session_id, work_item_id=None, at=began)
        _turn(store=store, project=project, session_id=session_id, index=0, began=began, requests=[
            _request(session_id=session_id, request_id="r", turn=0, at=began + timedelta(seconds=1), cost=None,
                     route="mindshub", requested_model="sonnet", model=served),
        ])
    remapped = {**entries, "sonnet": entries["sonnet"].model_copy(update={"model": "gpt-6-astra"})}
    with write_transaction(db_uri=store.db_uri) as session:
        import_prices(session=session, entries=remapped, effective_from=SNAPSHOT_DATE + timedelta(days=1))
        assert requested_entry(entries=current_prices(session=session), requested="sonnet").model == "gpt-6-astra"

    costs = _costs(_read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER))

    assert costs["steady"]["served_by"] == []
    assert costs["failed-over"]["served_by"] == ["gpt-6-astra"]
    assert store.rows(sql="SELECT session_id, served_model FROM factory_request_records ORDER BY session_id") == [
        ("failed-over", "gpt-6-astra"), ("steady", None),
    ]


def test_served_by_never_names_a_model_on_the_users_own_claude_sign_in(store, project):
    """MindsHub never served a request on the user's own sign-in, so its model
    names no failover, though the catalog's alias names another model."""
    with write_transaction(db_uri=store.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=began)
    _turn(store=store, project=project, session_id="agent", index=0, began=began, requests=[
        _request(session_id="agent", request_id="fallback", turn=0, at=began + timedelta(seconds=1), cost="0.01",
                 requested_model="opus-5.5", model="claude-sonnet-5-5"),
    ])

    cost, = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER).session_costs

    assert (cost.served_by, cost.usd_priced) == ([], 10_000)
    assert store.rows(sql="SELECT requested_model, model, served_model FROM factory_request_records") == [
        ("opus-5.5", "claude-sonnet-5-5", None),
    ]


@pytest.mark.sqlite_only
def test_a_snapshot_reads_the_request_records_through_their_indexes(store, project):
    """Today's total searches each of the owner's agents' requests from local
    midnight on, "served by" reads only the index that failovers enter, and the
    telemetry state looks up one turn's requests per agent, so no snapshot
    scans the whole request table."""
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=began)
    _turn(store=store, project=project, session_id="agent", index=0, began=began, requests=[
        _request(session_id="agent", request_id="r", turn=0, at=began + timedelta(seconds=1), cost="0.01"),
    ])
    with read_transaction(db_uri=store.db_uri) as session:
        engine = session.get_bind()
    statements = []

    def trace(_connection, _cursor, sql, parameters, _context, _many):
        if "factory_request_records" in sql:
            statements.append((sql, parameters))

    sa.event.listen(engine, "before_cursor_execute", trace)
    try:
        _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER)
    finally:
        sa.event.remove(engine, "before_cursor_execute", trace)

    with store.connect() as db:
        plans = [
            [row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + sql, parameters)
             if "factory_request_records" in row[-1]]
            for sql, parameters in statements
        ]
    assert len(plans) == 3 and all(plans), plans
    indexes = ("ix_factory_request_session_time", "ix_factory_request_served_model", "ix_factory_request_turn_time")
    for detail in (detail for plan in plans for detail in plan):
        assert any(index in detail for index in indexes), plans


def test_cost_is_unavailable_for_a_user_exporter_launch_or_a_row_without_hooks(store, project):
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    for session_id, telemetry in (("exporter", "user_exporter"), ("cowork", "cowork"), ("unhooked", "cowork")):
        _launch(store=store, project=project, session_id=session_id, work_item_id=None, at=began, telemetry=telemetry)
    for session_id in ("exporter", "cowork"):
        _turn(store=store, project=project, session_id=session_id, index=0, began=began, requests=[
            _request(session_id=session_id, request_id="r", turn=0, at=began + timedelta(seconds=1), cost="0.01"),
        ])

    state = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER)

    rows = {row.session_id: row for row in state.sessions}
    costs = _costs(state)
    assert {session_id: cost["cost_unavailable"] for session_id, cost in costs.items()} == {
        "exporter": True, "cowork": False, "unhooked": True,
    }
    # The exporter agent's hooks arrive; only its launch makes the cost unavailable.
    assert "cost_unavailable" not in rows["exporter"].watch_codes
    assert "cost_unavailable" in rows["unhooked"].watch_codes
    assert costs["exporter"]["usd_priced"] == costs["cowork"]["usd_priced"] == 10_000


def test_a_relaunch_on_cowork_telemetry_reads_the_newest_launch(store, project):
    """The OTLP receiver takes the newest launch's requests, so the cost reads the newest launch's state: off
    while the exporter launch is newest, and available once a relaunch on Cowork's telemetry is."""
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=began, telemetry="user_exporter")
    _turn(store=store, project=project, session_id="agent", index=0, began=began, requests=[])
    relaunched = began + timedelta(minutes=1)
    assert _read_snapshot(db_uri=store.db_uri, now=relaunched, owner_user_id=OWNER).session_costs[0].cost_unavailable
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=relaunched, telemetry="cowork")
    at = began + timedelta(minutes=2)
    _turn(store=store, project=project, session_id="agent", index=1, began=at, requests=[
        _request(session_id="agent", request_id="r", turn=1, at=at + timedelta(seconds=1), cost="0.01"),
    ])

    cost, = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER).session_costs

    assert not cost.cost_unavailable


def test_today_counts_the_owners_work_since_local_midnight_only(store, project, local_zone):
    _launch(store=store, project=project, session_id="mine", work_item_id=None, at=MIDNIGHT - timedelta(hours=1))
    yesterday = MIDNIGHT - timedelta(minutes=10)
    _turn(store=store, project=project, session_id="mine", index=0, began=yesterday, requests=[
        _request(session_id="mine", request_id="before", turn=0, at=yesterday + timedelta(seconds=5), cost="0.10"),
    ])
    # A request right at midnight counts; one a microsecond earlier doesn't. The
    # turn began before midnight, so its working time counts for yesterday.
    _turn(store=store, project=project, session_id="mine", index=1, began=MIDNIGHT - timedelta(seconds=1), seconds=2,
          requests=[
              _request(session_id="mine", request_id="edge-before", turn=1, at=MIDNIGHT - timedelta(microseconds=1),
                       cost="1"),
              _request(session_id="mine", request_id="edge-at", turn=1, at=MIDNIGHT, cost="0.003"),
          ])
    today = MIDNIGHT + timedelta(minutes=10)
    _turn(store=store, project=project, session_id="mine", index=2, began=today, seconds=30, requests=[
        _request(session_id="mine", request_id="after", turn=2, at=today + timedelta(seconds=5), cost="0.02"),
        _request(session_id="mine", request_id="unpriced", turn=2, at=today + timedelta(seconds=10), cost=None),
    ])
    _launch_as(store=store, project=project, session_id="theirs", user_id="someone", at=today)
    _turn(store=store, project=project, session_id="theirs", index=0, began=today, user_id="someone", requests=[
        _request(session_id="theirs", request_id="other", turn=0, at=today + timedelta(seconds=5), cost="5"),
    ])

    state = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER)

    assert state.today.since == MIDNIGHT
    assert (state.today.usd_priced, state.today.unpriced_requests) == (_micros("0.02", "0.003"), 1)
    assert state.today.working_seconds == 30
    mine = _costs(state)["mine"]
    assert mine["usd_priced"] == _micros("0.10", "0.02", "1", "0.003")
    assert mine["working_seconds"] == 20 + 30 + 2


def test_today_names_no_agent_whose_cost_went_missing_before_local_midnight(store, project, local_zone):
    """An agent that ended yesterday on the user's exporter spent nothing today, so today's total names no agent
    beside it, though the agent's own row still reads its cost unavailable."""
    yesterday = MIDNIGHT - timedelta(hours=2)
    _launch(store=store, project=project, session_id="ended", work_item_id=None, at=yesterday,
            telemetry="user_exporter")
    _turn(store=store, project=project, session_id="ended", index=0, began=yesterday, requests=[])
    _append(store=store, event=ev.SessionEnded(
        **_envelope(project=project, session_id="ended"), source="launcher", at=yesterday + timedelta(minutes=5),
        data=ev.ReasonData(reason="closed"),
    ))

    state = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER)

    assert _costs(state)["ended"]["cost_unavailable"]
    assert state.today.agents_without_cost == 0
    # A turn today names it again.
    _turn(store=store, project=project, session_id="ended", index=1, began=MIDNIGHT + timedelta(hours=1), requests=[])
    assert _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER).today.agents_without_cost == 1


def test_todays_working_time_equals_the_agents_when_all_their_work_is_today(store, project, local_zone):
    start = MIDNIGHT + timedelta(hours=1)
    for session_id in ("build", "review"):
        _launch(store=store, project=project, session_id=session_id, work_item_id=None, at=start)
    _turn(store=store, project=project, session_id="build", index=0, began=start, seconds=25, requests=[
        _request(session_id="build", request_id="a", turn=0, at=start + timedelta(seconds=2), cost="0.01"),
        _request(session_id="build", request_id="b", turn=0, at=start + timedelta(seconds=9), cost="0.01"),
    ])
    _turn(store=store, project=project, session_id="review", index=0, began=start + timedelta(minutes=1), seconds=12,
          requests=[_request(session_id="review", request_id="a", turn=0, at=start + timedelta(minutes=1, seconds=1),
                             cost="0.02")])
    # An open turn holds its settled requests' seconds until the turn clock replaces them.
    open_turn = start + timedelta(minutes=5)
    _append(store=store, event=_turn_started(project=project, session_id="build", index=1, at=open_turn))
    for n in range(3):
        at = open_turn + timedelta(seconds=4 * n + 1)
        record_request(db_uri=store.db_uri, request=_request(
            session_id="build", request_id=f"open-{n}", turn=1, at=at, cost="0.001",
        ), now=at)

    state = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER)

    costs = _costs(state)
    assert costs["build"]["working_seconds"] > 25
    assert state.today.working_seconds == pytest.approx(
        sum(cost["working_seconds"] for cost in costs.values()), abs=1e-9,
    )
    assert state.today.usd_priced == sum(cost["usd_priced"] for cost in costs.values())


def test_without_an_owner_today_is_zero_from_midnight_and_no_agent_carries_a_cost(store, project, local_zone):
    start = MIDNIGHT + timedelta(hours=1)
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=start)
    _turn(store=store, project=project, session_id="agent", index=0, began=start, requests=[
        _request(session_id="agent", request_id="a", turn=0, at=start + timedelta(seconds=1), cost="0.01"),
    ])

    state = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=None)

    assert state.today.model_dump() == {"since": MIDNIGHT, "usd_priced": 0, "unpriced_requests": 0,
                                        "working_seconds": 0, "agents_without_cost": 0}
    # The agent has a priced run and a row; with no owner, as with work items, it carries no cost.
    assert store.rows(sql="SELECT session_id, usd_priced FROM factory_run_rollups") == [("agent", 10_000)]
    assert [row.session_id for row in state.sessions] == ["agent"]
    assert state.session_costs == []


def test_another_owners_agent_carries_no_cost_in_the_snapshot(store, project, local_zone):
    """After an account switch on one Mac, the rows' costs match today's total:
    the other owner's agent keeps its row and carries no cost."""
    start = MIDNIGHT + timedelta(hours=1)
    _launch(store=store, project=project, session_id="mine", work_item_id=None, at=start)
    _launch_as(store=store, project=project, session_id="theirs", user_id="someone", at=start)
    _turn(store=store, project=project, session_id="mine", index=0, began=start, requests=[
        _request(session_id="mine", request_id="a", turn=0, at=start + timedelta(seconds=1), cost="0.01"),
    ])
    _turn(store=store, project=project, session_id="theirs", index=0, began=start, user_id="someone", requests=[
        _request(session_id="theirs", request_id="a", turn=0, at=start + timedelta(seconds=1), cost="5"),
    ])

    state = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER)

    assert store.rows(sql="SELECT session_id, usd_priced FROM factory_run_rollups ORDER BY session_id") == [
        ("mine", 10_000), ("theirs", 5_000_000),
    ]
    assert {row.session_id for row in state.sessions} == {"mine", "theirs"}
    assert set(_costs(state)) == {"mine"}
    assert state.today.usd_priced == sum(cost["usd_priced"] for cost in _costs(state).values()) == 10_000


@pytest.mark.parametrize(("now", "midnight"), [
    (NOW, MIDNIGHT),
    # The day daylight saving time ends starts at UTC-4, though it is UTC-5 by 11:00.
    (datetime(2026, 11, 1, 16, tzinfo=UTC), datetime(2026, 11, 1, 4, tzinfo=UTC)),
    # 23:30 on 1 November in New York is already 2 November in UTC.
    (datetime(2026, 11, 2, 4, 30, tzinfo=UTC), datetime(2026, 11, 1, 4, tzinfo=UTC)),
    # The day daylight saving time starts begins at UTC-5.
    (datetime(2026, 3, 8, 18, tzinfo=UTC), datetime(2026, 3, 8, 5, tzinfo=UTC)),
])
def test_local_midnight_follows_the_sidecars_zone(local_zone, now, midnight):
    assert local_midnight(now=now) == midnight


@pytest.mark.parametrize("path", ["admission", "deadline"])
async def test_a_settled_request_wakes_the_streams_and_the_next_snapshot_counts_it(store, project, path):
    began = datetime(2026, 11, 2, 9, tzinfo=UTC)
    _launch(store=store, project=project, session_id="agent", work_item_id=None, at=began)
    _append(store=store, event=_turn_started(project=project, session_id="agent", index=0, at=began))
    request = _request(session_id="agent", request_id="live", turn=0, at=began + timedelta(seconds=1), cost="0.25")
    ended = began + timedelta(seconds=10)
    if path == "deadline":
        record_request(db_uri=store.db_uri, request=request, now=request.began_at)
    _append(store=store, event=_turn_ended(project=project, session_id="agent", index=0, at=ended))
    assert _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER).session_costs[0].usd_priced == 0

    async with notifier_for(db_uri=store.db_uri).subscribe() as stream:
        if path == "admission":
            # Delivered after the turn's settle window, the request settles as it arrives.
            await asyncio.to_thread(record_request, db_uri=store.db_uri, request=request, now=ended + SETTLED)
        else:
            assert await asyncio.to_thread(flush_due_requests, db_uri=store.db_uri, now=ended + SETTLED) == 1
        assert await stream.wait(timeout=1)

    cost, = _read_snapshot(db_uri=store.db_uri, now=NOW, owner_user_id=OWNER).session_costs
    assert cost.usd_priced == 250_000
