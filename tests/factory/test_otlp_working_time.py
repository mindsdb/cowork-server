"""Claude exports can complete a request before Stop and reach Factory after it."""

from datetime import datetime
from unittest.mock import Mock

import pytest
from alembic import command

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import otlp_store
from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.measurement_writer import _next_deadline, flush_due_requests
from cowork.factory.otlp_observations import Observation
from cowork.factory.write_path import dispose_engines
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_store import boundary, no_silence_checks, request
from tests.factory.test_session_records import _launch, _work_item, store as session_store

pytestmark = pytest.mark.usefixtures(no_silence_checks.__name__)

store = session_store


@pytest.fixture
def tab(store, factory_work_item_project):
    project = factory_work_item_project
    item = _work_item(store=store, project=project)
    _launch(store=store, project=project, session_id="tab", work_item_id=item, at=when(0),
            launch_mode="own_login", telemetry="cowork")
    [(launch,)] = store.rows(sql="SELECT seq FROM factory_events WHERE kind='session.launching'")
    scope = SessionScope(db_uri=store.db_uri, user_id="owner", project_id=project, work_item_id=item,
                         harness="claude_code", flow_agent="start_work", launch_mode="own_login", launch_seq=launch)
    return store, CapabilityRecord("telemetry", "tab", scope)


def receive(monkeypatch, capability, observation, *, second):
    clock = Mock(wraps=datetime)
    clock.now.return_value = when(second)
    monkeypatch.setattr(otlp_store, "datetime", clock)
    otlp_store.ingest_logs(capability=capability, observations=[observation])


def check_totals(store, *, working, idle):
    assert store.rows(sql="SELECT working_seconds, idle_gap_seconds FROM factory_turn_records") == [(working, idle)]
    assert store.rows(sql="SELECT working_seconds, idle_gap_seconds FROM factory_run_rollups") == [(working, idle)]
    for table in ("factory_turn_rollups", "factory_session_records", "factory_work_item_rollups"):
        assert store.rows(sql=f"SELECT working_seconds FROM {table}") == [(working,)]


@pytest.mark.parametrize("after_stop", [False, True])
def test_both_ends_of_a_call_identify_activity_without_moving_its_start(tab, monkeypatch, after_stop):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt="one")
    call = request("call", 1000, "one", duration_ms=800_000)
    if not after_stop:
        receive(monkeypatch, cap, call, second=1001)
    boundary(store, cap, 1200, 1, open_turn=False, prompt="one")
    if after_stop:
        dispose_engines()
        receive(monkeypatch, cap, call, second=1201)
    check_totals(store, working=1200, idle=0)
    flush_due_requests(db_uri=store.db_uri, now=when(1230))
    receive(monkeypatch, cap, call, second=1250)
    assert store.rows(sql="SELECT working_seconds, latency_ms FROM factory_request_records") == [(1000, 800_000)]
    check_totals(store, working=1200, idle=0)
    # The facts inserted at Stop remain append-only, including when the view exposes a later correction.
    assert store.rows(sql="SELECT working_seconds, idle_gap_seconds FROM factory_turn_record_facts") == [
        (0, 1200) if after_stop else (1200, 0),
    ]


@pytest.mark.parametrize("arrived,expected", [(1201, 600), (1231, 0)])
def test_agent_view_request_uses_only_the_remaining_grace_period(tab, monkeypatch, arrived, expected):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt=None, source="agent_view")
    boundary(store, cap, 1200, 1, open_turn=False, prompt=None, source="agent_view")
    call = request("midpoint", 600, None)
    receive(monkeypatch, cap, call, second=arrived)
    flush_due_requests(db_uri=store.db_uri, now=when(1250))
    assert store.rows(sql="SELECT working_seconds FROM factory_request_records") == [(expected,)]
    check_totals(store, working=expected * 2, idle=1200 - expected * 2)
    assert store.rows(sql="SELECT COUNT(*) FROM factory_unclaimed_work WHERE idle") == [(0,)]


def test_tool_only_export_corrects_the_closed_turn_once(tab, monkeypatch):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt="one")
    boundary(store, cap, 1200, 1, open_turn=False, prompt="one")
    tool = Observation(kind="tool_result", at=when(600), prompt_id="one",
                       attributes={"tool_use_id": "call", "tool_name": "Read", "success": True})
    receive(monkeypatch, cap, tool, second=1201)
    receive(monkeypatch, cap, tool, second=1202)
    check_totals(store, working=1200, idle=0)
    assert _next_deadline(db_uri=store.db_uri) is None
    assert store.rows(sql="SELECT count(*) FROM factory_events WHERE kind='tool.used'") == [(1,)]
    assert store.rows(sql="SELECT working_seconds FROM factory_turn_record_facts") == [(0,)]


def test_worker_expires_remaining_idle_spans_without_another_export(tab):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt=None, source="agent_view")
    boundary(store, cap, 1200, 1, open_turn=False, prompt=None, source="agent_view")
    dispose_engines()
    assert _next_deadline(db_uri=store.db_uri) == when(1230)
    flush_due_requests(db_uri=store.db_uri, now=when(1230))
    assert _next_deadline(db_uri=store.db_uri) is None
    assert store.rows(sql="SELECT count(*) FROM factory_unclaimed_work") == [(0,)]
    check_totals(store, working=0, idle=1200)


@pytest.mark.sqlite_only
def test_corrected_times_survive_downgrade_and_reupgrade(tab, monkeypatch):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt="one")
    boundary(store, cap, 1400, 1, open_turn=False, prompt="one")
    receive(monkeypatch, cap, request("partial", 300, "one"), second=1401)
    check_totals(store, working=300, idle=1100)
    dispose_engines()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "d46ae7f16144")
            for table in ("factory_turn_records", "factory_run_rollups"):
                assert db.exec_driver_sql(f"SELECT working_seconds, idle_gap_seconds FROM {table}").all() == [(300, 1100)]
            assert db.exec_driver_sql("SELECT count(*) FROM factory_unclaimed_work WHERE idle").scalar_one() == 0
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    check_totals(store, working=300, idle=1100)


def test_correction_preserves_previous_request_credit(tab, monkeypatch):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt="one")
    for index, second in enumerate((0, 20)):
        receive(monkeypatch, cap, request(f"call-{index}", second, "one"), second=second)
    assert store.rows(sql="SELECT request_id, working_seconds FROM factory_request_records") == [("call-0", 20)]
    boundary(store, cap, 1220, 1, open_turn=False, prompt="one")
    receive(monkeypatch, cap, request("call-2", 620, "one"), second=1221)
    flush_due_requests(db_uri=store.db_uri, now=when(1250))
    assert store.rows(sql="SELECT request_id, working_seconds FROM factory_request_records ORDER BY request_id") == [
        ("call-0", 20), ("call-1", 600), ("call-2", 600),
    ]
    check_totals(store, working=1220, idle=0)
