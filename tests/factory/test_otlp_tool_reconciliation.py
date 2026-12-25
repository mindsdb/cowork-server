"""Correlate native tool reports with hook events and preserve exporter replay across upgrades."""

import json

import pytest
from alembic import command

from cowork.factory import events
from cowork.factory.connection_rules import migration_engine
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.otlp_observations import Observation
from cowork.factory.otlp_store import ingest_logs
from cowork.factory.write_path import dispose_engines
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_store import boundary, tab as telemetry_tab

tab = telemetry_tab


def report(second, *, tool_id=None, success=True):
    attrs = {"tool_name": "Read", "success": success, "event.sequence": second}
    if tool_id is not None:
        attrs["tool_use_id"] = tool_id
    return Observation(kind="tool_result", at=when(second), prompt_id="one", attributes=attrs)


def hook(store, cap, tool_id, second, *, success=True, tool_name="Read"):
    append_event(db_uri=store.db_uri, event=events.ToolUsed(
        session_id=cap.session_id, user_id="owner", project_id=cap.scope.project_id, harness="claude_code",
        prompt_id="one", source="hook", at=when(second),
        data=events.ToolUsedData(tool_name=tool_name, tool_use_id=tool_id, success=success),
    ))


def assert_counts(store, *, calls, failures):
    for table in ("factory_run_rollups", "factory_turn_rollups"):
        # ->> reads a key on both databases, and PostgreSQL answers it as text, so it is cast back to a count.
        assert store.rows(sql=f"SELECT CAST(tool_calls->>'Read' AS INTEGER),tool_failures FROM {table}") == [(calls, failures)]


@pytest.mark.parametrize("reports_first", [True, False])
def test_repeated_calls_and_replays_pair_by_multiplicity(tab, reports_first):
    store, cap = tab
    boundary(store, cap, 0, 0, open_turn=True, prompt="one")
    reports = [report(2), report(4, success=False)]
    if reports_first:
        ingest_logs(capability=cap, observations=reports)
        assert_counts(store, calls=2, failures=1)
    hook(store, cap, "first", 1)
    hook(store, cap, "second", 3)
    if not reports_first:
        ingest_logs(capability=cap, observations=reports)
    dispose_engines()
    ingest_logs(capability=cap, observations=list(reversed(reports)))
    assert_counts(store, calls=2, failures=1)
    assert store.rows(sql="SELECT source_event_id FROM factory_events WHERE source='otel' AND kind='tool.used'") == [(None,), (None,)]
    assert store.rows(sql="SELECT count(*) FROM factory_claude_tool_receipts") == [(2,)]


@pytest.mark.parametrize("keyed_first", [True, False])
def test_exact_tool_identity_takes_precedence_over_anonymous_pairing(tab, keyed_first):
    store, cap = tab
    boundary(store, cap, 0, 0, open_turn=True, prompt="one")
    hook(store, cap, "first", 1, success=False)
    hook(store, cap, "second", 2, success=False)
    keyed, anonymous = report(3, tool_id="first"), report(4, success=False)
    batch = [keyed, anonymous] if keyed_first else [anonymous, keyed]
    ingest_logs(capability=cap, observations=batch)
    assert_counts(store, calls=2, failures=1)
    hook(store, cap, "third", 5)
    assert_counts(store, calls=3, failures=1)


@pytest.mark.sqlite_only
def test_receipts_and_legacy_counts_survive_downgrade_upgrade_and_replay(tab):
    store, cap = tab
    boundary(store, cap, 0, 0, open_turn=True, prompt="one")
    hook(store, cap, "first", 1)
    observations = [report(2, success=False), report(3, tool_id="second")]
    ingest_logs(capability=cap, observations=observations)
    assert_counts(store, calls=2, failures=1)
    dispose_engines()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "d46ae7f16144")
            assert db.exec_driver_sql("""
                SELECT count(*) FROM factory_events WHERE kind='tool.used' AND source_event_id GLOB 'tool_result:*'
            """).scalar_one() == 2
            assert db.exec_driver_sql("SELECT json_extract(tool_calls,'$.Read') FROM factory_run_rollups").scalar_one() == 3
            # A legacy receiver could explicitly prefer hooks when the opener came from a hook.
            db.exec_driver_sql("""
                UPDATE factory_events SET data=json_set(data,'$.measurement_source','hook')
                WHERE source='otel' AND json_extract(data,'$.tool_use_id') IS NULL
            """)
            for table in ("factory_run_rollups", "factory_turn_rollups"):
                db.exec_driver_sql(f"""UPDATE {table} SET tool_calls='{{"Read":2}}',tool_failures=0""")
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    ingest_logs(capability=cap, observations=observations)
    assert_counts(store, calls=2, failures=1)
    assert store.rows(sql="SELECT source_event_id FROM factory_events WHERE source='otel' AND kind='tool.used'") == [(None,), (None,)]


@pytest.mark.sqlite_only
@pytest.mark.parametrize("hook_first", [True, False])
def test_unknown_tool_names_match_the_native_other_bucket_and_round_trip(tab, hook_first):
    store, cap = tab
    boundary(store, cap, 0, 0, open_turn=True, prompt="one")
    anonymous = report(2, success=False)
    anonymous.attributes["tool_name"] = "other"
    if hook_first:
        hook(store, cap, "one", 1, tool_name="CustomHookTool")
    ingest_logs(capability=cap, observations=[anonymous])
    if not hook_first:
        hook(store, cap, "one", 1, tool_name="CustomHookTool")
    dispose_engines()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            query = "SELECT tool_calls,tool_failures FROM factory_run_rollups"
            assert db.exec_driver_sql(query).one() == ('{"other": 1}', 1)
            command.downgrade(config, "d46ae7f16144")
            calls, failures = db.exec_driver_sql(query).one()
            assert json.loads(calls) == {"other": 1, "CustomHookTool": 1}
            assert failures == 1
            command.upgrade(config, "heads")
            assert db.exec_driver_sql(query).one() == ('{"other": 1}', 1)
    finally:
        engine.dispose()


@pytest.mark.sqlite_only
def test_upgrade_restores_anonymous_only_tools_on_a_still_open_turn(tab):
    store, cap = tab
    boundary(store, cap, 0, 0, open_turn=True, prompt="one")
    failed = report(2, success=False)
    ingest_logs(capability=cap, observations=[failed])
    dispose_engines()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "d46ae7f16144")
            db.exec_driver_sql("""UPDATE factory_events SET data=json_set(data,'$.measurement_source','hook')
                                  WHERE kind='tool.used' AND source='otel'""")
            db.exec_driver_sql("DELETE FROM factory_turn_rollups WHERE session_id='tab' AND turn_index=0")
            db.exec_driver_sql("UPDATE factory_run_rollups SET tool_calls='{}',tool_failures=NULL WHERE session_id='tab'")
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    boundary(store, cap, 3, 0, open_turn=False, prompt="one")
    ingest_logs(capability=cap, observations=[failed])
    assert_counts(store, calls=1, failures=1)
