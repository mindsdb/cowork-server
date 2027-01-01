"""Tool observations through the same append path used by harness adapters."""

import pytest
from alembic import command

from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.write_path import dispose_engines
from tests.factory.test_measurement_timing import emit


def counts(measurement_store):
    return measurement_store.rows(sql="SELECT tool_calls, tool_failures FROM factory_run_rollups")


@pytest.mark.parametrize("sources", [("hook", "otel"), ("otel", "hook")])
def test_correlated_tool_prefers_telemetry_in_both_orders(measurement_store, sources):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    for second, source in enumerate(sources, 1):
        emit(measurement_store, "tool.used", second, source=source, tool_use_id="id", tool_name=(
            "notion__connection__search" if source == "otel" else "Read"
        ), success=source == "hook")
        dispose_engines()
    assert counts(measurement_store) == [('{"mcp": 1}', 1)]
    assert measurement_store.rows(sql="SELECT tool_calls,tool_failures FROM factory_turn_rollups") == counts(measurement_store)
    assert measurement_store.rows(sql="SELECT name,source FROM factory_measurement_tool_observations") == [("mcp", "otel")]
    assert measurement_store.rows(sql="SELECT count(*) FROM factory_events WHERE kind='tool.used'") == [(2,)]
    emit(measurement_store, "turn.ended", 3, turn_index=0, reason="stop")
    emit(measurement_store, "turn.started", 4, turn_index=1, opened_by="user")
    emit(measurement_store, "tool.used", 5, tool_use_id="id", tool_name="Read", success=True)
    assert measurement_store.rows(sql="SELECT count(*) FROM factory_measurement_tool_observations") == [(2,)]


@pytest.mark.parametrize("chosen", ["hook", "otel"])
def test_adapter_selects_one_source_when_ids_cannot_be_joined(measurement_store, chosen):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    for source in ("hook", "otel"):
        emit(measurement_store, "tool.used", 1, source=source, measurement_source=chosen, tool_name="Read", success=source == "hook")
    assert counts(measurement_store) == [('{"Read": 1}', int(chosen == "otel"))]
    assert measurement_store.rows(sql="SELECT count(*) FROM factory_events WHERE kind='tool.used'") == [(2,)]


def test_upgrade_corrects_previously_counted_tools_and_remembers_the_preferred_source(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    for second, source, tool in ((1, "otel", "notion__connection__search"), (2, "hook", "Read")):
        emit(measurement_store, "tool.used", second, source=source, tool_name=tool, tool_use_id="shared", success=source == "hook")
    engine = migration_engine(db_uri=measurement_store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "aa09f73c815b")
            for table in ("factory_turn_rollups", "factory_run_rollups"):
                db.exec_driver_sql(f"UPDATE {table} SET tool_calls=?,tool_failures=1", ('{"notion__connection__search":1,"Read":1}',))
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    emit(measurement_store, "tool.used", 4, source="hook", tool_name="Read", tool_use_id="shared", success=True)
    assert counts(measurement_store) == [('{"mcp": 1}', 1)]
    assert measurement_store.rows(sql="SELECT tool_calls,tool_failures FROM factory_turn_rollups") == counts(measurement_store)


def test_schema_round_trip_preserves_two_same_named_logical_tool_calls(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    for call in ("one", "two"):
        for source in ("hook", "otel"):
            emit(measurement_store, "tool.used", 1, source=source, tool_name="Read", tool_use_id=call, success=True)
    engine = migration_engine(db_uri=measurement_store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "aa09f73c815b")
            assert db.exec_driver_sql("SELECT json_extract(tool_calls,'$.Read') FROM factory_run_rollups").scalar_one() == 4
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    assert counts(measurement_store) == [('{"Read": 2}', 0)]
