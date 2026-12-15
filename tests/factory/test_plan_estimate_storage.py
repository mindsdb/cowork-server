"""Plan revisions remain ordered through a store upgrade and rollback."""

import json
from sys import float_info

from alembic import command

from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.measurement_contracts import estimate_ratio
from tests.factory.test_work_item_cost import OWNER, store


def test_unrepresentable_ratio_is_unavailable():
    assert estimate_ratio(basis="build_after_go", high_hours=0.5, took_hours=float_info.max) is None
    assert estimate_ratio(basis="build_after_go", high_hours=1, took_hours=float_info.max) == float_info.max


def test_plan_revisions_survive_upgrade_and_downgrade(store):
    affected = store.item()
    intact = store.item()
    store.agent("live", affected, "review")
    store.agent("untouched", intact, "review")
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "7d89e1c4f60b")
            first, second = {"high_hours": 4}, {"high_hours": 6}
            connection.exec_driver_sql(
                "INSERT INTO factory_run_rollups(session_id, estimates) VALUES (?, ?)",
                [("build", json.dumps([first, second])), ("debug", "[]")],
            )
            connection.exec_driver_sql("""
                INSERT INTO factory_work_item_rollups(work_item_id, started_at, took_hours, cost_line)
                VALUES ('erased', '2026-10-01', 2, '{"took_hours":2}')
            """)
            connection.exec_driver_sql("""
                INSERT INTO factory_session_rows(session_id, user_id, project_id, projection)
                VALUES ('live', ?, ?, '{"reseeded_launch_seq":1}')
            """, (OWNER, store.project))
            connection.exec_driver_sql("""
                UPDATE factory_work_item_rollups SET took_hours=1, cost_line='{"took_hours":1}'
                WHERE work_item_id IN (?, ?)
            """, (affected, intact))
            command.upgrade(config, "79ea341bc602")
            read = connection.exec_driver_sql
            assert [json.loads(row.value) for row in read(
                "SELECT value FROM factory_plan_estimates WHERE session_id='build' ORDER BY id"
            )] == [first, second]
            assert read("SELECT count(work_item_close_seconds) FROM factory_run_rollups").scalar_one() == 0
            assert read("""SELECT took_hours, json_extract(cost_line, '$.took_hours')
                           FROM factory_work_item_rollups WHERE work_item_id='erased'""").one() == (None, None)
            for item, expected in [(affected, None), (intact, 1)]:
                assert read("""SELECT took_hours, json_extract(cost_line, '$.took_hours')
                               FROM factory_work_item_rollups WHERE work_item_id=?""", (item,)).one() == (expected, expected)
            third = {"high_hours": 8}
            read("INSERT INTO factory_plan_estimates(session_id, value) VALUES ('build', ?)", (json.dumps(third),))
            command.downgrade(config, "7d89e1c4f60b")
            restored = {sid: json.loads(history) for sid, history in read(
                "SELECT session_id, estimates FROM factory_run_rollups WHERE session_id IN ('build','debug')"
            )}
            assert restored == {"build": [first, second, third], "debug": []}
    finally:
        engine.dispose()
