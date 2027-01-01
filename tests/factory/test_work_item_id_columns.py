"""Every place the store keeps a work item's ID holds the item's UUID once the store is migrated, and the six tables
keyed by a work item come out of the migration as the models build them.

A new column that holds a work item's ID fails here until it joins a list below, so the revision that rekeys the
store and this walk stay in step with the schema."""

import json
import re
import sqlite3
from typing import Any

import pytest
import sqlalchemy as sa

from cowork.factory.models import FACTORY_METADATA
from cowork.factory.work_item_contracts import canonical_work_item_id
from tests.factory.test_work_item_uuid_migration import seed_and_upgrade

#: The work item's own key and the five foreign keys to it.
ITEM_KEYS = {
    ("factory_work_items", "id"),
    ("factory_work_item_members", "work_item_id"),
    ("factory_work_item_repositories", "work_item_id"),
    ("factory_pull_requests", "work_item_id"),
    ("factory_worktrees", "work_item_id"),
    ("factory_branch_worktrees", "work_item_id"),
}
#: Text columns that copy a work item's ID, with the rows whose value is one.
TEXT_COPIES = {
    ("factory_events", "work_item_id"): "1",
    ("asks", "work_item_id"): "1",
    ("factory_hosted_tabs", "work_item_id"): "1",
    ("factory_library_work_item_filters", "work_item_id"): "1",
    ("factory_agents_views", "work_item_id"): "1",
    ("factory_session_records", "work_item_id"): "1",
    ("library_pages", "work_item_id"): "1",
    ("library_source_requests", "work_item_id"): "1",
    ("library_tray_sends", "work_item_id"): "1",
    ("factory_run_rollups", "work_item_id"): "1",
    ("factory_work_item_rollups", "work_item_id"): "1",
    ("factory_work_items", "combined_into"): "1",
    ("factory_measurement_slices", "scope_id"): "scope = 'item'",
}
#: JSON columns that copy a work item's ID, with the path to each copy; ``*`` is every entry of a list.
JSON_COPIES = (
    ("asks", "proposal", ("work_item_id",)),
    ("asks", "changes", ("*", "work_item_id")),
    ("asks", "changes", ("*", "target_id")),
    ("factory_session_rows", "projection", ("work_item_id",)),
    ("factory_session_rows", "projection", ("kept_branch_owners", "*", "work_item_id")),
    ("factory_work_item_rollups", "cost_line", ("work_item_id",)),
    ("factory_work_item_rollups", "first_estimate", ("work_item_id",)),
    ("factory_plan_estimates", "value", ("work_item_id",)),
    ("factory_work_items", "combined_from", ("*",)),
)
#: Columns whose name reads like a work item's ID but hold something else.
NOT_ITEM_IDS: dict[tuple[str, str], str] = {}
#: Columns in a table a later revision creates, so they hold an item's UUID from their first row, with that revision.
CREATED_AFTER_THE_REKEY = {
    ("factory_memory_sources", "work_item_id"): "9137e8a10e7d",
    ("factory_inbox_read_state", "entry_key"): "b4e1d7c2a9f0",
    ("factory_work_item_comments", "work_item_id"): "f64443ec0924",
    ("factory_coordinator_suggestions", "work_item_id"): "6f5d8a86da0c",
    ("factory_linear_writes", "work_item_id"): "4889ac24bf1e",
    ("factory_branch_volumes", "work_item_id"): "feac0d64feaf",
}

REBUILT_TABLES = sorted({table for table, _ in ITEM_KEYS} | {"factory_branch_leases", "factory_work_item_prompts"})
#: What an ID from before the migration looks like: the public ``wi_<id>`` or a bare row id.
FORMER_ID = re.compile(r"wi_\d+|\d+")


def _names_an_item_id(table: sa.Table, column: sa.Column) -> bool:
    return (column.name == "work_item_id" or column.name.endswith("_work_item_id") or column.name == "combined_into"
            or any(key.target_fullname == "factory_work_items.id" for key in column.foreign_keys))


def test_every_column_that_holds_a_work_item_id_is_walked():
    """A new column named for a work item's ID, or with a foreign key to one, fails here until it joins a list."""
    in_metadata = {
        (table.name, column.name) for table in FACTORY_METADATA.tables.values() for column in table.columns
        if _names_an_item_id(table, column)
    }
    listed = ITEM_KEYS | set(TEXT_COPIES) | set(NOT_ITEM_IDS) | set(CREATED_AFTER_THE_REKEY)
    assert in_metadata - listed == set()
    # No list names a column the schema no longer has.
    for table, column, *_ in [*listed, *JSON_COPIES]:
        assert column in FACTORY_METADATA.tables[table].c, (table, column)


def test_the_migrated_store_has_no_work_item_id_column_the_walk_misses(factory_home):
    """The store a start migrates, the app's revisions not counted, holds no such column outside the lists either."""
    connection = factory_home.connect()
    try:
        names = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        migrated = {
            (table, column[1]) for table in names for column in connection.execute(f"PRAGMA table_info('{table}')")
            if column[1] == "work_item_id" or column[1].endswith("_work_item_id")
        } | {
            (table, key[3]) for table in names for key in connection.execute(f"PRAGMA foreign_key_list('{table}')")
            if (key[2], key[4]) == ("factory_work_items", "id")
        }
    finally:
        connection.close()
    assert migrated - ITEM_KEYS - set(TEXT_COPIES) - set(NOT_ITEM_IDS) - set(CREATED_AFTER_THE_REKEY) == set()


def _values(value: Any, path: tuple[str, ...]) -> list[Any]:
    """Each value at ``path`` in a JSON value; ``*`` steps into every entry of a list."""
    if not path:
        return [value]
    step, rest = path[0], path[1:]
    if step == "*":
        return [found for entry in value if isinstance(value, list) for found in _values(entry, rest)]
    if isinstance(value, dict) and step in value:
        return _values(value[step], rest)
    return []


def _former_id(value: Any) -> bool:
    """Whether ``value`` reads as an ID from before the migration."""
    if value is None:
        return False
    return not isinstance(value, str) or FORMER_ID.fullmatch(value) is not None


def _assert_named(copy: Any, values: list[Any], *, item_ids: set[str]) -> None:
    """No value is an ID from before the migration, and the walk found at least one item's UUID."""
    assert [value for value in values if _former_id(value)] == [], copy
    assert any(value in item_ids for value in values), f"the seeded store holds no copy in {copy}"


@pytest.mark.usefixtures("empty_factory_database")
def test_a_migrated_store_names_every_work_item_by_its_uuid(factory_home):
    seed_and_upgrade(factory_home)
    connection = factory_home.connect()
    try:
        for table, column in sorted(ITEM_KEYS):
            rows = connection.execute(f"SELECT {column}, typeof({column}) FROM {table} WHERE {column} IS NOT NULL")
            values = rows.fetchall()
            assert values, f"the seeded store has no row in {table}"
            assert all(kind == "text" and canonical_work_item_id(work_item_id=value) == value
                       for value, kind in values), (table, column)
        item_ids = {value for (value,) in connection.execute("SELECT id FROM factory_work_items")}
        for (table, column), where in sorted(TEXT_COPIES.items()):
            values = [value for (value,) in connection.execute(f"SELECT {column} FROM {table} WHERE {where}")]
            _assert_named((table, column), values, item_ids=item_ids)
        for table, column, path in JSON_COPIES:
            stored = [json.loads(text) for (text,) in connection.execute(
                f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL",
            )]
            found = [value for each in stored for value in _values(each, path)]
            _assert_named((table, column, path), found, item_ids=item_ids)
    finally:
        connection.close()


def _table_shape(database: Any, table: str) -> dict[str, Any]:
    """What SQLite enforces on ``table``: columns, keys, indexes with their collations, CHECKs and AUTOINCREMENT."""
    engine = sa.create_engine(f"sqlite:///{database}")
    try:
        checks = sorted((check["name"], check["sqltext"]) for check in sa.inspect(engine).get_check_constraints(table))
    finally:
        engine.dispose()
    connection = sqlite3.connect(database)
    try:
        return {**_pragma_shape(connection, table), "checks": checks}
    finally:
        connection.close()


def _pragma_shape(connection: sqlite3.Connection, table: str) -> dict[str, Any]:
    (sql,) = connection.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
    indexes = set()
    for _, name, unique, origin, partial in connection.execute(f"PRAGMA index_list('{table}')"):
        keys = tuple(
            (column, descending, collation)
            for _, _, column, descending, collation, key in connection.execute(f"PRAGMA index_xinfo('{name}')") if key
        )
        # SQLite numbers its own indexes by their order in the CREATE TABLE text, which the shape doesn't need.
        indexes.add((None if name.startswith("sqlite_autoindex_") else name, unique, origin, partial, keys))
    return {
        "columns": {row[1]: tuple(row[2:]) for row in connection.execute(f"PRAGMA table_xinfo('{table}')")},
        "foreign_keys": sorted(tuple(row[2:]) for row in connection.execute(f"PRAGMA foreign_key_list('{table}')")),
        "indexes": indexes,
        "autoincrement": "AUTOINCREMENT" in sql,
    }


@pytest.mark.parametrize("table", REBUILT_TABLES)
def test_the_migrated_table_matches_the_one_the_models_build(factory_home, tmp_path, table):
    """The six rebuilt tables, and the two whose foreign keys point into them, against a fresh store built from
    the models: types, nullability, defaults, keys, ``ON DELETE CASCADE``, uniques, indexes, CHECKs and
    AUTOINCREMENT."""
    built = tmp_path / "models.db"
    engine = sa.create_engine(f"sqlite:///{built}")
    try:
        FACTORY_METADATA.create_all(engine, tables=[FACTORY_METADATA.tables[name] for name in REBUILT_TABLES])
    finally:
        engine.dispose()
    assert _table_shape(factory_home.database, table) == _table_shape(built, table)
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'factory_work_item_counters'") == []
