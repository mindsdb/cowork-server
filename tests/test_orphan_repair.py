"""The repair of rows whose foreign key names a missing parent
(cowork.db.foreign_keys.repair_orphans), and the revision that runs it on a
desktop's SQLite file before the app's connections enforce foreign keys.

A row whose key is ON DELETE CASCADE or NOT NULL is deleted, and any other
loses the dangling link to NULL. A deleted row's own children are found by
the next round's check. The repair reads the schema from SQLite itself, so
these build their own tables rather than the app's models, except the
revision's case, which runs on the app's migrated schema.
"""
from __future__ import annotations

import contextlib
import logging
import sqlite3
from uuid import uuid4

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

from cowork.common.structured_logging import EVENT_FIELDS
from cowork.db import foreign_keys
from cowork.db.connection_rules import MIGRATION_RULES, install_connection_rules
from cowork.db.foreign_keys import (
    ForeignKeyViolation,
    OnDelete,
    OrphanRepair,
    OrphanRepairError,
    TableRepair,
    foreign_key_violations,
    refused_by_foreign_key,
    repair_orphans,
)
from cowork.db.migrations import run_schema_migrations
from test_schema_migrations import _alembic_version, _upgrade_to, expected_head

REVISION_BEFORE_THE_REPAIR = "520cc442e726"

SCHEMA = (
    "CREATE TABLE parents (id INTEGER PRIMARY KEY, name TEXT)",
    # A NOT NULL key, and an optional one: a child whose parent is gone is
    # deleted even though its buddy link alone would only be nulled.
    "CREATE TABLE children (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parents (id),"
    " buddy_id INTEGER REFERENCES parents (id), body TEXT)",
    "CREATE TABLE grandchildren (id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children (id))",
    # Optional, but ON DELETE CASCADE.
    "CREATE TABLE notes (id INTEGER PRIMARY KEY, child_id INTEGER REFERENCES children (id) ON DELETE CASCADE)",
    # Optional links with no action.
    "CREATE TABLE links (id INTEGER PRIMARY KEY, child_id INTEGER REFERENCES children (id),"
    " parent_id INTEGER REFERENCES parents (id))",
    # A key of two columns.
    "CREATE TABLE regions (code TEXT, zone TEXT, PRIMARY KEY (code, zone))",
    "CREATE TABLE sites (id INTEGER PRIMARY KEY, code TEXT, zone TEXT,"
    " FOREIGN KEY (code, zone) REFERENCES regions (code, zone))",
)

# Every row points at a parent that exists.
CLEAN_ROWS = (
    "INSERT INTO parents VALUES (1, 'one')",
    "INSERT INTO children VALUES (1, 1, 1, 'kept body')",
    "INSERT INTO grandchildren VALUES (1, 1)",
    "INSERT INTO notes VALUES (1, 1)",
    "INSERT INTO links VALUES (1, 1, 1)",
    "INSERT INTO regions VALUES ('eu', 'west')",
    "INSERT INTO sites VALUES (1, 'eu', 'west')",
)

# Parent 2 and child 99 do not exist. Child 2's own rows only dangle once the
# first round deletes child 2.
ORPHANED_ROWS = (
    "INSERT INTO children VALUES (2, 2, 2, 'secret body')",
    "INSERT INTO grandchildren VALUES (2, 2)",
    "INSERT INTO notes VALUES (2, 2)",
    "INSERT INTO notes VALUES (3, 99)",
    "INSERT INTO links VALUES (2, 2, 1)",
    "INSERT INTO links VALUES (3, 1, 2)",
    "INSERT INTO sites VALUES (2, 'us', 'east')",
)

TABLES = ("parents", "children", "grandchildren", "notes", "links", "regions", "sites")


@pytest.fixture
def engine():
    """An in-memory database on the migration's connection rules: foreign keys
    off, as every migration runs."""
    engine = sa.create_engine("sqlite://", poolclass=StaticPool)
    install_connection_rules(engine, rules=MIGRATION_RULES)
    with engine.begin() as connection:
        for statement in SCHEMA:
            connection.exec_driver_sql(statement)
    yield engine
    engine.dispose()


def _insert(engine, statements) -> None:
    with engine.begin() as connection:
        for statement in statements:
            connection.exec_driver_sql(statement)


def _contents(engine) -> dict[str, list[tuple]]:
    with engine.connect() as connection:
        return {
            table: [tuple(row) for row in connection.exec_driver_sql(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()]
            for table in TABLES
        }


def _repair(engine) -> OrphanRepair:
    with engine.begin() as connection:
        return repair_orphans(connection)


def _check(engine) -> list[tuple]:
    with engine.connect() as connection:
        return connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()


@pytest.fixture
def repair_lines(monkeypatch, caplog):
    """The warning lines the repair wrote. The migration tests' alembic env
    calls fileConfig, which disables every logger that existed before it for
    the rest of the session, so the repair's logger is turned back on first."""
    monkeypatch.setattr(foreign_keys.logger, "disabled", False)
    caplog.set_level(logging.DEBUG, logger=foreign_keys.logger.name)

    def lines() -> list[logging.LogRecord]:
        return [
            record for record in caplog.records
            if record.name == foreign_keys.logger.name and record.levelno >= logging.WARNING
        ]

    return lines


def test_the_check_names_each_broken_key_with_what_the_repair_needs(engine):
    _insert(engine, CLEAN_ROWS + ORPHANED_ROWS)

    with engine.connect() as connection:
        violations = set(foreign_key_violations(connection))

    assert violations == {
        ForeignKeyViolation(
            table="children", rowid=2, parent_table="parents", columns=("parent_id",),
            on_delete=OnDelete.NO_ACTION, nullable=False,
        ),
        ForeignKeyViolation(
            table="children", rowid=2, parent_table="parents", columns=("buddy_id",),
            on_delete=OnDelete.NO_ACTION, nullable=True,
        ),
        ForeignKeyViolation(
            table="notes", rowid=3, parent_table="children", columns=("child_id",),
            on_delete=OnDelete.CASCADE, nullable=True,
        ),
        ForeignKeyViolation(
            table="links", rowid=3, parent_table="parents", columns=("parent_id",),
            on_delete=OnDelete.NO_ACTION, nullable=True,
        ),
        ForeignKeyViolation(
            table="sites", rowid=2, parent_table="regions", columns=("code", "zone"),
            on_delete=OnDelete.NO_ACTION, nullable=True,
        ),
    }


def test_an_orphan_goes_with_its_own_children_and_a_dangling_optional_link_is_nulled(engine, repair_lines):
    _insert(engine, CLEAN_ROWS + ORPHANED_ROWS)

    repaired = _repair(engine)

    assert repaired == OrphanRepair(
        tables=(
            TableRepair(table="children", deleted_rows=1, nulled_rows=0),
            TableRepair(table="grandchildren", deleted_rows=1, nulled_rows=0),
            TableRepair(table="links", deleted_rows=0, nulled_rows=2),
            TableRepair(table="notes", deleted_rows=2, nulled_rows=0),
            TableRepair(table="sites", deleted_rows=0, nulled_rows=1),
        )
    )
    assert _contents(engine) == {
        "parents": [(1, "one")],
        "children": [(1, 1, 1, "kept body")],
        "grandchildren": [(1, 1)],
        "notes": [(1, 1)],
        # Link 2 lost the child the first round deleted; link 3 never had its parent.
        "links": [(1, 1, 1), (2, None, 1), (3, 1, None)],
        "regions": [("eu", "west")],
        "sites": [(1, "eu", "west"), (2, None, None)],
    }
    assert _check(engine) == []

    lines = repair_lines()
    assert [(line.levelname, line.getMessage()) for line in lines] == [
        ("WARNING", "Repaired rows whose foreign key named a missing parent")
    ] * 5
    assert [(line.event, line.table, line.deleted_rows, line.nulled_rows) for line in lines] == [
        ("orphan_rows_repaired", table.table, table.deleted_rows, table.nulled_rows) for table in repaired.tables
    ]
    # The JSON formatter keeps only the fields EVENT_FIELDS names.
    assert {"event", "table", "deleted_rows", "nulled_rows"} <= EVENT_FIELDS
    assert not any("secret body" in repr(vars(line)) for line in lines)


def test_a_clean_database_changes_no_row_and_logs_nothing(engine, repair_lines):
    _insert(engine, CLEAN_ROWS)
    before = _contents(engine)

    assert _repair(engine) == OrphanRepair(tables=())

    assert _contents(engine) == before
    assert {table: len(rows) for table, rows in before.items()} == dict.fromkeys(TABLES, 1)
    assert _check(engine) == []
    assert repair_lines() == []


def test_a_repair_that_needs_more_rounds_than_the_bound_raises_and_logs_nothing(engine, repair_lines, monkeypatch):
    """Child 2's grandchild dangles only after the first round, so one round
    is not enough. The raise leaves the rollback to the caller's transaction."""
    _insert(engine, CLEAN_ROWS + ORPHANED_ROWS)
    before = _contents(engine)
    monkeypatch.setattr(foreign_keys, "MAX_REPAIR_ROUNDS", 1)

    with pytest.raises(OrphanRepairError, match="after 1 rounds"):
        _repair(engine)

    assert _contents(engine) == before
    assert repair_lines() == []


def test_an_orphan_in_a_without_rowid_table_stops_the_repair(engine):
    """This schema has no WITHOUT ROWID table, and the repair finds a row by
    its rowid, so such a row is refused by name rather than guessed at."""
    _insert(engine, CLEAN_ROWS)
    _insert(engine, (
        "CREATE TABLE tags (name TEXT PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parents (id)) WITHOUT ROWID",
        "INSERT INTO tags VALUES ('lost', 2)",
    ))

    with engine.connect() as connection:
        [violation] = foreign_key_violations(connection)
    assert (violation.table, violation.rowid) == ("tags", None)
    with pytest.raises(OrphanRepairError, match="tags is a WITHOUT ROWID table"):
        _repair(engine)


def test_the_app_schema_has_no_without_rowid_table():
    """The WITHOUT ROWID refusal above is all the repair needs while this holds."""
    migrated = sa.create_engine("sqlite://", poolclass=StaticPool)
    try:
        run_schema_migrations(migrated, "sqlite://")
        with migrated.connect() as connection:
            definitions = connection.exec_driver_sql("SELECT sql FROM sqlite_master WHERE type = 'table'").scalars()
            assert not any("WITHOUT ROWID" in (definition or "").upper() for definition in definitions)
    finally:
        migrated.dispose()


# -- the revision ---------------------------------------------------------------


def test_the_revision_repairs_an_orphan_in_a_file_stamped_at_the_revision_before_it(tmp_path, repair_lines):
    """A conversation whose project is gone goes, with its message and that
    message's event, over three rounds; a run that pointed at it keeps its
    row and loses the link. The conversation whose project exists keeps
    everything."""
    path = tmp_path / "cowork.db"
    uri = f"sqlite:///{path}"
    engine = sa.create_engine(uri)
    _upgrade_to(engine, uri, REVISION_BEFORE_THE_REPAIR)
    engine.dispose()
    project, kept, orphan, gone_project, schedule = (uuid4().hex for _ in range(5))
    kept_message, orphan_message, orphan_run = (uuid4().hex for _ in range(3))
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.executemany(
            "INSERT INTO projects (id, name, path) VALUES (?, ?, ?)", [(project, "alpha", "/projects/alpha")]
        )
        connection.executemany(
            "INSERT INTO conversations (id, topic, project_id) VALUES (?, ?, ?)",
            [(kept, "kept", project), (orphan, "orphan", gone_project)],
        )
        connection.executemany(
            "INSERT INTO messages (id, conversation_id, role, content) VALUES (?, ?, 'user', 'hello')",
            [(kept_message, kept), (orphan_message, orphan)],
        )
        connection.executemany(
            "INSERT INTO message_events (id, message_id, sequence_number) VALUES (?, ?, 0)",
            [(uuid4().hex, kept_message), (uuid4().hex, orphan_message)],
        )
        connection.execute(
            "INSERT INTO schedules (id, title, prompt, cadence, next_run_at, project_id, model) "
            "VALUES (?, 'Daily', 'Summarize', 'daily', '2026-01-01 09:00:00', ?, 'model')",
            (schedule, project),
        )
        connection.execute(
            "INSERT INTO schedule_runs (id, schedule_id, started_at, status, conversation_id) "
            "VALUES (?, ?, '2026-01-01 09:00:00', 'succeeded', ?)",
            (orphan_run, schedule, orphan),
        )
        connection.commit()

    migrated = sa.create_engine(uri)
    try:
        run_schema_migrations(migrated, uri)
    finally:
        migrated.dispose()

    assert _alembic_version(path) == expected_head()
    with contextlib.closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT id FROM conversations").fetchall() == [(kept,)]
        assert connection.execute("SELECT id FROM messages").fetchall() == [(kept_message,)]
        assert connection.execute("SELECT count(*) FROM message_events").fetchone() == (1,)
        assert connection.execute("SELECT id, conversation_id FROM schedule_runs").fetchall() == [(orphan_run, None)]
    assert sorted((line.table, line.deleted_rows, line.nulled_rows) for line in repair_lines()) == [
        ("conversations", 1, 0),
        ("message_events", 1, 0),
        ("messages", 1, 0),
        ("schedule_runs", 0, 1),
    ]


def test_the_revision_changes_nothing_in_a_file_with_no_orphan(tmp_path, repair_lines):
    path = tmp_path / "cowork.db"
    uri = f"sqlite:///{path}"
    engine = sa.create_engine(uri)
    _upgrade_to(engine, uri, REVISION_BEFORE_THE_REPAIR)
    engine.dispose()
    project, conversation = uuid4().hex, uuid4().hex
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("INSERT INTO projects (id, name, path) VALUES (?, 'alpha', '/projects/alpha')", (project,))
        connection.execute(
            "INSERT INTO conversations (id, topic, project_id) VALUES (?, 'kept', ?)", (conversation, project)
        )
        connection.commit()

    migrated = sa.create_engine(uri)
    try:
        run_schema_migrations(migrated, uri)
    finally:
        migrated.dispose()

    assert _alembic_version(path) == expected_head()
    with contextlib.closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT id, project_id FROM conversations").fetchall() == [(conversation, project)]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert repair_lines() == []


# -- the refusal a write gets ---------------------------------------------------


def _sqlite_refusal(statement: str) -> IntegrityError:
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("CREATE TABLE parents (id INTEGER PRIMARY KEY)")
        connection.execute("CREATE TABLE children (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parents (id))")
        connection.execute("INSERT INTO parents VALUES (1)")
        try:
            connection.execute(statement)
        except sqlite3.IntegrityError as error:
            return IntegrityError(statement, (), error)
    raise AssertionError(f"{statement} was not refused")


def test_a_foreign_key_refusal_is_told_from_every_other_integrity_error():
    import psycopg.errors

    assert refused_by_foreign_key(_sqlite_refusal("INSERT INTO children VALUES (1, 2)"))
    assert not refused_by_foreign_key(_sqlite_refusal("INSERT INTO parents VALUES (1)"))
    assert not refused_by_foreign_key(_sqlite_refusal("INSERT INTO children VALUES (1, NULL)"))
    assert refused_by_foreign_key(IntegrityError("INSERT", (), psycopg.errors.ForeignKeyViolation("refused")))
    assert not refused_by_foreign_key(IntegrityError("INSERT", (), psycopg.errors.UniqueViolation("refused")))
    assert not refused_by_foreign_key(IntegrityError("INSERT", (), psycopg.errors.NotNullViolation("refused")))
