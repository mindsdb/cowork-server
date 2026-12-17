"""The start refuses a data store this build can't open, with a line that
names why, and upgrades an unstamped one in place only when asked to."""

import contextlib
import hashlib
import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

from cowork.db import migrations
from cowork.db.data_store_refusal import (
    UPGRADE_UNSTAMPED_STORE_ENV,
    DataStoreRefusal,
    DataStoreRefusedError,
    refusal_line,
)
from cowork.db.migrations import (
    _model_tables,
    INITIAL_REVISION,
    INITIAL_SCHEMA_TABLES,
    DatabaseSchemaAheadError,
    UnstampedDataStoreError,
    run_schema_migrations,
)
from tests.test_schema_migrations import _upgrade_to, expected_head

BACKUP_NAME = "cowork.db.pre-migration"
SEEDED_PROJECT = ("p1", "alpha", "/projects/alpha")


def _uri(path: Path) -> str:
    return f"sqlite:///{path}"


def _cowork_model_tables() -> frozenset[str]:
    """This build's model tables: every table a cowork model module defines
    (_model_tables), less the test-only ones other test modules add to
    SQLModel.metadata, such as test_scoped_session's notes. A shard that ran
    one of those first would add them to a store built from the metadata."""
    _model_tables()
    return frozenset(
        mapper.local_table.name for mapper in SQLModel._sa_registry.mappers
        if mapper.class_.__module__.startswith("cowork.")
    )


def _create_model_tables(engine) -> None:
    """Create this build's model tables only (_cowork_model_tables)."""
    SQLModel.metadata.create_all(engine, tables=[SQLModel.metadata.tables[name] for name in sorted(_cowork_model_tables())])


def _model_built_store(folder: Path) -> Path:
    """A store whose tables come straight from the models, as a test run's
    ``create_all`` makes them: every table, no ``alembic_version``. The
    session's ``db_schema`` fixture has imported every model module."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cowork.db"
    engine = create_engine(_uri(path))
    try:
        _create_model_tables(engine)
    finally:
        engine.dispose()
    _seed_project(path)
    return path


def _first_schema_store(folder: Path) -> Path:
    """A pre-Alembic store: the first revision's tables and no stamp."""
    path = folder / "cowork.db"
    engine = create_engine(_uri(path))
    try:
        _upgrade_to(engine, _uri(path), INITIAL_REVISION)
    finally:
        engine.dispose()
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TABLE alembic_version")
        connection.commit()
    assert _tables(path) == INITIAL_SCHEMA_TABLES
    _seed_project(path)
    return path


def _seed_project(path: Path) -> None:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("INSERT INTO projects (id, name, path, is_active) VALUES (?, ?, ?, 1)", SEEDED_PROJECT)
        connection.commit()


def _migrate(path: Path, *, upgrade_unstamped_store: bool = False) -> None:
    engine = create_engine(_uri(path))
    try:
        run_schema_migrations(engine, _uri(path), upgrade_unstamped_store=upgrade_unstamped_store)
    finally:
        engine.dispose()


def _tables(path: Path) -> set[str]:
    return _names(path, kind="table")


def _names(path: Path, *, kind: str) -> set[str]:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name NOT LIKE 'sqlite~_%' ESCAPE '~'", (kind,)
        )
        return {row[0] for row in rows}


def _stamp(path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return [row[0] for row in connection.execute("SELECT version_num FROM alembic_version")]


def _seeded_project(path: Path) -> tuple[str, str, str] | None:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return connection.execute("SELECT id, name, path FROM projects WHERE id = ?", SEEDED_PROJECT[:1]).fetchone()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entries_beside(path: Path) -> list[str]:
    return sorted(entry.name for entry in path.parent.iterdir() if entry.name != path.name)


def _refusal_lines(captured: str) -> list[str]:
    return [line for line in captured.splitlines() if line.startswith("cowork-server: ")]


def test_the_refusal_codes_and_the_line_the_desktop_app_reads():
    """The desktop app holds these codes, the line's shape and the setting's
    name (src/shared/server-launch.ts), so a change here changes it there."""
    assert {refusal.name: refusal.value for refusal in DataStoreRefusal} == {
        "UNSTAMPED": "data_store_unstamped",
        "NEWER": "data_store_newer",
        "MIGRATION_FAILED": "data_store_migration_failed",
    }
    assert UPGRADE_UNSTAMPED_STORE_ENV == "COWORK_UPGRADE_UNSTAMPED_STORE"
    for refusal in DataStoreRefusal:
        line = refusal_line(refusal=refusal)
        assert line.startswith(f"cowork-server: [{refusal.value}] ")
        assert "\n" not in line


def test_an_unstamped_store_past_the_first_schema_is_refused_and_left_as_it_was(tmp_path, capfd, caplog):
    path = _model_built_store(tmp_path)
    backup = tmp_path / BACKUP_NAME
    backup.write_bytes(b"the copy an earlier start took")
    before = _digest(path)

    with caplog.at_level(logging.ERROR), pytest.raises(UnstampedDataStoreError) as refused:
        _migrate(path)

    assert refused.value.refusal is DataStoreRefusal.UNSTAMPED
    assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.UNSTAMPED)]
    assert _digest(path) == before
    assert "alembic_version" not in _tables(path)
    # No copy is written, and the one an earlier start left stays.
    assert _entries_beside(path) == [BACKUP_NAME]
    assert backup.read_bytes() == b"the copy an earlier start took"
    logged = [
        record
        for record in caplog.records
        if record.name == "cowork.db.migrations" and record.levelno == logging.ERROR
    ]
    assert [record.event for record in logged] == ["data_store_unstamped"]


def test_the_upgrade_setting_updates_an_unstamped_store_in_place(tmp_path, capfd):
    """Every revision adds only what the store lacks, so a store built from
    this build's models ends at the head with the tables and indexes a
    migrated store has. A revision that creates something without looking
    first fails here."""
    path = _model_built_store(tmp_path / "unstamped")
    unstamped_tables = _tables(path)
    fresh = tmp_path / "fresh" / "cowork.db"
    fresh.parent.mkdir()
    _migrate(fresh)

    _migrate(path, upgrade_unstamped_store=True)

    assert _refusal_lines(capfd.readouterr().err) == []
    assert _stamp(path) == [expected_head()]
    assert _seeded_project(path) == SEEDED_PROJECT
    assert _tables(path) == _tables(fresh)
    assert _names(path, kind="index") == _names(fresh, kind="index")
    # The copy taken first holds the store as it was.
    assert _entries_beside(path) == [BACKUP_NAME]
    assert _tables(path.parent / BACKUP_NAME) == unstamped_tables


@pytest.mark.parametrize("upgrade_unstamped_store", [False, True])
def test_a_store_with_only_the_first_schema_is_stamped_and_upgraded(tmp_path, capfd, upgrade_unstamped_store):
    path = _first_schema_store(tmp_path)

    _migrate(path, upgrade_unstamped_store=upgrade_unstamped_store)

    assert _refusal_lines(capfd.readouterr().err) == []
    assert _stamp(path) == [expected_head()]
    assert _seeded_project(path) == SEEDED_PROJECT


def test_a_table_no_model_defines_does_not_make_a_pre_alembic_store_refused(tmp_path, capfd):
    """A person's own table beside the first schema says nothing about which
    revisions the store has had."""
    path = _first_schema_store(tmp_path)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE my_own_notes (id INTEGER PRIMARY KEY, body TEXT)")
        connection.commit()

    _migrate(path)

    assert _refusal_lines(capfd.readouterr().err) == []
    assert _stamp(path) == [expected_head()]
    assert "my_own_notes" in _tables(path)


def test_a_later_table_without_the_whole_first_schema_is_refused_too(tmp_path, capfd):
    path = tmp_path / "cowork.db"
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE projects (id VARCHAR PRIMARY KEY)")
        connection.execute("CREATE TABLE notices (id VARCHAR PRIMARY KEY)")
        connection.commit()

    with pytest.raises(UnstampedDataStoreError):
        _migrate(path)

    assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.UNSTAMPED)]
    assert _entries_beside(path) == []


def test_one_table_past_the_first_schema_is_enough_to_refuse(tmp_path, capfd):
    path = _first_schema_store(tmp_path)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE notices (id VARCHAR PRIMARY KEY)")
        connection.commit()

    with pytest.raises(UnstampedDataStoreError):
        _migrate(path)

    assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.UNSTAMPED)]
    assert _entries_beside(path) == []


@pytest.mark.parametrize("kind", ["file", "in memory"])
def test_a_database_with_only_another_applications_tables_gets_the_schema(tmp_path, capfd, kind):
    """No first-schema table, so nothing is stamped and the upgrade runs from
    the start, beside the tables already there."""
    path = tmp_path / "cowork.db"
    uri = _uri(path) if kind == "file" else "sqlite://"
    engine = create_engine(uri, poolclass=StaticPool, connect_args={"check_same_thread": False})
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE another_applications_rows (id INTEGER PRIMARY KEY)")
        run_schema_migrations(engine, uri)
        with engine.connect() as connection:
            stamped = connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalars().all()
            tables = set(connection.exec_driver_sql("SELECT name FROM sqlite_master WHERE type = 'table'").scalars())
    finally:
        engine.dispose()

    assert _refusal_lines(capfd.readouterr().err) == []
    assert stamped == [expected_head()]
    assert INITIAL_SCHEMA_TABLES < tables
    assert "another_applications_rows" in tables


def test_a_store_from_a_newer_build_prints_its_own_line(tmp_path, capfd):
    path = tmp_path / "cowork.db"
    _migrate(path)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("UPDATE alembic_version SET version_num = 'ffffffffffff_from_the_future'")
        connection.commit()
    capfd.readouterr()

    with pytest.raises(DatabaseSchemaAheadError) as refused:
        _migrate(path)

    assert refused.value.refusal is DataStoreRefusal.NEWER
    assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.NEWER)]


def test_a_migration_that_fails_rolls_back_and_prints_its_own_line(tmp_path, capfd, caplog, monkeypatch):
    path = _first_schema_store(tmp_path)

    def create_a_table_then_fail(config, revision):
        config.attributes["connection"].exec_driver_sql("CREATE TABLE half_done (id INTEGER)")
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(migrations.command, "upgrade", create_a_table_then_fail)

    with caplog.at_level(logging.ERROR), pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        _migrate(path)

    assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.MIGRATION_FAILED)]
    # Neither the stamp nor the table the failed run made was kept.
    assert _tables(path) == INITIAL_SCHEMA_TABLES
    assert _seeded_project(path) == SEEDED_PROJECT
    assert _entries_beside(path) == [BACKUP_NAME]
    logged = [
        record
        for record in caplog.records
        if record.name == "cowork.db.migrations" and record.levelno == logging.ERROR
    ]
    assert [(record.event, record.error_type) for record in logged] == [
        ("data_store_migration_failed", "OperationalError")
    ]


def test_a_store_with_part_of_the_first_schema_fails_its_migration_by_name(tmp_path, capfd):
    """No stamp and not every first table: the first revision runs, meets
    the table already there and fails, which rolls back."""
    path = tmp_path / "cowork.db"
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE projects (id VARCHAR PRIMARY KEY)")
        connection.commit()

    with pytest.raises(OperationalError, match="table projects already exists"):
        _migrate(path)

    assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.MIGRATION_FAILED)]
    assert _tables(path) == {"projects"}


@pytest.mark.parametrize("upgrade_unstamped_store", [False, True])
def test_an_in_memory_store_follows_the_same_rule(capfd, upgrade_unstamped_store):
    """In-memory SQLite migrates on the app's engine, not on a file's own
    connection, and that path refuses and upgrades alike."""
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    try:
        _create_model_tables(engine)
        if not upgrade_unstamped_store:
            with pytest.raises(UnstampedDataStoreError):
                run_schema_migrations(engine, "sqlite://")
            assert _refusal_lines(capfd.readouterr().err) == [refusal_line(refusal=DataStoreRefusal.UNSTAMPED)]
            return
        run_schema_migrations(engine, "sqlite://", upgrade_unstamped_store=True)
        with engine.connect() as connection:
            stamped = connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalars().all()
        assert stamped == [expected_head()]
    finally:
        engine.dispose()


def test_the_later_tables_are_read_with_every_model_module_loaded():
    """In a process that imported only the migration module, as a script
    does. This session's schema fixture has loaded every model already, so a
    reader that loaded none would still pass here in-process."""
    program = "import json; from cowork.db.migrations import _model_tables; print(json.dumps(sorted(_model_tables())))"

    run = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120, check=True)

    assert set(json.loads(run.stdout.splitlines()[-1])) == set(_cowork_model_tables())
    assert INITIAL_SCHEMA_TABLES < set(_cowork_model_tables())


#: The revision that the one creating the channel tables follows.
BEFORE_CHANNELS = "b8a2f4c6d9e1"

def test_a_revision_tolerates_what_is_there_only_in_the_upgrade_a_launch_asked_for(tmp_path):
    """A stamped store whose schema is not what its revision left still fails
    on the revision's own statement, with the upgrade setting on or off."""
    path = tmp_path / "cowork.db"
    engine = create_engine(_uri(path))
    _upgrade_to(engine, _uri(path), BEFORE_CHANNELS)
    with engine.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE channel_installations (id VARCHAR PRIMARY KEY)")
    engine.dispose()

    for upgrade_unstamped_store in (False, True):
        with pytest.raises(OperationalError, match="channel_installations"):
            _migrate(path, upgrade_unstamped_store=upgrade_unstamped_store)

    assert _stamp(path) == [BEFORE_CHANNELS]


def test_a_refusal_before_any_write_is_one_error_family():
    for error in (DatabaseSchemaAheadError, UnstampedDataStoreError):
        assert issubclass(error, DataStoreRefusedError)
    assert DatabaseSchemaAheadError.refusal is DataStoreRefusal.NEWER
    assert UnstampedDataStoreError.refusal is DataStoreRefusal.UNSTAMPED
