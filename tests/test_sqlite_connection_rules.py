"""The rules every app connection to SQLite runs with, and the foreign keys a
migration turns off on its own connection (cowork.db.connection_rules).

Each new connection the app's engine opens runs with WAL, synchronous NORMAL,
foreign keys on and a 5 second busy timeout. The file migration's own
connection runs with the same rules but foreign keys off. The engine path's
migration (in-memory SQLite, a URI with a query string) turns them off on the
engine's connection for its transaction and back on after it, since an
in-memory engine hands that same connection to the app next.
"""
from __future__ import annotations

import contextlib
import sqlite3

import pytest
import sqlalchemy as sa

from cowork.db import migrations
from cowork.db import session as session_mod
from cowork.db.connection_rules import APP_RULES, apply_connection_rules, foreign_keys_off
from cowork.db.migrations import run_schema_migrations

# synchronous reads back as a number: NORMAL is 1.
APP_RULES_READ_BACK = ("wal", 1, 1, 5000)
MIGRATION_RULES_READ_BACK = ("wal", 1, 0, 5000)


def _rules_on(connection: sa.Connection) -> tuple[object, ...]:
    return tuple(
        connection.exec_driver_sql(f"PRAGMA {name}").scalar()
        for name in ("journal_mode", "synchronous", "foreign_keys", "busy_timeout")
    )


def _foreign_keys(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA foreign_keys").fetchone()[0]


def test_every_connection_the_app_engine_opens_on_a_file_runs_with_the_four_rules(tmp_path):
    engine = session_mod._create_engine(f"sqlite:///{tmp_path / 'cowork.db'}")
    try:
        with engine.connect() as first, engine.connect() as second:
            assert first.connection.driver_connection is not second.connection.driver_connection
            assert _rules_on(first) == APP_RULES_READ_BACK
            assert _rules_on(second) == APP_RULES_READ_BACK
    finally:
        engine.dispose()


def test_an_in_memory_app_engine_stays_in_memory_mode_with_foreign_keys_on():
    """WAL needs a file: an in-memory database answers `memory`, and the
    other rules still hold."""
    engine = session_mod._create_engine("sqlite://")
    try:
        with engine.connect() as connection:
            assert _rules_on(connection) == ("memory", 1, 1, 5000)
    finally:
        engine.dispose()


def test_the_rules_set_the_busy_timeout_and_give_a_legacy_connection_its_isolation_level_back():
    with contextlib.closing(sqlite3.connect(":memory:", timeout=0, isolation_level="IMMEDIATE")) as connection:
        apply_connection_rules(connection, rules=APP_RULES)

        assert connection.isolation_level == "IMMEDIATE"
        assert connection.execute("PRAGMA busy_timeout").fetchone() == (5000,)
        assert _foreign_keys(connection) == 1


def test_the_rules_refuse_a_connection_that_holds_a_transaction():
    """Foreign keys can't change inside a transaction, and switching the
    connection to autocommit would commit the caller's work."""
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE notes (body TEXT)")
        connection.execute("INSERT INTO notes VALUES ('kept uncommitted')")

        with pytest.raises(RuntimeError, match="outside a transaction"):
            apply_connection_rules(connection, rules=APP_RULES)

        assert connection.in_transaction
        assert _foreign_keys(connection) == 0
        connection.rollback()
        assert connection.execute("SELECT count(*) FROM notes").fetchone() == (0,)


def test_foreign_keys_off_sets_them_back_to_what_they_were_however_the_block_ends():
    with contextlib.closing(sqlite3.connect(":memory:")) as on, contextlib.closing(sqlite3.connect(":memory:")) as off:
        on.execute("PRAGMA foreign_keys=ON")

        with foreign_keys_off(on):
            assert _foreign_keys(on) == 0
        assert _foreign_keys(on) == 1

        with pytest.raises(ValueError), foreign_keys_off(on):
            raise ValueError("the block failed")
        assert _foreign_keys(on) == 1

        with foreign_keys_off(off):
            assert _foreign_keys(off) == 0
        assert _foreign_keys(off) == 0


def _recording_upgrade(monkeypatch, *, fail: bool = False) -> list[tuple[object, ...]]:
    """Read the migration connection's rules as Alembic's upgrade starts, then
    run the real upgrade, or fail in its place."""
    seen: list[tuple[object, ...]] = []
    real = migrations.command.upgrade

    def upgrade(config, revision):
        connection = config.attributes["connection"]
        seen.append((*_rules_on(connection), connection.connection.driver_connection))
        if fail:
            raise RuntimeError("the upgrade failed")
        real(config, revision)

    monkeypatch.setattr(migrations.command, "upgrade", upgrade)
    return seen


def test_a_file_migrates_on_its_own_connection_with_foreign_keys_off(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'cowork.db'}"
    engine = session_mod._create_engine(uri)
    seen = _recording_upgrade(monkeypatch)
    try:
        # The app's connection is open and enforces foreign keys while the
        # migration runs on its own.
        with engine.connect() as app_connection:
            run_schema_migrations(engine, uri)
            assert _rules_on(app_connection) == APP_RULES_READ_BACK
    finally:
        engine.dispose()

    [(*rules, _driver_connection)] = seen
    assert tuple(rules) == MIGRATION_RULES_READ_BACK


def test_the_engine_path_migrates_with_foreign_keys_off_and_hands_the_connection_back_with_them_on(monkeypatch):
    engine = session_mod._create_engine("sqlite://")
    seen = _recording_upgrade(monkeypatch)
    try:
        run_schema_migrations(engine, "sqlite://")

        [(*rules, migrated_on)] = seen
        assert rules[2] == 0
        with engine.connect() as connection:
            # The same in-memory connection, now the app's.
            assert connection.connection.driver_connection is migrated_on
            assert _rules_on(connection) == ("memory", 1, 1, 5000)
            assert sa.inspect(connection).has_table("notices")
    finally:
        engine.dispose()


def test_an_engine_path_migration_that_fails_still_hands_the_connection_back_with_foreign_keys_on(monkeypatch):
    engine = session_mod._create_engine("sqlite://")
    seen = _recording_upgrade(monkeypatch, fail=True)
    try:
        with pytest.raises(RuntimeError, match="the upgrade failed"):
            run_schema_migrations(engine, "sqlite://")

        [(*rules, _migrated_on)] = seen
        assert rules[2] == 0
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    finally:
        engine.dispose()
