"""The factory's write path: one writer that opens each transaction with
``BEGIN IMMEDIATE``, and readers that hold one snapshot per batch."""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import UTC, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from cowork.factory import write_path
from cowork.factory.connection_rules import BUSY_TIMEOUT_MS
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryLineageCommit
from cowork.factory.write_path import read_transaction, write_transaction


@pytest.fixture
def table(factory_home) -> str:
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.connection().execute(text("CREATE TABLE records (id INTEGER PRIMARY KEY, v TEXT)"))
    return factory_home.db_uri


def _other_writer(*, factory_home) -> sqlite3.Connection:
    """A connection that fails at once, rather than waiting, when another
    connection holds the write lock."""
    connection = sqlite3.connect(factory_home.database, autocommit=True, timeout=0)
    connection.execute("PRAGMA busy_timeout=0")
    return connection


def test_a_write_transaction_holds_the_write_lock_from_its_start(factory_home, table):
    other = _other_writer(factory_home=factory_home)
    try:
        with write_transaction(db_uri=table) as session:
            # No statement has run yet in this transaction but BEGIN IMMEDIATE.
            session.connection()
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        other.execute("BEGIN IMMEDIATE")
        other.execute("ROLLBACK")
    finally:
        other.close()


def test_a_write_transaction_commits_on_return_and_rolls_back_on_raise(factory_home, table):
    with write_transaction(db_uri=table) as session:
        session.connection().execute(text("INSERT INTO records (v) VALUES ('kept')"))
    with pytest.raises(RuntimeError):
        with write_transaction(db_uri=table) as session:
            session.connection().execute(text("INSERT INTO records (v) VALUES ('dropped')"))
            raise RuntimeError("roll back")

    assert factory_home.rows(sql="SELECT v FROM records") == [("kept",)]


def test_a_read_transaction_sees_one_snapshot_for_its_batch(factory_home, table):
    with write_transaction(db_uri=table) as session:
        session.connection().execute(text("INSERT INTO records (v) VALUES ('first')"))

    with read_transaction(db_uri=table) as reader:
        before = reader.connection().execute(text("SELECT count(*) FROM records")).scalar()
        with write_transaction(db_uri=table) as session:
            session.connection().execute(text("INSERT INTO records (v) VALUES ('second')"))
        during = reader.connection().execute(text("SELECT count(*) FROM records")).scalar()
    with read_transaction(db_uri=table) as reader:
        after = reader.connection().execute(text("SELECT count(*) FROM records")).scalar()

    assert (before, during, after) == (1, 1, 2)


def test_a_write_in_a_read_transaction_fails_even_on_a_quiet_database(factory_home, table):
    """No writer committed after the batch's snapshot, so without
    ``query_only`` the write would commit. It fails every time instead, with
    an error that names the misuse."""
    with (
        pytest.raises(OperationalError, match="attempt to write a readonly database"),
        read_transaction(db_uri=table) as reader,
    ):
        reader.connection().execute(text("INSERT INTO records (v) VALUES ('stray')"))

    assert factory_home.rows(sql="SELECT v FROM records") == []


def test_the_writer_is_one_connection_and_engines_are_made_once_per_database(factory_home, table):
    engines = write_path._engines_for(db_uri=table)
    assert engines.writer.pool.size() == 1
    assert write_path._engines_for(db_uri=table) is engines

    write_path.dispose_engines()

    assert write_path._engines_for(db_uri=table) is not engines


def test_the_write_path_refuses_a_database_that_is_neither_sqlite_nor_postgresql():
    with pytest.raises(ValueError, match="SQLite and PostgreSQL"), write_transaction(db_uri="mysql://example.test/cowork"):
        pass


def test_models_write_and_read_through_the_sessions(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    record = FactoryLineageCommit(
        commit="d" * 40, public_head="p", factory_head="f", recorded_at=datetime(2026, 11, 30, tzinfo=UTC)
    )

    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(record)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        commits = session.exec(select(FactoryLineageCommit.commit)).all()

    assert "d" * 40 in commits
    assert record.id is not None


def _held_reader(*, factory_home) -> sqlite3.Connection:
    """A connection whose open read snapshot keeps a checkpoint from truncating the WAL until it closes."""
    reader = sqlite3.connect(factory_home.database)
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM records").fetchone()
    return reader


def test_a_checkpoint_a_reader_holds_back_gives_up_soon_and_leaves_the_writers_own_wait(
    factory_home, table, monkeypatch, caplog,
):
    """A reader that keeps the WAL makes each try wait a short while only, so a records delete that answers a
    window isn't held for the writer's whole busy timeout. The checkpoint then says the WAL is still there and
    logs it, and the writer's own wait for the lock comes back for the writes after it."""
    monkeypatch.setattr(write_path, "CHECKPOINT_ATTEMPTS", 2)
    with write_transaction(db_uri=table) as session:
        session.connection().execute(text("INSERT INTO records (v) VALUES ('held')"))
    reader = _held_reader(factory_home=factory_home)
    try:
        with write_transaction(db_uri=table) as session:
            session.connection().execute(text("INSERT INTO records (v) VALUES ('after')"))
        with caplog.at_level(logging.WARNING, logger=write_path.__name__):
            started = time.monotonic()
            truncated = write_path.checkpoint_truncate(db_uri=table)
            waited = time.monotonic() - started
    finally:
        reader.close()

    assert truncated is False
    assert waited < 2 * (write_path.CHECKPOINT_BUSY_TIMEOUT_MS / 1000 + write_path.CHECKPOINT_RETRY_PAUSE_SECONDS) + 1
    assert [record.event for record in caplog.records if record.name == write_path.__name__] == [
        "factory_checkpoint_busy",
    ]
    with write_transaction(db_uri=table) as session:
        assert session.connection().execute(text("PRAGMA busy_timeout")).scalar() == BUSY_TIMEOUT_MS
    assert write_path.checkpoint_truncate(db_uri=table) is True
    assert factory_home.database.with_name("cowork.db-wal").stat().st_size == 0


def test_a_delete_whose_wal_a_reader_holds_raises_once_it_committed(factory_home, table, monkeypatch):
    """The delete commits, and its scrub can't truncate the WAL while the reader holds it, so the deleted pages
    stay there and the delete raises, with the reason as its cause."""
    monkeypatch.setattr(write_path, "CHECKPOINT_ATTEMPTS", 1)
    with write_transaction(db_uri=table) as session:
        session.connection().execute(text("INSERT INTO records (v) VALUES ('deleted')"))
    reader = _held_reader(factory_home=factory_home)
    try:
        with pytest.raises(write_path.ScrubFailed) as failed:
            with write_path.delete_transaction(db_uri=table) as session:
                session.connection().execute(text("DELETE FROM records"))
    finally:
        reader.close()

    assert type(failed.value.__cause__) is write_path.WalStillHeld
    assert factory_home.rows(sql="SELECT count(*) FROM records") == [(0,)]
