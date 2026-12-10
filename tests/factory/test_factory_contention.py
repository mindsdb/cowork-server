"""Factory writes and today's routes share ``cowork.db`` without "database is
locked" or ``SQLITE_BUSY_SNAPSHOT`` on either side.

Today's routes run through the FastAPI app, as the route tests do, against a
fresh database that a real start made, with the connection rules on. The
factory writes go through ``cowork.factory.write_path``.
"""

from __future__ import annotations

import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, text

from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.session import statement_operation
from cowork.dev_setup import run_dev_setup
from cowork.factory.connection_rules import BUSY_TIMEOUT_MS
from cowork.factory.write_path import write_transaction

# These tests run the whole start, the app's chain first.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

FACTORY_WRITES = 1000
FACTORY_WRITERS = 4
SETTINGS_WRITES = 100
CONVERSATION_CREATES = 100
LOOPBACK = {"Host": "localhost"}
# How long the factory holds its transaction open while the route waits.
HOLD_SECONDS = 1.0
# A pause between one writer's transactions, so the factory's writes span the
# routes' requests rather than finishing before them.
FACTORY_PACE_SECONDS = 0.005


@pytest.fixture
def routes(factory_home, monkeypatch) -> TestClient:
    """The app, on a fresh database a real start made with the rules on."""
    from cowork.server import create_app

    run_dev_setup()
    monkeypatch.setattr(db_session, "settings", get_app_settings())
    monkeypatch.setattr(db_session.get_open_session, "__defaults__", (factory_home.db_uri,))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.connection().execute(
            text("CREATE TABLE factory_contention (id INTEGER PRIMARY KEY, writer INTEGER, n INTEGER)")
        )
    return TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))


def _assert_routes_run_with_the_rules_on(*, factory_home) -> None:
    with db_session._engines[factory_home.db_uri].connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
        assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar() >= 5000


def test_factory_writes_and_todays_routes_never_meet_a_locked_database(factory_home, routes):
    errors: list[BaseException] = []
    statuses: list[tuple[str, int]] = []
    factory_done: list[float] = []
    routes_done: list[float] = []
    # The factory starts writing once the routes have answered, so the two
    # sides overlap however slowly the app's first request runs.
    routes_answering = threading.Event()

    def factory_writer(*, worker: int) -> None:
        routes_answering.wait(timeout=60)
        for n in range(FACTORY_WRITES // FACTORY_WRITERS):
            try:
                # A read, then a write, in one transaction.
                with write_transaction(db_uri=factory_home.db_uri) as session:
                    connection = session.connection()
                    written = connection.execute(
                        text("SELECT count(*) FROM factory_contention WHERE writer = :writer"), {"writer": worker}
                    ).scalar()
                    connection.execute(
                        text("INSERT INTO factory_contention (writer, n) VALUES (:writer, :n)"),
                        {"writer": worker, "n": written},
                    )
                factory_done.append(time.monotonic())
            except BaseException as error:
                errors.append(error)
            time.sleep(FACTORY_PACE_SECONDS)

    def settings_writer() -> None:
        for n in range(SETTINGS_WRITES):
            try:
                response = routes.put("/api/v1/settings/greeting", json={"value": f"hello {n}"}, headers=LOOPBACK)
                statuses.append(("settings", response.status_code))
                routes_done.append(time.monotonic())
                routes_answering.set()
            except BaseException as error:
                errors.append(error)

    def conversation_creator() -> None:
        for n in range(CONVERSATION_CREATES):
            try:
                response = routes.post("/api/v1/conversations/", json={"topic": f"chat {n}"}, headers=LOOPBACK)
                statuses.append(("conversation", response.status_code))
                routes_done.append(time.monotonic())
            except BaseException as error:
                errors.append(error)

    threads = [threading.Thread(target=factory_writer, kwargs={"worker": worker}) for worker in range(FACTORY_WRITERS)]
    threads += [threading.Thread(target=settings_writer), threading.Thread(target=conversation_creator)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert sorted(set(statuses)) == [("conversation", 201), ("settings", 200)]
    assert len(statuses) == SETTINGS_WRITES + CONVERSATION_CREATES
    assert factory_home.rows(sql="SELECT count(*) FROM factory_contention") == [(FACTORY_WRITES,)]
    # Each writer's reads saw its own earlier commits: n counts 0, 1, 2, ...
    assert factory_home.rows(sql="SELECT count(DISTINCT writer || ':' || n) FROM factory_contention") == [(FACTORY_WRITES,)]
    assert factory_home.rows(sql="SELECT count(*) FROM conversations") == [(CONVERSATION_CREATES,)]
    assert factory_home.rows(sql="SELECT value FROM settings WHERE key = 'greeting'") == [(f"hello {SETTINGS_WRITES - 1}",)]
    # The two sides ran at the same time.
    overlapping = [at for at in routes_done if min(factory_done) < at < max(factory_done)]
    assert len(overlapping) >= 20, (len(overlapping), min(factory_done), max(factory_done), min(routes_done))
    _assert_routes_run_with_the_rules_on(factory_home=factory_home)


def test_a_route_that_reads_then_writes_waits_for_a_factory_commit(factory_home, routes):
    """The route reads while a factory transaction holds the write lock, then
    its write waits for the commit and lands within busy_timeout. Legacy mode
    opens the route's transaction at its first write, so its read held no
    snapshot that the factory's commit could make stale."""
    statements: list[tuple[float, str, str]] = []
    app_engine = db_session._engines[factory_home.db_uri]

    def before(conn, cursor, statement, parameters, context, executemany):
        statements.append((time.monotonic(), "before", statement_operation(statement)))

    def after(conn, cursor, statement, parameters, context, executemany):
        statements.append((time.monotonic(), "after", statement_operation(statement)))

    event.listen(app_engine, "before_cursor_execute", before)
    event.listen(app_engine, "after_cursor_execute", after)
    holding = threading.Event()
    release = threading.Event()
    committed: list[float] = []
    result: dict[str, object] = {}

    def factory_transaction() -> None:
        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.connection().execute(text("INSERT INTO factory_contention (writer, n) VALUES (0, 0)"))
            holding.set()
            release.wait(timeout=10)
        committed.append(time.monotonic())

    def route() -> None:
        started = time.monotonic()
        try:
            result["response"] = routes.put(
                "/api/v1/settings/greeting", json={"value": "after the factory commit"}, headers=LOOPBACK
            )
        except BaseException as error:
            result["error"] = error
        result["elapsed"] = time.monotonic() - started

    factory = threading.Thread(target=factory_transaction)
    factory.start()
    assert holding.wait(timeout=5)
    request = threading.Thread(target=route)
    try:
        request.start()
        time.sleep(HOLD_SECONDS)
    finally:
        # Taken before the factory can commit, so the route's write, which
        # waits for that commit, can't finish before it.
        released_at = time.monotonic()
        release.set()
        factory.join()
        request.join()
        event.remove(app_engine, "before_cursor_execute", before)
        event.remove(app_engine, "after_cursor_execute", after)

    assert "error" not in result, result.get("error")
    assert result["response"].status_code == 200, result["response"].text
    assert HOLD_SECONDS * 0.8 <= result["elapsed"] < BUSY_TIMEOUT_MS / 1000
    (commit_time,) = committed
    reads = [at for at, phase, operation in statements if phase == "after" and operation == "SELECT settings"]
    writes_started = [
        at for at, phase, operation in statements if phase == "before" and operation in ("INSERT settings", "UPDATE settings")
    ]
    writes_done = [
        at for at, phase, operation in statements if phase == "after" and operation in ("INSERT settings", "UPDATE settings")
    ]
    assert reads and min(reads) < commit_time, "the route read before the factory committed"
    assert writes_started and min(writes_started) < commit_time, "the route's write waited on the lock"
    assert writes_done and min(writes_done) >= released_at, "the route's write waited for the factory's commit"
    assert factory_home.rows(sql="SELECT value FROM settings WHERE key = 'greeting'") == [("after the factory commit",)]
    _assert_routes_run_with_the_rules_on(factory_home=factory_home)


def test_a_snapshot_read_before_a_factory_commit_meets_busy_snapshot(factory_home, routes):
    """The control for the test above: a connection whose transaction opens
    at its read (the driver's autocommit=False) can't write after the
    factory commits. This is the error legacy mode keeps away from today's
    routes."""
    reader = sqlite3.connect(factory_home.database, autocommit=False, timeout=BUSY_TIMEOUT_MS / 1000)
    try:
        reader.execute("SELECT count(*) FROM factory_contention").fetchall()
        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.connection().execute(text("INSERT INTO factory_contention (writer, n) VALUES (0, 0)"))
        with pytest.raises(sqlite3.OperationalError) as failure:
            reader.execute("INSERT INTO factory_contention (writer, n) VALUES (1, 1)")
    finally:
        reader.close()

    assert failure.value.sqlite_errorname == "SQLITE_BUSY_SNAPSHOT"
