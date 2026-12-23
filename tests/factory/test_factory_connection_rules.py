"""The app engine's connections and the factory writer's and readers' run
the connection rules: WAL, ``synchronous=NORMAL``, foreign keys on and a busy
timeout of at least 5,000 ms. The migration engines run them with foreign keys
off. The sites test below says why each other connection runs none."""

from __future__ import annotations

import ast
import sqlite3
import threading
from collections import Counter
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, text

from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import connection_rules, write_path
from cowork.factory.connection_rules import BUSY_TIMEOUT_MS, migration_engine

# These tests read the settings a fresh database file starts with.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

ROOT = Path(__file__).resolve().parents[2]


def _pragmas(*, connection) -> tuple[str, int, int, int]:
    return (
        connection.exec_driver_sql("PRAGMA journal_mode").scalar(),
        connection.exec_driver_sql("PRAGMA synchronous").scalar(),
        connection.exec_driver_sql("PRAGMA foreign_keys").scalar(),
        connection.exec_driver_sql("PRAGMA busy_timeout").scalar(),
    )


def _every_connection(*, engine: Engine, count: int) -> list[tuple[str, int, int, int]]:
    """The pragmas of ``count`` connections held open together, each opened
    on its own thread, as route units open them."""
    seen: list[tuple[str, int, int, int]] = []
    held = []
    lock = threading.Lock()

    def open_one() -> None:
        connection = engine.connect()
        with lock:
            held.append(connection)
            seen.append(_pragmas(connection=connection))

    threads = [threading.Thread(target=open_one) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for connection in held:
        connection.close()
    return seen


def test_the_app_engine_runs_the_rules_on_every_connection(factory_home):
    engine = db_session.get_engine(factory_home.db_uri)

    seen = _every_connection(engine=engine, count=4)

    assert seen == [("wal", 1, 1, BUSY_TIMEOUT_MS)] * 4
    assert BUSY_TIMEOUT_MS >= 5000


def test_the_rules_set_the_busy_timeout_they_name(tmp_path):
    """``sqlite3.connect`` already waits 5 s by default, so only a timeout of
    the rules' own shows that the listener sets it."""
    engine = create_engine(f"sqlite:///{tmp_path / 'scratch.db'}")
    connection_rules.install_connection_rules(
        engine=engine, rules=connection_rules.ConnectionRules(foreign_keys=True, busy_timeout_ms=7000)
    )
    try:
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar() == 7000
    finally:
        engine.dispose()


def test_the_app_engine_keeps_the_drivers_legacy_transactions(factory_home):
    """Today's request sessions keep the driver's legacy mode, which opens a
    transaction at the first write, so a read never holds a snapshot that a
    later write in the same session would need to upgrade."""
    engine = db_session.get_engine(factory_home.db_uri)
    with engine.connect() as connection:
        driver = connection.connection.driver_connection
        assert driver.autocommit == sqlite3.LEGACY_TRANSACTION_CONTROL
        assert driver.isolation_level == ""
        connection.exec_driver_sql("SELECT 1").all()
        assert not driver.in_transaction


def test_the_factory_writer_and_readers_run_the_rules(factory_home):
    with write_path.write_transaction(db_uri=factory_home.db_uri) as session:
        assert _pragmas(connection=session.connection()) == ("wal", 1, 1, BUSY_TIMEOUT_MS)
    with write_path.read_transaction(db_uri=factory_home.db_uri) as session:
        assert _pragmas(connection=session.connection()) == ("wal", 1, 1, BUSY_TIMEOUT_MS)


def test_the_migration_engine_runs_the_rules_with_foreign_keys_off_in_real_transactions(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.connect() as connection:
            assert _pragmas(connection=connection) == ("wal", 1, 0, BUSY_TIMEOUT_MS)
        with pytest.raises(RuntimeError):
            with engine.begin() as connection:
                connection.exec_driver_sql("CREATE TABLE probe (id INTEGER PRIMARY KEY)")
                raise RuntimeError("roll back")
    finally:
        engine.dispose()
    # The CREATE TABLE rolled back with the transaction.
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'probe'") == []


def test_with_the_rules_off_an_engine_keeps_sqlites_defaults(factory_home, monkeypatch):
    monkeypatch.setattr(connection_rules, "rules_enabled", False)
    engine = create_engine(factory_home.db_uri)
    connection_rules.install_connection_rules(engine=engine)
    try:
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "delete"
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 0
    finally:
        engine.dispose()


def test_the_suites_shared_engine_runs_the_apps_own_rules(pytestconfig):
    """The suite's pytest plugin (tests/factory_connection_rules_off.py) turns
    only the factory's rules off. The suite's shared engine still runs the
    app's own rules (cowork.db.connection_rules.APP_RULES)."""
    assert pytestconfig.pluginmanager.has_plugin("tests.factory_connection_rules_off")
    shared = db_session.get_engine(get_app_settings().database.uri)
    with shared.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1


# Every place cowork/ builds a SQLAlchemy engine or opens a sqlite3
# connection, keyed by file and enclosing function, with why the rules hold
# there or don't apply.
ENGINE_SITES = {
    # The app's engine: SQLite gets install_connection_rules; the other call is PostgreSQL's.
    ("cowork/db/session.py", "_create_engine", "create_engine"): 2,
    # Only the alembic command line reaches it, and it runs the app's MIGRATION_RULES;
    # the start hands in its own connection.
    ("cowork/db/alembic/env.py", "run_migrations_online", "create_engine"): 1,
    # The app's migration of a SQLite file: its own connection with foreign keys
    # off and one real transaction, and an engine over only that connection.
    # The factory's check runs on it before commit (before_commit).
    ("cowork/db/migrations.py", "_migrate_sqlite_file", "sqlite3.connect"): 1,
    ("cowork/db/migrations.py", "_upgrade_in_one_transaction", "create_engine"): 1,
    # PostgreSQL advisory locks only.
    ("cowork/services/shared_resources.py", "_database_lock_engine", "create_engine"): 1,
    # MIGRATION_RULES: the rules with foreign keys off.
    ("cowork/factory/connection_rules.py", "migration_engine", "create_engine"): 1,
    # APP_RULES for the factory's writer and readers.
    ("cowork/factory/write_path.py", "_engine", "create_engine"): 1,
    # The factory's engines on a PostgreSQL URI in org mode: an advisory lock
    # serializes the writer and the readers run REPEATABLE READ. No SQLite
    # pragma applies there.
    ("cowork/factory/write_path.py", "_postgresql_engine", "create_engine"): 1,
    # Org mode's db-migrate step, which upgrades cowork's lineage and then the
    # factory's in one transaction on PostgreSQL.
    ("cowork/db/hosted_migrate.py", "migrate", "create_engine"): 1,
    # The factory's PostgreSQL lineage on a postgresql:// URI; a SQLite URI
    # goes through migration_engine instead.
    ("cowork/factory/lineage.py", "run_factory_migrations", "create_engine"): 1,
    # The read-only look before migrations, which the cost queries' command
    # also opens: it can't set a pragma that writes, reads only, and closes
    # before the migrations run.
    ("cowork/factory/start.py", "read_only_connection", "create_engine"): 1,
    ("cowork/factory/start.py", "read_only_connection", "sqlite3.connect"): 1,
    # The read-only VACUUM INTO that writes the backup, and the copy of a
    # quarantine bucket's database that a start applies the bucket's records
    # marker on.
    ("cowork/factory/backup.py", "write_snapshot", "sqlite3.connect"): 1,
    # One plain connection on that copy once every other connection to it
    # closed. It runs only journal_mode=DELETE, which folds the copy's WAL into
    # the file and frees no page.
    ("cowork/factory/records_delete.py", "_leave_wal_mode", "sqlite3.connect"): 1,
    # One plain read that lets SQLite roll back a hot rollback journal a build
    # without these rules left, so the read-only look can open the database.
    # It runs no pragma, and only when that journal exists.
    ("cowork/factory/start.py", "roll_back_hot_journal", "sqlite3.connect"): 1,
    # Codex's own stores, never cowork.db: VACUUM and a truncating checkpoint
    # after a records delete. It sets no pragma, so Codex's settings stay its own.
    ("cowork/coding/engines/codex_threads.py", "scrub_stores", "sqlite3.connect"): 1,
    # Codex's thread index, read-only (mode=ro): the threads a deleted task's
    # thread spawned, and whether Codex still holds a thread it was asked to delete.
    ("cowork/coding/engines/codex_threads.py", "_state_rows", "sqlite3.connect"): 1,
    # Another store's database of this build, read-only (mode=ro), once per
    # check: the folders it keeps that an overlap check in this store compares
    # with. The connection only reads that store, and it sets no pragma.
    ("cowork/factory/other_stores.py", "_read", "create_engine"): 1,
    ("cowork/factory/other_stores.py", "_read", "sqlite3.connect"): 1,
}


def _engine_sites() -> Counter:
    found: Counter = Counter()
    for path in sorted((ROOT / "cowork").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "create_engine":
                name = "create_engine"
            elif isinstance(func, ast.Attribute) and func.attr == "create_engine":
                name = "create_engine"
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "connect"
                and isinstance(func.value, ast.Name)
                and func.value.id == "sqlite3"
            ):
                name = "sqlite3.connect"
            else:
                continue
            owner = node
            while owner in parents and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parents[owner]
            function = owner.name if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)) else "<module>"
            found[(relative, function, name)] += 1
    return found


def test_every_engine_and_sqlite_connection_site_is_accounted_for():
    assert _engine_sites() == Counter(ENGINE_SITES)


def test_the_rules_are_the_ones_the_design_names():
    assert connection_rules.APP_RULES.pragmas() == [
        "PRAGMA journal_mode=WAL",
        "PRAGMA synchronous=NORMAL",
        "PRAGMA foreign_keys=ON",
        "PRAGMA busy_timeout=5000",
        "PRAGMA secure_delete=ON",
    ]
    assert connection_rules.MIGRATION_RULES.pragmas()[2] == "PRAGMA foreign_keys=OFF"
    assert connection_rules.MIGRATION_RULES.pragmas()[4] == "PRAGMA secure_delete=ON"


def test_every_connection_that_writes_the_database_zeroes_what_it_frees(factory_home):
    """A records delete leaves no copy in a free page only when every writer
    ran ``secure_delete`` before it freed the page: SQLite never zeroes a page
    freed while the setting was off."""
    from cowork.db.connection_rules import APP_RULES as PUBLIC_APP_RULES, MIGRATION_RULES as PUBLIC_MIGRATION_RULES
    from cowork.factory.write_path import read_transaction, write_transaction

    assert "PRAGMA secure_delete=ON" in PUBLIC_APP_RULES.pragmas()
    assert "PRAGMA secure_delete=ON" in PUBLIC_MIGRATION_RULES.pragmas()
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(text("PRAGMA secure_delete")).one() == (1,)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(text("PRAGMA secure_delete")).one() == (1,)
    with db_session.get_engine(factory_home.db_uri).connect() as connection:
        assert connection.execute(text("PRAGMA secure_delete")).one() == (1,)
    engine = connection_rules.migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.connect() as connection:
            assert connection.execute(text("PRAGMA secure_delete")).one() == (1,)
    finally:
        engine.dispose()


def test_the_alembic_command_lines_engine_runs_the_apps_migration_rules(factory_home, monkeypatch):
    """The app's ``env.py`` builds its own engine only for the alembic command line, since a start hands in its
    own connection. That engine runs the app's ``MIGRATION_RULES``, as the start's migration of the file does, so
    what a migration run from the command line frees is zeroed too."""
    import sqlalchemy
    from alembic import command
    from alembic.config import Config

    built: list[Engine] = []
    real_create_engine = sqlalchemy.create_engine

    def recording_create_engine(*args, **kwargs) -> Engine:
        engine = real_create_engine(*args, **kwargs)
        built.append(engine)
        return engine

    # Alembic runs env.py afresh for each command, so its import of create_engine finds this one.
    monkeypatch.setattr(sqlalchemy, "create_engine", recording_create_engine)
    config = Config()
    config.set_main_option("script_location", str(ROOT / "cowork" / "db" / "alembic"))
    command.current(config)

    [engine] = built
    try:
        with engine.connect() as connection:
            # synchronous reads back as a number: NORMAL is 1.
            assert _pragmas(connection=connection) == ("wal", 1, 0, 5000)
            assert connection.exec_driver_sql("PRAGMA secure_delete").scalar() == 1
    finally:
        engine.dispose()


def test_a_write_through_the_app_engine_enforces_foreign_keys(factory_home):
    engine = db_session.get_engine(factory_home.db_uri)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE parent (id INTEGER PRIMARY KEY)"))
        connection.execute(text("CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parent(id))"))
    with pytest.raises(Exception, match="FOREIGN KEY constraint failed"):
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO child (id, parent_id) VALUES (1, 99)"))
