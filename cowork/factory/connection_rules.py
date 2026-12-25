"""The pragmas the app's connections to ``cowork.db`` run when they open.

WAL lets readers and the one writer work at once, ``synchronous=NORMAL`` is
WAL's safe setting, ``foreign_keys`` enforces the schema's keys and their
``ON DELETE`` actions, and ``busy_timeout`` makes a writer wait for the lock
instead of failing at once with "database is locked". ``secure_delete``
overwrites what a delete or an update frees with zeros, so a deleted record
leaves no copy in a free page. SQLite zeroes only what it frees while the
setting is on, so every connection that writes ``cowork.db`` runs it, the
app's own included (``cowork.db.connection_rules``).

The factory's writer and readers get ``APP_RULES`` in
``cowork.factory.write_path``. The app's engine runs its own rules
(``cowork.db.connection_rules``), installed in
``cowork.db.session._create_engine``. Five kinds of the sidecar's connections
run without the full rules. The factory's migration engines use
``MIGRATION_RULES``, with foreign keys off, so a batch rebuild's drop of a
parent table doesn't fire its children's ``ON DELETE`` actions. The read-only
look before migrations (``cowork.factory.start.read_only_connection``) runs
none of them: it opens the database read-only and only reads it, so a refusing
build writes nothing to the database. A start reads another store's
revisions on the same kind of connection before it applies that store's
records marker (``store_schema``). The ``VACUUM INTO`` snapshot
(``cowork.factory.backup.write_snapshot``), which writes the backup and the
copy of a quarantine bucket's database that a records delete migrates, runs
none of them either: it also opens the database read-only, in autocommit, and
only reads it. Once every other connection to that copy closed,
``cowork.factory.records_delete._leave_wal_mode`` opens one plain connection on
it and runs only ``journal_mode=DELETE``, which folds the copy's WAL into the
file and frees no page.
``cowork.factory.start.roll_back_hot_journal`` runs none of them on its one
plain read-write connection. It opens that connection only when a ``-journal``
file sits beside the database, and one read on it lets SQLite roll that
journal back. Since it sets no pragma, it changes nothing else.

The sidecar runs no WAL checkpoint of its own at exit, so ``cowork.db-wal``
can still hold committed pages after it stops. A records delete folds the WAL
into the database and truncates it after its commit, and fails when a reader
keeps it from that, and each start does the same once
(``cowork.factory.write_path.checkpoint_truncate``), so the older copies of
the pages a delete zeroed leave the WAL. Nothing needs them folded into
``cowork.db``: the backup reads through the WAL, and desktop main's restore
deletes the WAL with the database it replaces. A build that refuses newer data
never folds them either, since it refuses before anything opens the database
read-write (``cowork.factory.start.refuse_newer_data_at_start``).
"""

import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

#: The shortest wait a connection gives another writer before it fails.
BUSY_TIMEOUT_MS = 5000


class ConnectionRules(BaseModel):
    """The pragmas one engine's connections run when they open."""

    model_config = ConfigDict(frozen=True)

    foreign_keys: bool
    journal_mode: Literal["wal"] = "wal"
    synchronous: Literal["normal"] = "normal"
    busy_timeout_ms: int = BUSY_TIMEOUT_MS
    secure_delete: Literal[True] = True

    def pragmas(self) -> list[str]:
        return [
            f"PRAGMA journal_mode={self.journal_mode.upper()}",
            f"PRAGMA synchronous={self.synchronous.upper()}",
            f"PRAGMA foreign_keys={'ON' if self.foreign_keys else 'OFF'}",
            f"PRAGMA busy_timeout={self.busy_timeout_ms}",
            f"PRAGMA secure_delete={'ON' if self.secure_delete else 'OFF'}",
        ]


APP_RULES = ConnectionRules(foreign_keys=True)
MIGRATION_RULES = ConnectionRules(foreign_keys=False)

#: Tests only. The suite's pytest plugin
#: (``tests/factory_connection_rules_off.py``) sets this to False so the tests
#: outside ``tests/factory/`` run on the driver's defaults; ``tests/factory/``
#: sets it back to True for the engines its tests create. With it False,
#: ``install_connection_rules`` installs nothing, and connections keep
#: SQLite's defaults, where foreign keys are off. Nothing else changes it.
rules_enabled = True


def apply_connection_rules(*, dbapi_connection: sqlite3.Connection, rules: ConnectionRules) -> None:
    """Run ``rules``' pragmas on one driver connection.

    The driver is put in autocommit for the pragmas and then set back as it
    was: inside an open transaction SQLite ignores ``foreign_keys`` and
    refuses a change of ``journal_mode``. A connection made with
    ``autocommit=False`` opens its transaction again when it is set back.
    """
    legacy = dbapi_connection.autocommit == sqlite3.LEGACY_TRANSACTION_CONTROL
    saved_isolation_level = dbapi_connection.isolation_level
    saved_autocommit = dbapi_connection.autocommit
    if legacy:
        dbapi_connection.isolation_level = None
    else:
        dbapi_connection.autocommit = True
    try:
        cursor = dbapi_connection.cursor()
        try:
            for pragma in rules.pragmas():
                cursor.execute(pragma).fetchall()
        finally:
            cursor.close()
    finally:
        if legacy:
            dbapi_connection.isolation_level = saved_isolation_level
        else:
            dbapi_connection.autocommit = saved_autocommit


def install_connection_rules(*, engine: Engine, rules: ConnectionRules = APP_RULES) -> None:
    """Make every connection ``engine`` opens run ``rules``' pragmas first.

    Only for SQLite engines. Installs nothing while ``rules_enabled`` is False.
    """
    if not rules_enabled:
        return

    def _on_connect(dbapi_connection, connection_record) -> None:
        apply_connection_rules(dbapi_connection=dbapi_connection, rules=rules)

    event.listen(engine, "connect", _on_connect)


def migration_engine(*, db_uri: str) -> Engine:
    """An unpooled engine for one migration step on a SQLite database.

    Its connections run ``MIGRATION_RULES`` (foreign keys off) and use the
    driver's ``autocommit=False``, so each ``engine.begin()`` block is one
    real transaction: DDL included, it commits whole or rolls back whole. In
    the driver's legacy mode a CREATE or ALTER before the first INSERT would
    commit on its own.
    """
    if not db_uri.startswith("sqlite"):
        raise ValueError("the factory's migration engine is for SQLite databases only")
    engine = create_engine(
        db_uri,
        poolclass=NullPool,
        connect_args={"check_same_thread": False, "autocommit": False},
        hide_parameters=True,
    )
    install_connection_rules(engine=engine, rules=MIGRATION_RULES)
    return engine
