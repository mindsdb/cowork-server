"""The rules every connection to the desktop's SQLite database runs with.

SQLite keeps ``foreign_keys``, ``synchronous`` and ``busy_timeout`` per
connection and forgets them when the connection closes, so each one is set
again on every new connection. ``journal_mode=WAL`` is stored in the file
itself and is then a cheap no-op; an in-memory database answers ``memory``
and stays in memory mode.

The app's engine applies APP_RULES to each connection it opens
(cowork.db.session._create_engine). A migration runs with foreign keys off
(MIGRATION_RULES on the file migration's own connection, foreign_keys_off on
the engine's), because a migration that rebuilds a parent table would
otherwise cascade-delete its children or fail on a row it has not yet moved.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import event
from sqlalchemy.engine import Engine


class JournalMode(StrEnum):
    """SQLite's ``journal_mode`` values."""

    DELETE = "DELETE"
    TRUNCATE = "TRUNCATE"
    PERSIST = "PERSIST"
    MEMORY = "MEMORY"
    WAL = "WAL"
    OFF = "OFF"


class Synchronous(StrEnum):
    """SQLite's ``synchronous`` values."""

    OFF = "OFF"
    NORMAL = "NORMAL"
    FULL = "FULL"
    EXTRA = "EXTRA"


@dataclass(frozen=True, kw_only=True)
class SqliteConnectionRules:
    """The PRAGMAs one SQLite connection runs with.

    WAL lets readers go on while one connection writes, and NORMAL is the
    durability WAL is designed for: a power cut can lose the last commits,
    never corrupt the file. ``busy_timeout_ms`` is how long a statement waits
    for another connection's lock before it fails with "database is locked".
    ``secure_delete`` overwrites what a delete or an update frees with zeros.
    SQLite zeroes only what it frees while it is on, so a page this
    connection frees never keeps a deleted row's text for a later scrub to
    miss.
    """

    foreign_keys: bool
    journal_mode: JournalMode = JournalMode.WAL
    synchronous: Synchronous = Synchronous.NORMAL
    busy_timeout_ms: int = 5000
    secure_delete: bool = True

    def pragmas(self) -> tuple[str, ...]:
        """The statements that apply these rules, in order. The busy timeout
        comes first, so the switch to WAL waits for a lock like any statement."""
        return (
            f"PRAGMA busy_timeout={self.busy_timeout_ms:d}",
            f"PRAGMA journal_mode={self.journal_mode.value}",
            f"PRAGMA synchronous={self.synchronous.value}",
            f"PRAGMA foreign_keys={'ON' if self.foreign_keys else 'OFF'}",
            f"PRAGMA secure_delete={'ON' if self.secure_delete else 'OFF'}",
        )


APP_RULES = SqliteConnectionRules(foreign_keys=True)
MIGRATION_RULES = SqliteConnectionRules(foreign_keys=False)


def apply_connection_rules(connection: sqlite3.Connection, *, rules: SqliteConnectionRules) -> None:
    """Run *rules*' PRAGMAs on *connection*, outside any transaction."""
    _run_outside_a_transaction(connection, statements=rules.pragmas())


def install_connection_rules(engine: Engine, *, rules: SqliteConnectionRules) -> None:
    """Apply *rules* to every new connection *engine*'s pool opens."""

    @event.listens_for(engine, "connect")
    def _apply_rules(dbapi_connection: sqlite3.Connection, _connection_record: object) -> None:
        apply_connection_rules(dbapi_connection, rules=rules)


@contextmanager
def foreign_keys_off(connection: sqlite3.Connection) -> Iterator[None]:
    """Foreign keys off on *connection* for the block, and set back to what
    they were when it ends, however it ends.

    The block must end its own transaction: the PRAGMA that sets them back
    runs outside one, and a transaction left open makes it raise rather than
    leave the connection's foreign keys off.
    """
    (were_on,) = connection.execute("PRAGMA foreign_keys").fetchone()
    _run_outside_a_transaction(connection, statements=("PRAGMA foreign_keys=OFF",))
    try:
        yield
    finally:
        if were_on:
            _run_outside_a_transaction(connection, statements=("PRAGMA foreign_keys=ON",))


def _run_outside_a_transaction(connection: sqlite3.Connection, *, statements: tuple[str, ...]) -> None:
    """Run each statement in autocommit.

    ``PRAGMA foreign_keys`` is a silent no-op inside a transaction, so this
    refuses a connection that holds one rather than leave the rules unset or
    commit the caller's work. A legacy-mode pysqlite connection (the app's
    engine) runs with ``isolation_level`` None for the statements, so the
    driver opens no transaction around them, and gets its own level back
    after. A connection opened with ``autocommit=True`` runs them as they are.
    """
    if connection.in_transaction:
        raise RuntimeError("SQLite connection rules apply only outside a transaction")
    saved_isolation_level = connection.isolation_level
    connection.isolation_level = None
    try:
        for statement in statements:
            connection.execute(statement).fetchall()
    finally:
        connection.isolation_level = saved_isolation_level
