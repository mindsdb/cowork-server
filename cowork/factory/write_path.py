"""How factory code writes and reads its records in ``cowork.db``.

Writes go through one connection per database, one at a time under an
in-process lock, and each opens its transaction with ``BEGIN IMMEDIATE``. That
takes SQLite's write lock before the first read, so the transaction waits up
to ``busy_timeout`` for another writer and then never meets
``SQLITE_BUSY_SNAPSHOT``. Keep each write transaction short: it holds the
database's one write lock until it ends. Three rules hold for every caller:

- Open one ``write_transaction`` at a time. The writer has one connection.
  Pass its session to functions that participate in the transaction.
- Call it from a worker thread (``asyncio.to_thread``), never on the event
  loop. Its wait for the lock and for ``BEGIN IMMEDIATE`` blocks the thread
  it runs on.
- Commit the request session first. A factory write on a thread whose request
  session holds a flushed write waits ``busy_timeout`` for the write lock that
  session holds, and then fails with "database is locked".

Reads go through their own connections. Each read opens one deferred
transaction, so every query in the batch sees the same snapshot; WAL lets it
run while a write commits. Read in one batch and leave, since an open read
transaction keeps the WAL from being checkpointed past its snapshot. Reader
connections run ``PRAGMA query_only=ON``, so a write in a read batch fails at
once with "attempt to write a readonly database".

Today's request sessions (``cowork.db.session``) keep the driver's legacy
mode, which opens a transaction at the first write.

A delete whose rows must leave the files, such as a records delete, uses
``delete_transaction``. Every connection runs ``secure_delete``, so the pages
it frees are zeroed, but the database and the WAL still hold the older copies
of those pages until a checkpoint copies the new ones into the database and
the WAL is truncated. After its commit, ``delete_transaction`` rebuilds the
database with ``VACUUM``, which drops every free page, also pages freed
before ``secure_delete`` was on, and then runs that checkpoint, also when
``VACUUM`` failed.

On PostgreSQL (cowork-server's org mode) the same three rules hold, and each
transaction takes the same roles. The writer opens with a transaction-level
advisory lock that every Factory writer of the database shares
(``FACTORY_WRITE_LOCK_KEY``), so writes still run one at a time across pods,
as SQLite's write lock runs them on one Mac. Its ``lock_timeout`` is SQLite's
``busy_timeout``, so a write that waits on its own request session's lock
fails after that wait instead of hanging. The wait for the in-process lock is
bounded by the same time there, since one organization's held-up write would
otherwise hold the writes of all the others behind it. Readers run
``REPEATABLE READ READ ONLY``: every query in a batch sees one snapshot, and a
write fails at once.
Postgres keeps its own files, so ``delete_transaction`` and
``checkpoint_truncate`` run no ``VACUUM`` or checkpoint there.

Every PostgreSQL transaction here also names its organization, which the
policies on the Factory's tables compare with each row's ``org_id``
(``cowork.factory.organization_schema``). A helper reads it from the caller
(``caller.organization_id``) before it takes a lock or a connection, and
raises when there is none. It names the caller too, when there is one, for the
few tables that hold a person's own settings. Code that reads a Factory table on another session,
such as cowork's project delete, calls ``work_for_organization`` on it first,
which raises in org mode for a session with none.

Usage::

    with write_transaction(db_uri=uri) as session:
        session.add(record)
    with read_transaction(db_uri=uri) as session:
        rows = session.exec(select(Record)).all()
"""

import logging
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Connection, Engine
from sqlmodel import Session

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import log_slow_statements, postgres_session_options
from cowork.db.units import DatabaseBusy
from cowork.factory import caller
from cowork.factory.connection_rules import APP_RULES, BUSY_TIMEOUT_MS, install_connection_rules
from cowork.factory.dialect import is_postgresql_uri, on_postgresql
from cowork.factory.organization_schema import ORGANIZATION_SETTING, PERSON_SETTING
from cowork.services.shared_resources import advisory_lock_key

logger = logging.getLogger(__name__)

#: The pool the readers of one database share.
READER_POOL_SIZE = 4

#: How many times ``checkpoint_truncate`` asks SQLite to truncate the WAL
#: while a reader's snapshot holds it, how long each try waits for the
#: readers, and the pause before each next try. The writer holds the
#: process's write lock through every try, so each wait is short: a read
#: batch of this process ends in milliseconds, and a reader that holds the
#: WAL for longer fails the delete's scrub (``ScrubFailed``) instead of
#: stalling every factory write.
CHECKPOINT_ATTEMPTS = 4
CHECKPOINT_BUSY_TIMEOUT_MS = 250
CHECKPOINT_RETRY_PAUSE_SECONDS = 0.2

#: The advisory lock every Factory write transaction on one PostgreSQL
#: database takes first, so writes run one at a time, as on SQLite.
FACTORY_WRITE_LOCK_KEY = advisory_lock_key(b"cowork\0factory_write")
_POSTGRESQL_WRITER_BEGIN = (
    f"SET LOCAL lock_timeout = {BUSY_TIMEOUT_MS}",
    f"SELECT pg_advisory_xact_lock({FACTORY_WRITE_LOCK_KEY})",
)
_POSTGRESQL_READER_BEGIN = ("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY",)
#: The engine option, and the ``Session.info`` key, that hold who a PostgreSQL
#: transaction works for.
_WORKS_FOR = "factory_works_for"


class _WorksFor(NamedTuple):
    organization: str
    #: None for a task of the server's own.
    person: str | None


class WalCheckpoint(NamedTuple):
    """The row ``PRAGMA wal_checkpoint`` answers."""

    #: 1 when a reader or another writer kept the checkpoint from finishing.
    busy: int
    log_frames: int
    checkpointed_frames: int


class _FactoryEngines:
    """The writer and readers of one database, created on first use."""

    def __init__(self, *, db_uri: str) -> None:
        self.write_lock = threading.RLock()
        self.postgresql = is_postgresql_uri(db_uri)
        if self.postgresql:
            self.writer = _postgresql_engine(db_uri=db_uri, begin=_POSTGRESQL_WRITER_BEGIN, pool_size=1)
            self.readers = _postgresql_engine(db_uri=db_uri, begin=_POSTGRESQL_READER_BEGIN, pool_size=READER_POOL_SIZE)
            return
        self.writer = _engine(db_uri=db_uri, begin="BEGIN IMMEDIATE", pool_size=1)
        self.readers = _engine(db_uri=db_uri, begin="BEGIN", pool_size=READER_POOL_SIZE)
        # Registered after the connection rules' listener, so it runs after them.
        event.listen(self.readers, "connect", _query_only)

    def dispose(self) -> None:
        self.writer.dispose()
        self.readers.dispose()

    def works_for(self) -> _WorksFor | None:
        """The caller, whom a transaction on PostgreSQL works for; None on SQLite."""
        if not self.postgresql:
            return None
        return _WorksFor(organization=caller.organization_id(), person=caller.person_id())

    @contextmanager
    def writing(self) -> Iterator[None]:
        """Hold the process's one write lock. On PostgreSQL a wait past ``BUSY_TIMEOUT_MS`` raises ``DatabaseBusy``."""
        if not self.write_lock.acquire(timeout=BUSY_TIMEOUT_MS / 1000 if self.postgresql else -1):
            raise DatabaseBusy("a Factory write waited too long for this server's other Factory writes")
        try:
            yield
        finally:
            self.write_lock.release()


def _session(*, engine: Engine, works_for: _WorksFor | None, expire_on_commit: bool = False) -> Session:
    """A session on ``engine`` whose every transaction works for ``works_for``."""
    if works_for is None:
        return Session(engine, expire_on_commit=expire_on_commit)
    session = Session(engine.execution_options(**{_WORKS_FOR: works_for}), expire_on_commit=expire_on_commit)
    session.info[_WORKS_FOR] = works_for
    return session


def organization_of(*, session: Session) -> str | None:
    """The organization a Factory ``session`` works for; None on SQLite. A
    process-wide map keyed by a value one organization counts, such as an
    event's ``seq``, adds this to its key."""
    works_for: _WorksFor | None = session.info.get(_WORKS_FOR)
    return works_for.organization if works_for is not None else None


def _set_works_for(*, connection: Connection, works_for: _WorksFor) -> None:
    # SET LOCAL takes no parameter. set_config's third argument gives it the same life, one transaction. An empty
    # person reads as none.
    connection.exec_driver_sql(
        "SELECT set_config(%s, %s, true), set_config(%s, %s, true)",
        (ORGANIZATION_SETTING, works_for.organization, PERSON_SETTING, works_for.person or ""),
    )


def work_for_organization(*, session: Session, org_id: str | None) -> None:
    """Let the open transaction of a session that isn't the Factory's read and
    write the Factory's rows of the organization ``org_id``, except each
    person's own (``organization_schema.PERSON_TABLES``). It does nothing on
    SQLite, whose rows name no organization. In org mode it raises for none,
    since the policies would hide every row and a delete would leave the
    Factory's rows behind and report success."""
    if not on_postgresql(session):
        return
    if org_id is not None:
        _set_works_for(connection=session.connection(), works_for=_WorksFor(organization=org_id, person=None))
    elif caller.in_org_mode():
        raise caller.no_organization()


def casefold(text: str) -> str:
    """``text`` in NFC and case folded, as the readers' SQL function
    ``casefold`` folds a column, so a search folds its needle here and a
    column there alike, a name macOS keeps in NFD included."""
    return unicodedata.normalize("NFC", text).casefold()


def _query_only(dbapi_connection, connection_record) -> None:
    """Make a reader refuse every write at once. Without it, a write in a read
    batch commits on a quiet database and fails with "database is locked"
    only when a writer committed after the batch's snapshot."""
    dbapi_connection.execute("PRAGMA query_only=ON").close()
    # SQLite's built-in lower() folds ASCII only. Library searches can match any language.
    dbapi_connection.create_function("casefold", 1, casefold, deterministic=True)


def _engine(*, db_uri: str, begin: str, pool_size: int) -> Engine:
    """An engine whose transactions start with ``begin``.

    The driver is put in autocommit (``isolation_level=None``) so it never
    issues a BEGIN of its own, and SQLAlchemy's ``begin`` event issues
    ``begin`` instead; the driver still commits and rolls back.
    """
    if not db_uri.startswith("sqlite"):
        raise ValueError("the factory's write path is for SQLite and PostgreSQL databases only")
    engine = create_engine(
        db_uri,
        connect_args={"check_same_thread": False, "isolation_level": None},
        pool_size=pool_size,
        max_overflow=0,
        hide_parameters=True,
    )
    install_connection_rules(engine=engine, rules=APP_RULES)

    @event.listens_for(engine, "begin")
    def _begin(connection) -> None:
        connection.exec_driver_sql(begin)

    return engine


def _postgresql_engine(*, db_uri: str, begin: tuple[str, ...], pool_size: int) -> Engine:
    """A PostgreSQL engine whose transactions run ``begin`` first and then set
    who they work for. The driver opens each transaction at its first
    statement, so ``begin``'s statements are that transaction's first, as
    ``SET TRANSACTION`` must be. The operator's limits for the server's own
    engine (``DatabaseSettings``) hold here too, except the pool's size."""
    database = get_app_settings().database
    options = postgres_session_options(database)
    engine = create_engine(
        db_uri,
        connect_args={"options": options} if options else {},
        pool_size=pool_size,
        max_overflow=0,
        pool_timeout=database.pool_timeout,
        pool_recycle=database.pool_recycle,
        pool_pre_ping=True,
        hide_parameters=True,
    )
    if database.slow_statement_log_ms:
        log_slow_statements(engine, threshold_ms=database.slow_statement_log_ms)

    @event.listens_for(engine, "begin")
    def _begin(connection) -> None:
        for statement in begin:
            connection.exec_driver_sql(statement)
        _set_works_for(connection=connection, works_for=connection.get_execution_options()[_WORKS_FOR])

    return engine


_engines: dict[str, _FactoryEngines] = {}
_engines_lock = threading.Lock()


def _engines_for(*, db_uri: str) -> _FactoryEngines:
    with _engines_lock:
        engines = _engines.get(db_uri)
        if engines is None:
            engines = _engines[db_uri] = _FactoryEngines(db_uri=db_uri)
        return engines


@contextmanager
def writer_lock(*, db_uri: str) -> Iterator[None]:
    """Order a launch and its first engine read without keeping a SQL transaction open.

    Hold this across CodingService.create_session and the launch-event
    commit. write_transaction can take the lock again on the launcher
    thread. The new task's runtime then reads the committed identity.
    """
    with _engines_for(db_uri=db_uri).writing():
        yield


def publish_library_page_after_commit(*, session: Session, page_id: str) -> None:
    """A composite Factory write changed this page. Publish its current head once the writer commits."""
    session.info.setdefault("library_pages_to_publish", set()).add(page_id)


@contextmanager
def write_transaction(*, db_uri: str) -> Iterator[Session]:
    """A session for one write transaction on ``db_uri``.

    Waits for the process's other factory writer, then opens the transaction
    with ``BEGIN IMMEDIATE``. Commits when the block returns and rolls back
    when it raises. Objects stay loaded after the commit.

    Never nest transactions: a second writer connection cannot begin until
    the first commits. Call it from a worker thread (``asyncio.to_thread``),
    never on the event loop, since its waits block the thread. Commit the
    request session first: on a thread whose request session holds a flushed
    write, it waits ``busy_timeout`` and fails with "database is locked".
    """
    engines = _engines_for(db_uri=db_uri)
    works_for = engines.works_for()
    with engines.writing():
        with _session(engine=engines.writer, works_for=works_for) as session:
            with session.begin():
                yield session
            pages = session.info.pop("library_pages_to_publish", ())
    if pages:
        from cowork.factory.library import publish_pending_page

        for page_id in pages:
            publish_pending_page(db_uri=db_uri, page_id=page_id)


class ScrubFailed(Exception):
    """A ``delete_transaction`` committed, and the scrub after the commit
    failed: its ``VACUUM`` or its checkpoint raised, or a reader kept the WAL
    from being truncated (``WalStillHeld``). ``__cause__`` holds the first
    failure. The rows are gone; a retry of the delete runs the scrub again."""


class WalStillHeld(Exception):
    """A reader kept the WAL from being truncated after a delete, so the WAL,
    and the database where an earlier checkpoint copied it, still hold the
    pages the delete freed."""


@contextmanager
def delete_transaction(*, db_uri: str) -> Iterator[Session]:
    """A ``write_transaction`` for a delete whose rows must leave the files.

    After the commit, still holding the writer, it runs ``VACUUM``, which
    rebuilds the database without its free pages, and then
    ``checkpoint_truncate``, which runs also when ``VACUUM`` raised, since the
    checkpoint alone copies the zeroed pages over the old ones and empties the
    WAL. A ``VACUUM`` or checkpoint that raises, such as one another
    connection's write keeps locked or a full disk, and a checkpoint a reader
    keeps busy, raise ``ScrubFailed`` from the first failure, so the caller
    knows the delete committed and the deleted text may still be in the files.
    Same rules as ``write_transaction``: never nest it, and call it from a
    worker thread.
    """
    engines = _engines_for(db_uri=db_uri)
    # With no organization it raises here, before it waits for the lock.
    engines.works_for()
    with engines.writing():
        with write_transaction(db_uri=db_uri) as session:
            yield session
        if engines.postgresql:
            return
        vacuum_error: Exception | None = None
        try:
            _on_the_writer(engines=engines, statement="VACUUM")
        except Exception as error:
            vacuum_error = error
        try:
            truncated = checkpoint_truncate(db_uri=db_uri)
        except Exception as error:
            raise ScrubFailed() from vacuum_error or error
        if vacuum_error is not None:
            raise ScrubFailed() from vacuum_error
        if not truncated:
            raise ScrubFailed() from WalStillHeld()


def checkpoint_truncate(*, db_uri: str) -> bool:
    """Copy every page in the WAL into the database and truncate the WAL to
    zero bytes, on the writer's own connection, outside a transaction.

    SQLite truncates only when no reader's snapshot still needs the WAL, and
    answers busy otherwise, after its busy timeout. This tries
    ``CHECKPOINT_ATTEMPTS`` times, each waiting ``CHECKPOINT_BUSY_TIMEOUT_MS``
    at most. Returns False, after logging, when the WAL is still there. A
    start's own call then leaves it for the next start's checkpoint, which
    runs before any reader opens, and ``delete_transaction`` raises
    ``ScrubFailed``.
    """
    engines = _engines_for(db_uri=db_uri)
    if engines.postgresql:
        return True
    with engines.write_lock:
        for attempt in range(CHECKPOINT_ATTEMPTS):
            if attempt:
                time.sleep(CHECKPOINT_RETRY_PAUSE_SECONDS)
            if not _checkpoint_on_the_writer(engines=engines).busy:
                return True
    logger.warning(
        "A reader kept the WAL from being truncated",
        extra={"event": "factory_checkpoint_busy"},
    )
    return False


@contextmanager
def _writer_driver(*, engines: _FactoryEngines) -> Iterator[sqlite3.Connection]:
    """The writer's driver connection, in autocommit, as ``VACUUM`` and
    ``wal_checkpoint`` need; the caller holds ``write_lock``."""
    pooled = engines.writer.raw_connection()
    try:
        yield pooled.driver_connection
    finally:
        pooled.close()


def _fetch_one(*, driver: sqlite3.Connection, statement: str) -> tuple:
    cursor = driver.execute(statement)
    try:
        return cursor.fetchone() or ()
    finally:
        cursor.close()


def _on_the_writer(*, engines: _FactoryEngines, statement: str) -> None:
    """Run ``statement``, such as ``VACUUM``, on the writer's driver connection; the caller holds ``write_lock``."""
    with _writer_driver(engines=engines) as driver:
        _fetch_one(driver=driver, statement=statement)


def _checkpoint_on_the_writer(*, engines: _FactoryEngines) -> WalCheckpoint:
    """One ``wal_checkpoint(TRUNCATE)`` on the writer's driver connection,
    whose wait for a reader is ``CHECKPOINT_BUSY_TIMEOUT_MS`` at most. The
    connection's own busy timeout comes back afterwards, so its writes still
    wait as long as its rules say. The caller holds ``write_lock``."""
    with _writer_driver(engines=engines) as driver:
        (busy_timeout_ms,) = _fetch_one(driver=driver, statement="PRAGMA busy_timeout")
        _fetch_one(driver=driver, statement=f"PRAGMA busy_timeout={CHECKPOINT_BUSY_TIMEOUT_MS}")
        try:
            return WalCheckpoint(*_fetch_one(driver=driver, statement="PRAGMA wal_checkpoint(TRUNCATE)"))
        finally:
            _fetch_one(driver=driver, statement=f"PRAGMA busy_timeout={int(busy_timeout_ms)}")


@contextmanager
def read_transaction(*, db_uri: str) -> Iterator[Session]:
    """A session for one batch of reads on ``db_uri``, all in one snapshot.

    For reads only. Its connections run ``PRAGMA query_only=ON``, so a write
    here fails at once with "attempt to write a readonly database".
    """
    engines = _engines_for(db_uri=db_uri)
    with _session(engine=engines.readers, works_for=engines.works_for()) as session:
        with session.begin():
            yield session


@contextmanager
def startup_sessions(*, db_uri: str) -> Iterator[tuple[Session, Session]]:
    """A reader and a BEGIN IMMEDIATE writer owned and closed by one startup.

    Each session may open multiple transactions. The caller borrows no runtime
    connections, so a setup-only process can close its database after recovery.
    """
    engines = _FactoryEngines(db_uri=db_uri)
    try:
        works_for = engines.works_for()
        with (
            _session(engine=engines.readers, works_for=works_for, expire_on_commit=True) as reader,
            _session(engine=engines.writer, works_for=works_for, expire_on_commit=True) as writer,
        ):
            yield reader, writer
    finally:
        engines.dispose()


def dispose_engines_for(*, db_uri: str) -> None:
    """Close one database's factory connections, as after a start applied another store's records marker."""
    with _engines_lock:
        engines = _engines.pop(db_uri, None)
    if engines is not None:
        engines.dispose()


def dispose_engines() -> None:
    """Close every factory connection, for tests and shutdown."""
    with _engines_lock:
        for engines in _engines.values():
            engines.dispose()
        _engines.clear()
