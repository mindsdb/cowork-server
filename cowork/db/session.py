"""Database connection and session management using SQLAlchemy"""

import hashlib
import re
import time
from collections.abc import Callable
from pathlib import Path

from fastapi.exceptions import RequestValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.orm import sessionmaker
from sqlmodel import Session as SQLModelSession
from starlette.exceptions import HTTPException

from cowork.common.logger import get_logger, setup_logging
from cowork.common.settings.app_settings import DatabaseSettings, get_app_settings

logger = setup_logging()
statement_logger = get_logger("cowork.db.statements")
settings = get_app_settings()

# Global cache for engines and session factories
_engines = {}
_session_factories = {}



def _is_expected_refusal(exc: BaseException) -> bool:
    """True for an answer the request was meant to get: a 4xx HTTPException, the
    422 for a body that failed validation, or the 503 for a pool that freed no
    connection in time (cowork.server answers it). Another error's status_code,
    such as a provider SDK's, is not one."""
    if isinstance(exc, PoolTimeoutError):
        return True
    # Its str() and traceback carry the submitted body, a password or a DSN on
    # a connector form; FastAPI answers it with 422.
    if isinstance(exc, RequestValidationError):
        return True
    if not isinstance(exc, HTTPException):
        return False
    status = exc.status_code
    return type(status) is int and 400 <= status < 500


def postgres_session_options(database: DatabaseSettings) -> str:
    """The libpq ``options`` that set each app connection's session timeouts,
    or "" when both are off."""
    options = []
    if database.statement_timeout_ms:
        options.append(f"-c statement_timeout={database.statement_timeout_ms}")
    if database.idle_in_transaction_timeout_ms:
        options.append(f"-c idle_in_transaction_session_timeout={database.idle_in_transaction_timeout_ms}")
    return " ".join(options)


_OPERATION_TABLE = re.compile(r"\b(?:FROM|INTO|UPDATE|JOIN)\s+\"?([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)


def statement_operation(statement: str) -> str:
    """The statement's verb and first table, such as ``SELECT schedule_runs``.
    Built from the SQL text alone, so no bound value reaches the log."""
    words = statement.split(None, 1)
    verb = words[0].upper() if words else "UNKNOWN"
    table = _OPERATION_TABLE.search(statement)
    return f"{verb} {table.group(1)}" if table else verb


def statement_fingerprint(statement: str) -> str:
    """A short, stable name for one statement's SQL text, so its slow runs
    can be counted together."""
    return hashlib.sha256(" ".join(statement.split()).encode()).hexdigest()[:12]


def log_slow_statements(engine, *, threshold_ms: int) -> None:
    """Log each statement on ``engine`` that takes at least ``threshold_ms``.

    The line carries the statement's verb and first table and a fingerprint
    of its SQL text, never the SQL or its parameters.
    """

    @event.listens_for(engine, "before_cursor_execute")
    def _started(conn, cursor, statement, parameters, context, executemany):
        conn.info["statement_started"] = time.perf_counter()

    @event.listens_for(engine, "after_cursor_execute")
    def _finished(conn, cursor, statement, parameters, context, executemany):
        started = conn.info.pop("statement_started", None)
        if started is None:
            return
        duration_ms = (time.perf_counter() - started) * 1000
        if duration_ms >= threshold_ms:
            statement_logger.warning(
                "Database statement was slow",
                extra={
                    "event": "db_statement_slow",
                    "duration_ms": round(duration_ms),
                    "operation": statement_operation(statement),
                    "statement_fingerprint": statement_fingerprint(statement),
                },
            )


def log_http_error(exc: HTTPException) -> None:
    """Log an HTTPException that rolled a session back, unless it is an
    expected refusal (``_is_expected_refusal``).

    Starlette answers an HTTPException (FastAPI's subclasses it) itself and
    logs nothing, so this line is the only record of what caused a 5xx, from
    the request's session (get_session) or a unit's (cowork.db.units). The
    cause's traceback goes through the handler filters, which replace a
    database or provider chain; the exception's own detail is the client's
    answer and stays out. The record names its caller as its site and
    operation, the session whose work raised.
    """
    if _is_expected_refusal(exc):
        return
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    logger.error(
        "Session error: error_type=%s status=%d cause=%s",
        type(exc).__name__,
        exc.status_code,
        type(cause).__name__ if cause is not None else "none",
        exc_info=cause,
        stacklevel=2,
    )


#: The files SQLite keeps beside a database: its rollback journal, and in WAL
#: mode its log and the log's shared-memory index. Opening the database plays a
#: leftover journal or log back into it.
_SQLITE_COMPANIONS = ("-journal", "-wal", "-shm")


def keep_the_database_to_the_users_files(db_uri: str) -> None:
    """On the desktop, refuse a SQLite database file that isn't the user's, and remove a journal or log beside it that isn't.

    An older build left the Cowork home open to other accounts where the
    umask allowed it. SQLite plays a leftover rollback journal or
    write-ahead log back into the database when it opens it, so one another
    account planted beside it would write that account's rows into the
    user's database, such as a provider's address or a tool's command. Such a
    file is none of the user's data, so it is removed, with a warning that
    names it: the folder that holds it is the user's own. A link another
    account made there is removed the same way, without following it. The
    user's own link to nothing at ``-shm`` is removed too, with a warning,
    since that file only indexes the log and SQLite rebuilds it. The user's
    own link to nothing at the database, its journal or its log stays, and
    startup stops with a message that names it: the file it pointed to may
    hold changes the database lacks, on a disk that isn't connected. A
    database file another account owns, or a link to one, raises
    PrivateFolderRefused naming it. Ownership that can't be read stops
    startup and keeps the file (check_sqlite_file). On Linux, a database
    whose folder sits on a FUSE mount another account made, or one whose
    mount can't be checked, raises PrivateFolderRefused before anything is
    opened (refuse_writing_on_others_fuse): SQLite would write every row,
    the sealed settings among them, to that account's program. Any error
    opening the folder for that check, an answer that it is missing
    included, stops startup with reason ``unreadable``: SQLite makes no
    folder, and such a program can give that answer for the folder it
    serves while it answers SQLite's own look at the database as it likes.
    The check runs once, at engine creation, and SQLite then opens the files
    by path. Elsewhere, where the operator's files stay as they are
    (protect_desktop_project_dirs), and for a database that isn't a SQLite
    file, it does nothing.
    """
    from cowork.common.paths import pinned_dir
    from cowork.common.private_project import (
        PrivateFolderRefused,
        SqliteFileCheck,
        check_sqlite_file,
        refuse_writing_on_others_fuse,
        shown_from_home,
    )

    if not get_app_settings().protect_desktop_project_dirs:
        return
    try:
        database = sqlite_database_file(db_uri=db_uri)
    except ArgumentError:
        # create_engine reports a URI it can't parse, as it always has.
        return
    if database is None:
        return
    try:
        with pinned_dir(database.parent) as folder:
            refuse_writing_on_others_fuse(folder, path=database)
    except PrivateFolderRefused:
        raise
    except OSError as exc:
        raise PrivateFolderRefused(
            f"Cowork couldn't verify {shown_from_home(database.parent)}, the folder that holds the database "
            f"({exc}). Check its ownership and restart Cowork.",
            reason="unreadable",
        ) from exc
    checked = check_sqlite_file(database)
    if checked is SqliteFileCheck.NOT_THE_USERS:
        raise PrivateFolderRefused(
            f"{shown_from_home(database)} belongs to another account on this computer, or is a link to a file "
            "that isn't yours, so Cowork won't open it. Remove it, or ask an administrator to, and restart Cowork.",
            reason="another_account",
        )
    if checked is SqliteFileCheck.LINK_TO_NOTHING:
        raise PrivateFolderRefused(
            f"{shown_from_home(database)} is a link to a file Cowork can't find, so Cowork won't open it. If the "
            "file it points to is on a disk that isn't connected, connect it; otherwise remove the link. Then "
            "restart Cowork.",
            reason="link_to_nothing",
        )
    for suffix in _SQLITE_COMPANIONS:
        companion = database.with_name(database.name + suffix)
        checked = check_sqlite_file(companion, remove_foreign=True, remove_link_to_nothing=suffix == "-shm")
        if checked is SqliteFileCheck.LINK_TO_NOTHING:
            raise PrivateFolderRefused(
                f"{shown_from_home(companion)} is a link to a file Cowork can't find, and that file may hold "
                "changes the database doesn't have yet, so Cowork won't open the database. SQLite won't use a "
                f"linked file beside the database, so move the file it points to into "
                f"{shown_from_home(database.parent)} in place of the link, or remove the link if you don't need "
                "those changes. Then restart Cowork.",
                reason="link_to_nothing",
            )
        if checked is SqliteFileCheck.REMOVED_NOT_THE_USERS:
            logger.warning(
                "Removed %s from beside the database: another account owns it, or it is a link to a file that isn't yours",
                shown_from_home(companion),
                extra={"event": "database_companion_removed", "reason": "not_the_users"},
            )
        elif checked is SqliteFileCheck.REMOVED_LINK_TO_NOTHING:
            logger.warning(
                "Removed %s from beside the database: it was a link to a file that doesn't exist, and SQLite "
                "rebuilds it",
                shown_from_home(companion),
                extra={"event": "database_companion_removed", "reason": "link_to_nothing"},
            )


def _create_engine(db_uri: str):
    is_sqlite = db_uri.startswith("sqlite")
    if is_sqlite:
        keep_the_database_to_the_users_files(db_uri)
    try:
        if is_sqlite:
            engine = create_engine(
                db_uri,
                connect_args={"check_same_thread": False},
                hide_parameters=True,
            )
        else:
            options = postgres_session_options(settings.database)
            engine = create_engine(
                db_uri,
                connect_args={"options": options} if options else {},
                hide_parameters=True,
                pool_size=settings.database.pool_size,
                max_overflow=settings.database.max_overflow,
                pool_timeout=settings.database.pool_timeout,
                pool_recycle=settings.database.pool_recycle,
                pool_pre_ping=settings.database.pool_pre_ping,
            )
            if settings.database.slow_statement_log_ms:
                log_slow_statements(engine, threshold_ms=settings.database.slow_statement_log_ms)
        return engine
    except Exception as e:
        error_msg = str(e).lower()
        logger.error("Failed to create engine: error_type=%s", type(e).__name__)
        raise RuntimeError(f"Engine creation failed: {error_msg}") from e


def get_engine(db_uri: str):
    """Get or create a database engine for the specified connection URI.

    Args:
        db_uri: Database connection URI

    Returns:
        SQLAlchemy engine instance
    """
    if db_uri not in _engines:
        _engines[db_uri] = _create_engine(db_uri=db_uri)
    return _engines[db_uri]


def sqlite_database_file(*, db_uri: str) -> Path | None:
    """The file a SQLite ``db_uri`` names, or None for an in-memory SQLite
    database or another kind of database."""
    parsed = make_url(db_uri)
    if (
        parsed.drivername.startswith("sqlite")
        and parsed.database
        and parsed.database != ":memory:"
    ):
        return Path(parsed.database)
    return None


def get_session_factory(engine):
    """Get or create a session factory for the specified engine.

    Args:
        engine: SQLAlchemy engine instance

    Returns:
        SQLAlchemy session maker instance
    """
    engine_id = id(engine)
    if engine_id not in _session_factories:
        _session_factories[engine_id] = sessionmaker(
            class_=SQLModelSession,  # <- SQLModel-compatible session
            autocommit=False,
            autoflush=False,
            bind=engine,
            expire_on_commit=False,
        )
    return _session_factories[engine_id]


async def get_session():
    """
    FastAPI dependency that provides a database session with automatic cleanup.

    This is a generator-based dependency that ensures sessions are always closed
    after the request completes, preventing database connection leaks.

    An async generator, so FastAPI runs it on the event loop rather than on one
    of anyio's default threads, which sync routes and their file store work
    share. Opening the session does no I/O. Rolling it back and closing it
    return its connection to the pool, so they run on the threads database
    units run on (run_on_unit_threads), unless the session never took one.

    It takes no parameters: FastAPI reads a dependency's parameters from the
    request, so the database URI comes from settings only.

    Usage:
        @router.get("/example")
        async def endpoint(session: Session = Depends(get_session)):
            # Session will be automatically closed after this function completes
            pass

    Yields:
        SQLModelSession: Database session that will be automatically closed
    """

    engine = get_engine(db_uri=settings.database.uri)
    session_factory = get_session_factory(engine)

    db = session_factory()
    try:
        logger.debug("🔗 Created database session")
        yield db
    except Exception as e:
        # A 4xx HTTPException is the endpoint's intended answer (a 409 for a
        # steer during an approval, a 404 for a missing task), and so is the
        # 503 for a full pool. Each still rolls the transaction back, but none
        # is an error worth an error-level log. A plain pool timeout carries no
        # status_code; cowork.server answers it with a 503.
        # Exception text and tracebacks can expose SQL, credentials or database
        # error details, even when create_engine hides bound parameters.
        if _is_expected_refusal(e):
            logger.debug(
                "Session rolled back after an expected refusal: error_type=%s status=%s",
                type(e).__name__,
                422 if isinstance(e, RequestValidationError) else getattr(e, "status_code", 503),
            )
        elif isinstance(e, HTTPException):
            log_http_error(e)
        else:
            # Any other exception goes on to Uvicorn, which logs its traceback
            # through the same filters, or to an app exception handler that
            # answers it. That includes an error that carries a status_code
            # without being an HTTPException, such as a provider SDK's.
            logger.error("Session error: error_type=%s", type(e).__name__)
        await _off_the_loop(db, release=db.rollback)
        raise
    finally:
        logger.debug("🔒 Closing database session")
        await _off_the_loop(db, release=db.close)


async def _off_the_loop(db: SQLModelSession, *, release: Callable[[], None]) -> None:
    """``release`` (the session's rollback or close) on the units' threads
    when the session holds a connection; inline when it never took one."""
    if not db.in_transaction():
        release()
        return
    from cowork.db.units import run_on_unit_threads

    await run_on_unit_threads(release)


def get_open_session(db_uri: str = settings.database.uri):
    """
    Get an open SQLModel session.

    Args:
        db_uri: Database connection URI (defaults to settings value)

    Returns:
        SQLModelSession: Open SQLModel session
    """
    engine = get_engine(db_uri=db_uri)
    session_factory = get_session_factory(engine)
    return session_factory()
