"""Schema migration helpers."""

import contextlib
import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import psutil
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

from cowork.db.connection_rules import MIGRATION_RULES, apply_connection_rules, foreign_keys_off
from cowork.db.data_store_refusal import DataStoreRefusal, DataStoreRefusedError, print_refusal
from cowork.db.migration_backup import (
    back_up_before_migrating,
    failure_reason,
    remove_leftover_backup,
)
from cowork.db.migration_scripts import migration_script
from cowork.db.model_built_store import MODEL_BUILT_STORE_ATTRIBUTE
from cowork.factory.foreign_keys import ForeignKeyCheckFailed
from cowork.db.session import sqlite_database_file
from cowork.services.shared_resources import advisory_lock_key

logger = logging.getLogger(__name__)


class DatabaseSchemaAheadError(DataStoreRefusedError):
    """The database is stamped at a migration this build does not know about.

    This happens when a newer version of the app advanced the schema and an
    older build is then opened against the same database (ENG-324). Alembic
    would otherwise fail deep inside ``command.upgrade`` with an opaque
    "Can't locate revision identified by '<rev>'" that gives the user nothing
    to act on. We detect the condition up front and raise this instead, with a
    message that names the offending revision(s) and tells the user what to do.
    """

    refusal = DataStoreRefusal.NEWER


class UnstampedDataStoreError(DataStoreRefusedError):
    """The database holds a table that a revision after the first one makes,
    and no ``alembic_version`` table, so no migration made it and nothing
    records which revisions it has had. Raised before anything is written."""

    refusal = DataStoreRefusal.UNSTAMPED


INITIAL_REVISION = "93375a6617f4"
INITIAL_SCHEMA_TABLES = {
    "conversations",
    "files",
    "message_events",
    "messages",
    "pins",
    "projects",
    "schedule_runs",
    "schedules",
    "settings",
    "skills",
}


MIGRATION_LOCK_KEY = advisory_lock_key(b"cowork\0alembic_upgrade")


def lock_migrations(connection: sa.Connection) -> None:
    """Take the migration lock on PostgreSQL, inside the migration's
    transaction, before Alembic reads the database's revision.

    Every pod a rollout creates runs ``alembic upgrade head`` in its
    ``db-migrate`` init container, and they start together. With the lock
    they run one at a time: a run that waited reads the revision the one
    before it committed and applies nothing. The transaction's end releases
    it. A SQLite file (desktop) has one process migrating it and no such lock;
    its migration still runs in one transaction (_migrate_sqlite_file).
    """
    if connection.dialect.name != "postgresql":
        return
    connection.execute(sa.text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK_KEY})


def _script_location() -> Path:
    return Path(__file__).resolve().parent / "alembic"


def _alembic_config(db_uri: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_script_location()))
    config.set_main_option("sqlalchemy.url", db_uri)
    return config


def _stamp_existing_schema(config: Config, connection: sa.Connection) -> None:
    inspector = sa.inspect(connection)
    table_names = set(inspector.get_table_names())
    if not table_names or "alembic_version" in table_names:
        return

    if INITIAL_SCHEMA_TABLES.issubset(table_names):
        command.stamp(config, INITIAL_REVISION)


def _refuse_unstamped_schema(connection: sa.Connection, *, upgrade_unstamped_store: bool) -> bool:
    """_refuse_unstamped_store for the tables *connection* lists."""
    return _refuse_unstamped_store(
        tables=frozenset(sa.inspect(connection).get_table_names()),
        upgrade_unstamped_store=upgrade_unstamped_store,
    )


def _refuse_unstamped_store(*, tables: frozenset[str], upgrade_unstamped_store: bool) -> bool:
    """Raise UnstampedDataStoreError when *tables* hold no ``alembic_version``
    and a table that a revision after the first one makes.

    Every build has made its tables through Alembic since the first schema,
    so such a store was built some other way, straight from the models, and
    the revision to stamp it at is unknown. The later tables are the ones
    this build's models define outside the first schema (_model_tables). A
    table of another application, or one a person added, is not one of them:
    a pre-Alembic store that holds one is still stamped and upgraded
    (_stamp_existing_schema), and a database that holds only such tables gets
    its schema from the first revision on. *upgrade_unstamped_store* lets
    the refused store through, and the answer is then True: the caller marks
    the run (MODEL_BUILT_STORE_ATTRIBUTE), the store is stamped at the first
    revision when it holds the first schema, and each revision adds only
    what the store lacks. The answer is False for every other store.
    """
    if "alembic_version" in tables:
        return False
    other_tables = tables - INITIAL_SCHEMA_TABLES
    if not other_tables:
        return False
    later_tables = other_tables & _model_tables()
    if not later_tables:
        return False
    if upgrade_unstamped_store:
        logger.warning(
            "Upgrading a database that has tables past the first schema and no migration version",
            extra={
                "event": "data_store_unstamped_upgrade",
                "table_count": len(tables),
                "later_table_count": len(later_tables),
            },
        )
        return True
    logger.error(
        "The database has tables past the first schema and no migration version",
        extra={
            "event": DataStoreRefusal.UNSTAMPED.value,
            "table_count": len(tables),
            "later_table_count": len(later_tables),
        },
    )
    raise UnstampedDataStoreError(
        "This database has tables past the first schema and no alembic_version table. Nothing was changed."
    )


def _model_tables() -> frozenset[str]:
    """Every table this build's models define.

    A table is in the metadata only once its module is imported, and no one
    import loads them all, so each model module is named here. The data
    store refusal tests fail when a module with a table is missing.
    """
    import cowork.models.artifact_datasource_approval  # noqa: F401
    import cowork.models.artifact_identity  # noqa: F401
    import cowork.models.artifact_location  # noqa: F401
    import cowork.models.artifact_owner_choice  # noqa: F401
    import cowork.models.artifact_sort_time  # noqa: F401
    import cowork.models.channel  # noqa: F401
    import cowork.models.code_control  # noqa: F401
    import cowork.models.comparison  # noqa: F401
    import cowork.models.content_report  # noqa: F401
    import cowork.models.conversation  # noqa: F401
    import cowork.models.conversation_folder  # noqa: F401
    import cowork.models.custom_connector  # noqa: F401
    import cowork.models.doc_theme  # noqa: F401
    import cowork.models.file  # noqa: F401
    import cowork.models.held_artifact_root  # noqa: F401
    import cowork.models.live_app  # noqa: F401
    import cowork.models.live_app_preview  # noqa: F401
    import cowork.models.message  # noqa: F401
    import cowork.models.message_event  # noqa: F401
    import cowork.models.notice  # noqa: F401
    import cowork.models.pin  # noqa: F401
    import cowork.models.project  # noqa: F401
    import cowork.models.project_access  # noqa: F401
    import cowork.models.project_repository  # noqa: F401
    import cowork.models.published_page  # noqa: F401
    import cowork.models.push_device  # noqa: F401
    import cowork.models.queued_agent_repair  # noqa: F401
    import cowork.models.schedule  # noqa: F401
    import cowork.models.setting  # noqa: F401
    import cowork.models.shared_resource  # noqa: F401
    import cowork.models.skill  # noqa: F401
    import cowork.models.skill_access  # noqa: F401
    import cowork.models.skill_user_setting  # noqa: F401
    import cowork.models.task_object  # noqa: F401
    import cowork.models.teams_contact  # noqa: F401

    return frozenset(SQLModel.metadata.tables)


def _assert_db_not_ahead(config: Config, connection: sa.Connection) -> None:
    """Fail fast (and legibly) if the DB is newer than this build's migrations.

    Compares the revision(s) recorded in the database's ``alembic_version``
    table against every revision this build ships. If the database references a
    revision we don't have, upgrading is impossible — the schema was written by
    a newer app — so we raise :class:`DatabaseSchemaAheadError` before Alembic
    hits its own opaque failure.

    A fresh database (no ``alembic_version`` row) reports no current heads, so
    this is a no-op there and on any in-sync or behind database.
    """
    context = MigrationContext.configure(connection)
    _refuse_unknown_heads(
        script=ScriptDirectory.from_config(config),
        current_heads=frozenset(context.get_current_heads()),
    )


def _refuse_unknown_heads(*, script: ScriptDirectory, current_heads: frozenset[str]) -> None:
    """Raise DatabaseSchemaAheadError when *current_heads* names a revision
    *script* does not ship."""
    known_revisions = {script_rev.revision for script_rev in script.walk_revisions()}

    unknown = current_heads - known_revisions
    if unknown:
        revs = ", ".join(sorted(unknown))
        logger.error(
            "Database is ahead of this build: unknown migration(s) %s. "
            "Known head(s): %s.",
            revs,
            ", ".join(script.get_heads()) or "(none)",
        )
        raise DatabaseSchemaAheadError(
            f"This database was created by a newer version of the app "
            f"(unknown migration(s): {revs}). Update to the latest version "
            f"to continue."
        )


def rekey_legacy_attachment_purpose(purpose: str) -> str | None:
    """New-format tag for an old-format attachment purpose, or None if the
    row needs no rewrite.

    Old format: "attachment:{project_name}:{session_id}"; new format:
    "attachment:{session_id}" (ENG-338). Keeps the segment after the LAST
    colon — project names may contain colons; session ids from real clients
    (UUIDs, the legacy timestamp allocator) never do, and the upload route
    rejects colon-bearing ids to keep it that way. Twin of the frozen copy
    inside migration f7d2b9e4a1c6.
    """
    if not purpose.startswith("attachment:"):
        return None
    rest = purpose[len("attachment:"):]
    if ":" not in rest:
        return None  # already new-format
    return f"attachment:{rest.rsplit(':', 1)[1]}"


def _rekey_stray_legacy_attachment_rows(connection: sa.Connection) -> int:
    """Idempotent safety net behind migration f7d2b9e4a1c6.

    The alembic migration rewrites old-format rows exactly once — but a
    rolled-back build from the skip-on-unknown-revision era (pre ENG-324
    ahead-guard) can boot against an already-migrated DB and write NEW
    old-format rows; on re-upgrade ``command.upgrade`` is a no-op and those
    rows would be invisible forever. Running the same rewrite on every boot
    heals them. The range predicate walks ix_files_purpose (created by
    f7d2b9e4a1c6) — a prefix-wildcard LIKE alone would full-scan — so a clean
    boot costs one index seek over the attachment tags; normally it rewrites
    nothing. Only server-shaped tags can be multi-colon: the compat upload
    route rejects colon-bearing session ids and POST /v1/files rejects the
    "attachment:" namespace outright, so anything this matches is a legacy
    "attachment:{project}:{session}" row by construction.
    """
    rows = connection.execute(
        # ';' is ':' + 1 — the half-open range covers exactly the namespace.
        sa.text(
            "SELECT id, purpose FROM files "
            "WHERE purpose >= 'attachment:' AND purpose < 'attachment;' "
            "AND purpose LIKE 'attachment:%:%'"
        )
    ).fetchall()
    rekeyed = 0
    for row_id, purpose in rows:
        new = rekey_legacy_attachment_purpose(purpose)
        if new is not None:
            connection.execute(
                sa.text("UPDATE files SET purpose = :new WHERE id = :id"),
                {"new": new, "id": row_id},
            )
            rekeyed += 1
    if rekeyed:
        logger.warning(
            "Re-keyed %d stray legacy attachment purpose row(s) — likely "
            "written by an older build against this database (ENG-338).",
            rekeyed,
        )
    return rekeyed


class _SqliteFileState(NamedTuple):
    tables: frozenset[str]
    heads: frozenset[str]


def run_schema_migrations(
    engine: Engine,
    db_uri: str,
    *,
    before_commit: Callable[[sa.Connection], None] | None = None,
    upgrade_unstamped_store: bool = False,
) -> None:
    """Run schema migrations, baselining pre-Alembic local databases.

    *before_commit*, when given, runs on the migration's connection just
    before its transaction commits, also when nothing was applied. It raising
    rolls the whole migration back.

    A database this build can't open stops the run after its refusal line
    is printed on stderr (cowork.db.data_store_refusal.print_refusal). One
    stamped at a revision this build doesn't ship, and one with tables past
    the first schema and no stamp, unless *upgrade_unstamped_store* is set,
    raise a DataStoreRefusedError before anything is written. A SQLite file
    whose migration fails raises the migration's own error
    (_migrate_sqlite_file).

    A SQLite file migrates on a connection of its own, in one transaction,
    after a copy of the file is taken (_migrate_sqlite_file); *engine* is not
    used for it. Every other database migrates on *engine*. PostgreSQL holds
    the whole migration in one transaction there. In-memory SQLite and a
    SQLite URI with a query string run on the engine's legacy-mode driver,
    which opens no transaction before DDL, so each schema change there still
    commits on its own.

    On PostgreSQL the app's engine can carry statement and idle-in-transaction
    timeouts (cowork.db.session.postgres_session_options). The migration turns
    both off for its own transaction: it waits on the migration lock for as
    long as another process migrates, and runs as one long transaction.

    On SQLite the app's engine turns foreign keys on for each connection
    (cowork.db.connection_rules.APP_RULES). The migration turns them off on
    its connection before its transaction starts, as the file migration does,
    and sets them back once the transaction ends: an in-memory engine hands
    that same connection to the app afterwards.
    """
    try:
        _migrate(
            engine=engine, db_uri=db_uri, before_commit=before_commit, upgrade_unstamped_store=upgrade_unstamped_store,
        )
    except DataStoreRefusedError as refused:
        print_refusal(refusal=refused.refusal)
        raise


def _migrate(
    *,
    engine: Engine,
    db_uri: str,
    before_commit: Callable[[sa.Connection], None] | None,
    upgrade_unstamped_store: bool,
) -> None:
    config = _alembic_config(db_uri)
    database_file = _migrated_sqlite_file(db_uri=db_uri)
    if database_file is not None:
        _migrate_sqlite_file(
            config=config, database_file=database_file, before_commit=before_commit,
            upgrade_unstamped_store=upgrade_unstamped_store,
        )
        return
    if make_url(db_uri).get_backend_name() == "sqlite":
        with engine.connect() as connection:
            with foreign_keys_off(connection.connection.driver_connection), connection.begin():
                _upgrade_on(
                    config=config, connection=connection, before_commit=before_commit,
                    upgrade_unstamped_store=upgrade_unstamped_store,
                )
        return
    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            connection.exec_driver_sql("SET LOCAL statement_timeout = 0")
            connection.exec_driver_sql("SET LOCAL idle_in_transaction_session_timeout = 0")
        _upgrade_on(
            config=config, connection=connection, before_commit=before_commit,
            upgrade_unstamped_store=upgrade_unstamped_store,
        )


def _upgrade_on(
    *,
    config: Config,
    connection: sa.Connection,
    before_commit: Callable[[sa.Connection], None] | None,
    upgrade_unstamped_store: bool,
) -> None:
    """Refuse an unstamped store, then stamp, guard, upgrade and rekey on
    *connection*, in the transaction its caller holds, then run *before_commit* on it."""
    config.attributes["connection"] = connection
    config.attributes[MODEL_BUILT_STORE_ATTRIBUTE] = _refuse_unstamped_schema(
        connection, upgrade_unstamped_store=upgrade_unstamped_store
    )
    _stamp_existing_schema(config, connection)
    _assert_db_not_ahead(config, connection)
    command.upgrade(config, "head")
    _rekey_stray_legacy_attachment_rows(connection)
    if before_commit is not None:
        before_commit(connection)


def _migrated_sqlite_file(*, db_uri: str) -> Path | None:
    """The SQLite file *db_uri* names, or None for in-memory SQLite, for a URI
    with query parameters (a ``file:`` URI SQLite itself parses), and for
    every other database."""
    if make_url(db_uri).query:
        return None
    return sqlite_database_file(db_uri=db_uri)


def _migrate_sqlite_file(
    *,
    config: Config,
    database_file: Path,
    before_commit: Callable[[sa.Connection], None] | None,
    upgrade_unstamped_store: bool,
) -> None:
    """Migrate a SQLite file in one transaction, backing it up first when a
    migration is pending.

    The app's engine runs Python's sqlite3 in its legacy transaction mode,
    which opens no transaction before DDL, so each revision's schema changes
    would commit as they ran and a failure midway would leave a half-migrated
    file. This connection turns autocommit off instead, which opens a real
    transaction that holds the DDL too.

    In order, on that one connection: the ahead guard and the unstamped-store
    guard (_refuse_unstamped_store), before any write, so a database this
    build refuses never replaces a good backup; the backup, when
    the file has tables and a revision to apply; the migration's connection
    rules (MIGRATION_RULES), whose foreign keys are off, so a rebuilt parent
    table doesn't cascade-delete its children; then the stamp, the upgrade and
    the rekey in one transaction. A start with nothing to migrate removes a
    backup an earlier process left (remove_leftover_backup).

    A migration that raises has rolled back, so the file holds what it held
    and the backup stays beside it. Its error is logged by type and short
    reason, the failed-migration refusal line is printed, and the error is
    raised again as it was.
    """
    connection = sqlite3.connect(database_file, autocommit=True)
    try:
        state = _read_sqlite_file_state(connection=connection)
        script = migration_script(config)
        _refuse_unknown_heads(script=script, current_heads=state.heads)
        config.attributes[MODEL_BUILT_STORE_ATTRIBUTE] = _refuse_unstamped_store(
            tables=state.tables, upgrade_unstamped_store=upgrade_unstamped_store
        )
        target_heads = frozenset(script.get_heads())
        # An unstamped database has no heads, so a pre-Alembic one is pending too.
        pending = state.heads != target_heads
        if pending and state.tables:
            backup = back_up_before_migrating(database_file=database_file, connection=connection)
            logger.warning(
                "Backed up the database before migrating it",
                extra={
                    "event": "migration_backup_taken",
                    "from_revision": ", ".join(sorted(state.heads)) or "unstamped",
                    "to_revision": ", ".join(sorted(target_heads)),
                    "backup_bytes": backup.size_bytes,
                },
            )
        # Inside a transaction PRAGMA foreign_keys is a silent no-op, so the
        # rules go on while autocommit is still on.
        apply_connection_rules(connection, rules=MIGRATION_RULES)
        connection.autocommit = False
        try:
            _upgrade_in_one_transaction(config=config, connection=connection, before_commit=before_commit)
        except ForeignKeyCheckFailed:
            # The start's foreign key check names itself: it isn't a migration that failed, and the
            # person's fix is the row it names, not setting the store aside.
            raise
        except Exception as error:
            logger.error(
                "The database's migration failed and rolled back",
                extra={
                    "event": DataStoreRefusal.MIGRATION_FAILED.value,
                    "error_type": type(error).__name__,
                    "reason": failure_reason(error=_driver_error(error=error)),
                    "from_revision": ", ".join(sorted(state.heads)) or "unstamped",
                    "to_revision": ", ".join(sorted(target_heads)),
                },
            )
            print_refusal(refusal=DataStoreRefusal.MIGRATION_FAILED)
            raise
    finally:
        connection.close()
    if not pending:
        try:
            remove_leftover_backup(database_file=database_file)
        except (OSError, psutil.Error) as error:
            logger.warning(
                "Could not remove a leftover migration backup",
                extra={
                    "event": "migration_backup_not_removed",
                    "error_type": type(error).__name__,
                    "reason": failure_reason(error=error),
                },
            )


def _driver_error(*, error: BaseException) -> BaseException:
    """The SQLite error SQLAlchemy wrapped in *error*, or *error* itself."""
    original = getattr(error, "orig", None)
    return original if isinstance(original, sqlite3.Error) else error


def _read_sqlite_file_state(*, connection: sqlite3.Connection) -> _SqliteFileState:
    """The file's tables, without SQLite's own, as the inspector lists them,
    and the revisions its ``alembic_version`` table records."""
    tables = frozenset(
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite~_%' ESCAPE '~'"
        )
    )
    heads: frozenset[str] = frozenset()
    if "alembic_version" in tables:
        heads = frozenset(row[0] for row in connection.execute("SELECT version_num FROM alembic_version"))
    return _SqliteFileState(tables=tables, heads=heads)


def _upgrade_in_one_transaction(
    *,
    config: Config,
    connection: sqlite3.Connection,
    before_commit: Callable[[sa.Connection], None] | None,
) -> None:
    """Stamp, upgrade and rekey inside the transaction *connection* holds, then
    commit, or roll back and raise the first error.

    The engine wraps this one connection and nothing else: the app's pooled
    engine would hand a connection with autocommit off back to app sessions.
    Alembic sees the open transaction and adds none of its own. The pool
    doesn't roll back on checkin, since this function ends the transaction
    itself.
    """
    engine = sa.create_engine(
        "sqlite://",
        creator=lambda: connection,
        poolclass=StaticPool,
        pool_reset_on_return=None,
        hide_parameters=True,
    )
    try:
        with engine.connect() as migration:
            migration.begin()
            config.attributes["connection"] = migration
            try:
                _stamp_existing_schema(config, migration)
                command.upgrade(config, "head")
                _rekey_stray_legacy_attachment_rows(migration)
                if before_commit is not None:
                    before_commit(migration)
                migration.commit()
            except BaseException:
                # SQLite rolls back by itself after an I/O error, and a second
                # rollback then raises "no transaction is active"; the first
                # error is the one to raise.
                with contextlib.suppress(sa.exc.SQLAlchemyError, sqlite3.Error):
                    migration.rollback()
                raise
    finally:
        engine.dispose()
