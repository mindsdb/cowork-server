"""The factory's steps around the app's migrations at every start.

``cowork.server.lifespan`` runs ``refuse_newer_data_at_start`` as its first
step, before anything opens the database read-write. ``cowork.dev_setup.run_dev_setup``
then calls the other steps on three lines::

    before_public_migrations(db_uri=db_uri)
    run_schema_migrations(engine, db_uri, before_commit=public_foreign_key_check(db_uri=db_uri))
    after_public_migrations(db_uri=db_uri)

Each step acts only on a SQLite database file. On any other database each one
does nothing, and the app's chain runs on the app's engine as before.
"""

import logging
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, NamedTuple

import sqlalchemy as sa
from alembic.script import ScriptDirectory
from pydantic import BaseModel, ConfigDict
from sqlalchemy.pool import NullPool

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.common.paths import desktop_coding_root, pinned_dir
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.migration_scripts import migration_script
from cowork.db.migrations import _alembic_config, _upgrade_on
from cowork.db.session import sqlite_database_file
from cowork.factory.backup import keep_pre_orphan_repair_copy, read_only_uri, take_backup
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import (
    factory_backup_failed_line,
    factory_migration_failed_line,
    factory_newer_refusal_line,
    foreign_key_check_failed_line,
)
from cowork.factory.epoch import settle_stream_epoch
from cowork.factory.foreign_keys import ForeignKeyCheckFailed, RepairAction, check_foreign_keys, repair_orphans
from cowork.factory.handoffs import close_waiting_final_handoffs_at_start
from cowork.factory.library import capture_outside_edits, recover_pending_pages
from cowork.factory.library_folder import remove_leftover_files_at_start
from cowork.factory.library_intake import recover_source_attachments
from cowork.factory.library_purge import return_set_aside_files_at_start
from cowork.factory.library_reminders import expire_reminders_at_start
from cowork.factory.lineage import (
    UNKNOWN_COMMIT,
    FactoryMigrationFailed,
    factory_heads,
    factory_script,
    newest_lineage_commit,
    public_heads,
    record_lineage_commit,
    run_factory_migrations,
)
from cowork.factory.memory_versions import recover_pending_rule_slots
from cowork.factory.measurement_rollups import recover_unassigned_runs
from cowork.factory.migrated_copy import remove_cut_off_copy
from cowork.factory.memory_watch import capture_outside_slots
from cowork.factory.user_story_conversion import convert_work_items_at_start
from cowork.factory.worktree_ports import recover_code_ports

logger = logging.getLogger(__name__)

#: How the refusal names the commit when no row names one: the table is
#: missing or empty, or the newest row recorded ``UNKNOWN_COMMIT``.
UNKNOWN_REFUSAL_COMMIT = "an unknown commit"
#: What a failed foreign key check names as the app's chain commits: the app's
#: migrations when the chain had a revision to apply, and the check alone
#: otherwise.
PUBLIC_MIGRATIONS_STEP = "the app's migrations"
START_CHECK_STEP = "the start's foreign key check"


class FactoryDataIsNewer(RuntimeError):
    """The database holds a revision, of either lineage, that this build
    doesn't ship: a newer ``factory-m0`` commit migrated it."""


class DatabaseLook(BaseModel):
    """What the read-only look before the app's migrations found."""

    model_config = ConfigDict(frozen=True)

    has_tables: bool
    public_pending: bool
    factory_current: tuple[str, ...]
    factory_pending: bool


def _tell_desktop(*, line: str) -> None:
    """Write the one line desktop main reads from the sidecar's stderr."""
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


@contextmanager
def read_only_connection(*, database: Path) -> Iterator[sa.Connection]:
    engine = sa.create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(read_only_uri(database=database), uri=True, check_same_thread=False),
        poolclass=NullPool,
    )
    try:
        with engine.connect() as connection:
            yield connection
    finally:
        engine.dispose()


@contextmanager
def _migration_transaction(*, db_uri: str) -> Iterator[sa.Connection]:
    """One transaction on an unpooled migration engine, disposed afterwards."""
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            yield connection
    finally:
        engine.dispose()


def _public_script(*, db_uri: str) -> ScriptDirectory:
    return migration_script(_alembic_config(db_uri))


def _public_pending(*, connection: sa.Connection, public: ScriptDirectory) -> bool:
    return set(public_heads(connection=connection)) != set(public.get_heads())


def _unknown_revisions(*, current: tuple[str, ...], script: ScriptDirectory) -> set[str]:
    return set(current) - {revision.revision for revision in script.walk_revisions()}


def _refuse_newer_data(*, connection: sa.Connection, factory: ScriptDirectory, public: ScriptDirectory) -> None:
    """Refuse a database that either lineage holds a revision of that this
    build doesn't ship. A newer ``factory-m0`` commit moves either one: the
    factory lineage through its own revisions, and the app's chain through the
    app revisions that commit carries. Both mean the same thing to the dev, so
    both get the one refusal line, naming the newest recorded commit."""
    unknown = sorted(
        _unknown_revisions(current=factory_heads(connection=connection), script=factory)
        | _unknown_revisions(current=public_heads(connection=connection), script=public)
    )
    if not unknown:
        return
    commit = newest_lineage_commit(connection=connection)
    if commit is None or commit == UNKNOWN_COMMIT:
        commit = UNKNOWN_REFUSAL_COMMIT
    line = factory_newer_refusal_line(commit=commit, revision=", ".join(unknown))
    logger.error(
        "The database holds a revision this build doesn't ship",
        extra={"event": "factory_data_is_newer", "outcome": ", ".join(unknown)},
    )
    _tell_desktop(line=line)
    raise FactoryDataIsNewer(line.removeprefix(SERVER_REFUSAL_PREFIX))


def look_at_database(*, database: Path, db_uri: str) -> DatabaseLook:
    """Read both lineages' revisions on a read-only connection, and refuse a
    database either lineage can't migrate.

    A revision of either lineage that this build doesn't ship writes the
    refusal line and raises ``FactoryDataIsNewer``, before the app's own
    ``DatabaseSchemaAheadError`` check could advise resetting the database.
    Neither writes to the database.
    """
    script = factory_script()
    public = _public_script(db_uri=db_uri)
    with read_only_connection(database=database) as connection:
        _refuse_newer_data(connection=connection, factory=script, public=public)
        current_factory = factory_heads(connection=connection)
        return DatabaseLook(
            has_tables=bool(sa.inspect(connection).get_table_names()),
            public_pending=_public_pending(connection=connection, public=public),
            factory_current=current_factory,
            factory_pending=set(current_factory) != set(script.get_heads()),
        )


#: Where both lineages of another store's database stand against this
#: build's heads (``store_schema``).
StoreSchema = Literal["at_heads", "behind", "unmigrated", "no_factory_lineage", "newer"]


class LineageScripts(NamedTuple):
    """Both lineages' revision scripts, read once for every store a start looks at (``store_schema``).

    Reading them runs each revision file, and the files are the same for every store of this build.
    """

    factory: ScriptDirectory
    public: ScriptDirectory


def lineage_scripts(*, db_uri: str) -> LineageScripts:
    return LineageScripts(factory=factory_script(), public=_public_script(db_uri=db_uri))


def store_schema(*, database: Path, db_uri: str, scripts: LineageScripts | None = None) -> StoreSchema:
    """Where both lineages of another store's ``database`` stand, read on a read-only connection.

    ``newer`` when either lineage holds a revision this build doesn't ship,
    ``no_factory_lineage`` when the factory lineage has never run on it, so it
    holds no factory table and no factory record, ``unmigrated`` when only
    the app's has never run, ``behind`` when both have run and one has a
    revision to apply, and ``at_heads`` otherwise. Unlike
    ``look_at_database``, it writes no refusal line, since desktop main reads
    that line as the refusal of the store the sidecar serves, and this asks
    about another store of the account. ``scripts`` are read here when the
    caller has none.
    """
    factory, public = scripts or lineage_scripts(db_uri=db_uri)
    with read_only_connection(database=database) as connection:
        current_factory, current_public = factory_heads(connection=connection), public_heads(connection=connection)
    if _unknown_revisions(current=current_factory, script=factory) | _unknown_revisions(
        current=current_public, script=public,
    ):
        return "newer"
    if not current_factory:
        return "no_factory_lineage"
    if not current_public:
        return "unmigrated"
    if set(current_factory) == set(factory.get_heads()) and set(current_public) == set(public.get_heads()):
        return "at_heads"
    return "behind"


def migrate_unserved_store(*, db_uri: str) -> None:
    """Bring a copy of a database that no process serves, whose lineages
    have both run on it before, to this build's heads with the start's own
    migration steps: the app's chain, whose foreign key check runs before it
    commits, then the checkout's commit and the factory lineage
    (``record_lineage_commit`` and ``run_factory_migrations``, as
    ``after_public_migrations`` runs them).

    The app's chain runs its stamp, guard, upgrade and rekey (``_upgrade_on``)
    in one transaction on the factory's migration engine, whose connections
    run the factory's ``MIGRATION_RULES`` (``cowork.factory.connection_rules``),
    the app's pragmas with foreign keys off, as
    ``run_schema_migrations`` runs them on a SQLite file. It takes no copy of
    the database first (``back_up_before_migrating``): the database is itself
    a copy, which the caller removes when a step fails, and that backup's
    failure would print a line that desktop main reads as the served store's
    refusal. Desktop main reads every line with ``SERVER_REFUSAL_PREFIX``
    that way, so the foreign key check here raises without one too. It leaves
    out ``before_public_migrations``, whose backup the copy stands in for and
    whose orphan repair runs only where the factory lineage has never run,
    and the steps after the factory lineage, which recover the served store's
    own files.
    """
    with _migration_transaction(db_uri=db_uri) as connection:
        # A migrated copy of another store never upgrades an unstamped store in place: it refuses, and the
        # store's records delete waits for that store's own start.
        _upgrade_on(
            config=_alembic_config(db_uri), connection=connection, before_commit=_check_unserved_foreign_keys,
            upgrade_unstamped_store=False,
        )
    with _migration_transaction(db_uri=db_uri) as connection:
        record_lineage_commit(connection=connection)
    run_factory_migrations(db_uri=db_uri)


def _check_unserved_foreign_keys(connection: sa.Connection) -> None:
    check_foreign_keys(dbapi_connection=connection.connection.driver_connection, step=PUBLIC_MIGRATIONS_STEP)


def refuse_newer_data_at_start() -> None:
    """Refuse data a newer ``factory-m0`` commit migrated, before anything
    opens the database read-write.

    The lifespan runs this before its sealing check, whose connection to the
    app's engine is read-write. That connection, or its close at exit, would
    fold the pages a newer build left in ``cowork.db-wal`` into ``cowork.db``,
    so a refusing build would rewrite the file it refuses. ``run_dev_setup``
    also runs without the server, so ``before_public_migrations`` looks again.

    What a start of another build left beside the database when it was cut
    off while it applied this store's records marker on a migrated copy is
    settled first (``_settle_cut_off_copy``), since the look's read-only
    connection would read the database without a WAL that went aside.

    A hot rollback journal beside the database stops a read-only connection
    from opening it at all, and only a build without the connection rules,
    which turn WAL on for good, leaves one. Such a database is never newer
    than this build, so the look then waits for ``before_public_migrations``,
    which rolls the journal back first.
    """
    db_uri = get_app_settings().database.uri
    database = sqlite_database_file(db_uri=db_uri)
    if database is None or not database.exists():
        return
    _settle_cut_off_copy(database=database)
    if database.with_name(database.name + "-journal").exists():
        return
    look_at_database(database=database, db_uri=db_uri)


def _settle_cut_off_copy(*, database: Path) -> None:
    """Settle what a start of another build left beside the served ``database``
    when it was cut off while it applied this store's records marker on a
    migrated copy (``remove_cut_off_copy``).

    Desktop main can serve again the quarantine bucket its own process
    makes. A start spawned without ``PROCESS_QUARANTINE_BUCKET_ENV`` treats
    no bucket as its process's own, so it can apply that bucket's marker on
    a copy and be cut off mid-swap, as when the updater stops a trial start.
    Before the copy's rename, the WAL that went aside goes back, so the store
    serves every row it held. After the rename, the set-aside WAL holds only
    the old database's pages, and it goes. This runs before anything opens
    the database.
    """
    with pinned_dir(database.parent) as folder:
        remove_cut_off_copy(folder=folder, database_name=database.name)


def roll_back_hot_journal(*, database: Path) -> None:
    """Let SQLite roll back a hot rollback journal that a build without the
    connection rules left when it died mid-write, so the read-only look can
    open the database. The first read on a read-write connection does it, and
    this connection runs no pragma, so it changes nothing else."""
    if not database.with_name(database.name + "-journal").exists():
        return
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA schema_version").fetchone()
    finally:
        connection.close()


def _repair_orphans_once(*, db_uri: str) -> Counter[tuple[str, RepairAction]]:
    with _migration_transaction(db_uri=db_uri) as connection:
        return repair_orphans(dbapi_connection=connection.connection.driver_connection)


def before_public_migrations(*, db_uri: str) -> None:
    """The refusal check, the backup, and the one-time orphan repair.

    What a cut-off migrated copy left beside the database is settled first,
    as ``refuse_newer_data_at_start`` does, since ``run_dev_setup`` also runs
    without the server.

    The backup is taken only when the database already has tables and either
    lineage has a revision to apply, so a restart with nothing to migrate
    takes none. A backup that fails writes the failed-backup line and raises.
    The orphan repair runs only on a database where the factory lineage has
    never run, which always has a factory revision to apply, so it runs
    behind this start's backup. When the repair changed any row, that backup
    is also kept as ``cowork.db.pre-orphan-repair``, which desktop main never
    deletes, so the rows as they stood before the repair stay on disk.
    """
    database = sqlite_database_file(db_uri=db_uri)
    if database is None or not database.exists():
        return
    _settle_cut_off_copy(database=database)
    roll_back_hot_journal(database=database)
    look = look_at_database(database=database, db_uri=db_uri)
    if not look.has_tables or not (look.public_pending or look.factory_pending):
        return
    try:
        take_backup(database=database)
    except Exception as error:
        _tell_desktop(line=factory_backup_failed_line(error_class=type(error).__name__))
        raise
    if look.factory_current:
        return
    repairs = _repair_orphans_once(db_uri=db_uri)
    if repairs:
        kept = keep_pre_orphan_repair_copy(database=database)
        logger.warning(
            "Kept the database as it stood before the orphan repair",
            extra={"event": "factory_orphan_repair_copy", "outcome": kept.name, "count": sum(repairs.values())},
        )


def _check_public_foreign_keys(*, connection: sa.Connection, step: str) -> None:
    """Raise ``ForeignKeyCheckFailed`` naming ``step``, after writing its line
    for desktop main, when ``PRAGMA foreign_key_check`` returns any row."""
    try:
        check_foreign_keys(dbapi_connection=connection.connection.driver_connection, step=step)
    except ForeignKeyCheckFailed as failure:
        _tell_desktop(line=foreign_key_check_failed_line(step=failure.step, tables=failure.tables))
        raise


def _public_step(*, database: Path, db_uri: str) -> str:
    """The step a failed check as the app's chain commits names, read before
    the chain runs: the app's migrations when the chain has a revision to
    apply, and the check alone otherwise."""
    if not database.exists():
        return PUBLIC_MIGRATIONS_STEP
    with read_only_connection(database=database) as connection:
        pending = _public_pending(connection=connection, public=_public_script(db_uri=db_uri))
    return PUBLIC_MIGRATIONS_STEP if pending else START_CHECK_STEP


def public_foreign_key_check(*, db_uri: str) -> Callable[[sa.Connection], None] | None:
    """The check the app's chain runs just before it commits
    (``run_schema_migrations``' ``before_commit``), or None off a SQLite file.

    The app's chain migrates a SQLite file on a connection of its own with
    foreign keys off, in one transaction, so a batch rebuild's drop of a
    parent table fires no ``ON DELETE`` action. ``PRAGMA foreign_key_check``
    runs as that transaction commits, also when the chain has nothing to
    apply. A row it returns writes one line that names the step and the
    tables, and raises there, which rolls the whole chain back.
    """
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        return None
    step = _public_step(database=database, db_uri=db_uri)

    def check_before_commit(connection: sa.Connection) -> None:
        _check_public_foreign_keys(connection=connection, step=step)

    return check_before_commit


def after_public_migrations(*, db_uri: str) -> None:
    """Record the checkout's commit, run the factory lineage, then move the
    event stream's epoch if a restore left its marker.

    The commit is recorded in a transaction of its own right after the app's
    chain commits, so a move of the app's chain keeps its row even when the factory step
    then fails, and an older build's refusal names this checkout. A failed
    factory step writes the failed-migration line and raises
    ``FactoryMigrationFailed``.
    """
    if sqlite_database_file(db_uri=db_uri) is None:
        return
    with _migration_transaction(db_uri=db_uri) as connection:
        record_lineage_commit(connection=connection)
    try:
        run_factory_migrations(db_uri=db_uri)
    except FactoryMigrationFailed as failure:
        _tell_desktop(line=factory_migration_failed_line(revision=failure.revision, error_class=failure.error_class))
        raise
    settle_stream_epoch(db_uri=db_uri)
    recover_unassigned_runs(db_uri=db_uri)
    recover_source_attachments(db_uri=db_uri)
    from cowork.factory.work_items import adopt_existing_findings

    adopt_existing_findings(db_uri=db_uri)
    # A file that a delete left under its hidden name goes back first, so the conversion doesn't take it for a file the
    # user deleted.
    return_set_aside_files_at_start(db_uri=db_uri)
    # Before the pages' pending writes are published, so each converted page's file gets its new text at this start,
    # unless the user deleted or moved the file.
    convert_work_items_at_start(db_uri=db_uri)
    recover_pending_pages(db_uri=db_uri)
    remove_leftover_files_at_start(db_uri=db_uri)
    recover_pending_rule_slots(db_uri=db_uri)
    if get_app_settings().tenancy_mode == "local":
        recover_code_ports(db_uri=db_uri, root=desktop_coding_root())
        capture_outside_slots(db_uri=db_uri)
    capture_outside_edits(db_uri=db_uri)
    expire_reminders_at_start(db_uri=db_uri)
    close_waiting_final_handoffs_at_start(db_uri=db_uri)
