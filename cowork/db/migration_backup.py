"""The copy of a SQLite database that a migration takes before it changes the file.

Every name here derives from the database file's path alone, so a process that
knows only that path finds the copy. The Cowork desktop app's
src/main/migration-backup.ts mirrors these names. After a start that took the
copy fails, the desktop app puts the copy back by a rename: it writes the
restore intent file, which records the copy's identity, deletes SQLite's
``-journal``, ``-wal`` and ``-shm`` files, renames the copy over the database,
and then deletes the intent file. A restore it can't finish leaves the intent
file, and the next spawn finishes the restore. Old desktop builds keep running
new server releases, so a name here never changes.
"""

import contextlib
import errno
import logging
import os
import sqlite3
import sys
from pathlib import Path
from typing import NamedTuple

import psutil

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_fsync,
    dir_lstat,
    dir_open,
    dir_replace,
    dir_unlink,
    pinned_dir,
    retry_while_file_is_held,
)

logger = logging.getLogger(__name__)

# Mirrored by the Cowork desktop app's src/main/migration-backup.ts.
BACKUP_SUFFIX = ".pre-migration"
TEMP_SUFFIX = ".pre-migration.tmp"
RESTORING_SUFFIX = ".pre-migration.restoring"

_BACKUP_FAILED_MESSAGE = (
    "Could not back up the database before migrating it, so nothing was migrated. "
    "Free some disk space or check that the database's folder is writable, then start again."
)


class MigrationBackupError(RuntimeError):
    """The copy a migration takes first could not be written, so nothing migrated."""


class MigrationBackupNames(NamedTuple):
    """The files beside a database, each a direct child of the database's folder."""

    backup: str
    temp: str
    # Written by the desktop app before it renames the backup over the
    # database, and deleted once the rename is done. A restore the desktop app
    # can't finish leaves it for the next spawn. The server only reads whether
    # it exists.
    restoring: str


class MigrationBackup(NamedTuple):
    path: Path
    size_bytes: int


def migration_backup_names(*, database_file: Path) -> MigrationBackupNames:
    name = database_file.name
    return MigrationBackupNames(
        backup=name + BACKUP_SUFFIX,
        temp=name + TEMP_SUFFIX,
        restoring=name + RESTORING_SUFFIX,
    )


def migration_backup_path(*, database_file: Path) -> Path:
    """Where the copy of *database_file* taken before a migration lives."""
    return database_file.with_name(migration_backup_names(database_file=database_file).backup)


def back_up_before_migrating(*, database_file: Path, connection: sqlite3.Connection) -> MigrationBackup:
    """Copy *database_file* to its backup name, replacing any earlier backup.

    *connection* is the migration's own autocommit connection to
    *database_file*, so the copy holds exactly what the migration then
    changes.

    The copy is a ``VACUUM INTO`` a temp file this call first creates with
    ``O_CREAT | O_EXCL | O_NOFOLLOW`` and mode 0600: a planted link or file at
    the temp name is removed, never written through, and ``VACUUM INTO`` keeps
    the mode of a file that already exists, so the copy is owner-only on
    POSIX. The temp is flushed to disk and renamed over the backup name, so the
    backup name always holds a whole copy. The rename is retried while a
    scanner holds the just-written temp (retry_while_file_is_held).

    Raises MigrationBackupError, with the temp removed, when a step fails: a
    full disk, a read-only folder or a locked database. Before it raises, it
    logs ``migration_backup_failed`` with the error's type and reason, and
    prints the server's refusal line on stderr, which the desktop app shows as
    the start error.
    """
    names = migration_backup_names(database_file=database_file)
    try:
        with pinned_dir(database_file.parent) as folder:
            try:
                return _write_backup(folder=folder, names=names, connection=connection)
            except BaseException:
                with contextlib.suppress(OSError):
                    _unlink_if_present(folder=folder, name=names.temp)
                raise
    except (OSError, sqlite3.Error) as error:
        logger.error(
            "Could not back up the database before migrating it",
            extra={
                "event": "migration_backup_failed",
                "error_type": type(error).__name__,
                "reason": failure_reason(error=error),
            },
        )
        print(f"{SERVER_REFUSAL_PREFIX}{_BACKUP_FAILED_MESSAGE}", file=sys.stderr, flush=True)
        raise MigrationBackupError(_BACKUP_FAILED_MESSAGE) from error


def remove_leftover_backup(*, database_file: Path) -> None:
    """Remove the backup and temp an earlier process left beside *database_file*.

    Runs at a start that has nothing to migrate. A file whose mtime is at or
    after this process's start is this process's own and stays. Nothing is
    removed while the desktop app's restore intent file exists: that restore
    renames the backup over the database, and a restore the desktop app could
    not finish runs again at its next spawn. Raises OSError when a file can't
    be checked or removed, and psutil.Error when this process's start time
    can't be read.
    """
    _remove_backup(database_file=database_file, made_before=psutil.Process().create_time())


def remove_backup_after_delete(*, database_file: Path) -> None:
    """Remove the backup and temp beside *database_file*, whenever they were made.

    Runs after a records delete this process served, so no copy of the
    deleted rows outlives the delete. This process's start already
    succeeded, so its own backup is no longer needed for a restore. Like
    remove_leftover_backup, it removes nothing while the desktop app's
    restore intent file exists. Raises OSError when a file can't be checked
    or removed.
    """
    _remove_backup(database_file=database_file, made_before=None)


def _remove_backup(*, database_file: Path, made_before: float | None) -> None:
    """Remove the temp and the backup, only those older than *made_before*
    when it is given, and none while the restore intent exists. Each removal
    runs whatever the other does, and the first failure raises once both ran."""
    names = migration_backup_names(database_file=database_file)
    failure: OSError | None = None
    with pinned_dir(database_file.parent) as folder:
        if _exists(folder=folder, name=names.restoring):
            return
        for name in (names.temp, names.backup):
            try:
                if made_before is None or dir_lstat(folder, name).st_mtime < made_before:
                    dir_unlink(folder, name)
            except FileNotFoundError:
                continue
            except OSError as error:
                failure = failure or error
    if failure is not None:
        raise failure


def failure_reason(*, error: BaseException) -> str:
    """A short name for what failed, which a log keeps where it drops the
    error's text: the errno name of an OSError (ENOSPC, EACCES), or SQLite's
    name for its error code (SQLITE_FULL, SQLITE_BUSY). "unknown" when the
    error carries neither."""
    if isinstance(error, OSError) and error.errno is not None:
        return errno.errorcode.get(error.errno, str(error.errno))
    if isinstance(error, sqlite3.Error):
        return getattr(error, "sqlite_errorname", None) or "unknown"
    return "unknown"


def _write_backup(
    *, folder: PinnedDir, names: MigrationBackupNames, connection: sqlite3.Connection
) -> MigrationBackup:
    _unlink_if_present(folder=folder, name=names.temp)
    os.close(dir_open(folder, names.temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600))
    _vacuum_into(connection=connection, destination=folder.path / names.temp)
    # Write access, since Windows flushes only a file opened for writing.
    fd = dir_open(folder, names.temp, os.O_WRONLY | O_NOFOLLOW)
    try:
        os.fsync(fd)
        size_bytes = os.fstat(fd).st_size
    finally:
        os.close(fd)
    retry_while_file_is_held(operation=lambda: dir_replace(folder, names.temp, names.backup))
    try:
        dir_fsync(folder)
    except OSError:
        # The copy is durable and the rename atomic; a filesystem that can't
        # flush a folder to disk only loses the rename's durability.
        pass
    return MigrationBackup(path=folder.path / names.backup, size_bytes=size_bytes)


def _vacuum_into(*, connection: sqlite3.Connection, destination: Path) -> None:
    """Write one consistent snapshot of *connection*'s database to *destination*.

    The path is a bound parameter: a home folder can hold an apostrophe."""
    connection.execute("VACUUM INTO ?", (str(destination),))


def _unlink_if_present(*, folder: PinnedDir, name: str) -> None:
    try:
        dir_unlink(folder, name)
    except FileNotFoundError:
        pass


def _exists(*, folder: PinnedDir, name: str) -> bool:
    try:
        dir_lstat(folder, name)
    except FileNotFoundError:
        return False
    return True
