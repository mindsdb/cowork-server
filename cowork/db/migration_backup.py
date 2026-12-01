"""The copy of a SQLite database that a migration takes before it changes the file.

Every name here derives from the database file's path alone, so a process that
knows only that path finds the copy. The Cowork desktop app's
src/main/migration-backup.ts mirrors these names: it restores the copy over the
database after a start that took the copy fails, and it creates the restore
intent file while it does so. Old desktop builds keep running new server
releases, so a name here never changes.
"""

import contextlib
import os
import sqlite3
from pathlib import Path
from typing import NamedTuple

import psutil

from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_fsync,
    dir_lstat,
    dir_open,
    dir_replace,
    dir_unlink,
    pinned_dir,
)

# Mirrored by the Cowork desktop app's src/main/migration-backup.ts.
BACKUP_SUFFIX = ".pre-migration"
TEMP_SUFFIX = ".pre-migration.tmp"
RESTORING_SUFFIX = ".pre-migration.restoring"


class MigrationBackupFailed(RuntimeError):
    """The copy a migration takes first could not be written, so nothing migrated."""


class MigrationBackupNames(NamedTuple):
    """The files beside a database, each a direct child of the database's folder."""

    backup: str
    temp: str
    # Created by the desktop app while it restores; the server only reads
    # whether it exists.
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


def back_up_before_migrating(
    *, database_file: Path, connection: sqlite3.Connection | None = None
) -> MigrationBackup:
    """Copy *database_file* to its backup name, replacing any earlier backup.

    The copy is a ``VACUUM INTO`` a temp file this call first creates with
    ``O_CREAT | O_EXCL | O_NOFOLLOW`` and mode 0600: a planted link or file at
    the temp name is removed, never written through, and ``VACUUM INTO`` keeps
    the mode of a file that already exists, so the copy is private like the
    database. The temp is flushed to disk and renamed over the backup name, so
    the backup name always holds a whole copy.

    *connection* is an autocommit connection to *database_file*. A migration
    passes its own, so the copy holds exactly what it then migrates. Without
    one, this call opens the file read-only, which never creates it, and closes
    it again.

    Raises MigrationBackupFailed, with the temp removed, when a step fails: a
    full disk, a read-only folder or a locked database.
    """
    names = migration_backup_names(database_file=database_file)
    try:
        with contextlib.ExitStack() as stack:
            if connection is None:
                read_only = database_file.resolve().as_uri() + "?mode=ro"
                connection = stack.enter_context(
                    contextlib.closing(sqlite3.connect(read_only, uri=True, autocommit=True))
                )
            folder = stack.enter_context(pinned_dir(database_file.parent))
            try:
                return _write_backup(folder=folder, names=names, connection=connection)
            except BaseException:
                with contextlib.suppress(OSError):
                    _unlink_if_present(folder=folder, name=names.temp)
                raise
    except (OSError, sqlite3.Error) as error:
        raise MigrationBackupFailed(
            "Could not back up the database before migrating it, so nothing was migrated. "
            "Free some disk space or check that the database's folder is writable, then start again."
        ) from error


def remove_leftover_backup(*, database_file: Path) -> None:
    """Remove the backup and temp an earlier process left beside *database_file*.

    Runs at a start that has nothing to migrate. A file whose mtime is at or
    after this process's start is this process's own and stays. Nothing is
    removed while the desktop app's restore intent file exists, since that
    restore copies from the backup. Raises OSError when a file can't be
    checked or removed.
    """
    names = migration_backup_names(database_file=database_file)
    started_at = psutil.Process().create_time()
    with pinned_dir(database_file.parent) as folder:
        if _exists(folder=folder, name=names.restoring):
            return
        for name in (names.temp, names.backup):
            try:
                if dir_lstat(folder, name).st_mtime < started_at:
                    dir_unlink(folder, name)
            except FileNotFoundError:
                continue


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
    dir_replace(folder, names.temp, names.backup)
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
