"""The copy of ``cowork.db`` a start takes before it migrates.

``VACUUM INTO`` writes one consistent snapshot of every committed row,
including rows still in ``cowork.db-wal``. A copy of the database file alone
would miss those. Desktop main restores this file when a new build's first
start fails (cowork's ``src/main/factory/restore-guard.ts``).
"""

import os
import shutil
import sqlite3
from contextlib import suppress
from pathlib import Path

from cowork.common.paths import O_NOFOLLOW, PinnedDir, dir_open, dir_replace, dir_unlink, pinned_dir
from cowork.factory.contract import FACTORY_BACKUP_SUFFIX, FACTORY_BACKUP_TEMP_SUFFIX

#: The backup is kept beside the database as its file name plus this suffix
#: when the one-time orphan repair changed a row. Desktop main deletes only
#: the ``FACTORY_BACKUP_SUFFIX`` file, so this copy stays.
PRE_ORPHAN_REPAIR_SUFFIX = ".pre-orphan-repair"


def backup_path(*, database: Path) -> Path:
    return database.with_name(database.name + FACTORY_BACKUP_SUFFIX)


def backup_temp_path(*, database: Path) -> Path:
    """The file ``take_backup`` writes the backup to before it renames it over ``backup_path``."""
    return database.with_name(database.name + FACTORY_BACKUP_TEMP_SUFFIX)


def pre_orphan_repair_path(*, database: Path) -> Path:
    return database.with_name(database.name + PRE_ORPHAN_REPAIR_SUFFIX)


def read_only_uri(*, database: Path) -> str:
    """A ``sqlite3`` URI that opens ``database`` read-only."""
    return f"{database.resolve().as_uri()}?mode=ro"


def write_snapshot(*, database: Path, folder: PinnedDir, name: str) -> None:
    """Write one consistent snapshot of ``database`` to ``name`` in ``folder``, flushed to disk.

    ``name`` is created owner-only first, and a file or a link already at it
    is refused (``O_EXCL | O_NOFOLLOW``), since ``VACUUM INTO`` keeps the mode
    of a file that exists. The read is on a read-only connection in
    autocommit, since ``VACUUM INTO`` can't run inside a transaction, and it
    reads the WAL's committed pages too. SQLite doesn't fsync the file
    ``VACUUM INTO`` writes, so this does. A step that fails raises and leaves
    whatever it wrote at ``name`` for the caller to remove.
    """
    os.close(dir_open(folder, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600))
    connection = sqlite3.connect(read_only_uri(database=database), uri=True, autocommit=True)
    try:
        connection.execute("VACUUM INTO ?", (str(folder.path / name),))
    finally:
        connection.close()
    flush_file(folder=folder, name=name)


def flush_file(*, folder: PinnedDir, name: str) -> None:
    """Flush ``name`` in ``folder`` to disk."""
    # Write access, since Windows flushes only a file opened for writing.
    descriptor = dir_open(folder, name, os.O_WRONLY | O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def take_backup(*, database: Path) -> Path:
    """Write the backup beside ``database`` and return its path.

    It writes a temporary file first (``write_snapshot``) and then moves it
    over the previous backup, so only the newest backup is kept, and a start
    that stops half-way leaves the previous one whole. A failed ``VACUUM
    INTO`` or fsync deletes the temporary file and raises.
    """
    target = backup_path(database=database)
    partial = backup_temp_path(database=database)
    partial.unlink(missing_ok=True)
    try:
        with pinned_dir(database.parent) as folder:
            write_snapshot(database=database, folder=folder, name=partial.name)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, target)
    return target


def keep_pre_orphan_repair_copy(*, database: Path) -> Path:
    """Copy this start's backup to the file desktop main never deletes, and
    return its path. A later copy replaces an earlier one.

    The copy holds every record, so it is owner-only, as the backup is. Its
    bytes go to a new file created owner-only (``O_EXCL | O_NOFOLLOW``),
    flushed to disk and renamed over the name, so an earlier copy with a
    wider mode, or a link at the name, is replaced and never written
    through, and a start cut off midway leaves the earlier copy whole.
    """
    target = pre_orphan_repair_path(database=database)
    partial = target.name + ".tmp"
    with pinned_dir(database.parent) as folder:
        with suppress(FileNotFoundError):
            dir_unlink(folder, partial)
        descriptor = dir_open(folder, partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as copy, backup_path(database=database).open("rb") as backup:
                shutil.copyfileobj(backup, copy)
                copy.flush()
                os.fsync(copy.fileno())
            dir_replace(folder, partial, target.name)
        except BaseException:
            with suppress(FileNotFoundError):
                dir_unlink(folder, partial)
            raise
    return target
