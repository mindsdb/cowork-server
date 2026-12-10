"""The files a start's migrated copy of a database leaves beside it.

A start applies a quarantine bucket's records marker on a copy of the bucket's
database that it brings to this build's heads, sets SQLite's companions of the
database aside and renames the copy over the database
(``cowork.factory.records_delete._delete_on_a_migrated_copy``). A start cut
off on the way leaves the copy, the copy's companions or the set-aside
companions. Before anything opens a database, a start settles what was left
beside it (``remove_cut_off_copy``): the account step for each other store of
the account, and the start's first step for the store it serves
(``cowork.factory.start.refuse_newer_data_at_start``), since a start of
another build can have applied that store's marker while it wasn't served.
"""

from __future__ import annotations

import logging

from cowork.common.paths import PinnedDir, dir_exists, dir_fsync, dir_replace, dir_unlink
from cowork.factory.contract import SQLITE_COMPANION_SUFFIXES

logger = logging.getLogger(__name__)

#: The copy sits beside the database as the database's file name plus this
#: suffix, so ``cowork.db`` is copied to ``cowork.db.records-delete.tmp``.
MIGRATED_COPY_SUFFIX = ".records-delete.tmp"
#: Before the copy's rename, each of SQLite's companions of the database goes
#: aside to its own name plus this suffix, so ``cowork.db-wal`` goes to
#: ``cowork.db-wal.records-delete-old``.
MIGRATED_COPY_SET_ASIDE_SUFFIX = ".records-delete-old"


def remove_cut_off_copy(*, folder: PinnedDir, database_name: str) -> None:
    """Remove what a start that applied a marker on a migrated copy of ``database_name`` left in ``folder``.

    With the copy still there, the rename never happened, so each companion
    of the database that went aside goes back to its name, and the copy goes.
    With no copy, the rename happened, so the set-aside companions, which
    hold the old database's pages, go. A companion whose own name is taken
    again goes too, since something opened the database after it went aside.
    SQLite's companions of the copy go either way, and the copy goes last, so
    a removal that stops midway leaves the copy to decide the next one.
    """
    copy = database_name + MIGRATED_COPY_SUFFIX
    copy_left = dir_exists(folder, copy)
    for suffix in SQLITE_COMPANION_SUFFIXES:
        name = database_name + suffix
        aside = name + MIGRATED_COPY_SET_ASIDE_SUFFIX
        if not dir_exists(folder, aside):
            continue
        if copy_left and not dir_exists(folder, name):
            dir_replace(folder, aside, name)
        else:
            dir_unlink(folder, aside)
    for name in (*(copy + suffix for suffix in SQLITE_COMPANION_SUFFIXES), copy):
        if dir_exists(folder, name):
            dir_unlink(folder, name)
    flush_folder(folder=folder)


def flush_folder(*, folder: PinnedDir) -> None:
    """Make the renames in ``folder`` durable.

    A filesystem that can't flush a folder loses only their durability, so a
    failed flush logs its error's class and the caller goes on: the renames
    themselves are done, and a crash before the filesystem writes them leaves
    what ``remove_cut_off_copy`` settles at the next start.
    """
    try:
        dir_fsync(folder)
    except OSError as error:
        logger.warning(
            "A folder's renames could not be flushed to disk",
            extra={"event": "factory_records_folder_flush_failed", "error_class": type(error).__name__},
        )
