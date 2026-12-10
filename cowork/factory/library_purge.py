"""Remove the Library pages that have spent longer than ``TRASH_RETENTION`` in the Trash."""

import asyncio
import logging
import re
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, delete, select

from cowork.common.paths import PinnedDir, dir_fsync, dir_scandir, dir_unlink
from cowork.factory.library import (
    PageLocation,
    PageLocationError,
    _location,
    _page_folder,
    _sqlite_busy,
    _warn_and_go_on,
    record_unlisted_file_in_transaction,
)
from cowork.factory.library_contracts import TRASH_RETENTION
from cowork.factory.models import LibraryPageRow, MemorySlotVersion, PageBlobRow, PageVersionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction

logger = logging.getLogger(__name__)

#: How often the sidecar looks for pages due while it runs, after the purge at
#: its start. asyncio's clock stops while a Mac sleeps, so the wait is short,
#: and the wall-clock cutoff in ``_due_page_ids`` decides which pages go.
PURGE_CHECK_INTERVAL = timedelta(hours=1)


def _due_page_ids(*, session: Session, now: datetime) -> list[str]:
    return list(session.exec(
        select(LibraryPageRow.page_id).where(col(LibraryPageRow.trashed_at) < now - TRASH_RETENTION)
    ).all())


def _leftover_copy(*, name: str) -> re.Pattern[str]:
    """The name ``dir_atomic_write`` gives its temporary copy of ``name``:
    ``.<name>.<32 hex digits>.tmp``. A crash inside a publish can leave one
    beside the page's file, holding the page's body."""
    return re.compile(rf"\.{re.escape(name)}\.[0-9a-f]{{32}}\.tmp")


def _unlink_unless_gone(*, folder: PinnedDir, name: str) -> None:
    try:
        dir_unlink(folder, name)
    except FileNotFoundError:
        pass


def _sync_folder(*, folder: PinnedDir, page_id: str) -> None:
    """Make the unlinks durable before the purge commits, so a host crash
    can't bring the file back once its page is gone."""
    try:
        dir_fsync(folder)
    except OSError as error:
        # A volume that can't sync a folder only loses the unlinks' durability.
        # Raising here would keep the page in the Trash for good.
        logger.warning(
            "Could not sync a Library folder after a purge",
            extra={"event": "factory_library_purge_sync", "page_id": page_id, "error_class": type(error).__name__},
        )


def _remove_page_file(*, location: PageLocation, page_id: str, keep_file: bool) -> None:
    """Unlink the page's file, unless ``keep_file``, and any temporary copy a
    crashed publish left beside it, through the pinned folder and following
    no link. Then sync the folder, so the unlinks are durable before the rows
    go.

    Only ENOENT reads as already gone, for a name or for a folder on the way.
    Any other error raises, so the page stays in the Trash for the next
    purge: a link on the way to the file is refused, not read as gone. With
    ``keep_file``, nothing of the user's is removed, so a folder the purge
    can't open or read, such as one now behind a link or one it may not
    read, holds no temporary copy it can reach: it is logged, and the purge
    goes on.
    """
    copy = _leftover_copy(name=location.name)
    try:
        with _page_folder(folder=location.folder, create=False) as folder:
            with dir_scandir(folder) as entries:
                copies = [entry.name for entry in entries if copy.fullmatch(entry.name)]
            for name in copies if keep_file else [location.name, *copies]:
                _unlink_unless_gone(folder=folder, name=name)
            # A file already gone may be an earlier purge's unlink that wasn't durable yet.
            _sync_folder(folder=folder, page_id=page_id)
    except FileNotFoundError:
        # A folder on the way isn't there, so nothing of the page is left in it.
        pass
    except OSError as error:
        if not keep_file:
            raise
        logger.warning(
            "Purging a listed Library page whose folder can't be read, so a temporary copy beside its file may stay",
            extra={"event": "factory_library_purge_copies_unreachable", "page_id": page_id, "error_class": type(error).__name__},
        )


def _purge_page(*, session: Session, db_uri: str, page_id: str, now: datetime) -> bool:
    """Purge one page under the writer lock: its file first, then its versions,
    its row and each of its blobs that no other version names. A crash before
    the commit leaves the page in the Trash with its file gone, and the next
    purge finishes it. Returns whether the page was purged.

    The page's file is placed by the Library folders read under the same lock,
    so a project's own folder saved since the purge listed its pages counts.
    A page listed from a project's own Library folder (``file_origin``
    ``folder``) keeps its file byte for byte: only the temporary copies a
    crashed publish left beside it go, when the purge can reach its folder
    (``_remove_page_file``), and the same write records its path
    (``record_unlisted_file_in_transaction``), so no listing lists the file
    again. A page whose stored path no Library folder holds, such as a page
    listed from the own folder of a project since deleted, goes with its file
    left where it is: Cowork can't reach that file, and it never deletes a
    file it can't place."""
    page = session.get(LibraryPageRow, page_id)
    if page is None or page.trashed_at is None or page.trashed_at >= now - TRASH_RETENTION:
        return False
    digests = set(session.exec(select(PageVersionRow.sha256).where(PageVersionRow.page_id == page_id)).all())
    try:
        location = _location(session=session, db_uri=db_uri, page=page)
    except PageLocationError:
        logger.warning(
            "Purging a Library page whose file no Library folder holds, so its file stays",
            extra={"event": "factory_library_purge_unplaced", "page_id": page_id},
        )
    else:
        _remove_page_file(location=location, page_id=page_id, keep_file=page.file_origin == "folder")
    if page.file_origin == "folder":
        record_unlisted_file_in_transaction(session=session, page=page, at=now)
    session.exec(delete(PageVersionRow).where(col(PageVersionRow.page_id) == page_id))
    session.delete(page)
    # Delete the versions before the blobs they name, so the blob check below sees them gone.
    session.flush()
    # Library history and memory slot history share the same content-addressed blobs.
    page_refs = select(PageVersionRow.sha256).where(col(PageVersionRow.sha256).in_(digests))
    memory_refs = select(MemorySlotVersion.sha256).where(col(MemorySlotVersion.sha256).in_(digests))
    session.exec(delete(PageBlobRow).where(
        col(PageBlobRow.sha256).in_(digests), col(PageBlobRow.sha256).not_in(page_refs.union_all(memory_refs)),
    ))
    logger.info("Purged a Library page from the Trash", extra={"event": "factory_library_purged", "page_id": page_id})
    return True


def _leave_for_the_next_purge(*, page_id: str) -> AbstractContextManager[None]:
    """A file error, or a writer another process holds, leaves the page in the Trash for the next purge."""
    return _warn_and_go_on(message="Could not purge a Library page", event="factory_library_purge", page_id=page_id)


def purge_trash_at_start(*, db_uri: str) -> None:
    """At start, after the Library's own recovery: purge every page due.

    A file error leaves its page for the next purge and goes on. When
    another process holds the writer, the purge logs once with the count of
    pages it left and stops, so a busy store never holds up the start. The
    hourly check picks those pages up.
    """
    now = datetime.now(UTC)
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            due = _due_page_ids(session=reader, now=now)
        for index, page_id in enumerate(due):
            with _leave_for_the_next_purge(page_id=page_id):
                try:
                    with writer.begin():
                        _purge_page(session=writer, db_uri=db_uri, page_id=page_id, now=now)
                except OperationalError as error:
                    if not _sqlite_busy(error=error):
                        raise
                    logger.warning(
                        "Stopped the Library start purge because another process holds the writer",
                        extra={"event": "factory_library_start_purge_busy", "unpurged_pages": len(due) - index},
                    )
                    return


def purge_trash(*, db_uri: str, now: datetime | None = None) -> int:
    """Purge every page due while the sidecar runs, and tell an open Library,
    even when a later page's purge raises. Returns how many pages went."""
    now = now or datetime.now(UTC)
    with read_transaction(db_uri=db_uri) as session:
        due = _due_page_ids(session=session, now=now)
    purged = 0
    try:
        for page_id in due:
            with _leave_for_the_next_purge(page_id=page_id):
                with write_transaction(db_uri=db_uri) as session:
                    removed = _purge_page(session=session, db_uri=db_uri, page_id=page_id, now=now)
                if removed:
                    purged += 1
    finally:
        if purged:
            notifier_for(db_uri=db_uri).publish_state_change()
    return purged


async def purge_trash_hourly(*, db_uri: str) -> None:
    """Look for pages due once an hour while the sidecar runs. The wait counts
    only the time the Mac is awake, so a page goes within an hour of awake
    time once its 30 days pass. The start already purged, so the first check
    waits an hour. A failed run is logged and the next one tries again."""
    while True:
        await asyncio.sleep(PURGE_CHECK_INTERVAL.total_seconds())
        try:
            await asyncio.to_thread(purge_trash, db_uri=db_uri)
        except Exception as error:
            # A failed purge must not end the loop: the pages wait for the next run.
            logger.warning(
                "The hourly Library purge failed", extra={"event": "factory_library_purge_failed", "error_class": type(error).__name__},
            )
