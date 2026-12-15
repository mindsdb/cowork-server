"""Delete a Library page for good: an archived page on the user's word, or a deleted to-do's note."""

import logging
import re
from pathlib import Path

from sqlmodel import Session, col, delete, select

from cowork.common.paths import PinnedDir, dir_fsync, dir_scandir, dir_unlink
from cowork.factory.library import _page_file, _page_folder
from cowork.factory.models import LibraryPageRow, MemorySlotVersion, PageBlobRow, PageVersionRow

logger = logging.getLogger(__name__)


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
    """Make the unlinks durable before the delete commits, so a host crash
    can't bring the file back once its page is gone."""
    try:
        dir_fsync(folder)
    except OSError as error:
        # A volume that can't sync a folder only loses the unlinks' durability.
        # Raising here would leave the page archived, though its file is gone.
        logger.warning(
            "Could not sync a Library folder after a delete",
            extra={"event": "factory_library_delete_sync", "page_id": page_id, "error_class": type(error).__name__},
        )


def _remove_page_file(*, directory: Path, page: LibraryPageRow) -> None:
    """Unlink the page's file, and any temporary copy a crashed publish left
    beside it, through the pinned folder and following no link. Then sync the
    folder, so the unlinks are durable before the rows go.

    Only ENOENT reads as already gone, for a name or for a folder on the way.
    Any other error raises, so the delete answers ``page_file_unwritable``
    and the page stays archived: a link on the way to the file is refused,
    not read as gone.
    """
    file = _page_file(page=page)
    copy = _leftover_copy(name=file.name)
    try:
        with _page_folder(directory=directory, file=file, create=False) as folder:
            with dir_scandir(folder) as entries:
                copies = [entry.name for entry in entries if copy.fullmatch(entry.name)]
            for name in (file.name, *copies):
                _unlink_unless_gone(folder=folder, name=name)
            # A file already gone may be an earlier delete's unlink that wasn't durable yet.
            _sync_folder(folder=folder, page_id=page.page_id)
    except FileNotFoundError:
        # A folder on the way isn't there, so nothing of the page is left in it.
        pass


def delete_archived_page(*, session: Session, directory: Path, page_id: str) -> bool:
    """Delete one archived page under the writer lock, as ``delete_page`` does.
    A crash before the commit leaves the page archived with its file gone, and
    the next delete finishes it. A listed page stays. Returns whether the page
    was deleted."""
    page = session.get(LibraryPageRow, page_id)
    if page is None or page.trashed_at is None:
        return False
    delete_page(session=session, directory=directory, page=page)
    logger.info("Deleted an archived Library page", extra={"event": "factory_library_page_deleted", "page_id": page_id})
    return True


def delete_page(*, session: Session, directory: Path, page: LibraryPageRow) -> None:
    """Delete one page in the caller's write, under the writer lock: its file
    first, then its versions, its row and each of its blobs that no other
    version names. A file the delete can't remove raises ``OSError`` and the
    caller's write rolls back the rows."""
    page_id = page.page_id
    digests = set(session.exec(select(PageVersionRow.sha256).where(PageVersionRow.page_id == page_id)).all())
    _remove_page_file(directory=directory, page=page)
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
