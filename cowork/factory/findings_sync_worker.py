"""Refresh opened findings and publish locally changed versions without waiting in an editor or writer."""

import asyncio
import logging
import os
import threading
from pathlib import Path

from sqlalchemy import or_
from sqlmodel import col, select

from cowork.db.units import run_to_completion
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.findings_sync import reconcile_page
from cowork.factory.library import PageLocationError, library_roots
from cowork.factory.library_linear_images import UNSUPPORTED
from cowork.factory.models import FindingsSyncRow, LibraryPageRow
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)
SCAN_SECONDS = 3
RETRY_SECONDS = 60
#: The pages that sync at once, so a page with many images doesn't hold the others back.
PAGES_AT_ONCE = 4

#: The size and change time of each image file of a page, by Library path, or None for a file that isn't there.
type ImageStamps = dict[str, tuple[int, int] | None]


def due_pages(*, db_uri: str, owner: str, recover: bool = False) -> dict[str, str | None]:
    """The committed Library head is the durable queue, including file edits and interrupted network writes."""
    with read_transaction(db_uri=db_uri) as db:
        query = select(FindingsSyncRow.page_id, FindingsSyncRow.last_error).join(LibraryPageRow).where(
            col(FindingsSyncRow.enabled).is_(True), LibraryPageRow.owner_user_id == owner,
            col(LibraryPageRow.trashed_at).is_(None),
        )
        if not recover:
            query = query.where(or_(
                col(FindingsSyncRow.common_version).is_(None),
                col(FindingsSyncRow.common_version) != col(LibraryPageRow.head_version),
                col(FindingsSyncRow.pending_version).is_not(None),
                col(FindingsSyncRow.last_error).is_not(None),
            ))
        return dict(db.exec(query).all())


def image_stamps(*, db_uri: str, owner: str) -> dict[str, ImageStamps]:
    """The image files each linked page shows, as they are on disk. A replaced file changes no page version."""
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(select(FindingsSyncRow.page_id, FindingsSyncRow.sent_images, LibraryPageRow.project_id).join(
            LibraryPageRow).where(
            col(FindingsSyncRow.enabled).is_(True), LibraryPageRow.owner_user_id == owner,
            col(LibraryPageRow.trashed_at).is_(None), col(FindingsSyncRow.sent_images).is_not(None),
        )).all()
        roots = library_roots(session=db, db_uri=db_uri) if rows else None
    stamps: dict[str, ImageStamps] = {}
    for page_id, images, project_id in rows:
        if not images:
            continue
        try:
            folder = roots.project_folder(project_id=project_id).path()
        except PageLocationError:
            continue
        stamps[page_id] = {path: _stamp(folder / path) for path in images if path != UNSUPPORTED}
    return stamps


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = os.lstat(path)
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


class FindingsSyncWorker:
    def __init__(self, *, db_uri: str):
        self.db_uri = db_uri
        self.loop = asyncio.get_running_loop()
        self.opened: set[tuple[str, str]] = set()
        self.wake = asyncio.Event()
        self.stamps: dict[str, ImageStamps] = {}
        self.syncing: set[str] = set()
        #: When a page that failed may sync again, and the pages whose failure the store doesn't hold.
        self.next_retry: dict[str, float] = {}
        self.raised: set[str] = set()
        self.stopping = threading.Event()
        self.slots = asyncio.Semaphore(PAGES_AT_ONCE)

    def page_opened(self, *, owner: str, page_id: str) -> None:
        self.loop.call_soon_threadsafe(self._enqueue, owner, page_id)

    def _enqueue(self, owner: str, page_id: str) -> None:
        self.opened.add((owner, page_id))
        self.wake.set()

    def _with_replaced_images(self, due: dict[str, str | None], stamps: dict[str, ImageStamps],
                              in_flight: set[str]) -> None:
        """Add each page whose image files changed since the last scan. A file seen for the first time counts too,
        since it can have changed after the sync that sent it read it."""
        for page_id, stamp in stamps.items():
            # A skipped page must not consume the stamp that will trigger its next sync.
            if page_id not in in_flight:
                earlier = self.stamps.get(page_id, {})
                if any(path not in earlier or stamp[path] != earlier[path] for path in stamp):
                    due[page_id] = None
                self.stamps[page_id] = stamp
        for page_id in self.stamps.keys() - stamps.keys() - in_flight:
            del self.stamps[page_id]

    async def _sync(self, owner: str, page_id: str) -> None:
        self.raised.discard(page_id)
        try:
            async with self.slots:
                if owner == factory_owner_user_id() and await run_to_completion(asyncio.to_thread(
                    reconcile_page, db_uri=self.db_uri, owner_user_id=owner, page_id=page_id,
                    stopping=self.stopping.is_set,
                )):
                    # The next scan then sees the page's image files as new.
                    self.stamps.pop(page_id, None)
        except Exception as error:
            self.raised.add(page_id)
            self._log(error)
        finally:
            self.next_retry[page_id] = self.loop.time() + RETRY_SECONDS
            self.syncing.discard(page_id)
            if (owner, page_id) in self.opened:
                self.wake.set()

    @staticmethod
    def _log(error: Exception) -> None:
        # The next pass retries. Keep document text and credential errors out of the log.
        logger.warning("Findings sync pass failed", extra={"error_class": type(error).__name__})

    async def run(self) -> None:
        async with asyncio.TaskGroup() as pages:
            try:
                await self._scan(pages)
            finally:
                # Before the group waits for its pages, so each one stops ahead of its next image.
                self.stopping.set()

    async def _scan(self, pages: asyncio.TaskGroup) -> None:
        first = True
        while True:
            self.wake.clear()
            owner = factory_owner_user_id()
            if owner:
                try:
                    # A sync can persist a refusal and finish between the two reads.
                    # Its completion wakes us for a fresh scan of any queued open.
                    in_flight = self.syncing.copy()
                    due = await asyncio.to_thread(due_pages, db_uri=self.db_uri, owner=owner, recover=first)
                    self._with_replaced_images(
                        due, await asyncio.to_thread(image_stamps, db_uri=self.db_uri, owner=owner), in_flight)
                    first = False
                    opened, self.opened = self.opened, set()
                    for who, page in opened:
                        if who == owner:
                            due.setdefault(page, None)
                    now = self.loop.time()
                    self.next_retry = {p: until for p, until in self.next_retry.items() if until > now}
                    for page_id, error in due.items():
                        failed = error or page_id in self.raised
                        if page_id in in_flight or failed and page_id in self.next_retry:
                            # The running sync may already have read Linear. Keep one
                            # refresh for its finish or the end of the retry delay.
                            if (owner, page_id) in opened:
                                self.opened.add((owner, page_id))
                            continue
                        self.syncing.add(page_id)
                        pages.create_task(self._sync(owner, page_id))
                except Exception as error:
                    self._log(error)
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=SCAN_SECONDS)
            except TimeoutError:
                pass
