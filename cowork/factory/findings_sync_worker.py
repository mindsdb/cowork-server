"""Refresh opened findings and publish locally changed versions without waiting in an editor or writer."""

import asyncio
import logging

from sqlalchemy import or_
from sqlmodel import col, select

from cowork.db.units import run_to_completion
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.findings_sync import reconcile_page
from cowork.factory.models import FindingsSyncRow, LibraryPageRow
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)
SCAN_SECONDS = 3
RETRY_SECONDS = 60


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


class FindingsSyncWorker:
    def __init__(self, *, db_uri: str):
        self.db_uri = db_uri
        self.loop = asyncio.get_running_loop()
        self.opened: set[tuple[str, str]] = set()
        self.wake = asyncio.Event()

    def page_opened(self, *, owner: str, page_id: str) -> None:
        self.loop.call_soon_threadsafe(self._enqueue, owner, page_id)

    def _enqueue(self, owner: str, page_id: str) -> None:
        self.opened.add((owner, page_id))
        self.wake.set()

    async def run(self) -> None:
        first = True
        next_retry: dict[str, float] = {}
        while True:
            self.wake.clear()
            owner = factory_owner_user_id()
            if owner:
                try:
                    due = await asyncio.to_thread(due_pages, db_uri=self.db_uri, owner=owner, recover=first)
                    first = False
                    opened, self.opened = self.opened, set()
                    for who, page in opened:
                        if who == owner:
                            due.setdefault(page, None)
                    now = self.loop.time()
                    next_retry = {p: until for p, until in next_retry.items() if until > now}
                    for page_id, error in due.items():
                        if error and page_id in next_retry:
                            continue
                        if owner != factory_owner_user_id():
                            break
                        next_retry[page_id] = self.loop.time() + RETRY_SECONDS
                        await run_to_completion(asyncio.to_thread(
                            reconcile_page, db_uri=self.db_uri, owner_user_id=owner, page_id=page_id,
                        ))
                except Exception as error:
                    # The next pass retries. Keep document text and credential errors out of the log.
                    logger.warning("Findings sync pass failed", extra={"error_class": type(error).__name__})
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=SCAN_SECONDS)
            except TimeoutError:
                pass
