"""What tells a doc's subscriptions in this process that there is something new.

The hub does: this replica's writes and, through the relay, the others'. A signal
can get lost and the agent's code can rewrite the file, so the file is looked at
every POLL_S too. The batches themselves always come from the log, which has them
in order whichever replica wrote them.
"""

from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi.concurrency import run_in_threadpool

from cowork.db.units import FilesystemBusy, run_efs
from cowork.docs.changelog import Batch, LogUnavailable, State, chain, get_changelog
from cowork.docs.hub import DOC_PUBLISHED, doc_topic, hub
from cowork.docs.model import DocError
from cowork.docs.store import LOG_BUDGET_S, doc_mtime, read_doc

from .presence import Presence

if TYPE_CHECKING:
    from .subscription import Subscription

logger = logging.getLogger(__name__)

POLL_S = 2.0
# After a log that didn't answer, how long the others here don't wait for it in turn.
LOG_REST_S = 1.0


class LiveDoc:
    """One doc's subscriptions on one event loop. Lives while it has any."""

    def __init__(self, folder: Path, forget: Callable[[], None]) -> None:
        self.folder = folder
        self.share = f"doc:{folder.name}"
        self.heard = 0  # the rev the last signal named
        self._topic = doc_topic(folder)
        self._forget = forget
        self._subs: set[Subscription] = set()
        self._tail: list[Batch] = []
        self._reading = asyncio.Lock()
        self._mtime: int | None = None
        self.ended: str | None = None  # the log's last hash, once the file has left the log's story
        self._doubt: tuple[str, str | None] | None = None  # the file's hash and the log's last, when a look found them apart
        self._log_down_until = 0.0
        self._queue = hub.subscribe(self._topic)
        self.presence = Presence(folder, self._people_changed)
        self._task = asyncio.get_running_loop().create_task(self._run(), name=f"doc-live:{folder.name}")

    def add(self, sub: Subscription) -> None:
        self._subs.add(sub)
        # The same editor on a new connection: the one before is lost, though it may take a while
        # to show, and the others would see the person twice.
        for old in [s for s in self._subs if s is not sub
                    and (s.scope.user_id, s.client_id) == (sub.scope.user_id, sub.client_id)]:
            old.stop()

    def remove(self, sub: Subscription) -> None:
        if sub not in self._subs:
            return
        self._subs.discard(sub)
        if not self._subs:
            self._forget()
            self._task.cancel()
            self.presence.stop()
            hub.unsubscribe(self._topic, self._queue)

    def _people_changed(self) -> None:
        for sub in list(self._subs):
            sub.people_changed()

    async def after(self, state: State) -> list[Batch] | None:
        """The next batches after ``state``, perhaps not all of them; none when the log has
        none that count. None when the log doesn't answer or doesn't lead on from ``state``."""
        async with self._reading:
            # Everyone in the doc asks for the same batch at once: one of them reads it.
            for n, batch in enumerate(self._tail):
                if batch["prevHash"] == state.hash:
                    return self._tail[n:]
            if time.monotonic() < self._log_down_until:
                return None  # or each of them would wait for it in turn
            try:
                batches = await run_in_threadpool(self._logged, state.rev)
            except LogUnavailable:
                self._log_down_until = time.monotonic() + LOG_REST_S
                return None
            if batches and batches[-1]["hash"] == self.ended:
                return []
            if batches:
                if chain(batches, state, batches[-1]["hash"]) is None:
                    return None
                self._tail = batches
            return batches

    def _logged(self, rev: int) -> list[Batch]:
        log = get_changelog()
        if log is None:
            raise LogUnavailable("off")
        with log.within(LOG_BUDGET_S):
            return log.after(self._topic, rev)

    async def _run(self) -> None:
        look_at = time.monotonic() + POLL_S
        while True:
            left = look_at - time.monotonic()
            if left > 0:
                try:
                    self._hear(await asyncio.wait_for(self._queue.get(), left))
                    continue
                except asyncio.TimeoutError:
                    pass
            try:
                await self._look()
            except FilesystemBusy:
                pass
            except Exception:  # noqa: BLE001 - the next look may do better
                logger.warning("could not look at a doc's file", exc_info=True, extra={"artifact_slug": self.folder.name})
            look_at = time.monotonic() + POLL_S

    def _hear(self, event: dict[str, Any]) -> None:
        if event.get("type") == DOC_PUBLISHED:
            for sub in list(self._subs):
                sub.published()
            return
        self.heard = int(event.get("rev") or 0)
        for sub in list(self._subs):
            sub.wake()

    async def _look(self) -> None:
        """Whether the file is where the log ends. A write may be on its way between the two,
        and this host may still see an older file, so only the same two ends found twice in
        a row count: then nothing is on its way, and the file is the doc."""
        scope = next(iter(self._subs)).scope
        mtime = await run_efs(partial(doc_mtime, self.folder), scope=scope, share_as=self.share)
        if mtime == self._mtime and self._doubt is None:
            return
        try:
            _doc, state = await run_efs(partial(read_doc, self.folder), scope=scope, share_as=self.share)
        except DocError as err:
            state = State(0, err.code)
        self._mtime = mtime
        try:
            batches = await run_in_threadpool(self._logged, max(0, state.rev - 1))
        except LogUnavailable:
            batches = []
        ends = state.hash, batches[-1]["hash"] if batches else None
        certain = ends[0] != ends[1] and ends == self._doubt
        self._doubt = ends if ends[0] != ends[1] and not certain else None
        if certain:
            self.ended, self._tail = ends[1], []
        elif self._doubt is None:
            self.ended = None
        for sub in list(self._subs):
            sub.wake(check_file=certain and (sub.state is None or sub.state.hash != state.hash))


# One set per event loop: a subscription's tasks belong to the loop its connection is on.
_docs: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, LiveDoc]] = weakref.WeakKeyDictionary()


def live_doc(folder: Path) -> LiveDoc:
    docs = _docs.setdefault(asyncio.get_running_loop(), {})
    key = doc_topic(folder)
    if key not in docs:
        docs[key] = LiveDoc(folder, forget=lambda: docs.pop(key, None))
    return docs[key]


__all__ = ["POLL_S", "LiveDoc", "live_doc"]
