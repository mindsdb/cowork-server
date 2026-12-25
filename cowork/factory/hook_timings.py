"""Keep each handled hook's handling time in ``factory_hook_timings``, off the hook's response path.

``HookReceiver.handle`` hands each ``HookTiming`` to ``HookTimingWriter.record``,
which only queues it. A task writes the queued samples in batches on a worker
thread through ``write_path.write_transaction``, so no hook waits for the
insert, and a held PermissionRequest's row can land before its answer. The
task holds the first sample of a burst for ``FLUSH_DELAY_SECONDS``
so the burst shares one write, since each write takes the store's one writer,
which the hook adapter's own writes wait for. At shutdown,
``HookTimingWriter.stop`` writes what is queued, for at most
``STOP_TIMEOUT_SECONDS``. A sample that Settings' Delete all of its owner's
records caught in the queue is dropped at its write.
"""

import asyncio
import contextlib
import logging
from collections.abc import Sequence

from cowork.factory.hooks import HookTiming
from cowork.factory.models import FactoryHookTimingRow
from cowork.factory.records_delete import hook_times_deleted_through
from cowork.factory.write_path import write_transaction

logger = logging.getLogger(__name__)

#: The most samples that wait for a write. A store that can't keep up loses
#: the newest samples, never a hook's answer.
MAX_QUEUED = 16_384
#: The most rows one write transaction inserts.
BATCH_SIZE = 1_000
#: How long the first queued sample waits for later ones to join its write.
FLUSH_DELAY_SECONDS = 1.0
#: How long a shutdown waits for the queued samples' writes.
STOP_TIMEOUT_SECONDS = 2.0


def write_hook_timings(*, db_uri: str, timings: Sequence[HookTiming]) -> None:
    """Insert ``timings`` in one write transaction. Call it from a worker thread.

    A sample received at or before Settings' Delete all of its owner's
    records is dropped, since that delete removed the owner's hook times
    (``records_delete.hook_times_deleted_through``). The check runs inside the
    write, which the store's one writer runs after the delete's commit."""
    with write_transaction(db_uri=db_uri) as session:
        session.add_all(
            FactoryHookTimingRow(
                received_at=timing.received_at, user_id=timing.user_id, harness=timing.harness, kind=timing.kind,
                handling_ms=timing.handling_ms,
            )
            for timing in timings
            if not _deleted(db_uri=db_uri, timing=timing)
        )


def _deleted(*, db_uri: str, timing: HookTiming) -> bool:
    through = hook_times_deleted_through(db_uri=db_uri, user_id=timing.user_id)
    return through is not None and timing.received_at <= through


class HookTimingWriter:
    """Queue hook timings on the listener's loop and write them in the background."""

    def __init__(self, *, db_uri: str, max_queued: int = MAX_QUEUED) -> None:
        self._db_uri = db_uri
        self._queue: asyncio.Queue[HookTiming] = asyncio.Queue(maxsize=max_queued)
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        #: Samples a full queue or a stopped writer dropped.
        self.dropped = 0

    def record(self, timing: HookTiming) -> None:
        """Queue one sample without waiting. A full queue or a stopped writer drops it."""
        if self._stopping.is_set():
            self.dropped += 1
            return
        try:
            self._queue.put_nowait(timing)
        except asyncio.QueueFull:
            self.dropped += 1
            # Log the 1st, 2nd, 4th, 8th... drop, so a long overload logs a few lines.
            if self.dropped & (self.dropped - 1) == 0:
                logger.warning("factory_hook_timings_dropped", extra={"dropped": self.dropped})
            return
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain(), name="factory-hook-timings")

    async def _drain(self) -> None:
        while not self._queue.empty():
            if not self._stopping.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stopping.wait(), FLUSH_DELAY_SECONDS)
            batch = [self._queue.get_nowait() for _ in range(min(self._queue.qsize(), BATCH_SIZE))]
            try:
                await asyncio.to_thread(write_hook_timings, db_uri=self._db_uri, timings=batch)
            except Exception:
                # The samples are lost; the next batch tries again.
                logger.exception("factory_hook_timings_write_failed", extra={"samples": len(batch)})

    async def stop(self, *, timeout: float = STOP_TIMEOUT_SECONDS) -> None:
        """Write the queued samples, waiting at most ``timeout``. Later samples are dropped."""
        self._stopping.set()
        task = self._task
        if task is None or task.done():
            return
        try:
            async with asyncio.timeout(timeout):
                await asyncio.shield(task)
        except TimeoutError:
            task.cancel()
            logger.warning("factory_hook_timings_stop_timed_out", extra={"queued": self._queue.qsize()})

