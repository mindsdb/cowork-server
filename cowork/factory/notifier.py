"""Wakes the factory's open event streams when an event commits.

The append (``cowork.factory.event_stream.append_event``) runs on a worker
thread and calls ``publish`` after its transaction commits. Each open stream
holds one ``StreamWake`` on the event loop that serves it, so a commit wakes
every stream at once, with no thread parked per stream.

A stream clears its wake before it reads, then waits on it once the read finds
nothing new. A commit between the read and the wait leaves the wake set, so
the wait returns at once and the next read finds the event.
"""

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class StreamWake:
    """One open stream's wake, set by every commit after it subscribed."""

    def __init__(self, *, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self._event = asyncio.Event()
        # A state-only commit may have happened since the client's snapshot,
        # including while it was disconnected. Invalidate once on subscribe.
        self._state_changed = True

    def take_state_change(self) -> bool:
        changed = self._state_changed
        self._state_changed = False
        return changed

    def clear(self) -> None:
        self._event.clear()

    async def wait(self, *, timeout: float | None) -> bool:
        """Wait for a commit. True when one woke it, False when ``timeout``
        seconds passed first. None waits as long as it takes."""
        try:
            async with asyncio.timeout(timeout):
                await self._event.wait()
        except TimeoutError:
            return False
        return True

    def set_from_any_thread(self, *, state_changed: bool = False) -> None:
        self.loop.call_soon_threadsafe(self._set, state_changed)

    def _set(self, state_changed: bool) -> None:
        self._state_changed |= state_changed
        self._event.set()


class StreamNotifier:
    """The open streams of one database, and the call that wakes them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wakes: set[StreamWake] = set()
        self._deadline_wakes: set[StreamWake] = set()

    @asynccontextmanager
    async def subscribe(self, *, deadlines: bool = False) -> AsyncIterator[StreamWake]:
        """Hold a wake for the length of the block. The wake goes when the
        block ends, the stream's cancellation included."""
        wake = StreamWake(loop=asyncio.get_running_loop())
        with self._lock:
            self._wakes.add(wake)
            if deadlines:
                self._deadline_wakes.add(wake)
        try:
            yield wake
        finally:
            with self._lock:
                self._wakes.discard(wake)
                self._deadline_wakes.discard(wake)

    def publish(self) -> None:
        """Wake every open stream. Safe from any thread."""
        self._publish(state_changed=False)

    def publish_state_change(self) -> None:
        """The read model changed without a durable event. Ask all clients to reload it."""
        self._publish(state_changed=True)

    def publish_deadline(self) -> None:
        """A newly scheduled request needs a timer but added no event to the stream."""
        self._publish(state_changed=False, deadlines_only=True)

    def _publish(self, *, state_changed: bool, deadlines_only: bool = False) -> None:
        with self._lock:
            wakes = list(self._deadline_wakes if deadlines_only else self._wakes)
        for wake in wakes:
            try:
                wake.set_from_any_thread(state_changed=state_changed)
            except RuntimeError:
                # Its event loop has closed, so no stream waits on it.
                with self._lock:
                    self._wakes.discard(wake)
                    self._deadline_wakes.discard(wake)

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._wakes)


_notifiers: dict[str, StreamNotifier] = {}
_notifiers_lock = threading.Lock()


def notifier_for(*, db_uri: str) -> StreamNotifier:
    """The notifier for ``db_uri``'s stream, made on first use."""
    with _notifiers_lock:
        notifier = _notifiers.get(db_uri)
        if notifier is None:
            notifier = _notifiers[db_uri] = StreamNotifier()
        return notifier
