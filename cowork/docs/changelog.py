"""The last edits applied to each doc, for whoever has an older copy of it.

A batch is what one file write added:

    {"rev", "prevHash", "hash", "at", "edits": [entry, …]}      (entries: cowork.docs.doc_diff)

``prevHash`` and ``hash`` name the doc file before and after it, so batches form a
chain. The log matches the file when its last batch ends at the file's hash. Only the
writer, under the doc's lock, adds to it or starts it again; a reader who finds the
two apart may just have come between the file's write and the log's.

Losing the log loses no text: a client that can't be told what changed reads the
doc again. Where replicas share Redis it is a stream per doc (cowork.docs.redis_changelog),
elsewhere this process's memory.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from typing import Any, NamedTuple, Protocol, TypeVar

from cowork.common.settings.app_settings import get_app_settings

from .doc_diff import as_reload, size

Batch = dict[str, Any]
T = TypeVar("T")

MAX_BATCHES = 2000
MAX_LOG_BYTES = 4 * 1024 * 1024
TTL_S = 3600
# A batch goes to the editors as one WebSocket message.
MAX_BATCH_BYTES = 400 * 1024


class LogUnavailable(Exception):
    """The log could not be read or written in time."""


class State(NamedTuple):
    """Which doc someone has: its rev and its file's hash. A rev alone is not enough:
    after a lost lock or a hand edit two texts may share one."""

    rev: int
    hash: str


def file_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:32]


class ChangeLog(Protocol):
    def last(self, topic: str) -> Batch | None: ...

    def after(self, topic: str, rev: int) -> list[Batch]:
        """The batches newer than ``rev``, oldest first."""

    def append(self, topic: str, batch: Batch, *, clear: bool) -> None:
        """Add ``batch``; ``clear``: as the first of a new chain. The caller holds the doc's lock."""

    def within(self, seconds: float) -> AbstractContextManager[object]:
        """Calls made inside give up after ``seconds``."""


class MemoryChangeLog:
    """For a single process: desktop and self-hosted."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._guard = threading.Lock()
        # topic -> (when last written, its batches with their sizes); oldest written first.
        self._logs: OrderedDict[str, tuple[float, deque[tuple[Batch, int]]]] = OrderedDict()

    def _batches(self, topic: str) -> list[Batch]:
        with self._guard:
            entry = self._logs.get(topic)
            return [b for b, _size in entry[1]] if entry is not None and entry[0] > self._clock() - TTL_S else []

    def last(self, topic: str) -> Batch | None:
        batches = self._batches(topic)
        return batches[-1] if batches else None

    def after(self, topic: str, rev: int) -> list[Batch]:
        return [b for b in self._batches(topic) if b["rev"] > rev]

    def append(self, topic: str, batch: Batch, *, clear: bool) -> None:
        now, added = self._clock(), size(batch)
        with self._guard:
            while self._logs and next(iter(self._logs.values()))[0] <= now - TTL_S:
                self._logs.popitem(last=False)
            entry = self._logs.pop(topic, None)
            kept = deque() if clear or entry is None else entry[1]
            kept.append((batch, added))
            total = sum(n for _batch, n in kept)
            while len(kept) > 1 and (len(kept) > MAX_BATCHES or total > MAX_LOG_BYTES):
                total -= kept.popleft()[1]
            self._logs[topic] = (now, kept)

    def within(self, seconds: float) -> AbstractContextManager[object]:
        return nullcontext()


class Timed:
    """``log`` for one hold of the doc's lock: all its calls together take at most ``budget_s``."""

    def __init__(self, log: ChangeLog, topic: str, budget_s: float) -> None:
        self._log = log
        self._topic = topic
        self._left = budget_s

    def last(self) -> Batch | None:
        return self._within(lambda: self._log.last(self._topic))

    def after(self, rev: int) -> list[Batch]:
        return self._within(lambda: self._log.after(self._topic, rev))

    def append(self, batch: Batch, *, clear: bool) -> None:
        self._within(lambda: self._log.append(self._topic, batch, clear=clear))

    def _within(self, call: Callable[[], T]) -> T:
        if self._left <= 0:
            raise LogUnavailable("out of time")
        started = time.monotonic()
        try:
            with self._log.within(self._left):
                return call()
        finally:
            self._left -= time.monotonic() - started


def new_batch(before: State, after: State, edits: list[dict[str, Any]], *, now: float | None = None) -> Batch:
    """The batch of ``edits``. Past MAX_BATCH_BYTES its largest edits become reloads until it fits."""
    sizes = {n: size(e) for n, e in enumerate(edits)}
    edits = list(edits)
    total = sum(sizes.values())
    for n in sorted(sizes, key=sizes.get, reverse=True):
        if total <= MAX_BATCH_BYTES:
            break
        edits[n] = as_reload(edits[n])
        total += size(edits[n]) - sizes[n]
    at = datetime.fromtimestamp(time.time() if now is None else now, timezone.utc)
    return {"rev": after.rev, "prevHash": before.hash, "hash": after.hash,
            "at": at.isoformat(timespec="milliseconds").replace("+00:00", "Z"), "edits": edits}


def chain(batches: list[Batch], start: State, end_hash: str) -> list[Batch] | None:
    """The batches that lead from ``start`` past ``end_hash``; None when they don't.

    ``batches`` are those newer than ``start.rev``. Reaching the file's hash is what
    shows nothing is missing: a server that died between the file and the log left
    an edit no batch has.
    """
    at, reached = start.hash, start.hash == end_hash
    for batch in batches:
        if batch["prevHash"] != at:
            return None
        at = batch["hash"]
        reached = reached or at == end_hash
    return batches if reached else None


_memory = MemoryChangeLog()


def get_changelog() -> ChangeLog | None:
    """This server's log; None when editing together is off."""
    if not get_app_settings().doc_coedit:
        return None
    # Imported here: both load the Redis client, which a desktop does without.
    from cowork.streaming.backend import get_backend

    if get_backend() != "redis":
        return _memory
    from .redis_changelog import RedisChangeLog

    return RedisChangeLog()


__all__ = ["Batch", "ChangeLog", "LogUnavailable", "MemoryChangeLog", "State", "Timed", "chain",
           "file_hash", "get_changelog", "new_batch"]
