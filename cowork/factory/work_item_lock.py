"""Serialize the slow outside work of one work item: Git for its branch, and each of its Linear writes."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from cowork.factory.work_item_contracts import canonical_work_item_id
from cowork.factory.work_items import WorkItemNotFound


@dataclass
class _Lock:
    lock: threading.Lock = field(default_factory=threading.Lock)
    #: The calls that hold or wait for ``lock``; the entry goes when none is left.
    users: int = 0


_locks_guard = threading.Lock()
_locks: dict[str, _Lock] = {}


@contextmanager
def _held(key: str) -> Iterator[None]:
    with _locks_guard:
        entry = _locks.setdefault(key, _Lock())
        entry.users += 1
    try:
        with entry.lock:
            yield
    finally:
        with _locks_guard:
            entry.users -= 1
            if entry.users == 0:
                del _locks[key]


def _canonical(work_item_id: str) -> str:
    key = canonical_work_item_id(work_item_id=work_item_id)
    if key is None:
        raise WorkItemNotFound
    return key


@contextmanager
def work_item_lock(work_item_id: str) -> Iterator[None]:
    """Order branch creation and competing hand-off answers without holding a SQLite writer during Git."""
    with _held(_canonical(work_item_id)):
        yield


@contextmanager
def linear_write_lock(*, work_item_id: str, target: str) -> Iterator[None]:
    """Keep one Linear write at a time for each ``target`` while its requests are out: the ticket's receipt, a part's,
    or every update of the work item (``linear_writes._complete``). The work item's own lock stays free, so the
    person's clicks on it don't wait for Linear. A caller that also needs that lock takes it inside this one."""
    with _held(f"{_canonical(work_item_id)}:linear:{target}"):
        yield


@contextmanager
def library_linear_lock(*, page_id: str) -> Iterator[None]:
    """Order a Library page's approvals, retries and worker without requiring a work item."""
    with _held(f"library:linear:{page_id}"):
        yield
