"""Serialize branch creation and window answers for one work item during Git I/O."""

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
def work_item_lock(work_item_id: str) -> Iterator[None]:
    """Order branch creation and competing hand-off answers without holding a SQLite writer during Git."""
    key = canonical_work_item_id(work_item_id=work_item_id)
    if key is None:
        raise WorkItemNotFound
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
