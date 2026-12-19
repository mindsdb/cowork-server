"""Coordinate the desktop's task starts with removal of their Project or Code setup."""
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

from cowork.coding.control_errors import StateConflict


_lock = Lock()
_starting: Counter[str] = Counter()
_deleting: set[str] = set()


@contextmanager
def project_activity(project_id: str, *, deleting: bool) -> Iterator[None]:
    """Reserve the canonical Project. Only the counters are accessed under a lock."""
    with _lock:
        if project_id in _deleting:
            raise StateConflict("This project's setup is being removed. Try again in a moment.")
        if deleting:
            if _starting[project_id]:
                raise StateConflict("A coding task is starting in this project. Try again in a moment.")
            _deleting.add(project_id)
        else:
            _starting[project_id] += 1
    try:
        yield
    finally:
        with _lock:
            if deleting:
                _deleting.remove(project_id)
            else:
                _starting[project_id] -= 1
                if not _starting[project_id]:
                    del _starting[project_id]
