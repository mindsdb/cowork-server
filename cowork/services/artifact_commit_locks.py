"""One commit at a time for each conversation's staged artifact.

A slow commit that finished after a newer one would put the older version of
a file back into the shared root. Commits of one slug from one conversation
therefore never overlap: the lock is held from the commit's preparation to
the end of its replacement. Commits run on the file store's threads, so it is
a thread lock, and it lives in this process: a turn and its host tool calls
run in the process that runs the turn. Replicas are kept apart by the
artifact_staging_pending claim.
"""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class SlugBusy(Exception):
    """Another commit of the same slug from the same conversation is running."""


_guard = threading.Lock()
# (conversation, slug) -> [lock, holders and waiters]; dropped when nobody uses it.
_locks: dict[tuple[str, str], list] = {}


@contextmanager
def held_slug(conversation_id, slug: str, *, wait_s: float) -> Iterator[None]:
    """Hold the slug's lock; wait at most ``wait_s`` seconds, or not at all
    for 0. Raises SlugBusy when it stays taken."""
    key = (str(conversation_id), slug)
    with _guard:
        entry = _locks.setdefault(key, [threading.Lock(), 0])
        entry[1] += 1
    acquired = False
    try:
        acquired = entry[0].acquire(timeout=wait_s) if wait_s > 0 else entry[0].acquire(blocking=False)
        if not acquired:
            raise SlugBusy(slug)
        yield
    finally:
        if acquired:
            entry[0].release()
        with _guard:
            entry[1] -= 1
            if entry[1] == 0:
                _locks.pop(key, None)
