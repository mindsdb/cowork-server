"""Test support for cowork.streaming.turn_observers' process-global hooks."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from cowork.streaming import turn_observers


#: How long a turn's start waits for its observers in these tests. The server's
#: two seconds can pass on a loaded machine before the worker thread even runs,
#: and the turn would then run unobserved. The wait ends as soon as they are built.
BUILD_WAIT_SECONDS = 30.0
#: How long these tests wait for the Anton adapter's writer to write what is
#: queued (AntonEventWriter.flush), for the same reason. It ends once written.
WRITE_WAIT_SECONDS = 30.0


@contextmanager
def isolated_hooks() -> Iterator[None]:
    """Run with no hook or factory registered and with BUILD_WAIT_SECONDS for
    the observers' build, then put back whatever was registered before, such as
    a feature's own registration at startup, and the server's wait."""
    registries = (
        turn_observers._factories,
        turn_observers._answer_hooks,
        turn_observers._deleted_hooks,
    )
    saved = [list(entries) for entries in registries]
    saved_wait = turn_observers.OBSERVER_BUILD_TIMEOUT_SECONDS
    turn_observers.clear_hooks()
    turn_observers.OBSERVER_BUILD_TIMEOUT_SECONDS = BUILD_WAIT_SECONDS
    try:
        yield
    finally:
        turn_observers.OBSERVER_BUILD_TIMEOUT_SECONDS = saved_wait
        turn_observers.clear_hooks()
        for entries, kept in zip(registries, saved):
            entries.extend(kept)
