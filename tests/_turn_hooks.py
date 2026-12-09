"""Test support for cowork.streaming.turn_observers' process-global hooks."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from cowork.streaming import turn_observers


@contextmanager
def isolated_hooks() -> Iterator[None]:
    """Run with no hook or factory registered, then put back whatever was
    registered before, such as a feature's own registration at startup."""
    registries = (
        turn_observers._factories,
        turn_observers._answer_hooks,
        turn_observers._picks_hooks,
        turn_observers._deleted_hooks,
    )
    saved = [list(entries) for entries in registries]
    turn_observers.clear_hooks()
    try:
        yield
    finally:
        turn_observers.clear_hooks()
        for entries, kept in zip(registries, saved):
            entries.extend(kept)
