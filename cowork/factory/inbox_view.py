"""Which agent pages the window shows, as its last in-view report said.

Only the window knows which agent's page is in the active tab of a visible
pane while Factory is picked in Cowork's switch, so it reports the set, and
each ``waiting.user`` producer reads it to decide whether the wait marks New.
The set lives in memory: a restarted sidecar starts with nothing in view, so a
wait marks New until the window reports again.
"""

from __future__ import annotations

import threading

_LOCK = threading.Lock()
_IN_VIEW: frozenset[str] = frozenset()


def report_in_view(*, session_ids: list[str]) -> None:
    """Replace the set with the window's newest report."""
    global _IN_VIEW
    with _LOCK:
        _IN_VIEW = frozenset(session_ids)


def in_view(*, session_id: str) -> bool:
    with _LOCK:
        return session_id in _IN_VIEW
