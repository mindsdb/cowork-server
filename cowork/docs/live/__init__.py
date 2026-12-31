"""Docs over the realtime connection: edits in, everyone's edits out.

An editor asks over HTTP, where its rights are checked, for a one-time token
(``tokens``), and opens the doc with it. From then on it is subscribed
(``subscription``): it gets every batch of the doc's log after the state it has,
in order and without gaps, its own edits among them, which is how it learns that
they are saved. ``watch`` wakes the subscriptions of a doc when it changes.
"""

from __future__ import annotations

from cowork.docs.changelog import get_changelog
from cowork.docs.hub import hub
from cowork.realtime import dispatch
from cowork.realtime.availability import websocket_available
from cowork.streaming.backend import get_backend

from .handler import closed, handle


def available() -> bool:
    """Whether editors here can edit together. Where replicas share Redis it takes the
    relay too: without it nobody hears of an edit made on another replica."""
    return get_changelog() is not None and websocket_available() and (get_backend() != "redis" or hub.relayed)


def install() -> None:
    dispatch.register("doc.", handle, closed)


__all__ = ["available", "install"]
