"""Which feature a frame of the realtime connection goes to.

One connection serves every feature. A message is a JSON object, and the start
of its ``type`` ("doc." for docs) names the feature that takes it. A handler
runs on the connection's read loop, so it only starts the work: while it runs
the server reads nothing else from that client, not even a ping.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from cowork.realtime.connection import Connection

logger = logging.getLogger(__name__)

Handler = Callable[[Connection, dict[str, Any]], None]
Closed = Callable[[Connection], None]

_handlers: dict[str, tuple[Handler, Closed]] = {}


def register(prefix: str, handler: Handler, closed: Closed) -> None:
    """Send messages whose type starts with ``prefix`` to ``handler``, and tell ``closed``
    when a connection ends, whether or not it ever sent one."""
    _handlers[prefix] = (handler, closed)


async def dispatch(connection: Connection, frame: str | bytes) -> None:
    """A frame nobody takes is dropped: a newer client may speak of what this server doesn't know."""
    message = _message(frame)
    kind = message.get("type") if message is not None else None
    if message is None or not isinstance(kind, str):
        logger.debug("realtime frame dropped: not a message")
        return
    for prefix, (handler, _closed) in _handlers.items():
        if kind.startswith(prefix):
            try:
                handler(connection, message)
            except Exception:  # one feature's bug must not close the others' connection
                logger.exception("realtime message failed", extra={"event": "ws_message_failed"})
            return
    logger.debug("realtime frame dropped: no handler")


def closed(connection: Connection) -> None:
    for _handler, on_closed in _handlers.values():
        try:
            on_closed(connection)
        except Exception:
            logger.exception("realtime close failed", extra={"event": "ws_message_failed"})


def _message(frame: str | bytes) -> dict[str, Any] | None:
    if not isinstance(frame, str):
        return None
    try:
        message = json.loads(frame)
    except (ValueError, RecursionError):
        return None
    return message if isinstance(message, dict) else None
