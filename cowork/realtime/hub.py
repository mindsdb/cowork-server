"""This process's realtime connections and the one handler their frames go to.

Delivery to connections on other replicas is not here: whoever adds the
first broadcast adds it, on Redis pub/sub like cowork/docs/relay.py.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Awaitable, Callable

from cowork.realtime import dispatch
from cowork.realtime.connection import Connection

MessageHandler = Callable[[Connection, "str | bytes"], Awaitable[None]]


class ConnectionHub:
    def __init__(self) -> None:
        self._by_id: dict[str, Connection] = {}
        self._by_user: dict[str, set[str]] = defaultdict(set)
        self._handler: MessageHandler | None = None
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._by_id)

    def register(self, connection: Connection, *, limit: int) -> bool:
        ids = self._by_user[connection.user_key]
        if len(ids) >= limit:
            return False
        ids.add(connection.connection_id)
        self._by_id[connection.connection_id] = connection
        return True

    def unregister(self, connection: Connection) -> None:
        self._by_id.pop(connection.connection_id, None)
        ids = self._by_user.get(connection.user_key)
        if ids is not None:
            ids.discard(connection.connection_id)
            if not ids:
                del self._by_user[connection.user_key]

    def connections_of(self, user_key: str) -> list[Connection]:
        return [self._by_id[i] for i in sorted(self._by_user.get(user_key, ())) if i in self._by_id]

    def set_message_handler(self, handler: MessageHandler | None) -> None:
        self._handler = handler

    async def dispatch(self, connection: Connection, frame: str | bytes) -> bool:
        if self._handler is None:
            self.dropped += 1
            return False
        await self._handler(connection, frame)
        return True

    async def close_user(self, user_key: str, *, code: int, reason: str) -> None:
        await asyncio.gather(*(c.close(code, reason) for c in self.connections_of(user_key)), return_exceptions=True)

    async def close_all(self, *, code: int, reason: str) -> None:
        await asyncio.gather(*(c.close(code, reason) for c in list(self._by_id.values())), return_exceptions=True)


_hub: ConnectionHub | None = None


def get_connection_hub() -> ConnectionHub:
    global _hub
    if _hub is None:
        _hub = ConnectionHub()
        _hub.set_message_handler(dispatch.dispatch)
    return _hub


def reset_connection_hub_for_tests() -> None:
    global _hub
    _hub = None
