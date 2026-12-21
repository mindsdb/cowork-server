from __future__ import annotations

import pytest
from starlette.websockets import WebSocketDisconnect

from cowork.principal import Principal
from cowork.realtime.connection import Connection
from cowork.realtime.hub import ConnectionHub


class FakeSocket:
    def __init__(self) -> None:
        self.sent: list[object] = []
        self.closed: list[tuple[int, str]] = []

    async def send_text(self, text: str) -> None:
        self.sent.append(text)

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.append((code, reason))


def _connection(user: str | None = "u-1") -> Connection:
    principal = None if user is None else Principal(user_id=user, org_id="o-1")
    return Connection(websocket=FakeSocket(), principal=principal, origin="http://x", opened_at=0.0, lease_expires_at=60.0)


def test_the_user_key_is_local_without_a_principal():
    assert _connection(None).user_key == "local"
    assert _connection("u-9").user_key == "u-9"


def test_register_stops_at_the_per_user_limit():
    hub = ConnectionHub()
    first, second, other = _connection(), _connection(), _connection("u-2")
    assert hub.register(first, limit=1) is True
    assert hub.register(second, limit=1) is False
    assert hub.register(other, limit=1) is True
    assert hub.connections_of("u-1") == [first]
    hub.unregister(first)
    assert hub.register(second, limit=1) is True
    assert len(hub) == 2


async def test_frames_go_to_the_one_handler_or_are_dropped():
    hub = ConnectionHub()
    connection = _connection()
    assert await hub.dispatch(connection, "x") is False
    assert hub.dropped == 1
    seen = []

    async def handler(conn, frame):
        seen.append((conn, frame))

    hub.set_message_handler(handler)
    assert await hub.dispatch(connection, b"\x01") is True
    assert seen == [(connection, b"\x01")]


async def test_close_user_and_close_all():
    hub = ConnectionHub()
    a1, a2, b = _connection("a"), _connection("a"), _connection("b")
    for connection in (a1, a2, b):
        hub.register(connection, limit=5)
    await hub.close_user("a", code=4403, reason="revoked")
    assert [c.close_code for c in (a1, a2, b)] == [4403, 4403, None]
    await hub.close_all(code=1012, reason="server_restart")
    assert b.close_code == 1012
    assert a1.websocket.closed == [(4403, "revoked")]


async def test_close_is_idempotent():
    connection = _connection()
    await connection.close(4401, "lease")
    await connection.close(1000)
    assert connection.websocket.closed == [(4401, "lease")]


async def test_closing_a_vanished_peer_does_not_raise():
    from starlette.websockets import WebSocketDisconnect

    class Gone(FakeSocket):
        async def close(self, code: int = 1000, reason: str = "") -> None:
            raise WebSocketDisconnect(code=1006)

    hub = ConnectionHub()
    gone = Connection(websocket=Gone(), principal=None, origin="", opened_at=0.0, lease_expires_at=1.0)
    hub.register(gone, limit=5)
    await hub.close_all(code=1012, reason="server_restart")
    assert gone.close_code == 1012


@pytest.mark.parametrize(
    "error",
    [WebSocketDisconnect(code=1006), RuntimeError("closed")],
    ids=["disconnect", "runtime_error"],
)
async def test_connection_close_swallows_a_dead_peer(error):
    class Dead(FakeSocket):
        async def close(self, code: int = 1000, reason: str = "") -> None:
            raise error

    connection = Connection(websocket=Dead(), principal=None, origin="", opened_at=0.0, lease_expires_at=1.0)
    await connection.close(1012, "server_restart")
    assert connection.close_code == 1012


async def test_connection_close_does_not_swallow_other_errors():
    class Broken(FakeSocket):
        async def close(self, code: int = 1000, reason: str = "") -> None:
            raise ValueError("boom")

    connection = Connection(websocket=Broken(), principal=None, origin="", opened_at=0.0, lease_expires_at=1.0)
    with pytest.raises(ValueError):
        await connection.close(1012)


def test_unregister_twice_is_safe():
    hub = ConnectionHub()
    connection = _connection()
    hub.register(connection, limit=5)
    hub.unregister(connection)
    hub.unregister(connection)
    assert hub.connections_of("u-1") == []
    assert len(hub) == 0
