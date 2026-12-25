"""A real uvicorn, and a client that stops reading."""
from __future__ import annotations

import asyncio
import base64
import socket
from contextlib import asynccontextmanager

import uvicorn
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute

from cowork.realtime.limits import uvicorn_ws_options

CHUNK = "x" * 100_000


@asynccontextmanager
async def stuck_client(talk, **options):
    """A client that opened a connection to ``talk`` and reads nothing by itself."""
    listener = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(
        Starlette(routes=[WebSocketRoute("/", talk)]), log_config=None, lifespan="off", timeout_graceful_shutdown=1,
        **{**uvicorn_ws_options(), **options}))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    client = socket.socket()
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    client.setblocking(False)
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(20):
            await loop.sock_connect(client, listener.getsockname())
            await loop.sock_sendall(client, (
                "GET / HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                f"Sec-WebSocket-Key: {base64.b64encode(b'0' * 16).decode()}\r\n\r\n").encode())
            yield client
    finally:
        client.close()
        server.should_exit = True
        await serving


class Talk:
    """Sends CHUNK after CHUNK."""

    def __init__(self) -> None:
        self.sent = 0
        self.ended = asyncio.Event()

    async def __call__(self, websocket) -> None:
        await websocket.accept()
        try:
            for _ in range(300):
                await websocket.send_text(CHUNK)
                self.sent += 1
        finally:
            self.ended.set()

    async def stalled(self) -> int:
        while not self.sent:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.5)
        return self.sent


async def test_the_server_waits_for_a_client_that_does_not_read():
    talk = Talk()

    async def endpoint(websocket):
        await talk(websocket)

    async with stuck_client(endpoint) as client:
        stopped_at = await talk.stalled()
        assert stopped_at < 100  # the rest of the 30 MB isn't waiting in this process
        await asyncio.sleep(0.2)
        assert talk.sent == stopped_at
        while talk.sent == stopped_at:
            await asyncio.get_running_loop().sock_recv(client, 65536)
        client.close()
        await talk.ended.wait()  # a client that is gone holds nobody


async def test_a_client_that_neither_reads_nor_leaves_is_let_go():
    talk = Talk()

    async def endpoint(websocket):
        await talk(websocket)

    async with stuck_client(endpoint, ws_ping_interval=0.5, ws_ping_timeout=0.5):
        await talk.stalled()
        async with asyncio.timeout(5):
            await talk.ended.wait()
        assert talk.sent < 100
