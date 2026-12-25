"""A real uvicorn, and a client that stops reading."""
from __future__ import annotations

import asyncio
import base64
import socket

import uvicorn
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute

from cowork.realtime.limits import uvicorn_ws_options

CHUNK = "x" * 100_000


async def test_the_server_waits_for_a_client_that_does_not_read():
    sent, ended = [], asyncio.Event()

    async def talk(websocket):
        await websocket.accept()
        try:
            for n in range(300):
                await websocket.send_text(CHUNK)
                sent.append(n)
        finally:
            ended.set()

    listener = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(
        Starlette(routes=[WebSocketRoute("/", talk)]), log_config=None, lifespan="off", **uvicorn_ws_options()))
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
            while not sent:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.5)
            stopped_at = len(sent)
            assert stopped_at < 100  # the rest of the 30 MB isn't waiting in this process
            await asyncio.sleep(0.2)
            assert len(sent) == stopped_at
            while len(sent) == stopped_at:
                await loop.sock_recv(client, 65536)
            client.close()
            await ended.wait()  # a client that is gone holds nobody
    finally:
        client.close()
        server.should_exit = True
        await serving
