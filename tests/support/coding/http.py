"""Serve the mounted application on loopback for coding HTTP and stream tests."""

import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn

from cowork.server import create_app


@asynccontextmanager
async def serve_coding_app() -> AsyncIterator[int]:
    """Serve without startup migrations against the test worker's isolated database."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        create_app(), host="127.0.0.1", port=port, lifespan="off",
        log_config=None, access_log=False, timeout_graceful_shutdown=1,
    ))
    serve = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(10):
            while not (server.started or serve.done()):
                await asyncio.sleep(0.01)
        assert not serve.done(), "test HTTP server failed to start"
        yield port
    finally:
        server.should_exit = True
        await asyncio.wait_for(serve, timeout=10)
        sock.close()
