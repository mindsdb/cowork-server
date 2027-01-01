"""Admission of the first agent turn while a Factory desktop is already serving reads."""

import asyncio
from contextlib import asynccontextmanager
from functools import wraps

from fastapi import FastAPI, Request


async def wait_for_agent_runtime(task: asyncio.Task | None) -> None:
    if task is not None:
        # A closed HTTP connection or cancelled scheduled run cannot stop another turn's warmup.
        await asyncio.shield(task)


def request_agent_warmup(*, request: Request) -> asyncio.Task | None:
    """The server's agent runtime start, which every agent turn waits on; None where the server started it before
    serving."""
    return getattr(request.app.state, "agent_warmup", None)


async def wait_for_request_agent_runtime(request: Request) -> None:
    await wait_for_agent_runtime(request_agent_warmup(request=request))


def own_agent_warmup(lifespan):
    """The lifespan owns the import worker, including when a later startup step refuses."""
    @wraps(lifespan)
    @asynccontextmanager
    async def owned(app: FastAPI):
        app.state.agent_warmup = None
        try:
            async with lifespan(app):
                yield
        finally:
            # Cancelling to_thread would leave the actual Python imports running after teardown.
            task = app.state.agent_warmup
            if task is not None:
                # A worker failure is reported when it happens. Preserve any separate startup refusal.
                await asyncio.gather(task, return_exceptions=True)
            app.state.agent_warmup = None

    return owned
