"""The threads the Factory's long Git work runs on, apart from anyio's default limiter.

Sync routes share that limiter's 40 threads. A worktree setup can hold its
thread for many minutes, and a branch check or creation for as long as a
remote takes to answer, so neither takes a thread the other routes need.
"""

import math
from collections.abc import Callable
from typing import TypeVar

import anyio
from anyio.lowlevel import RunVar

from cowork.db.units import run_to_completion

T = TypeVar("T")

# Per event loop, like anyio's own default thread limiter.
_SETUP_THREADS: RunVar[anyio.CapacityLimiter] = RunVar("cowork_factory_setup_threads")


def _setup_threads() -> anyio.CapacityLimiter:
    """A limiter that never makes anyone wait."""
    try:
        return _SETUP_THREADS.get()
    except LookupError:
        pass
    limiter = anyio.CapacityLimiter(math.inf)
    _SETUP_THREADS.set(limiter)
    return limiter


async def off_the_shared_threads(work: Callable[[], T]) -> T:
    """Run ``work`` on a setup thread. A cancel waits for it to end."""
    return await run_to_completion(anyio.to_thread.run_sync(work, limiter=_setup_threads()))
