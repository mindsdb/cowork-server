"""The one sanctioned way for cowork-server to construct anton's ChatSession.

`anton.core.session.ChatSession` registers the `scratchpad` tool
unconditionally and, with no `runtime_factory` override, binds it to
`local_scratchpad_runtime_factory`: a `LocalScratchpadRuntime` that spawns a
subprocess of THIS process and pipes LLM-written Python into it, with `cwd`
set to the workspace's project directory. In org mode that directory sits on
the shared EFS tree, whose files are written by every organization's agent, so
any ChatSession built inside cowork-server is arbitrary code execution in the
process that holds every organization's data and the deployment's credentials.
`noexec` on the mount does not help: it blocks `./script`, not
`python script.py`.

The guard lives here, on construction, rather than on each caller, because two
independent constructors already existed (the anton harness's turn path and the
credential probe reached from POST /connectors/submissions/), each of which
would have needed, and one of which did not get, its own check. Construction is
also the point a static test can see: `tests/test_no_subprocess_static.py`
treats a `ChatSession(...)` call anywhere under `cowork/` other than the one
below as a new execution site and fails, so a third caller cannot be added
without either routing through this function or being reviewed as an exception.
Guarding `turn_stream` instead would be invisible to that test, since it is a
method call on whatever the caller named its session object.

Both callers also stop their session's scratchpad processes through
`close_session_scratchpads`. It closes pads only, never `ChatSession.close()`,
and nothing else in cowork-server stops them.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Awaitable, Callable

from cowork.code_sandbox import refuse_a_missing_policy
from cowork.common.settings.app_settings import get_app_settings

logger = logging.getLogger(__name__)

NO_IN_PROCESS_TURN_DETAIL = (
    "Agent turns do not run inside this deployment's server process; "
    "they are dispatched to a worker."
)


def in_process_agent_allowed() -> bool:
    """False on the multi-tenant (org) deployment, where the workspace an
    agent would run against is shared-EFS storage written by every
    organization."""
    return get_app_settings().tenancy_mode != "org"


def build_chat_session(config):
    """Construct an anton ChatSession, or refuse in org mode, and under the
    code sandbox when `config` carries no policy (refuse_a_missing_policy).

    `config` is an `anton.core.session.ChatSessionConfig`. It is not annotated
    because anton is imported lazily below: importing `anton.core.session` at
    cowork import time pulls the whole agent runtime into every process that
    touches this module, including ones that only ever refuse.
    """
    if not in_process_agent_allowed():
        raise RuntimeError(NO_IN_PROCESS_TURN_DETAIL)
    refuse_a_missing_policy(getattr(config, "cell_sandbox", None), site="a chat session")
    from anton.core.session import ChatSession

    return ChatSession(config)


# Strong references for the detached closes below: asyncio holds only a weak
# reference to a task once nothing else does, so a dropped `create_task` result
# can be garbage-collected mid-flight. Discarded on completion.
_scratchpad_closes: set[asyncio.Task[None]] = set()
# A failed Factory close retains its checkout lease until the same cleanup succeeds. Its retries wait twice as
# long after each failure, up to the cap, and only its first failure logs a warning.
_CLOSE_RETRY_SECONDS = 2.0
_CLOSE_RETRY_MAX_SECONDS = 300.0
_retry_scratchpad_closes: dict[Callable[[], object], asyncio.TimerHandle | None] = {}


def _queue_close_retry(retry: Callable[[], object], *, failures: int) -> None:
    if retry in _retry_scratchpad_closes:
        return

    def run():
        _retry_scratchpad_closes.pop(retry, None)
        retry()

    delay = min(_CLOSE_RETRY_SECONDS * 2 ** (failures - 1), _CLOSE_RETRY_MAX_SECONDS)
    try:
        timer = asyncio.get_running_loop().call_later(delay, run)
    except RuntimeError:
        timer = None  # A later shutdown drain can still pick up this close.
    _retry_scratchpad_closes[retry] = timer


def close_session_scratchpads(
    session, *, owner: str, after_close: Callable[[], Awaitable[None]] | None = None,
) -> asyncio.Task[None] | None:
    """Kill the scratchpad processes a finished ChatSession started.

    Every pad is a child process that exits only when told to. Dropping the
    session does not stop it, because asyncio's child watcher keeps the pad's
    transport referenced, so without this call each turn that ran Python
    leaves a process behind until the server exits.

    Pads only. `ChatSession.close()` also reaps the full-stack backends the
    session launched, and those must keep serving after the turn. anton has no
    public pads-only close, so this calls `session._scratchpads.close_all()`,
    as anton's own CLI does on Ctrl-C. `close_all()` keeps each pad's
    namespace snapshot on disk, and the next turn's fresh pad restores it.

    Scheduled, never awaited, so a caller's `finally` can use it without an
    `await`. A second cancel while the caller unwinds (Stop pressed twice, or
    Stop then shutdown) would cut an awaited close off after its first pad;
    the task runs to completion either way. It never raises, so the caller's
    later cleanup steps still run. `drain_scratchpad_closes` waits for any
    still running at shutdown.
    """
    return _close_scratchpads(session, owner=owner, after_close=after_close, failures=0)


def _close_scratchpads(
    session, *, owner: str, after_close: Callable[[], Awaitable[None]] | None, failures: int,
) -> asyncio.Task[None] | None:
    """`close_session_scratchpads`, after `failures` failed Factory closes of the same session."""
    retry = (functools.partial(_close_scratchpads, session, owner=owner, after_close=after_close, failures=failures + 1)
             if after_close is not None else None)
    # A retried close already logged its first failure, so its later ones log only at debug level.
    log = logger.warning if failures == 0 else logger.debug
    manager = getattr(session, "_scratchpads", None)
    if manager is None:
        # anton's ChatSession.__init__ always sets it, so None means an anton
        # release renamed it. The desktop wheel installs anton outside uv.lock,
        # where no test pins the name, so say so instead of leaking quietly.
        log("Cannot close the scratchpads of %s: the session has no _scratchpads", owner)
        if retry is not None:
            _queue_close_retry(retry, failures=failures + 1)
        return None

    async def close():
        if after_close is None:
            await manager.close_all()
            return
        try:
            await manager.close_all()
        except (Exception, asyncio.CancelledError):
            # Anton retains its pads until all close. Retry any unfinished child before
            # giving the worktree to another agent, even if the first close was cancelled.
            logger.debug("Retrying the scratchpad close for %s", owner, exc_info=True)
            await manager.close_all()
        await after_close()

    try:
        task = asyncio.get_running_loop().create_task(close())
    except Exception:
        (logger.exception if failures == 0 else logger.debug)("Could not schedule closing the scratchpads of %s", owner)
        if retry is not None:
            _queue_close_retry(retry, failures=failures + 1)
        return None
    _scratchpad_closes.add(task)
    task.add_done_callback(functools.partial(_log_scratchpad_close, owner=owner, retry=retry, failures=failures))
    return task


def _log_scratchpad_close(
    task: asyncio.Task[None], *, owner: str, retry: Callable[[], object] | None, failures: int,
) -> None:
    _scratchpad_closes.discard(task)
    if retry is not None and (task.cancelled() or task.exception() is not None):
        _queue_close_retry(retry, failures=failures + 1)
    log = logger.warning if failures == 0 else logger.debug
    if task.cancelled():
        log("Closing the scratchpads of %s was cancelled; some may still be running", owner)
        return
    exc = task.exception()
    if exc is not None:
        log("Closing the scratchpads of %s failed", owner, exc_info=exc if failures == 0 else None)


async def drain_scratchpad_closes(*, timeout: float = 5.0) -> None:
    """Wait for scheduled scratchpad closes, for shutdown.

    A close still pending when the event loop stops is destroyed with its
    pads alive. Turns that finished unwinding inside `registry.shutdown()`'s
    grace have queued their close by now, and closes queued while this waits
    are picked up too. A turn that shutdown cancels mid-cell is the exception:
    anton kills that pad itself, swallows the cancel and carries on, so its
    close can come after this returns. Any pad still alive when the server
    exits reads EOF on stdin and exits. `asyncio.wait` does not cancel on
    timeout, so a slow close keeps running for as long as the loop does.
    """
    # Try each previously failed Factory close once per drain. A permanently
    # unclosed child keeps its lease and cannot block other sessions' cleanup.
    retries = tuple(_retry_scratchpad_closes.items())
    _retry_scratchpad_closes.clear()
    for retry, timer in retries:
        if timer is not None:
            timer.cancel()
        retry()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while pending := [task for task in _scratchpad_closes if not task.done()]:
        left = deadline - loop.time()
        if left <= 0:
            logger.warning("%d scratchpad close(s) did not finish within %.1fs", len(pending), timeout)
            return
        await asyncio.wait(pending, timeout=left)
