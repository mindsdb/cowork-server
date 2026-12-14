"""Give an Anton agent its Stop's wrap-up text from the sidecar, since its chat has no terminal to type into.

A Stop on a Working Anton agent waits for the agent's reply to end (``session_wrap_up.request``). Desktop main's
stop-ready poll then claims the ready wrap-up. Once that ``request_stops`` call commits, the sidecar takes the grant
as desktop main does for a terminal, and starts the chat's next turn on ``WRAP_UP_TEXT`` in this process. The turn
runs as the person's own send in the agent's chat would run: interactive, on Anton with the agent's model and effort,
and as the desktop's local principal. The handler's ``wrap_up_attempt_id`` reaches the turn's ``TurnContext``
(``RunRegistry.start``), and ``anton_events`` opens the turn with ``opened_by`` "wrap_up" while that attempt is still
the row's wrap-up. No HTTP request can set it. The router never answers the text itself
(``response_routing.ineligible_reason``), since only the agent's tools write its note.

The poll's route runs on a worker thread, and the turn registry runs on the server's event loop, so the start goes to
the loop through ``anyio.from_thread`` and the poll waits until the turn has started. The turn then runs detached in
the registry, and the agent's chat tails it from there. Every turn waits on the server's agent runtime start
(``cowork.agent_warmup``). The poll doesn't wait on it: while it still runs, the start is refused as below.

A chat that already runs a turn, such as the person's own message sent a moment earlier, refuses the start
(``TurnInProgress``). That refusal, a runtime still starting, and any other failure record ``unconfirmed``, so the next stop-ready poll claims
the text again after ``session_wrap_up.WRAP_UP_RETRY_AFTER``, or after that turn's end (``session_wrap_up.feedback``).
The ``authorized`` receipt is single use, so one claim starts at most one turn, and a turn the registry already runs
for the attempt is never started again.

A Stop now replaces the wrap-up. One that lands before the start leaves the ``authorized`` receipt stale, so nothing
starts. One that lands while the turn starts makes the sidecar cancel the turn it just started. A Stop now's key names
the run the row recorded last, so the sidecar also cancels a running wrap-up turn that the key doesn't name.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from functools import partial

import anyio.from_thread

from cowork.agent_warmup import wait_for_agent_runtime
from cowork.factory import session_wrap_up
from cowork.factory.contract import WRAP_UP_TEXT
from cowork.factory.engine_events import serves_desktop_store
from cowork.factory.events import HarnessPick, StopObservationOutcome
from cowork.factory.models import FactorySessionRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import StopBatch, StopCommand, observe_sidecar_delivery
from cowork.factory.write_path import read_transaction
from cowork.handlers.responses import ResponsesHandler
from cowork.schemas.responses import ResponsesRequest
from cowork.streaming.cancellation import cancel_run
from cowork.streaming.registry import RunHandle, TurnInProgress, registry

logger = logging.getLogger(__name__)

#: The harness an Anton agent's chat runs on. A request that names none runs on the account's default harness.
_ANTON = "anton"


class WrapUpUnavailable(RuntimeError):
    """This process can't start the agent's wrap-up turn now: it doesn't serve the desktop's own Factory store, or
    its agent runtime is still starting."""


def _current_row(*, db_uri: str, command: StopCommand) -> SessionProjection | None:
    """The agent's row while ``command``'s attempt is still its wrap-up; None once a Stop now replaced it or the
    agent ended."""
    with read_transaction(db_uri=db_uri) as reader:
        stored = reader.get(FactorySessionRow, command.session_id)
        row = SessionProjection.model_validate(stored.projection) if stored is not None else None
    if row is None or not session_wrap_up.is_current(row=row, attempt_id=command.attempt_id):
        return None
    return row


async def _start_on_loop(*, command: StopCommand, pick: HarnessPick,
                         agent_warmup: asyncio.Task | None) -> RunHandle | None:
    """Start the wrap-up turn in the agent's chat, or find the one the registry already runs for this attempt.
    Runs on the server's event loop."""
    running = registry.get(command.session_id)
    if running is not None and running.lifecycle.wrap_up_attempt_id == command.attempt_id:
        return running
    if agent_warmup is not None and not agent_warmup.done():
        raise WrapUpUnavailable("the agent runtime is still starting")
    # A finished start returns at once, and a failed one raises its error.
    await wait_for_agent_runtime(agent_warmup)
    # No principal: the desktop's window sends none either, since this process serves the desktop's own store only
    # where no identity middleware runs (``serves_desktop_store``), so the turn runs in the same local scope.
    handler = ResponsesHandler(principal=None, interactive=True, wrap_up_attempt_id=command.attempt_id)
    stream = await handler.handle(ResponsesRequest(
        input=WRAP_UP_TEXT, conversation=command.session_id, stream=True, harness=_ANTON,
        model=pick.model, reasoning_effort=pick.effort,
    ))
    if isinstance(stream, AsyncGenerator):
        # Nothing reads the turn's stream here. Closing the reader before it starts leaves the turn running.
        await stream.aclose()
    return handler.last_run_handle


def _start_turn(*, db_uri: str, command: StopCommand, pick: HarnessPick,
                agent_warmup: asyncio.Task | None) -> RunHandle | None:
    """Start the wrap-up turn on the server's event loop from the route's worker thread, and wait until it started.
    Raises when the chat refuses it."""
    if not serves_desktop_store(db_uri=db_uri):
        raise WrapUpUnavailable("this process doesn't serve the desktop's own Factory store")
    return anyio.from_thread.run(partial(_start_on_loop, command=command, pick=pick, agent_warmup=agent_warmup))


def _cancel_if_replaced(*, db_uri: str, command: StopCommand, handle: RunHandle) -> None:
    """Cancel the wrap-up turn just started when a Stop now replaced the wrap-up, or the agent ended, while the turn
    started. That Stop now's key named the run before this one."""
    try:
        if _current_row(db_uri=db_uri, command=command) is None:
            anyio.from_thread.run(cancel_run, handle)
    except Exception as error:  # noqa: BLE001 - the turn already started, so its receipt stands.
        logger.warning("Could not check whether a Stop now replaced an Anton agent's wrap-up while its turn started",
                       extra={"session_id": command.session_id, "error_type": type(error).__name__})


def _deliver(*, db_uri: str, owner: str, command: StopCommand, agent_warmup: asyncio.Task | None) -> None:
    if not observe_sidecar_delivery(db_uri=db_uri, owner=owner, command=command, outcome="authorized"):
        # A Stop now replaced the wrap-up, or the agent ended, after the claim.
        return
    row = _current_row(db_uri=db_uri, command=command)
    if row is None:
        # A Stop now replaced it after the grant.
        return
    outcome: StopObservationOutcome = "dispatched"
    handle = None
    try:
        handle = _start_turn(db_uri=db_uri, command=command, pick=row.pick, agent_warmup=agent_warmup)
    except TurnInProgress:
        # The person's own message, or another turn, runs in the chat: the text goes after that turn ends.
        outcome = "unconfirmed"
    except Exception as error:  # noqa: BLE001 - a refused start is claimed again, with Stop now offered meanwhile.
        logger.warning("Could not start a Stop's wrap-up turn in an Anton agent's chat",
                       extra={"session_id": command.session_id, "error_type": type(error).__name__})
        outcome = "unconfirmed"
    # A wrap-up turn whose start the adapter already recorded has moved the attempt past ``authorized``, so its
    # receipt is stale.
    observe_sidecar_delivery(db_uri=db_uri, owner=owner, command=command, outcome=outcome)
    if handle is not None:
        _cancel_if_replaced(db_uri=db_uri, command=command, handle=handle)


def _cancel_turn_the_key_misses(*, command: StopCommand) -> None:
    """Cancel a running wrap-up turn that a Stop now's key doesn't name. The key names the run the row recorded last,
    so a wrap-up turn that started just before the Stop now, before the adapter recorded its start, runs on
    otherwise. Desktop main's cancel stops the turn the key names."""
    running = registry.get(command.session_id)
    if running is None or running.lifecycle.wrap_up_attempt_id is None or running.run_id == command.engine_turn_id:
        return
    try:
        # A turn that already ended is no longer answering, so cancel_run leaves it.
        anyio.from_thread.run(cancel_run, running)
    except Exception as error:  # noqa: BLE001 - Stop now's key goes to desktop main whatever this cancel does.
        logger.warning("Could not cancel an Anton agent's wrap-up turn after a Stop now",
                       extra={"session_id": command.session_id, "error_type": type(error).__name__})


def _anton_wrap_up(*, command: StopCommand) -> bool:
    return command.harness == _ANTON and command.how == "wrap_up"


def deliver_anton_wrap_ups(*, db_uri: str, owner: str, batch: StopBatch,
                           agent_warmup: asyncio.Task | None = None) -> StopBatch:
    """Start the wrap-up turn of each Anton agent whose wrap-up the batch claimed, and return the batch desktop main
    gets, which holds no Anton wrap-up. ``stop_commands.request_stops`` calls this after its transaction commits.
    ``agent_warmup`` is the server's agent runtime start, None where the server started it before serving."""
    for command in batch.commands:
        if _anton_wrap_up(command=command):
            _deliver(db_uri=db_uri, owner=owner, command=command, agent_warmup=agent_warmup)
        elif command.harness == _ANTON:
            _cancel_turn_the_key_misses(command=command)
    return batch.model_copy(update={"commands": [c for c in batch.commands if not _anton_wrap_up(command=c)]})
