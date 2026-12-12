"""Give a Code mode engine agent its Stop's wrap-up text from the sidecar, since it has no terminal to type into.

A Stop on a Working engine agent starts its wrap-up attempt ``ready`` (``session_wrap_up.request``), so the
``request_stops`` call that records the Stop also claims it. After that call commits, the sidecar takes the grant
as desktop main does for a terminal, and queues ``WRAP_UP_TEXT`` at the head of Code's queue with ``queue_turn``, so
it runs as the very next turn, ahead of instructions the user queued earlier. The submission's
``wrap_up_attempt_id`` marks that turn's "Agent started" (``cowork.coding.turns.TurnExecutor``), which
``engine_event_map`` maps to a turn opened by "wrap_up". With no turn running, the text starts a new turn instead.
Code runs neither the queue nor a pending go's build turn after the wrap-up turn, and the go waits for Resume.

A text Code refused records ``unconfirmed``, so the next stop-ready poll claims it again after
``session_wrap_up.WRAP_UP_RETRY_AFTER`` (``session_wrap_up.feedback``). The queued instruction keeps its attempt's
id, so a retried claim never queues the text twice. Only Factory removes it: the person can't steer or remove it,
Code withdraws it when the turn ahead of it ends any way but completed, and a Stop now withdraws it. Code checks
``wrap_up_is_current`` before it runs one, so a text whose wrap-up ended never runs.
"""

import logging
from datetime import UTC, datetime
from typing import Protocol

from cowork.coding.contracts import CodingSession, InputReference
from cowork.coding.control_errors import NoActiveTurn
from cowork.coding.engines.base import EngineCredentials
from cowork.factory.contract import WRAP_UP_TEXT
from cowork.factory.engine_plan_go import desktop_code_service, desktop_credentials
from cowork.factory.events import StopObservationOutcome
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.models import FactorySessionRow
from cowork.factory.session_launches import active_launch
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import (
    NoSuchAgent, StaleObservation, StopBatch, StopCommand, StopObservation, observe_stop,
)
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)

_Attachments = list[InputReference] | tuple[InputReference, ...]


class EngineTexts(Protocol):
    """The part of Code's service that gives an engine agent text (``cowork.coding.service_turns``)."""

    def get_session(self, session_id: str) -> CodingSession: ...

    def queue_turn(self, session_id: str, prompt: str, attachments: _Attachments = (),
                   *, factory_input: EngineSubmission | None = None, first: bool = False) -> CodingSession: ...

    def submit_turn(self, session_id: str, prompt: str, credentials: EngineCredentials,
                    attachments: _Attachments = (),
                    *, factory_input: EngineSubmission | None = None) -> CodingSession: ...

    def withdraw_wrap_up(self, session_id: str) -> CodingSession: ...


class EngineUnavailable(RuntimeError):
    """This process can't give the agent text: it doesn't run the store's Code service, the agent's launch ended,
    or the desktop has pushed no MindsHub key."""


def _engine(*, db_uri: str) -> EngineTexts:
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        raise EngineUnavailable("this process doesn't run the agent's Code service")
    return service


def send_engine_text(*, db_uri: str, session_id: str, text: str, factory_input: EngineSubmission) -> None:
    """Start a new turn on ``text`` in an engine agent that runs no turn, with the credentials a Factory start reads.
    Raises when Code refuses it, as it does while a turn runs."""
    service = _engine(db_uri=db_uri)
    credentials = desktop_credentials()
    if not credentials.minds_api_key:
        raise EngineUnavailable("the desktop has pushed no MindsHub key")
    service.submit_turn(session_id, text, credentials, factory_input=factory_input)


def wrap_up_is_current(*, db_uri: str, session_id: str, attempt_id: str) -> bool:
    """Whether ``attempt_id`` is still the agent's current Stop wrap-up, so its queued text may run. Code asks this
    before it runs a queued wrap-up text (``cowork.coding.service_turns``)."""
    with read_transaction(db_uri=db_uri) as reader:
        stored = reader.get(FactorySessionRow, session_id)
        if stored is None:
            return False
        attempt = SessionProjection.model_validate(stored.projection).stop_attempt
    return attempt is not None and attempt.how == "wrap_up" and attempt.id == attempt_id


def _give_text(*, db_uri: str, command: StopCommand) -> None:
    """Queue the wrap-up text at the head of the queue, or start a turn on it when no turn runs."""
    service = _engine(db_uri=db_uri)
    task = service.get_session(command.session_id)
    if any(item.wrap_up_attempt_id == command.attempt_id for item in task.queued_instructions):
        return
    launch = active_launch(db_uri=db_uri, session_id=command.session_id)
    if launch is None:
        raise EngineUnavailable("the agent's launch ended")
    submission = EngineSubmission(launch_seq=launch.seq, spans=[], wrap_up_attempt_id=command.attempt_id)
    try:
        service.queue_turn(command.session_id, WRAP_UP_TEXT, factory_input=submission, first=True)
    except NoActiveTurn:
        send_engine_text(db_uri=db_uri, session_id=command.session_id, text=WRAP_UP_TEXT, factory_input=submission)


def _observe(*, db_uri: str, owner: str, command: StopCommand, outcome: StopObservationOutcome) -> bool:
    """Record one receipt for the attempt, as desktop main reports its own. False when the attempt moved on."""
    try:
        observe_stop(db_uri=db_uri, owner=owner, observation=StopObservation(
            session_id=command.session_id, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
        ))
    except (NoSuchAgent, StaleObservation):
        return False
    return True


def _deliver(*, db_uri: str, owner: str, command: StopCommand) -> None:
    if not _observe(db_uri=db_uri, owner=owner, command=command, outcome="authorized"):
        # A Stop now replaced the wrap-up, or the agent ended, after the claim.
        return
    outcome: StopObservationOutcome = "dispatched"
    try:
        _give_text(db_uri=db_uri, command=command)
    except Exception as error:  # noqa: BLE001 - a refused text is claimed again, with Stop now offered meanwhile.
        logger.warning("Could not give a Stop's wrap-up text to its engine agent",
                       extra={"session_id": command.session_id, "error_type": type(error).__name__})
        outcome = "unconfirmed"
    # A wrap-up turn that already started has moved the attempt past ``authorized``, so its receipt is stale.
    _observe(db_uri=db_uri, owner=owner, command=command, outcome=outcome)


def _withdraw_queued_text(*, db_uri: str, session_id: str) -> None:
    """Remove a wrap-up text still queued behind the turn a Stop now interrupts. The Stop now never starts Code for
    this: the sidecar's start already starts it when Factory has engine launches (``engine_events.recover_on_start``)."""
    service = desktop_code_service(db_uri=db_uri, start=False)
    if service is None:
        return
    try:
        service.withdraw_wrap_up(session_id)
    except Exception as error:  # noqa: BLE001 - Stop now's key goes to desktop main whatever the queue holds.
        logger.warning("Could not remove a Stop's queued wrap-up text from its engine agent",
                       extra={"session_id": session_id, "error_type": type(error).__name__})


def _engine_wrap_up(*, command: StopCommand) -> bool:
    return command.harness == "codex_engine" and command.how == "wrap_up"


def deliver_engine_wrap_ups(*, db_uri: str, owner: str, batch: StopBatch) -> StopBatch:
    """Give each engine agent whose wrap-up the batch claimed its text, and return the batch desktop main gets,
    which holds no engine wrap-up. ``stop_commands.request_stops`` calls this after its transaction commits."""
    for command in batch.commands:
        if _engine_wrap_up(command=command):
            _deliver(db_uri=db_uri, owner=owner, command=command)
        elif command.harness == "codex_engine":
            _withdraw_queued_text(db_uri=db_uri, session_id=command.session_id)
    return batch.model_copy(update={"commands": [c for c in batch.commands if not _engine_wrap_up(command=c)]})
