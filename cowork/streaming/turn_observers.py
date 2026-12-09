"""Observers of in-process turns, and the hooks the answer route, a turn's
picks and a chat delete call.

A feature that follows turns registers here at startup, and unregisters at
shutdown, so a server restarted in the same process asks only its own:

- A turn observer factory. ``RunRegistry.start`` calls it with each
  interactive turn's ``TurnContext`` on a worker thread, before the turn's
  producer starts; a scheduled run or a channel turn asks no factory. A
  factory that returns an observer gets every frame the turn's buffer writes
  of the types it names (``frame_types``), through ``on_frame``, and then one
  ``on_end`` with how the turn ended, even when the start is refused or
  cancelled after the factory ran. Both are called on the event loop, inline
  in the write, so an observer never blocks and never raises; one that needs
  the database queues the work.
- An answer hook, called by ``POST /api/v1/responses/answer`` once an answer
  reaches a waiting question. Its ``AnswerNote`` never holds the typed text.
- A turn picks hook, called once a send saved a model or effort pick that
  differs from the conversation's (``ConversationService.record_turn_picks``).
- A conversation deleted hook, called once per deleted conversation after
  its delete commits (``ConversationService.finalize_staged_conversation_delete``).

Every hook's failure is logged and swallowed: a follower never changes what
the turn, the answer or the delete does.
"""
from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from cowork.common.event_clock import event_at_ms
from cowork.common.logger import log_context
from cowork.streaming.liveness import MODEL_WAIT_PHASE
from cowork.streaming.records import REASON_TO_TYPE
from cowork.streaming.sse import SseFrame, parse_sse_frame, sse_frame

if TYPE_CHECKING:
    from cowork.streaming.registry import TurnLifecycle

logger = logging.getLogger(__name__)

__all__ = [
    "ANSWER_SOURCE_HEADER",
    "ANSWER_SOURCE_INBOX",
    "ASK_USER_EXTENDED_EVENT",
    "AnswerNote",
    "TurnContext",
    "TurnEnding",
    "TurnObservation",
    "TurnObserver",
    "TurnOutcome",
    "TurnPicksChange",
    "clear_hooks",
    "extend_live_frame",
    "note_answer",
    "note_conversation_deleted",
    "note_turn_picks",
    "observe_turn",
    "register_answer_hook",
    "register_conversation_deleted_hook",
    "register_turn_observer_factory",
    "register_turn_picks_hook",
    "turn_ending",
    "unregister_answer_hook",
    "unregister_conversation_deleted_hook",
    "unregister_turn_observer_factory",
    "unregister_turn_picks_hook",
]

#: The header a view sends with an answer to name where the person answered.
#: Mirrored in cowork, which sends it from the Inbox list and the work
#: item's page. Any other value, or none, records the agent's own tab.
ANSWER_SOURCE_HEADER = "X-Cowork-Answer-Source"
ANSWER_SOURCE_INBOX = "inbox"

#: The live-only frame that tells the app a waiting question got more time.
#: Mirrored in cowork's stream reader, which resets its idle window on it.
ASK_USER_EXTENDED_EVENT = "response.ask_user_extended"

# preview_checker.ARTIFACT_CHECK_EVENT, restated because that module imports
# the whole anton harness. tests/test_turn_observers.py pins the two together.
_ARTIFACT_CHECK_EVENT = "response.artifact_check"

#: How long a turn's start waits for its observer factories, which may wait
#: for a database reader, before the turn runs unobserved.
OBSERVER_BUILD_TIMEOUT_SECONDS = 2.0


class TurnContext(BaseModel):
    """The turn a factory is asked to observe."""

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    # The conversation's message count when the turn started; a turn delete
    # makes the next turn reuse it.
    turn_id: int
    # A new uuid4 for every turn, never reused (RunIdentity.run_id).
    run_id: str
    interactive: bool
    # The harness the request picked (TurnLifecycle.harness). A turn's
    # response.created can name another, such as Cowork's direct answer.
    harness: str | None
    user_id: str | None
    org_id: str | None


#: "shutdown" is the server's own shutdown or restart; "interrupted" covers the
#: idle watchdog and a UI stall; "discarded" is a turn or chat delete, which
#: writes no terminal record, or a start the registry refused after its
#: observers were built, which never ran.
TurnEnding = Literal["completed", "cancelled", "error", "shutdown", "interrupted", "discarded"]


class TurnOutcome(BaseModel):
    """How a turn ended, handed to each of its observers once."""

    model_config = ConfigDict(frozen=True)

    ending: TurnEnding


class TurnObserver(Protocol):
    """What a factory returns for a turn it follows. Both calls run on the
    event loop and must return at once without raising. ``frame_types`` names
    the frames ``on_frame`` gets; the others are never parsed for it."""

    frame_types: frozenset[str]

    def on_frame(self, *, event_type: str, data: dict[str, Any]) -> None: ...

    def on_end(self, *, outcome: TurnOutcome) -> None: ...


class AnswerNote(BaseModel):
    """An answer that reached a waiting question. Never holds the typed text,
    only its length."""

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    question_id: str
    answered_in: Literal["inbox", "tab"]
    # len(text) when the person typed an answer, else None.
    answer_chars: int | None
    values: list[str]


class TurnPicksChange(BaseModel):
    """A send that saved a model or effort pick other than the
    conversation's. None stands for Model Router or the default effort."""

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    # The harness the send runs on, as its turn's TurnContext.harness names
    # it: the request's pick when that names a registered harness, else the
    # account's default. The conversation saves every send's picks, whichever
    # harness the send runs on.
    harness: str
    from_model: str | None
    to_model: str | None
    model_changed: bool
    from_effort: str | None
    to_effort: str | None
    effort_changed: bool


TurnObserverFactory = Callable[[TurnContext], "TurnObserver | None"]

_factories: list[TurnObserverFactory] = []
_answer_hooks: list[Callable[[AnswerNote], None]] = []
_picks_hooks: list[Callable[[TurnPicksChange], None]] = []
_deleted_hooks: list[Callable[[str], None]] = []


def _add(*, hooks: list[Any], hook: Any) -> None:
    """Register ``hook`` once: registering an equal one again changes nothing,
    so a bound method registered twice is still called once."""
    if hook not in hooks:
        hooks.append(hook)


def _remove(*, hooks: list[Any], hook: Any) -> None:
    if hook in hooks:
        hooks.remove(hook)


def register_turn_observer_factory(*, factory: TurnObserverFactory) -> None:
    """Ask ``factory`` about every turn RunRegistry.start starts. It runs on
    a worker thread, so it may read the database; None skips the turn."""
    _add(hooks=_factories, hook=factory)


def register_answer_hook(*, hook: Callable[[AnswerNote], None]) -> None:
    """Call ``hook`` on the event loop for every answer a waiting question
    accepts, right after the broker accepts it."""
    _add(hooks=_answer_hooks, hook=hook)


def register_turn_picks_hook(*, hook: Callable[[TurnPicksChange], None]) -> None:
    """Call ``hook`` for every interactive, unscheduled send that changed the
    conversation's picks, after the change commits."""
    _add(hooks=_picks_hooks, hook=hook)


def register_conversation_deleted_hook(*, hook: Callable[[str], None]) -> None:
    """Call ``hook`` with the id of each deleted conversation, after its
    delete commits, on the thread that deleted it."""
    _add(hooks=_deleted_hooks, hook=hook)


def unregister_turn_observer_factory(*, factory: TurnObserverFactory) -> None:
    """Stop asking ``factory`` about new turns. A turn it already observes keeps its observer to the end."""
    _remove(hooks=_factories, hook=factory)


def unregister_answer_hook(*, hook: Callable[[AnswerNote], None]) -> None:
    _remove(hooks=_answer_hooks, hook=hook)


def unregister_turn_picks_hook(*, hook: Callable[[TurnPicksChange], None]) -> None:
    _remove(hooks=_picks_hooks, hook=hook)


def unregister_conversation_deleted_hook(*, hook: Callable[[str], None]) -> None:
    _remove(hooks=_deleted_hooks, hook=hook)


def clear_hooks() -> None:
    """Forget every registered factory and hook. For tests: the lists are
    process globals."""
    _factories.clear()
    _answer_hooks.clear()
    _picks_hooks.clear()
    _deleted_hooks.clear()


def note_answer(*, note: AnswerNote) -> None:
    """Hand an accepted answer to every answer hook."""
    for hook in tuple(_answer_hooks):
        try:
            hook(note)
        except Exception:
            logger.exception(
                "An answer hook failed.",
                extra={"event": "answer_hook_failed", **log_context(conversation_id=note.conversation_id)},
            )


def note_turn_picks(*, change: TurnPicksChange) -> None:
    """Hand a saved picks change to every picks hook."""
    for hook in tuple(_picks_hooks):
        try:
            hook(change)
        except Exception:
            logger.exception(
                "A turn picks hook failed.",
                extra={"event": "turn_picks_hook_failed", **log_context(conversation_id=change.conversation_id)},
            )


def note_conversation_deleted(*, conversation_id: str) -> None:
    """Hand a deleted conversation's id to every conversation deleted hook."""
    for hook in tuple(_deleted_hooks):
        try:
            hook(conversation_id)
        except Exception:
            logger.exception(
                "A conversation deleted hook failed.",
                extra={"event": "conversation_deleted_hook_failed", **log_context(conversation_id=conversation_id)},
            )


def turn_ending(*, terminal_reason: str | None, lifecycle: TurnLifecycle) -> TurnEnding:
    """How a turn ended, from its stream's terminal record and its flags.

    A delete wins: the turn's rows are gone, and its producer writes no
    terminal record. A shutdown comes next, when the turn's record is an
    Interrupted one (``interrupted`` or ``restart``) or missing, since the
    producer the shutdown cancels writes one or the other. Otherwise the
    producer's own terminal record decides, since a watchdog or shutdown
    flag set while the turn finished its save does not undo that save. With
    no terminal record, the flags say why the task ended: the watchdog and a
    UI stall interrupt it, and a Stop cancels it. A turn that ended with none
    of these left its stream open, which only a failure does.
    """
    if lifecycle.discarded:
        return "discarded"
    if lifecycle.shutting_down and terminal_reason in (None, "interrupted", "restart"):
        return "shutdown"
    if terminal_reason is not None:
        return _ENDING_BY_REASON[terminal_reason]
    if lifecycle.timed_out or lifecycle.stalled:
        return "interrupted"
    if lifecycle.cancel_requested:
        return "cancelled"
    return "error"


# A restart's terminal record is an Interrupted record (records.REASON_TO_TYPE).
_ENDING_BY_REASON: dict[str, TurnEnding] = {
    "completed": "completed",
    "cancelled": "cancelled",
    "error": "error",
    "interrupted": "interrupted",
    "restart": "interrupted",
}


def _live_only(*, frame: SseFrame) -> bool:
    """A frame that only keeps the app's idle window open or asks its preview
    a question: the model-wait ticker's and the preview checker's."""
    if frame.event_type == _ARTIFACT_CHECK_EVENT:
        return True
    return frame.event_type == "response.in_progress" and frame.data.get("phase") == MODEL_WAIT_PHASE


class TurnObservation:
    """The observers of one turn. RunRegistry.start feeds it each record the
    turn's buffer writes and ends it from the task's done callback."""

    def __init__(self, *, context: TurnContext, observers: list[TurnObserver]) -> None:
        self.context = context
        self._observers = observers
        self._frame_types = frozenset().union(*(observer.frame_types for observer in observers))
        self._terminal_reason: str | None = None
        self._ended = False

    def record(self, *, type_: str, data: dict) -> None:
        """One record the buffer wrote. An SSE frame of a type an observer
        names goes to that observer, parsed; the terminal record is kept for
        ``end``. A record written after the end, such as the shutdown seal,
        goes nowhere."""
        if self._ended:
            return
        if type_ != "sse":
            reason = data.get("reason")
            if self._terminal_reason is None and isinstance(reason, str) and REASON_TO_TYPE.get(reason) == type_:
                self._terminal_reason = reason
            return
        frame = parse_sse_frame(frame=data.get("sse"), event_types=self._frame_types)
        if frame is None or _live_only(frame=frame):
            return
        for observer in self._observers:
            if frame.event_type not in observer.frame_types:
                continue
            try:
                observer.on_frame(event_type=frame.event_type, data=frame.data)
            except Exception:
                logger.exception(
                    "A turn observer failed on a frame.",
                    extra={"event": "turn_observer_failed", **log_context(conversation_id=self.context.conversation_id)},
                )

    def end(self, *, lifecycle: TurnLifecycle) -> None:
        """Tell each observer once how the turn ended."""
        ending = turn_ending(terminal_reason=self._terminal_reason, lifecycle=lifecycle)
        self._finish(outcome=TurnOutcome(ending=ending))

    def drop(self) -> None:
        """End the observation of a turn whose start the registry refused, or
        a caller cancelled, after its factories built the observers. The turn
        never ran, so each observer gets no frame and one ``discarded``
        ending, which lets it release what its factory took."""
        self._finish(outcome=TurnOutcome(ending="discarded"))

    def _finish(self, *, outcome: TurnOutcome) -> None:
        if self._ended:
            return
        self._ended = True
        for observer in self._observers:
            try:
                observer.on_end(outcome=outcome)
            except Exception:
                logger.exception(
                    "A turn observer failed on the turn's end.",
                    extra={"event": "turn_observer_failed", **log_context(conversation_id=self.context.conversation_id)},
                )


def _build_observers(*, context: TurnContext) -> list[TurnObserver]:
    """Each factory's observer of the turn. Runs on a worker thread. A
    factory that raises is logged and skipped."""
    observers: list[TurnObserver] = []
    for factory in tuple(_factories):
        try:
            observer = factory(context)
        except Exception:
            logger.exception(
                "A turn observer factory failed; the turn runs without its observer.",
                extra={"event": "turn_observer_factory_failed", **log_context(conversation_id=context.conversation_id)},
            )
            continue
        if observer is not None:
            observers.append(observer)
    return observers


async def observe_turn(*, context: TurnContext) -> TurnObservation | None:
    """The observation of a turn about to start, or None when no factory
    follows it. Asks the factories on a worker thread, since they may read
    the database; with none registered, or for a turn no person runs, it
    makes no thread hop.

    The start waits for the factories for up to
    ``OBSERVER_BUILD_TIMEOUT_SECONDS``, then runs its turn unobserved. A
    start cancelled while the factories run never starts its turn. Either
    way the factories still finish on their thread, and what they built is
    then dropped (``TurnObservation.drop``), so no observer misses its end.
    """
    if not _factories or not context.interactive:
        return None
    build = asyncio.ensure_future(asyncio.to_thread(_build_observers, context=context))
    try:
        observers = await asyncio.wait_for(asyncio.shield(build), timeout=OBSERVER_BUILD_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        build.add_done_callback(partial(_drop_built, context=context))
        raise
    except TimeoutError:
        build.add_done_callback(partial(_drop_built, context=context))
        logger.warning(
            "A turn's observers took too long to build; the turn runs without them.",
            extra={"event": "turn_observer_build_timed_out", **log_context(conversation_id=context.conversation_id)},
        )
        return None
    if not observers:
        return None
    return TurnObservation(context=context, observers=observers)


def _drop_built(build: asyncio.Future, *, context: TurnContext) -> None:
    """Done callback of a cancelled start's factories: drop the observers they built."""
    if build.cancelled() or build.exception() is not None:
        return
    TurnObservation(context=context, observers=build.result()).drop()


class _AskUserExtendedFrame(BaseModel):
    """The data of a ``response.ask_user_extended`` frame."""

    type: Literal["response.ask_user_extended"] = ASK_USER_EXTENDED_EVENT
    question_id: str
    # Seconds from now to the question's new deadline.
    timeout_s: int
    expires_at: datetime
    at_ms: int


async def extend_live_frame(
    *, conversation_id: str, question_id: str, seconds_left: float, expires_at: datetime,
) -> None:
    """Tell the app tailing the conversation's turn that a waiting question
    got more time: ``seconds_left`` to its new deadline, rounded up to whole
    seconds as ``response.ask_user``'s ``timeout_s``, and that deadline as
    ``expires_at``.

    Appends the frame straight to the running turn's buffer, never through
    the formatter's ``event_sink``, so the chat's saved events never hold it,
    as the model-wait ticker's frames (liveness.py). Does nothing when the
    conversation has no turn still answering. The frame only keeps the app's
    idle window open, so a failed write is logged and the extension stands.
    """
    from cowork.streaming.registry import registry

    handle = registry.get(conversation_id)
    if handle is None or not handle.is_answering:
        return
    frame = _AskUserExtendedFrame(
        question_id=question_id, timeout_s=math.ceil(seconds_left), expires_at=expires_at, at_ms=event_at_ms(),
    )
    try:
        await handle.buffer.append("sse", {"sse": sse_frame(ASK_USER_EXTENDED_EVENT, frame.model_dump(mode="json"))})
    except Exception:
        logger.warning(
            "Could not tell the app a question got more time.",
            exc_info=True,
            extra={"event": "ask_user_extended_frame_failed", **log_context(conversation_id=conversation_id)},
        )
