"""Cowork's Elicitor: open a future, wait for the HTTP answer, close.

It does not publish the question -- anton's ``elicit()`` emits
``StreamAskUser`` through the session emitter, which the stream formatter
turns into an SSE record. And it does not clean up: ``elicit()`` pairs
``begin`` with ``end`` in a ``finally``, so every early exit is covered
without this class duplicating the logic.

The wait ends at the question's wall-clock deadline in the broker, or
sooner on the loop clock when the wall clock was set back, and More time
can move both (AnswerBroker.extend) while this waits.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from anton.core.interaction.elicit import AskAnswer, AskRequest

from cowork.streaming.answers import AnswerBroker, AnswerPayload

logger = logging.getLogger(__name__)

__all__ = ["DEFAULT_TIMEOUT_S", "CoworkElicitor", "RemoteAskRequest"]

# Long enough for a real decision, short enough that a forgotten card returns
# the model to work. dispatch_tool is not wrapped in wait_for, and the turn's
# idle watchdog counts a waiting question as progress until its deadline
# (RunRegistry._run_bounded), so this deadline, moved by More time, is the
# only bound. Named so the harness's call site does not have to restate it:
# one number, one place.
DEFAULT_TIMEOUT_S = 300

# The longest the wait sleeps before it reads the wall clock again. The loop's
# timer runs on a clock that stops while the machine sleeps, so a deadline that
# passed during a sleep ends the wait within this many seconds of the wake.
_WALL_CLOCK_CHECK_S = 5.0


@dataclass(frozen=True, slots=True)
class RemoteAskRequest(AskRequest):
    """A relayed card can carry a summary even on older server-side Anton versions."""

    summary: str = ""


class CoworkElicitor:
    """Surfaces questions as inline cards in the cowork chat."""

    answer_hint = (
        "The user sees the options as clickable buttons and may also type a "
        "free-form answer, or skip the question entirely."
    )

    def __init__(
        self,
        conversation_id: str,
        broker: AnswerBroker,
        *,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        supported_kinds: tuple[str, ...] = ("choice",),
    ) -> None:
        self._conversation_id = conversation_id
        self._broker = broker
        self.timeout_s = timeout_s
        # anton reads this off the instance when it registers the session's
        # tools and before it shows each card. No file-browser widget yet, so
        # path questions stay CLI-only and select_path keeps degrading to
        # picker_unavailable here.
        self.supported_kinds = supported_kinds

    def _timeout_for(self, *, request: AskRequest) -> float:
        return request.timeout_s if request.timeout_s is not None else self.timeout_s

    async def begin(self, question_id: str, request: AskRequest) -> None:
        # Opening starts the question's clock, before the card is published.
        self._broker.open(self._conversation_id, question_id, request, timeout_s=self._timeout_for(request=request))

    async def ask(self, question_id: str, request: AskRequest) -> AskAnswer:
        future = self._broker.open(
            self._conversation_id, question_id, request, timeout_s=self._timeout_for(request=request),
        )
        payload = await self._wait(question_id=question_id, future=future)
        if payload is None:
            logger.info("Question %s timed out.", question_id)
            return AskAnswer(status="timeout")

        if payload.skipped:
            return AskAnswer(status="cancelled")
        return AskAnswer(status="answered", values=payload.values, text=payload.text)

    async def _wait(self, *, question_id: str, future: asyncio.Future) -> AnswerPayload | None:
        """The submitted answer, or None once the question's time was up
        with none.

        Waits toward the end of the wait as it stands, in slices of at most
        ``_WALL_CLOCK_CHECK_S``, then reads it again: More time may have
        moved it meanwhile, the machine may have slept, and the wall clock
        may have been set back, which the loop-clock bound covers. The read and the
        settle run with no ``await`` between them, so an answer or More time
        lands either before that decision, and counts, or on a settled
        question, and is refused. The future is shielded: a timed-out wait
        must not cancel the future the broker owns.
        """
        while True:
            remaining = self._broker.seconds_left(conversation_id=self._conversation_id, question_id=question_id)
            timeout = None if remaining is None else min(remaining, _WALL_CLOCK_CHECK_S)
            try:
                return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
            except TimeoutError:
                pass
            if future.done():
                # Answered after the timer fired but before this ran.
                return future.result()
            if self._broker.expire(conversation_id=self._conversation_id, question_id=question_id):
                return None

    async def end(self, question_id: str) -> None:
        self._broker.close(self._conversation_id, question_id)
