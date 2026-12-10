"""Pending-question registry: where a blocked turn waits for an answer.

A separate object rather than a field on ``RunHandle`` for a practical
reason: ``registry.start()`` builds the producer coroutine before the
``RunHandle`` exists, so the coroutine cannot reach it. Keying by
``conversation_id`` sidesteps the ordering problem and keeps this testable on
its own.

Single-instance by design, exactly like ``RunRegistry`` and the
``FileStreamBuffer`` next to it — one cowork-server process per user, so an
in-memory ``asyncio.Future`` is sufficient: the POST carrying the answer
reaches the same process that holds the run by construction. A future reader
should not mistake this for an oversight that needs to become a database
table or a cross-process queue.

Each question has a deadline in UTC wall-clock time, the one the Factory
ask's ``expires_at`` names, which the elicitor waits until. More time moves
it (``extend``). The loop clock stops while the machine sleeps and the wall
clock does not, so a wall-clock deadline is the one that still ends the wait
when the ask says it ends. The wall clock can also be set back, which the
loop clock never is, so the wait is bounded on the loop clock too: it ends
when either clock says the granted time is up. The elicitor settles the
question once that time is up, and so does an answer that comes later, and
a settled question takes no answer and no more time. Every call here runs
on the event loop, so a decision made with no ``await`` in it is atomic
against every other call.

A closed question leaves a tombstone, so a second answer that lands after
anton closed the question is told it came too late (409), not that the
question never existed (404). ``discard`` and ``reset`` clear them.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from anton.core.interaction.elicit import AskRequest

logger = logging.getLogger(__name__)

__all__ = ["AnswerBroker", "AnswerPayload", "ExtendResult", "SubmitResult", "broker"]

# How a closed question's tombstone answers More time. A submit to either
# gets ALREADY_ANSWERED.
_ClosedAs = Literal["already_answered", "expired"]

# The most tombstones kept, oldest dropped first. A late answer to a question
# this far back gets 404 instead of 409.
_TOMBSTONE_LIMIT = 1024


class SubmitResult(Enum):
    """Why a submit was accepted or not. Three states, not a bool: the
    endpoint has to tell "unknown question" (404) from "already answered"
    (409) from "not one of the options" (400), and those are three different
    situations for the frontend."""

    ACCEPTED = "accepted"
    NOT_FOUND = "not_found"
    ALREADY_ANSWERED = "already_answered"
    INVALID_OPTION = "invalid_option"


class AnswerPayload(BaseModel):
    """An answer to a waiting question: the options the person picked, the
    text they typed, or a skip. The answer route builds it, the broker checks
    it against the question, and the elicitor hands it to anton."""

    model_config = ConfigDict(frozen=True)

    values: tuple[str, ...] = ()
    text: str = ""
    skipped: bool = False


class ExtendResult(BaseModel):
    """What More time did to a question's wait.

    ``deadline_wall`` is the question's new wall-clock deadline in UTC, set
    only when the extension was accepted. It is the deadline the elicitor
    waits until (``AnswerBroker.deadline``), so the elicitor stops waiting
    then, a sleep of the machine included.
    """

    model_config = ConfigDict(frozen=True)

    status: Literal["accepted", "not_found", "already_answered", "expired"]
    deadline_wall: datetime | None = None


@dataclass
class _Pending:
    """One open question: the future its answer resolves, plus the request.

    The request is not a convenience — it is the *only* record of what was
    offered, and ``submit`` needs it to check an incoming answer against the
    declared contract (which options, how many of them, whether free text was
    invited). Without it the HTTP path would accept any shape and the model
    would receive an answer to a question it did not ask.

    ``deadline`` is the UTC wall-clock time the wait ends at, None until an
    ``open`` names a timeout. ``opened_at`` is the loop-clock time of that
    open, and ``granted_s`` the seconds granted since, the timeout plus each
    More time: the wait's bound on the loop clock. ``settled`` is set once
    the wait ended unanswered.
    """

    future: asyncio.Future
    request: "AskRequest"
    deadline: datetime | None = None
    opened_at: float = 0.0
    granted_s: float = 0.0
    settled: bool = False

    def start_clock(self, *, timeout_s: float) -> None:
        self.deadline = _wall_now() + timedelta(seconds=timeout_s)
        self.opened_at = self.future.get_loop().time()
        self.granted_s = timeout_s

    def seconds_left(self) -> float | None:
        """Seconds until the wait ends, by whichever clock ends it first, or
        None with no clock. Below zero once it has ended."""
        if self.deadline is None:
            return None
        wall = (self.deadline - _wall_now()).total_seconds()
        loop = self.opened_at + self.granted_s - self.future.get_loop().time()
        return min(wall, loop)

    def waits(self) -> bool:
        """Whether the question still waits for an answer, with time left."""
        left = self.seconds_left()
        return not self.settled and not self.future.done() and left is not None and left > 0


def _wall_now() -> datetime:
    """The wall clock every deadline here is read against."""
    return datetime.now(timezone.utc)


class AnswerBroker:
    """Process-wide map of questions awaiting an answer."""

    def __init__(self) -> None:
        self._pending: dict[tuple[str, str], _Pending] = {}
        self._tombstones: dict[tuple[str, str], _ClosedAs] = {}

    def open(
        self, conversation_id: str, question_id: str, request: "AskRequest", *, timeout_s: float | None = None,
    ) -> asyncio.Future:
        """Register *question_id* and return the future its answer resolves.

        Idempotent: a second call for the same key returns the same future
        rather than orphaning the first. ``elicit()`` calls ``begin()`` before
        publishing and the elicitor's ``ask()`` needs the same future, so both
        come through here.

        The request is stored alongside so ``submit`` can check the answer
        against the options that were actually offered. ``timeout_s`` starts
        the question's clock: the first open that names one sets the
        deadline, and a later one leaves it where it is.
        """
        key = (conversation_id, question_id)
        loop = asyncio.get_running_loop()
        existing = self._pending.get(key)
        if existing is not None:
            # Unconditional, including an already-resolved future: the
            # invariant "one question_id, one future" is simpler to reason
            # about than "one, unless it was answered". Replacing a resolved
            # entry would make a duplicate submit look like a fresh one and
            # return 200 where the client expects 409.
            if existing.deadline is None and timeout_s is not None:
                existing.start_clock(timeout_s=timeout_s)
            return existing.future
        # A question id can repeat (a held write asks again under its old
        # id); the new question is open, whatever the old one's tombstone said.
        self._tombstones.pop(key, None)
        future: asyncio.Future = loop.create_future()
        pending = _Pending(future=future, request=request)
        if timeout_s is not None:
            pending.start_clock(timeout_s=timeout_s)
        self._pending[key] = pending
        return future

    def submit(self, conversation_id: str, question_id: str, answer: AnswerPayload) -> SubmitResult:
        """Resolve the question's future with *answer*, if it fits the offer.

        Validation lives here rather than in the endpoint on purpose: the
        request is only reachable from this side, and a second caller (a future
        transport, a test harness) must not be able to route around the rule.

        A question whose wait timed out (settled) or that anton already
        closed (a tombstone) is ALREADY_ANSWERED: the model has moved on, and
        an answer accepted now would never reach it. So is one whose time is
        up that its elicitor has not settled yet, as in the seconds after the
        machine wakes from a sleep past the deadline: the submit settles it,
        as More time already refuses it.
        """
        key = (conversation_id, question_id)
        pending = self._pending.get(key)
        if pending is None:
            return SubmitResult.ALREADY_ANSWERED if key in self._tombstones else SubmitResult.NOT_FOUND
        if pending.settled or pending.future.done():
            return SubmitResult.ALREADY_ANSWERED
        left = pending.seconds_left()
        if left is not None and left <= 0:
            pending.settled = True
            return SubmitResult.ALREADY_ANSWERED

        if not answer.skipped:
            rejection = self._violation(pending.request, answer)
            if rejection is not None:
                logger.info(
                    "Rejected answer for question %s on conversation %s: %s",
                    question_id, conversation_id, rejection,
                )
                return SubmitResult.INVALID_OPTION

        pending.future.set_result(answer)
        return SubmitResult.ACCEPTED

    def deadline(self, *, conversation_id: str, question_id: str) -> datetime | None:
        """The UTC wall-clock time the question's wait ends at, or None for a
        question that is not open or has no clock."""
        pending = self._pending.get((conversation_id, question_id))
        return None if pending is None else pending.deadline

    def seconds_left(self, *, conversation_id: str, question_id: str) -> float | None:
        """Seconds from now to the end of the question's wait, by whichever
        clock ends it first, never below zero, or None for a question that is
        not open or has no clock."""
        pending = self._pending.get((conversation_id, question_id))
        left = None if pending is None else pending.seconds_left()
        return None if left is None else max(left, 0.0)

    def expire(self, *, conversation_id: str, question_id: str) -> bool:
        """Settle the question once its time is up. For the waiting
        elicitor, after its wait timed out.

        True when the wait is over unanswered: the question is now settled,
        or is gone. False when More time moved the deadline past now, so the
        wait goes on.
        """
        pending = self._pending.get((conversation_id, question_id))
        if pending is None:
            return True
        left = pending.seconds_left()
        if left is not None and left > 0:
            return False
        pending.settled = True
        return True

    def extend(self, *, conversation_id: str, question_id: str, seconds: float) -> ExtendResult:
        """Move a waiting question's deadline ``seconds`` later, on both clocks.

        Refused for a question that was answered, that settled, whose time
        is up (its elicitor is about to settle it), or that has no clock to
        move. With no cap: each call adds ``seconds``.
        """
        if seconds <= 0:
            raise ValueError(f"seconds must be positive, got {seconds}")
        key = (conversation_id, question_id)
        pending = self._pending.get(key)
        if pending is None:
            return ExtendResult(status=self._tombstones.get(key, "not_found"))
        if pending.future.done():
            return ExtendResult(status="already_answered")
        left = pending.seconds_left()
        if left is None or pending.deadline is None:
            return ExtendResult(status="not_found")
        if pending.settled or left <= 0:
            return ExtendResult(status="expired")
        pending.deadline += timedelta(seconds=seconds)
        pending.granted_s += seconds
        return ExtendResult(status="accepted", deadline_wall=pending.deadline)

    def awaits_answer(self, *, conversation_id: str) -> bool:
        """Whether a question of the conversation waits for an answer with
        time still left on both clocks. The idle watchdog counts that wait as
        progress."""
        return any(
            cid == conversation_id and pending.waits()
            for (cid, _question_id), pending in self._pending.items()
        )

    @staticmethod
    def _violation(request: "AskRequest", answer: AnswerPayload) -> str | None:
        """Why *answer* does not fit *request*, or None if it does.

        Rejects rather than truncates. ``CLIElicitor`` truncates a
        multi-selection down to one because a human typed it at a terminal and
        the intent is recoverable; the HTTP caller is a GUI that rendered this
        exact card, so a shape it never offered is a frontend bug and silently
        altering the answer would hide it. All three shapes map onto the
        spec's ``invalid_option``, since from the model's side they are the
        same failure: an answer that was not on the menu.
        """
        values = answer.values
        if values:
            offered = {option.value for option in request.options}
            unknown = sorted(set(values) - offered)
            if unknown:
                return f"values {unknown} were never offered"
            if len(set(values)) != len(values):
                return "values contains duplicates"
            if request.select == "one" and len(values) > 1:
                return f"{len(values)} values for a single-choice question"
        if answer.text and not request.allow_custom:
            return "free-form text for a question that does not allow it"
        return None

    def close(self, conversation_id: str, question_id: str) -> None:
        """Drop the entry and leave its tombstone. Idempotent: the owning
        ``elicit()`` calls this in a ``finally``, which can run after a
        submit or without one."""
        key = (conversation_id, question_id)
        pending = self._pending.pop(key, None)
        if pending is None:
            return
        answered = pending.future.done() and not pending.future.cancelled()
        self._tombstones[key] = "already_answered" if answered else "expired"
        while len(self._tombstones) > _TOMBSTONE_LIMIT:
            del self._tombstones[next(iter(self._tombstones))]
        if not pending.future.done():
            pending.future.cancel()

    def discard(self, *, conversation_id: str) -> None:
        """Forget the conversation's questions: its turn or the chat was
        deleted (RunRegistry.discard). An open question closes unanswered,
        leaving no tombstone, and the closed ones' tombstones go."""
        for key in [key for key in self._pending if key[0] == conversation_id]:
            pending = self._pending.pop(key)
            if not pending.future.done():
                pending.future.cancel()
        for key in [key for key in self._tombstones if key[0] == conversation_id]:
            del self._tombstones[key]

    def reset(self) -> None:
        """Drop every entry, cancelling any future still unresolved, and
        every tombstone.

        For tests: this object is a process global, so a question opened by one
        test would otherwise stay answerable in the next. Cancelling (rather
        than just clearing) keeps the ``close()`` invariant — an entry never
        leaves this map with a live future nobody will ever resolve.
        """
        for key in list(self._pending):
            self.close(*key)
        self._tombstones.clear()


# Single global instance per server process, mirroring streaming.registry.
broker: AnswerBroker = AnswerBroker()
