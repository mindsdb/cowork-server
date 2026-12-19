"""Structured agent questions. Answers never grant command permissions."""
from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, model_validator

from cowork.coding.input_request import InputRequest

logger = logging.getLogger(__name__)

AnswerText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8_000)]


class QuestionOption(BaseModel):
    label: str = Field(min_length=1, max_length=512)
    description: str = Field(default="", max_length=4_000)


class AgentQuestion(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    header: str = Field(default="Question", max_length=256)
    question: str = Field(min_length=1, max_length=8_000)
    options: list[QuestionOption] | None = Field(default=None, max_length=12)
    isOther: bool = True
    isSecret: bool = False


class PendingQuestion(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    questions: list[AgentQuestion] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def unique_ids(self) -> PendingQuestion:
        if len({question.id for question in self.questions}) != len(self.questions):
            raise ValueError("Question identifiers must be unique")
        return self


class QuestionResponse(BaseModel):
    answers: dict[str, list[AnswerText]] = Field(max_length=3)

    def validate_for(self, pending: PendingQuestion) -> None:
        if set(self.answers) != {question.id for question in pending.questions}:
            raise ValueError("Answer each question before continuing")
        for question in pending.questions:
            values = self.answers[question.id]
            # Codex questions are single-choice, with an optional free-text answer.
            if len(values) != 1:
                raise ValueError("Choose one answer for each question")
            if question.options and not question.isOther and not question.isSecret and values[0] not in {option.label for option in question.options}:
                raise ValueError("Choose one of the offered answers")

    def engine_payload(self) -> dict:
        return {"answers": {key: {"answers": values} for key, values in self.answers.items()}}


@dataclass
class _Waiter:
    session_id: str
    pending: PendingQuestion
    withdrawn: threading.Event | None
    future: Future[dict] = field(default_factory=Future)
    timer: threading.Timer | None = None
    closed: bool = False


class QuestionBroker:
    """Own one open question per task until it is answered, canceled, or its timer ends it.

    ``on_close`` takes the task, its question, the answer or None, and whether
    this broker's own timer ended the question.
    """

    def __init__(
        self,
        on_open: Callable[[str, PendingQuestion], None],
        on_close: Callable[[str, PendingQuestion, QuestionResponse | None, bool], None],
        timeout: float = 3600,
    ) -> None:
        self._on_open, self._on_close = on_open, on_close
        self._timeout = timeout
        self._lock = threading.RLock()
        self._waiters: dict[str, _Waiter] = {}

    @property
    def timeout(self) -> float:
        """Seconds an open question waits before it is canceled with no answer."""
        return self._timeout

    def request(self, session_id: str, params: dict) -> dict:
        return self.begin_request(session_id, params).future.result()

    def begin_request(
        self, session_id: str, params: dict, *, withdrawn: threading.Event | None = None,
    ) -> InputRequest[dict]:
        if withdrawn is not None and withdrawn.is_set():
            return InputRequest.answered(result={"answers": {}})
        pending = PendingQuestion.model_validate({"questions": params.get("questions")})
        waiter = _Waiter(session_id, pending, withdrawn)
        with self._lock:
            if session_id in self._waiters:
                return InputRequest.answered(result={"answers": {}})
            self._waiters[session_id] = waiter
            try:
                # Open and cancel are serialized; cancellation cannot miss a
                # waiter whose pending state has not yet been persisted.
                self._on_open(session_id, pending)
            except Exception:
                if self._waiters.get(session_id) is waiter:
                    del self._waiters[session_id]
                raise
            if not waiter.closed:
                waiter.timer = threading.Timer(self._timeout, self._expire, args=(waiter,))
                waiter.timer.daemon = True
                try:
                    waiter.timer.start()
                except Exception:
                    self._close(waiter=waiter, response=None)
                    raise
        cancel = partial(self._close, waiter=waiter, response=None)
        return InputRequest(future=waiter.future, abandon=cancel, withdraw=cancel)

    def resolve(self, session_id: str, question_id: str, response: QuestionResponse) -> None:
        with self._lock:
            waiter = self._waiters.get(session_id)
        if waiter is None or waiter.pending.id != question_id:
            raise KeyError("This question is no longer waiting for an answer")
        self._close(waiter=waiter, response=response)

    def is_waiting(self, *, session_id: str, question_id: str) -> bool:
        """Whether the task's open question is ``question_id`` and still takes an answer."""
        with self._lock:
            waiter = self._waiters.get(session_id)
            return waiter is not None and waiter.pending.id == question_id and not waiter.closed

    def _close(self, *, waiter: _Waiter, response: QuestionResponse | None, expired: bool = False) -> None:
        with self._lock:
            if self._waiters.get(waiter.session_id) is not waiter or waiter.closed:
                if response is not None:
                    raise KeyError("This question is no longer waiting for an answer")
                return
            if response is not None:
                if waiter.withdrawn is not None and waiter.withdrawn.is_set():
                    raise KeyError("This question is no longer waiting for an answer")
                response.validate_for(waiter.pending)
            waiter.closed = True
            if waiter.timer is not None:
                waiter.timer.cancel()
        payload = {"answers": {}}
        try:
            self._on_close(waiter.session_id, waiter.pending, response, expired)
            if response is not None:
                payload = response.engine_payload()
        finally:
            with self._lock:
                del self._waiters[waiter.session_id]
            waiter.future.set_result(payload)

    def _expire(self, waiter: _Waiter) -> None:
        try:
            self._close(waiter=waiter, response=None, expired=True)
        except Exception:
            logger.exception("Could not record expired question %s in task %s", waiter.pending.id, waiter.session_id)

    def cancel_session(self, session_id: str) -> None:
        with self._lock:
            waiter = self._waiters.get(session_id)
        if waiter is not None:
            self._close(waiter=waiter, response=None)
