from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Event

from cowork.coding.approvals import (
    MCP_ELICITATION_METHOD, PERMISSIONS_METHOD, ApprovalBroker, engine_reply, is_mcp_tool_approval,
)
from cowork.coding.control_errors import CardNoLongerPending
from cowork.coding.input_request import InputRequest
from cowork.coding.contracts import (
    ANSWER_NEEDED, QUESTION_CANCELLED, YOUR_ANSWERS, CodingEvent, CodingSession, EventType, QuestionRecordData,
    SessionStatus,
)
from cowork.coding.questions import PendingQuestion, QuestionBroker, QuestionResponse

USER_INPUT_METHOD = "item/tool/requestUserInput"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalEngineRequests:
    """Route one local task's user input and security approvals."""

    session_id: str
    approvals: ApprovalBroker
    questions: QuestionBroker

    def begin(
        self, method: str, params: dict | None, *, withdrawn: Event | None = None,
    ) -> InputRequest[dict]:
        if method == USER_INPUT_METHOD:
            return self.questions.begin_request(self.session_id, params or {}, withdrawn=withdrawn)
        if method in {MCP_ELICITATION_METHOD, PERMISSIONS_METHOD}:
            return self._begin_shaped_approval(method, params or {}, withdrawn=withdrawn)
        return self.approvals.begin_request(self.session_id, method, params, withdrawn=withdrawn)

    def _begin_shaped_approval(self, method: str, params: dict, *, withdrawn: Event | None) -> InputRequest[dict]:
        """An approval whose reply Codex reads in its own shape, not as a decision."""
        if method == MCP_ELICITATION_METHOD and not is_mcp_tool_approval(params):
            # Cowork shows no form for an MCP server's own question.
            return InputRequest.answered(result=engine_reply(method, "decline"))
        approval = self.approvals.begin_request(self.session_id, method, params, withdrawn=withdrawn)
        reply: Future[dict] = Future()

        def settle(done: Future[dict[str, str]]) -> None:
            if done.cancelled():
                reply.cancel()
            elif (error := done.exception()) is not None:
                reply.set_exception(error)
            else:
                reply.set_result(engine_reply(method, done.result().get("decision", "decline"), params))

        approval.future.add_done_callback(settle)
        return InputRequest(future=reply, abandon=approval.abandon, withdraw=approval.withdraw)

    def ask(self, method: str, params: dict | None) -> dict:
        """Block the calling thread until the request is answered. A request that can't be shown raises."""
        return self.begin(method, params).future.result()

    def __call__(self, method: str, params: dict | None) -> dict:
        # This runs on the engine client's only reader. An exception there
        # ends the client and with it the task's turn, so a request that
        # cannot be shown is refused instead.
        try:
            return self.ask(method, params)
        except Exception as exc:
            # Validation exceptions may contain the agent's original input.
            logger.warning("Coding task %s could not handle the engine's %s request (%s)", self.session_id, method, type(exc).__name__)
            if method == USER_INPUT_METHOD:
                return {"answers": {}}
            return engine_reply(method, "decline", params)


class CodingQuestionOperations:
    """Route input requests separately from security approvals."""

    def _requests_for_session(self, session_id: str) -> LocalEngineRequests:
        return LocalEngineRequests(session_id=session_id, approvals=self.approvals, questions=self.questions)

    def answer_question(self, session_id: str, question_id: str, response: QuestionResponse) -> CodingSession:
        session = self.get_session(session_id)
        if self._is_remote(session):
            raise ValueError("Answering structured questions requires a local task in this version")
        self.questions.resolve(session_id, question_id, response)
        return self.get_session(session_id)

    def _question_opened(self, session_id: str, pending: PendingQuestion) -> None:
        def update(current: CodingSession) -> None:
            current.pending_question = pending
            # Preserve the existing run-state protocol: awaiting_approval is
            # the durable waiting-for-user state; the typed payload identifies
            # whether the UI presents a question or a permission decision.
            current.status = SessionStatus.awaiting_approval

        with self._lock:
            running = self._running.get(session_id)
            if running is None or running.cancel_requested:
                raise RuntimeError("This turn is no longer accepting questions")
            self._emit(session_id, CodingEvent(
                type=EventType.session, title=ANSWER_NEEDED, phase="pending",
                data=QuestionRecordData(question_id=pending.id).record(),
            ), update)

    def _question_closed(
        self, session_id: str, pending: PendingQuestion, response: QuestionResponse | None, expired: bool,
    ) -> None:
        def update(current: CodingSession) -> None:
            if current.pending_question is None or current.pending_question.id != pending.id:
                if response is not None:
                    raise CardNoLongerPending("This question is no longer waiting for an answer")
                return
            current.pending_question = None
            if current.status == SessionStatus.awaiting_approval and current.pending_approval is None:
                current.status = SessionStatus.running

        # Secret values go only to the engine. They never enter task history,
        # events, OS notifications, or control-plane snapshots.
        answer_text = "\n\n".join(
            f"{question.header}: {'[private answer]' if question.isSecret else response.answers[question.id][0]}"
            for question in pending.questions
        ) if response else "The question was cancelled."
        # When the broker's own timer ended it, the record says so, as "Approval
        # expired" does, so EngineAsks._question_cancelled never has to compare
        # the record's time with a deadline.
        data = QuestionRecordData(question_id=pending.id, **({"status": "expired"} if expired else {}))
        self._emit(session_id, CodingEvent(
            type=EventType.user_message if response else EventType.session,
            title=YOUR_ANSWERS if response else QUESTION_CANCELLED,
            text=answer_text, phase="completed", data=data.record(),
        ), update)
