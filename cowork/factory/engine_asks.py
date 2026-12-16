"""Open and close the Factory asks of a Codex engine's own approvals and questions.

The engine adapter hands each ask record to ``EngineAsks.observe`` inside its
cursor's write transaction, in Code's order. A record opens an ask, closes one,
or is a marker the adapter's cursor keeps for the next close. Each close checks
in that transaction that the ask is still open, so it writes exactly one
``ask.*`` event whichever record closes it first.

An Inbox answer reaches the engine through a hold, which resolves the same
ApprovalBroker or QuestionBroker waiter that Code mode's own cards resolve
through CodingService. The engine's broker decides which answer wins and when
an ask expires: the Factory's clock expires none of them.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
from typing import Literal

from cowork.coding.approvals import ApprovalBroker
from cowork.coding.command_approvals import command_warning
from cowork.coding.control_errors import CardNoLongerPending
from cowork.coding.contracts import (
    ANSWER_NEEDED, QUESTION_CANCELLED, YOUR_ANSWERS, ApprovalDecision, CodingSession, EventType,
)
from cowork.coding.questions import PendingQuestion, QuestionBroker, QuestionResponse
from cowork.coding.redaction import REDACTED
from cowork.factory.ask_answers import PermissionAnswer, QuestionAnswer, WindowAnswer, invalid_answer
from cowork.factory.ask_broker import (
    AGENT_INTERRUPTED, COWORK_RESTARTED, QUESTION_WITHDRAWN, AnswerDropped, AskHold, HoldLost, MovedOn, TerminalState,
    finish_in_transaction, open_session_asks, record_opening_in_transaction,
)
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, Grant
from cowork.factory.permission_choices import PermissionChoice
from cowork.factory.claude_permission_grants import command_grant
from cowork.factory.contract import EngineWithdrawal
from cowork.factory.engine_capture import ENGINE_APPROVAL_CLOSES, is_quit_marker, is_stop_marker
from cowork.factory.engine_events import EngineAskInput, EngineAskWrites
from cowork.factory.models import AskRow
from cowork.factory.shell_commands import wrapped_script

logger = logging.getLogger(__name__)

_ENGINE_WITHDRAWALS: dict[str, EngineWithdrawal] = {
    "withdrawn": "Agent withdrew the request", "failed": "Approval could not start",
}

_ENGINE_DECISIONS = {
    "allow_once": ApprovalDecision.approve_once, "allow_session": ApprovalDecision.approve_session,
    "deny": ApprovalDecision.deny,
}
_INBOX_DECISIONS = {engine: inbox for inbox, engine in _ENGINE_DECISIONS.items()}


@contextmanager
def _engine_delivery(*, session_id: str, waiting: Callable[[], bool]) -> Iterator[None]:
    """Map a failed resolve of the engine broker's waiter for ``AskBroker.answer``.

    The broker refuses an answer it no longer waits for with KeyError, which is
    MovedOn: another answer settled the request, and its record closes the ask.
    CardNoLongerPending is the KeyError Code raises when its saved card is not
    the one the broker closes. The broker has then replied decline or no answer
    to the engine, and Code writes no record, so it is AnswerDropped.
    For any other failure, ``waiting`` asks the broker whether it still waits.
    If it does, the engine got nothing and the agent's Chat can still answer,
    which is HoldLost. If it does not, the broker closed its waiter without this
    answer. ``ApprovalBroker._finish`` and ``QuestionBroker._close`` do that when
    Code's record of the answer fails: they reply decline or no answer to the
    engine. That is AnswerDropped, and ``AskBroker.answer`` withdraws the ask.
    Code may have written the record before the failure. ``AskBroker.answer``
    holds the writer lock from delivery through the withdrawal, and
    ``EngineEventAdapter.drain`` reads under the same lock, so it reads that
    record only after the withdrawal. ``EngineAsks._open_row`` then finds no
    open ask, and the record closes nothing.
    """
    try:
        yield
    except CardNoLongerPending:
        logger.warning("Code no longer holds the card the Codex engine closed for an Inbox answer", extra={
            "event": "operation_failed", "operation": "deliver_engine_answer", "session_id": session_id,
        })
        raise AnswerDropped from None
    except KeyError:
        raise MovedOn from None
    except Exception:
        logger.exception("Could not hand an Inbox answer to the Codex engine", extra={
            "event": "operation_failed", "operation": "deliver_engine_answer", "session_id": session_id,
        })
        if waiting():
            raise HoldLost from None
        raise AnswerDropped from None


def shell_script(command: str) -> str:
    """The script inside a ``<shell> -c|-lc '<script>'`` wrapper, such as Codex's ``/bin/zsh -lc``, or the command as written.

    It takes off only a shell named without a folder or from a system
    folder (``wrapped_script``). A shell anywhere else may be the agent's own
    program, so the card keeps it and shows every program that runs.
    ``command_rule`` remembers only the shells ``shell_argv`` lists.
    """
    script = wrapped_script(command, from_any_folder=False)
    return command if script is None else script


def _inside(path: str | None, *, root: str) -> bool:
    """Whether ``path`` is ``root`` or a folder under it, once symlinks resolve.

    A path Code's redaction rewrote or cut names no real folder, so it is never inside.
    """
    if not path or not root or REDACTED in path or "[truncated]" in path:
        return False
    try:
        real, base = os.path.realpath(path), os.path.realpath(root)
        return os.path.commonpath([real, base]) == base
    except (OSError, ValueError):
        # Paths on two drives, or a NUL byte, compare as outside.
        return False


def _in_own_folder(path: str | None, *, task: CodingSession) -> bool:
    """Whether ``path`` is inside one of the task's own folders: its first repository's or another's."""
    roots = (task.workspace_path, *(folder.workspace_path for folder in task.workspaces))
    return any(_inside(path, root=root) for root in roots)


class EngineApprovalHold(AskHold):
    """Hands an Inbox decision to the engine's approval waiter.

    The waiter belongs to the engine, whose card in the agent's Chat keeps it
    until an answer or its own deadline, so releasing this hold leaves it waiting.
    """

    def __init__(self, *, approvals: ApprovalBroker, session_id: str, approval_id: str) -> None:
        self._approvals = approvals
        self._session_id = session_id
        self._approval_id = approval_id

    def check(self, *, answer: WindowAnswer) -> None:
        # The engine's reply carries no message, so a deny takes no note.
        if (not isinstance(answer, PermissionAnswer) or answer.decision not in _ENGINE_DECISIONS
                or answer.note is not None):
            raise invalid_answer()

    def waiting(self) -> bool:
        return self._approvals.is_waiting(session_id=self._session_id, approval_id=self._approval_id)

    def deliver(self, *, answer: WindowAnswer) -> None:
        assert isinstance(answer, PermissionAnswer)
        waiting = partial(self._approvals.is_waiting, session_id=self._session_id, approval_id=self._approval_id)
        with _engine_delivery(session_id=self._session_id, waiting=waiting):
            self._approvals.resolve(self._session_id, self._approval_id, _ENGINE_DECISIONS[answer.decision])

    def release(self) -> None:
        return None


class EngineQuestionHold(AskHold):
    """Hands Inbox answers to the engine's question waiter, by question index.

    The engine's question ids live only here, in memory: a restart withdraws
    every engine ask, so no later process needs them.
    """

    def __init__(self, *, questions: QuestionBroker, session_id: str, pending: PendingQuestion) -> None:
        self._questions = questions
        self._session_id = session_id
        self._pending = pending

    def _response(self, answer: WindowAnswer) -> QuestionResponse:
        if not isinstance(answer, QuestionAnswer):
            raise invalid_answer()
        by_index = {item.index: item for item in answer.answers}
        try:
            values = {}
            for index, question in enumerate(self._pending.questions):
                item = by_index[index]
                values[question.id] = [item.text if item.text is not None else item.values[0]]
            response = QuestionResponse(answers=values)
            response.validate_for(self._pending)
        except (KeyError, IndexError, ValueError):
            # The engine's own refusal, such as a typed answer to an options-only
            # question or one longer than it takes. Its message can hold the text.
            raise invalid_answer() from None
        return response

    def check(self, *, answer: WindowAnswer) -> None:
        self._response(answer)

    def waiting(self) -> bool:
        return self._questions.is_waiting(session_id=self._session_id, question_id=self._pending.id)

    def deliver(self, *, answer: WindowAnswer) -> None:
        response = self._response(answer)
        waiting = partial(self._questions.is_waiting, session_id=self._session_id, question_id=self._pending.id)
        with _engine_delivery(session_id=self._session_id, waiting=waiting):
            self._questions.resolve(self._session_id, self._pending.id, response)

    def release(self) -> None:
        return None


def _approval_grant(*, kind: str | None, detail: str, command_only: bool, session_rule: str | None) -> Grant:
    if kind == "command":
        # Code's detail is the whole command only when approving runs nothing
        # else; otherwise it may be a cut command or the agent's reason.
        # command_grant hides a command that holds a credential or Code's redaction.
        grant = command_grant(command=shell_script(detail)) if command_only else None
        if grant is None:
            return Grant(type="command")
        if session_rule is not None and grant.withheld is None:
            grant.choices = [PermissionChoice(decision="allow_session", keeps=[session_rule],
                                              warning=command_warning(session_rule))]
        return grant
    # The engine's event names no path or host yet, so these are answered in the agent's Chat.
    if kind == "file_change":
        return Grant(type="file_write")
    if kind == "network_or_permission":
        return Grant(type="network")
    return Grant(type="other")


class EngineAsks:
    """The ask owner of one CodingService's engine approvals and questions."""

    def __init__(self, *, approvals: ApprovalBroker, questions: QuestionBroker) -> None:
        self._approvals = approvals
        self._questions = questions

    def observe(self, observed: EngineAskInput) -> EngineAskWrites | None:
        # The Inbox lists work items. A Code mode task and the coordinator keep their own cards.
        if observed.launch.work_item_id is None:
            return None
        raw = observed.event
        if is_quit_marker(raw):
            return self._close_session(observed=observed)
        if is_stop_marker(raw):
            # The adapter's cursor records the Stop, which the next close reads.
            return None
        data = observed.data
        if data.approval_id is not None:
            if raw.type == EventType.approval and raw.phase == "pending":
                return self._open_approval(observed=observed, approval_id=data.approval_id)
            if raw.type == EventType.approval and raw.phase == "completed" and data.decision is not None:
                return self._approval_resolved(observed=observed, approval_id=data.approval_id)
            if raw.type == EventType.command_result and raw.title in ENGINE_APPROVAL_CLOSES:
                return self._approval_closed(observed=observed, approval_id=data.approval_id, status=data.status)
            return None
        if data.question_id is None:
            return None
        if raw.type == EventType.session and raw.title == ANSWER_NEEDED and raw.phase == "pending":
            return self._open_question(observed=observed, question_id=data.question_id)
        if raw.type == EventType.user_message and raw.title == YOUR_ANSWERS:
            return self._question_answered(observed=observed, question_id=data.question_id)
        if raw.type == EventType.session and raw.title == QUESTION_CANCELLED:
            return self._question_cancelled(observed=observed, question_id=data.question_id, status=data.status)
        return None

    def _open(self, *, observed: EngineAskInput, ask: Ask, hold: AskHold | None,
              tool_name: str | None = None) -> EngineAskWrites | None:
        launch = observed.launch
        admitted, created = record_opening_in_transaction(
            db=observed.session, ask=ask, user_id=launch.user_id, project_id=launch.project_id, source="engine",
            source_event_id=f"{observed.task.id}:{observed.event.seq}:ask", tool_name=tool_name, launch_seq=launch.seq,
        )
        if admitted is None or not created:
            return None
        return EngineAskWrites(opened=admitted.ask_id, hold=hold if "inbox" in admitted.answerable_in else None)

    def _open_approval(self, *, observed: EngineAskInput, approval_id: str) -> EngineAskWrites | None:
        raw, data = observed.event, observed.data
        grant = _approval_grant(kind=data.kind, detail=raw.text, command_only=data.command_only,
                                session_rule=data.session_rule)
        command = grant.type == "command"
        # The Inbox allows only what its card shows: the whole command, which
        # asks for nothing more and runs in one of the agent's own folders. A replay
        # with no waiter in this process opens a card the agent's Chat answers.
        inbox = (command and grant.command is not None and grant.withheld is None and _in_own_folder(data.cwd, task=observed.task)
                 and observed.live)
        answerable_in: list[Literal["inbox", "tab"]] = ["inbox", "tab"] if inbox else ["tab"]
        ask = Ask(
            ask_id=f"engine-approval-{approval_id}", kind="permission", session_id=observed.task.id,
            work_item_id=observed.launch.work_item_id, harness="codex_engine",
            summary=raw.title if command or not raw.text else raw.text, grant=grant, answerable_in=answerable_in,
            opened_at=raw.timestamp, expires_at=raw.timestamp + timedelta(seconds=self._approvals.timeout),
            expiry_effect="deny", question_id=approval_id,
        )
        hold = EngineApprovalHold(approvals=self._approvals, session_id=observed.task.id, approval_id=approval_id)
        return self._open(observed=observed, ask=ask, hold=hold, tool_name="command" if command else None)

    def _open_question(self, *, observed: EngineAskInput, question_id: str) -> EngineAskWrites | None:
        raw = observed.event
        pending = observed.task.pending_question
        if pending is not None and pending.id != question_id:
            pending = None
        questions = [
            AskQuestion(text=question.question, is_other=question.isOther, options=[
                AskOption(label=option.label, description=option.description or None)
                for option in question.options or []
            ])
            for question in (pending.questions if pending else [])
        ]
        secret = pending is not None and any(question.isSecret for question in pending.questions)
        live = observed.live and pending is not None and not secret
        ask = Ask(
            ask_id=f"engine-question-{question_id}", kind="question", session_id=observed.task.id,
            work_item_id=observed.launch.work_item_id, harness="codex_engine",
            summary=questions[0].text if questions else raw.title, questions=questions, secret=secret,
            answerable_in=["inbox", "tab"] if live else ["tab"], opened_at=raw.timestamp,
            expires_at=raw.timestamp + timedelta(seconds=self._questions.timeout), expiry_effect="no_answer",
            question_id=question_id,
        )
        hold = None
        if live and pending is not None:
            hold = EngineQuestionHold(questions=self._questions, session_id=observed.task.id, pending=pending)
        return self._open(observed=observed, ask=ask, hold=hold)

    def _approval_resolved(self, *, observed: EngineAskInput, approval_id: str) -> EngineAskWrites | None:
        row = self._open_row(observed=observed, ask_id=f"engine-approval-{approval_id}")
        if row is None:
            return None
        decision = observed.data.approval_decision
        # Only a delivery the engine took keeps the reservation, so a matching
        # reservation is the Inbox's own answer, even when a Stop followed it.
        if row.sent_at is not None and decision is not None and row.decision == _INBOX_DECISIONS.get(decision):
            return self._close(observed=observed, row=row, state="answered")
        # Code tags Stop's own deny, so no position decides it (CodingService._approval_closed).
        if observed.data.status == "cancelled":
            return self._close(observed=observed, row=row, state="withdrawn", reason=AGENT_INTERRUPTED)
        return self._close(observed=observed, row=row, state="answered_in_tab")

    def _approval_closed(self, *, observed: EngineAskInput, approval_id: str, status: str | None) -> EngineAskWrites | None:
        row = self._open_row(observed=observed, ask_id=f"engine-approval-{approval_id}")
        if row is None:
            return None
        if status == "expired":
            return self._close(observed=observed, row=row, state="expired")
        reason = AGENT_INTERRUPTED if observed.cursor.cancel_requested else _ENGINE_WITHDRAWALS.get(
            status or "", _ENGINE_WITHDRAWALS["withdrawn"],
        )
        return self._close(observed=observed, row=row, state="withdrawn", reason=reason)

    def _question_answered(self, *, observed: EngineAskInput, question_id: str) -> EngineAskWrites | None:
        row = self._open_row(observed=observed, ask_id=f"engine-question-{question_id}")
        if row is None:
            return None
        return self._close(observed=observed, row=row, state="answered" if row.sent_at is not None else "answered_in_tab")

    def _question_cancelled(self, *, observed: EngineAskInput, question_id: str,
                            status: str | None) -> EngineAskWrites | None:
        row = self._open_row(observed=observed, ask_id=f"engine-question-{question_id}")
        if row is None:
            return None
        if observed.cursor.cancel_requested:
            return self._close(observed=observed, row=row, state="withdrawn", reason=AGENT_INTERRUPTED)
        # The engine's QuestionBroker tags the cancel its own timer made, so no
        # wall clock decides it (CodingQuestionOperations._question_closed).
        if status == "expired":
            return self._close(observed=observed, row=row, state="expired")
        return self._close(observed=observed, row=row, state="withdrawn", reason=QUESTION_WITHDRAWN)

    def _close_session(self, *, observed: EngineAskInput) -> EngineAskWrites | None:
        """A quit writes its marker before it cancels the brokers, so their denials never read as answers."""
        launch = observed.launch
        rows = open_session_asks(
            session=observed.session, user_id=launch.user_id, project_id=launch.project_id,
            session_id=observed.task.id, harness="codex_engine",
        )
        closed = []
        for row in (row for row in rows if row.source == "engine"):
            closed.extend(self._close(observed=observed, row=row, state="withdrawn", reason=COWORK_RESTARTED).closed)
        return EngineAskWrites(closed=tuple(closed)) if closed else None

    @staticmethod
    def _open_row(*, observed: EngineAskInput, ask_id: str) -> AskRow | None:
        row = observed.session.get(AskRow, ask_id)
        launch = observed.launch
        if row is None or row.state != "open" or row.source != "engine" or row.harness != "codex_engine":
            return None
        if (row.session_id, row.user_id, row.project_id) != (observed.task.id, launch.user_id, launch.project_id):
            return None
        return row

    @staticmethod
    def _close(*, observed: EngineAskInput, row: AskRow, state: TerminalState,
               reason: EngineWithdrawal | Literal[""] = "") -> EngineAskWrites:
        finish_in_transaction(session=observed.session, row=row, state=state, reason=reason, source="engine",
                              at=observed.event.timestamp)
        return EngineAskWrites(closed=(row.ask_id,))
