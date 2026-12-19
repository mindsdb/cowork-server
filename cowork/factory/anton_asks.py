"""Open and close the Factory asks of an Anton agent's questions and approval cards.

Anton waits on each question in its own answer broker, and only its chat's
answer route (``POST /api/v1/responses/answer``) reaches that broker. The
Factory ask mirrors the wait: the Anton adapter opens it from the turn's
``response.ask_user`` frame and closes it from ``response.ask_user_answered``,
in the adapter's write transaction. Anton's clock is the only clock: a
timeout arrives as the frame's ``timeout`` status, and More time moves
Anton's deadline and the ask's ``expires_at`` together.
"""

import hashlib
import json
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict
from sqlmodel import Session

from cowork.factory.anton_capture import ASK_USER_TOOL, AntonAskAnswered, AntonAskUser
from cowork.factory.anton_event_map import AntonScope, tool_used
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import (
    AGENT_FAILED, AnswerConflict, answers_in_chat, finish_in_transaction, record_opening_in_transaction, withdrawable,
)
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, ask_from_row
from cowork.factory.contract import EngineWithdrawal
from cowork.factory.events import ToolUsed
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.streaming.turn_observers import AnswerNote

ASK_ID_PREFIX = "anton-question-"
#: Anton's own wait when a question names none. Restated from the elicitor's
#: ``DEFAULT_TIMEOUT_S``, whose module loads the whole Anton harness; a test
#: pins the two together.
DEFAULT_TIMEOUT_SECONDS = 300
#: What one click on More time adds to Anton's wait and to the ask's ``expires_at``.
MORE_TIME_SECONDS = 300
#: Question ids whose timeout tells Anton nobody answered: the model's own
#: questions, Anton's "Keep going?" limit questions (``limit:`` and
#: ``limit:time:``), where a timeout stops the turn at its limit, the
#: browser's hand-over (``browser:`` and a hex id), whose timeout ends the
#: turn, and ``select_path``'s yes/no card (``path:`` and a hex id), which
#: asks whether the one file or folder the model named is the one meant, and
#: whose timeout or "No" tells the model the path is not confirmed. Every
#: other id is an approval card, the browser's step approval
#: (``_APPROVAL_PREFIXES``) included, whose timeout refuses the change and the
#: turn goes on.
_MODEL_QUESTION_PREFIXES = ("ask:", "limit:", "browser:", "path:")
_APPROVAL_PREFIXES = ("browser:approve:",)
#: The option Anton adds to every approval card, which refuses its change.
_CANCEL_VALUE = "cancel"


class OpenedQuestion(BaseModel):
    """A question the adapter opened an ask for."""

    model_config = ConfigDict(frozen=True)

    ask_id: str


class MoreTimeTarget(BaseModel):
    """The Anton question a More time click extends."""

    model_config = ConfigDict(frozen=True)

    ask_id: str
    conversation_id: str
    question_id: str


def anton_ask_id(*, conversation_id: str, run_id: str, question_id: str, occurrence: int = 0) -> str:
    """The ask's id. The turn's ``run_id`` keeps a question id Anton reuses in a later turn apart, and
    ``occurrence`` counts the earlier times this turn asked under the same id, as a held write asks again."""
    key: list[str | int] = [conversation_id, run_id, question_id]
    if occurrence:
        key.append(occurrence)
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    return ASK_ID_PREFIX + digest[:40]


def is_model_question(*, question_id: str) -> bool:
    """Whether a timeout of the question tells Anton nobody answered, rather than refusing an approval card's change."""
    return question_id.startswith(_MODEL_QUESTION_PREFIXES) and not question_id.startswith(_APPROVAL_PREFIXES)


def open_anton_ask(*, db: Session, scope: AntonScope, run_id: str, launch_seq: int, turn_seq: int | None,
                   frame: AntonAskUser, at: datetime, occurrence: int = 0, estimate_text: str | None = None) -> str | None:
    """Open the ask of ``frame``'s question, in the caller's write. None when
    the store admits no opening for this launch and turn, or already holds it.
    With ``turn_seq`` None, the store admits it when the launch has no turn
    start left, or when it opened at or after the latest one."""
    model_question = is_model_question(question_id=frame.question_id)
    ask_id = anton_ask_id(conversation_id=scope.session_id, run_id=run_id, question_id=frame.question_id,
                          occurrence=occurrence)
    question = AskQuestion(
        text=frame.prompt, multi_select=frame.select == "many",
        # An approval card takes one of its options only.
        is_other=frame.allow_custom if model_question else False,
        options=[AskOption(label=option.label, description=option.detail or None, value=option.value)
                 for option in frame.options],
    )
    ask = Ask(
        ask_id=ask_id, kind="question", session_id=scope.session_id, work_item_id=scope.work_item_id,
        harness="anton", summary=frame.summary or frame.prompt, questions=[question], estimate_text=estimate_text,
        answerable_in=["inbox", "tab"], opened_at=at,
        expires_at=at + timedelta(seconds=frame.timeout_s or DEFAULT_TIMEOUT_SECONDS),
        expiry_effect="model_told" if model_question else "deny",
        conversation_id=scope.session_id, question_id=frame.question_id,
    )
    admitted, created = record_opening_in_transaction(
        db=db, ask=ask, user_id=scope.user_id, project_id=scope.project_id, source="anton_stream",
        source_event_id=f"{run_id}:ask:{ask_id.removeprefix(ASK_ID_PREFIX)}", launch_seq=launch_seq,
        turn_seq=turn_seq,
    )
    if admitted is None or not created:
        return None
    return admitted.ask_id


def _open_row(*, db: Session, scope: AntonScope, ask_id: str) -> AskRow | None:
    row = db.get(AskRow, ask_id)
    if row is None or row.state != "open" or not answers_in_chat(row=row):
        return None
    if (row.session_id, row.user_id, row.project_id) != (scope.session_id, scope.user_id, scope.project_id):
        return None
    return row


def _decision(*, row: AskRow, values: list[str]) -> str | None:
    """The labels of the options the person picked, as an Inbox answer's decision reads."""
    if not values:
        return None
    ask = ask_from_row(row=row)
    labels = {option.value: option.label for question in ask.questions for option in question.options
              if option.value is not None}
    return ", ".join(labels.get(value, value) for value in values)


def _approved(*, row: AskRow, frame: AntonAskAnswered) -> bool | None:
    """Whether an approval card's answer approved its change, by Anton's own
    rule (``ask_approval_choice``): one offered option other than Cancel, and
    no typed text. None for a question, whose answer approves nothing."""
    if row.expiry_effect != "deny":
        return None
    offered = {option.value for question in ask_from_row(row=row).questions for option in question.options}
    return (frame.status == "answered" and len(frame.values) == 1 and not frame.answer_chars
            and frame.values[0] in offered and frame.values[0] != _CANCEL_VALUE)


def close_anton_ask(*, db: Session, scope: AntonScope, ask_id: str, frame: AntonAskAnswered,
                    note: AnswerNote | None, at: datetime) -> str | None:
    """Close the ask from Anton's record of how its question closed, in the caller's write.

    ``note`` is the answer route's note of where the person answered: only
    an Inbox answer is ``answered``, with its decision and its typed answer's
    length. An answer with no Inbox note came from the agent's chat, and
    Anton's frame gives its decision. An approval card's answer also says
    whether it approved the change, which a pending Stop now waits on.
    """
    row = _open_row(db=db, scope=scope, ask_id=ask_id)
    if row is None:
        return None
    if frame.status == "timeout":
        finish_in_transaction(session=db, row=row, state="expired", source="anton_stream", at=at)
    elif frame.status == "error":
        finish_in_transaction(session=db, row=row, state="withdrawn", reason=AGENT_FAILED, source="anton_stream", at=at)
    elif note is not None and note.answered_in == "inbox":
        row.sent_at = at
        row.decision = _decision(row=row, values=note.values) if frame.status == "answered" else None
        row.answer_chars = note.answer_chars if frame.status == "answered" else None
        finish_in_transaction(session=db, row=row, state="answered", source="anton_stream", at=at,
                              approved=_approved(row=row, frame=frame))
    else:
        # Anton's frame gives the typed answer's length, wherever outside the Inbox the person answered.
        answered = frame.status == "answered"
        finish_in_transaction(session=db, row=row, state="answered_in_tab", source="anton_stream", at=at,
                              answer_chars_in_tab=frame.answer_chars if answered else None,
                              decision_in_tab=_decision(row=row, values=frame.values) if answered else None,
                              approved=_approved(row=row, frame=frame))
    return row.ask_id


def ask_user_tool_used(*, scope: AntonScope, run_id: str, at: datetime, turn_index: int, tool_use_id: str,
                       frame: AntonAskAnswered) -> ToolUsed:
    """The ``ask_user`` call's ``tool.used``, written once its question closed.
    Its success is the tool's own outcome, as every harness's ``tool.used``
    reports: Anton's ``ask_user`` works on an answer, a skip and a timeout, and
    fails only on an error. A call whose question the turn's end withdrew
    never finished, so it fails. It names the typed answer's length, never its
    text."""
    return tool_used(
        scope=scope, run_id=run_id, at=at, turn_index=turn_index, tool_name=ASK_USER_TOOL, tool_use_id=tool_use_id,
        success=frame.status != "error", answer_chars=frame.answer_chars if frame.status == "answered" else None,
    )


def withdraw_asks(*, db: Session, scope: AntonScope, ask_ids: list[str], reason: EngineWithdrawal,
                  at: datetime) -> list[str]:
    """Withdraw the asks a turn opened and left open before its end, in the
    caller's write. Another turn's asks stay: a discarded turn can end after
    the next turn opened one. A row no longer open is skipped."""
    closed = []
    for ask_id in ask_ids:
        row = _open_row(db=db, scope=scope, ask_id=ask_id)
        if row is not None and withdrawable(row=row):
            finish_in_transaction(session=db, row=row, state="withdrawn", reason=reason, source="anton_stream", at=at)
            closed.append(row.ask_id)
    return closed


def _moved_on() -> AskError:
    return AskError(status_code=409, body=AnswerConflict(reason="moved_on").model_dump())


def more_time_target(*, db_uri: str, owner: str, ask_id: str) -> MoreTimeTarget:
    """The open Anton question More time extends; raises the route's refusal otherwise."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
    if row is None or row.user_id != owner:
        raise AskError(status_code=404, body={"detail": "Ask not found"})
    if not answers_in_chat(row=row) or row.conversation_id is None or row.question_id is None:
        raise AskError(status_code=422, body={"detail": "anton_only", "reason": "anton_only"})
    if row.state != "open" or row.sent_at is not None:
        raise _moved_on()
    return MoreTimeTarget(ask_id=row.ask_id, conversation_id=row.conversation_id, question_id=row.question_id)


def record_more_time(*, db_uri: str, ask_id: str, expires_at: datetime) -> datetime:
    """Store the question's new deadline, once Anton's broker moved it, and return the stored one.

    Two More time requests can commit out of order, and Anton's deadline only
    ever moves later, so the stored deadline only moves later too. Raises the
    route's 409 when the ask closed in between.
    """
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None or row.state != "open" or row.sent_at is not None:
            raise _moved_on()
        if row.expires_at is None or expires_at > row.expires_at:
            row.expires_at = expires_at
            db.add(row)
        return row.expires_at


def seconds_left(*, expires_at: datetime) -> int:
    return max(0, round((expires_at - datetime.now(UTC)).total_seconds()))
