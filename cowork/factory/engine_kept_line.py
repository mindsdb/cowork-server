"""Give a Codex engine agent the line of its kept card's Ask again or Answer.

A kept card (``cowork.factory.kept_asks``) of a hosted agent sends its line through desktop main, which types it into
the agent's tab. A Codex engine agent has no tab, so its card's click reaches the answer route
(``cowork.factory.ask_routes.answer_ask``), and this module gives Code the same line: a turn queued behind the agent's
running one, or a new turn (``sign_off_line.give_engine_line``).

The card reads Sent while Code takes the line, and closes answered once Code has it. A line that Code refuses leaves
the card open and clickable, and the route answers why (``contract.KeptLineRefusal``). A Cowork that ends in between
leaves the card Sent. Its next start answers the card when Code queued the line, and otherwise makes it clickable again
(``ask_broker.AskBroker.recover``).
"""

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from typing import NamedTuple

from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.coding.control_errors import EngineRecordsDeleted, InstructionQueueFull
from cowork.coding.engines.base import EngineCredentials
from cowork.factory.ask_answers import AskError, invalid_answer
from cowork.factory.ask_broker import finish_in_transaction, window_conflict
from cowork.factory.ask_records import Ask, KeptAsk, ask_from_row
from cowork.factory.branch_worktrees import has_branch_authority
from cowork.factory.contract import KeptLineRefusal
from cowork.factory.engine_branch_use import RECLAIM
from cowork.factory.engine_plan_go import REFUSED_MOVE_WAITS, desktop_code_service, desktop_credentials, sender_lock
from cowork.factory.engine_wrap_up import EngineTexts
from cowork.factory.kept_asks import KeptAnswerInvalid, claim_kept_line, clear_kept_sent, sent_line_start
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.send_record_contracts import KeptLine
from cowork.factory.sign_off_line import engine_line_block, give_engine_line
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

_LINE: TypeAdapter[KeptLine] = TypeAdapter(KeptLine)


class _Claim(NamedTuple):
    """The claimed card's line, and the ``sent_at`` mark that is this send's own."""

    text: str
    sent_at: datetime


def sends_kept_line(*, db_uri: str, ask_id: str, body: object) -> bool:
    """Whether ``body`` is an Ask again or an Answer on a Codex engine agent's kept card, which this module sends. A
    Dismiss goes to the broker, as on any kept card."""
    if not isinstance(body, dict) or body.get("decision") not in ("answer", "ask_again"):
        return False
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
    return row is not None and row.kind == "kept_ask" and row.harness == "codex_engine"


def _refused(reason: KeptLineRefusal) -> AskError:
    return AskError(status_code=409, body={"reason": reason})


def refuse_blocked(*, db: Session, session_id: str) -> None:
    """Raise the refusal of an agent that can't take a line. An idle agent whose folder went to another agent reads as
    stopped too, and the user resumes that one by taking its folder back."""
    block = engine_line_block(db=db, session_id=session_id)
    if block == "ended":
        raise _refused("line_not_sent")
    if block == "stopped":
        raise _refused("agent_stopped" if has_branch_authority(session=db, session_id=session_id) else "folder_moved")


def _still_waits(*, db_uri: str, ask_id: str, claim: _Claim) -> bool:
    """Whether the card still waits for ``claim``'s line before another try. A Dismiss or a Stop may have come while
    the last try's refusal waited. Raises the refusal of an agent that can no longer take the line."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None or row.state != "open" or row.sent_at != claim.sent_at:
            return False
        assert row.session_id is not None
        refuse_blocked(db=db, session_id=row.session_id)
    return True


def _claim(*, db_uri: str, owner: str, ask_id: str, line: KeptLine) -> _Claim:
    """Claim the owner's open card for ``line``, in one write that reads the agent's state too. Raises the route's
    refusal when the card or its agent can't take the line."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None or row.user_id != owner:
            raise AskError(status_code=404, body={"detail": "Ask not found"})
        if row.state != "open" or row.sent_at is not None:
            raise window_conflict(row=row)
        assert row.session_id is not None
        if line.decision not in KeptAsk.model_validate(row.kept).actions:
            raise invalid_answer()
        refuse_blocked(db=db, session_id=row.session_id)
        at = datetime.now(UTC)
        try:
            text = claim_kept_line(session=db, owner=owner, project_id=row.project_id, ask_id=ask_id,
                                   session_id=row.session_id, line=line, at=at)
        except KeptAnswerInvalid:
            raise invalid_answer() from None
        assert text is not None
        return _Claim(text=text, sent_at=at)


def _settle(*, db_uri: str, ask_id: str, claim: _Claim, taken: bool) -> Ask:
    """Close the card once Code took its line, or make it clickable again. A card the user dismissed, or whose agent
    ended, while the line went keeps that close."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        assert row is not None
        if row.state == "open" and row.sent_at == claim.sent_at:
            if taken:
                finish_in_transaction(session=db, row=row, state="answered", source="window", answered_in="inbox")
            else:
                clear_kept_sent(row=row)
                db.add(row)
        return ask_from_row(row=row)


def _refusal(error: Exception) -> KeptLineRefusal | None:
    """The refusal of an error no later try can change, or None for one that may pass, such as a task that another
    operation holds for a moment."""
    if isinstance(error, InstructionQueueFull):
        return "queue_full"
    if isinstance(error, (KeyError, EngineRecordsDeleted)):
        return "line_not_sent"
    return "folder_moved" if str(error) == RECLAIM else None


def desktop_engine(*, db_uri: str) -> tuple[EngineTexts, EngineCredentials]:
    """Code and the key a line needs. Raises the route's refusal when either is missing."""
    service = desktop_code_service(db_uri=db_uri)
    credentials = desktop_credentials() if service is not None else None
    if service is None or credentials is None or not credentials.minds_api_key:
        raise _refused("line_not_sent")
    return service, credentials


def give_line(*, service: EngineTexts, session_id: str, text: str, credentials: EngineCredentials,
              still_waits: Callable[[], bool]) -> bool:
    """Give Code the line, and try again after each of the ``REFUSED_MOVE_WAITS`` when the refusal may pass. False when
    ``still_waits`` says between two tries that nothing waits for it anymore, so the line didn't go."""
    for wait in (*REFUSED_MOVE_WAITS, None):
        try:
            give_engine_line(service=service, session_id=session_id, text=text, credentials=credentials)
            return True
        except (KeyError, RuntimeError, ValueError) as error:
            reason = _refusal(error)
            if reason is None and wait is None:
                reason = "line_not_sent"
            if reason is not None:
                logger.warning("Could not give a Factory agent its line", extra={
                    "session_id": session_id, "reason": reason, "error_type": type(error).__name__,
                })
                raise _refused(reason) from error
        assert wait is not None
        time.sleep(wait)
        if not still_waits():
            return False
    raise AssertionError("the last try returns or raises")


def cards_with_queued_lines(*, db_uri: str) -> set[str]:
    """The Codex engine agents' cards still marked Sent whose line waits in Code's queue, for a start after a Cowork
    that ended before it closed them. A line that Code had started as a turn isn't here: that turn was cut too."""
    with read_transaction(db_uri=db_uri) as db:
        sent = db.exec(select(AskRow).where(
            AskRow.kind == "kept_ask", AskRow.state == "open", AskRow.harness == "codex_engine",
            col(AskRow.sent_at).is_not(None),
        )).all()
    service = desktop_code_service(db_uri=db_uri, start=False) if sent else None
    if service is None:
        return set()
    queued = set()
    for row in sent:
        assert row.session_id is not None and row.sent_at is not None
        try:
            instructions = service.get_session(row.session_id).queued_instructions
        except Exception:
            logger.exception("Could not read a Codex engine agent's queue for its kept card", extra={
                "event": "operation_failed", "operation": "recover_kept_line", "session_id": row.session_id,
            })
            continue
        start = sent_line_start(row=row)
        if any(item.created_at >= row.sent_at and item.prompt.startswith(start) for item in instructions):
            queued.add(row.ask_id)
    return queued


def send_engine_kept_line(*, db_uri: str, owner: str, ask_id: str, body: object) -> Ask:
    """Give the Codex engine agent of ``owner``'s kept card ``ask_id`` the line of the click ``body``, and return the
    card. Raises ``AskError`` with the route's refusal, which leaves the card as it was.

    The send holds the agent's sender lock from its claim to its settle, as every sender of an engine agent does
    (``engine_plan_go.sender_lock``), and calls Code outside every Factory write.
    """
    try:
        line = _LINE.validate_python(body)
    except ValidationError:
        raise invalid_answer() from None
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        session_id = row.session_id if row is not None else None
    if session_id is None:
        raise AskError(status_code=404, body={"detail": "Ask not found"})
    with sender_lock(session_id):
        claim = _claim(db_uri=db_uri, owner=owner, ask_id=ask_id, line=line)
        taken = False
        try:
            service, credentials = desktop_engine(db_uri=db_uri)
            taken = give_line(
                service=service, session_id=session_id, text=claim.text, credentials=credentials,
                still_waits=partial(_still_waits, db_uri=db_uri, ask_id=ask_id, claim=claim),
            )
        finally:
            card = _settle(db_uri=db_uri, ask_id=ask_id, claim=claim, taken=taken)
            notifier_for(db_uri=db_uri).publish()
    return card
