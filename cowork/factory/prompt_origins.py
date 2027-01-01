"""Bind the window's observation of submitted input to the native turn that accepted it."""

import hashlib
import hmac
import json
import logging
import secrets
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, col, select

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.coordinator_notes import holds_coordinator_notes
from cowork.factory.events import PromptSpan, TurnStarted, TurnStartedData
from cowork.factory.input_contracts import EngineSubmission, TerminalPosition, TerminalSubmission, WindowSpan
from cowork.factory.models import AskRow, FactoryClaudeHookState, FactoryEventRow, FactoryPromptSubmission, FactoryHostedTab
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
router = APIRouter()
# Receipts from a previous sidecar cannot authorize a hook after a restart.
_RECEIPT_KEY = secrets.token_bytes(32)


#: How Claude Code starts the prompt it writes when a background task ends.
TASK_NOTIFICATION_TAG = "<task-notification>"
#: The receipt of the prompts a launch's newest turn end listed as scheduled (``remember_scheduled_prompts``).
_SCHEDULED = "scheduled"
#: The prompts that schedule an autonomous loop. Claude Code puts its own text in their place when one comes due.
_AUTONOMOUS_LOOP_MARKERS = ("<<autonomous-loop-dynamic>>", "<<autonomous-loop>>")
#: How that text starts in Claude Code 2.1.355, at the loop's first turn (``check``) and each later one (``tick``).
_AUTONOMOUS_LOOP_TEXT = "# Autonomous loop "


def _digest(*, sha256: str) -> str:
    return hmac.new(_RECEIPT_KEY, sha256.encode("ascii"), "sha256").hexdigest()


def _terminal_position(*, db: Session, session_id: str, launch_seq: int, owner: str) -> TerminalPosition:
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    state = db.get(FactoryClaudeHookState, session_id)
    tab = db.get(FactoryHostedTab, session_id)
    if (launch is None or launch.user_id != owner or launch.harness != "claude_code"
            or launch.seq != launch_seq or state is None or state.launch_seq != launch.seq
            or tab is None or tab.launch_seq != launch.seq or tab.user_id != owner
            or tab.closed_at or state.conversation_ended or not state.harness_session_id):
        raise HTTPException(409, "inactive terminal")
    return TerminalPosition(conversation=state.harness_session_id, after_turn=state.turn_index)


@router.get("/sessions/{session_id}/submitted-input", dependencies=[Depends(require(WindowProof))])
def terminal_position(*, session_id: str, launch_seq: int, request: Request) -> TerminalPosition:
    from cowork.factory.start_routes import start_owner

    owner = start_owner(request=request)
    with read_transaction(db_uri=get_app_settings().database.uri) as db:
        return _terminal_position(db=db, session_id=session_id, launch_seq=launch_seq, owner=owner)


@router.post("/sessions/{session_id}/submitted-input", dependencies=[Depends(require(WindowProof))], status_code=204)
def terminal_submission(*, session_id: str, body: TerminalSubmission, request: Request) -> None:
    from cowork.factory.start_routes import start_owner

    owner = start_owner(request=request)
    if any(span.end > body.length for span in body.spans):
        raise HTTPException(422, "invalid input spans")
    with write_transaction(db_uri=get_app_settings().database.uri) as db:
        position = _terminal_position(db=db, session_id=session_id, launch_seq=body.launch_seq, owner=owner)
        if (position.conversation, position.after_turn) != (body.conversation, body.after_turn):
            raise HTTPException(409, "terminal turn changed")
        # Bind the next opener only. A second Enter before its hook makes the
        # sequence ambiguous and invalidates both submissions.
        existing = db.get(FactoryPromptSubmission, (body.launch_seq, "next"))
        native = f"{position.conversation}:{position.after_turn + 1}"
        digest = _digest(sha256=body.sha256)
        now = datetime.now(UTC)
        if existing is not None and existing.native_turn == native and now - existing.at <= timedelta(seconds=10):
            digest = ""
        db.merge(FactoryPromptSubmission(launch_seq=body.launch_seq, id="next", kind="terminal", native_turn=native,
                 at=now, prompt=digest, spans=[span.model_dump() for span in body.spans]))


def opens_with_start_line(*, db: Session, session_id: str, prompt: str | None) -> bool:
    """Whether ``prompt`` is the go's start line opening the session's first hook turn: the line the go check wrote,
    or that line without Cowork's skills. The agent list's turns, which may come first, hold no prompt."""
    if not prompt:
        return False
    prior_turn = select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started",
        FactoryEventRow.source == "hook",
    ).exists()
    start = db.exec(select(AskRow.go_start_line, AskRow.go_start_line_without_plugin).where(
        AskRow.launch_session_id == session_id, ~prior_turn,
    )).first()
    return start is not None and prompt in {line for line in start if line is not None}


def start_line_spans(*, db: Session, session_id: str, prompt: str) -> list[PromptSpan]:
    """Where a start line's text came from. The sidecar's own words take the line's first line, and the person's
    note follows on a line of its own (``handoffs._proposal``), so the rest is typed. The coordinator's notes in
    Plan's first line are an agent's words, so a line that holds them has none of the person's. A line the person
    edited on the card is their words throughout, and its first line still shows as the start. A sub-session's
    first message has its own parts (``sub_sessions.first_prompt_spans``)."""
    from cowork.factory.sub_sessions import first_prompt_spans, sub_session_start_of

    if (start := sub_session_start_of(session=db, session_id=session_id)) is not None:
        return first_prompt_spans(prompt=prompt, start=start)
    head, _, note = prompt.partition("\n")
    if holds_coordinator_notes(note):
        return [PromptSpan(start=0, end=len(prompt), origin="start_line")]
    spans = [PromptSpan(start=0, end=len(head), origin="start_line")]
    if note.strip():
        spans.append(PromptSpan(start=len(head) + 1, end=len(prompt), origin="typed"))
    return spans


def _receipt_proves(*, receipt: FactoryPromptSubmission, native_turn: str, prompt: str, at: datetime) -> bool:
    """Whether the window's ``receipt`` is of ``prompt``, submitted just before ``at`` to open ``native_turn``."""
    return (receipt.native_turn == native_turn and timedelta() <= at - receipt.at <= timedelta(seconds=10)
            and hmac.compare_digest(receipt.prompt, _digest(sha256=hashlib.sha256(prompt.encode("utf-8", "surrogatepass")).hexdigest())))


def typed_in_window(*, db: Session, launch_seq: int, native_turn: str, prompt: str, at: datetime) -> bool:
    """Whether the window's own receipt shows that the user submitted ``prompt`` to open ``native_turn``. The receipt
    stays for ``consume_terminal_spans``."""
    receipt = db.get(FactoryPromptSubmission, (launch_seq, "next"))
    return receipt is not None and _receipt_proves(receipt=receipt, native_turn=native_turn, prompt=prompt, at=at)


def _scheduled_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8", "surrogatepass")).hexdigest()


def remember_scheduled_prompts(
    *, db: Session, launch_seq: int, conversation: str, prompts: Iterable[str], at: datetime,
) -> None:
    """Keep digests of the prompts Claude Code will submit by itself, as the hook of a turn's end lists its scheduled
    wakeups and crons, in place of what the launch's last turn end listed. A prompt that comes due while a turn runs is
    still in that turn's list."""
    digests = sorted({_scheduled_digest(prompt) for prompt in prompts if prompt.strip()})
    known = db.get(FactoryPromptSubmission, (launch_seq, _SCHEDULED))
    if digests:
        db.merge(FactoryPromptSubmission(launch_seq=launch_seq, id=_SCHEDULED, kind=_SCHEDULED, native_turn=conversation,
                                         at=at, prompt=json.dumps(digests), spans=[]))
    elif known is not None:
        db.delete(known)


def reads_as_scheduled_prompt(*, db: Session, launch_seq: int, prompt: str) -> bool:
    """Whether ``prompt`` reads as one of the launch's scheduled prompts (``remember_scheduled_prompts``). Claude Code
    submits a due wakeup's or cron's text with nothing that marks it, so the user's own prompt can read the same."""
    known = db.get(FactoryPromptSubmission, (launch_seq, _SCHEDULED))
    if known is None:
        return False
    digests = json.loads(known.prompt)
    return _scheduled_digest(prompt) in digests or (
        prompt.startswith(_AUTONOMOUS_LOOP_TEXT)
        and any(_scheduled_digest(marker) in digests for marker in _AUTONOMOUS_LOOP_MARKERS)
    )


def move_receipt_past_turn(*, db: Session, launch_seq: int, conversation: str, turn_index: int) -> None:
    """Bind the window's receipt of the prompt that was to open ``turn_index`` to the turn after it, once a prompt the
    user didn't submit opened ``turn_index`` first."""
    receipt = db.get(FactoryPromptSubmission, (launch_seq, "next"))
    if receipt is not None and receipt.native_turn == f"{conversation}:{turn_index}":
        receipt.native_turn = f"{conversation}:{turn_index + 1}"


def consume_terminal_spans(*, db: Session, launch_seq: int, event: TurnStarted) -> list[PromptSpan]:
    receipt = db.get(FactoryPromptSubmission, (launch_seq, "next"))
    if receipt is None:
        return []
    db.delete(receipt)
    prompt = event.data.prompt
    if (event.data.opened_by != "user" or not prompt or event.at is None or not _receipt_proves(
            receipt=receipt, native_turn=f"{event.harness_session_id}:{event.data.turn_index}", prompt=prompt, at=event.at)):
        return []
    return [PromptSpan.model_validate(span) for span in receipt.spans]


def allow_engine_input(*, request: Request, session_id: str, prompt: str, spans: list[WindowSpan]) -> EngineSubmission:
    from cowork.factory.engine_events import owns_engine_launch
    from cowork.factory.start_routes import start_owner

    owner = start_owner(request=request)
    if any(span.end > len(prompt) for span in spans):
        raise HTTPException(422, "invalid input spans")
    with read_transaction(db_uri=get_app_settings().database.uri) as db:
        row = active_launch_in_transaction(session=db, session_id=session_id)
        if row is None or row.user_id != owner or not owns_engine_launch(db=db, launch=row):
            raise HTTPException(404, "factory_session_not_found")
        return EngineSubmission(launch_seq=row.seq, spans=spans)


def save_engine_input(*, db_uri: str, submission: EngineSubmission, session_id: str,
                      turn_id: str, prompt: str, steer: bool = False) -> None:
    from cowork.factory.event_stream import bounded_data

    try:
        with write_transaction(db_uri=db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=session_id)
            if not launch or launch.seq != submission.launch_seq or launch.harness != "codex_engine":
                return
            when = datetime.now(UTC)
            spans = [PromptSpan(**span.model_dump()) for span in submission.spans]
            if submission.tray_send_id is not None:
                from cowork.factory.models import LibraryTraySendRow

                send = db.get(LibraryTraySendRow, submission.tray_send_id)
                if (send is None or send.session_id != session_id or send.harness != launch.harness
                        or send.engine_instruction_id != submission.tray_instruction_id
                        or (send.owner_user_id, send.project_id) != (launch.user_id, launch.project_id)
                        or prompt != "".join(part["text"] for part in send.parts)):
                    return
                spans = [PromptSpan.model_validate(label) for label in send.spans]
            event = TurnStarted(user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
                                session_id=session_id, harness="codex_engine", source="engine", at=when,
                                data=TurnStartedData(opened_by="user", turn_index=0, engine_turn_id=turn_id,
                                                     prompt=prompt, spans=spans))
            body = bounded_data(event=event)
            db.add(FactoryPromptSubmission(launch_seq=launch.seq, id=str(uuid4()) if steer else "turn:" + turn_id,
                            kind="steer" if steer else "turn", native_turn=turn_id, at=when,
                            prompt=body["prompt"], spans=body["spans"]))
    except SQLAlchemyError:
        # The engine has already accepted this input. A provenance write
        # failure makes it ineligible for memory, and leaves its turn running.
        logger.warning("Could not record Factory input for its engine turn")


def apply_engine_input(*, db: Session, launch: FactoryEventRow, event: TurnStarted) -> TurnStarted:
    if event.data.opened_by == "start_line":
        start = db.exec(select(AskRow.go_start_line).where(AskRow.launch_session_id == launch.session_id)).first()
        if start:
            event = event.model_copy(update={"data": event.data.model_copy(update={
                "prompt": start, "spans": [PromptSpan(start=0, end=len(start), origin="start_line")],
            })})
    receipt = db.get(FactoryPromptSubmission, (launch.seq, "turn:" + event.data.engine_turn_id))
    if receipt is not None:
        if event.data.opened_by == "user":
            event = event.model_copy(update={"data": event.data.model_copy(update={
                "prompt": receipt.prompt, "spans": [PromptSpan.model_validate(span) for span in receipt.spans],
            })})
        db.delete(receipt)
    return event


class SteerInput(BaseModel):
    id: str
    at: datetime
    prompt: str
    spans: list[PromptSpan]


def engine_steer_inputs(*, db: Session, launch_seq: int, engine_turn_id: str) -> list[SteerInput]:
    rows = db.exec(select(FactoryPromptSubmission).where(
        FactoryPromptSubmission.launch_seq == launch_seq, FactoryPromptSubmission.kind == "steer",
        FactoryPromptSubmission.native_turn == engine_turn_id,
    ).order_by(col(FactoryPromptSubmission.at).desc())).all()
    return [SteerInput.model_validate(row, from_attributes=True) for row in rows]


def engine_steer_input_by_id(*, db: Session, launch_seq: int, receipt_id: str) -> SteerInput | None:
    row = db.get(FactoryPromptSubmission, (launch_seq, receipt_id))
    return SteerInput.model_validate(row, from_attributes=True) if row and row.kind == "steer" else None
