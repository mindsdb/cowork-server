"""Deliver Library sends through the Code engine and join native turns to the send they consumed."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from sqlmodel import Session, col, select

from cowork.coding.contracts import CodingEvent, EventType
from cowork.coding.control_errors import InstructionQueueFull, NoActiveTurn, TrayQuestionPending
from cowork.factory.engine_capture import is_confirmed_steer
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SessionLaunchingData, TurnEndedData, TurnStartedData
from cowork.factory.input_contracts import EngineSubmission, TrayInput
from cowork.factory.models import FactoryEventRow, FactorySessionRow, LibraryTraySendRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.tray_joins import attend, return_send, send_changed
from cowork.factory.tray_message import TrayMessagePart
from cowork.factory.write_path import read_transaction, write_transaction


def _message(*, send: LibraryTraySendRow) -> str:
    return "".join(TrayMessagePart.model_validate(part).text for part in send.parts)


def _changed(*, db: Session, send: LibraryTraySendRow) -> None:
    db.add(send)
    db.flush()
    append_in_transaction(session=db, event=send_changed(session=db, send=send, source="sidecar"))


def current_instruction(*, db_uri: str, session_id: str, submission: EngineSubmission) -> bool:
    """A queued instruction loses permission to run when its send returns or changes recipient."""
    with read_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, submission.tray_send_id)
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        return (
            send is not None and launch is not None and launch.seq == submission.launch_seq
            and (launch.user_id, launch.project_id, launch.harness) == (send.owner_user_id, send.project_id, send.harness)
            and send.session_id == session_id and send.engine_instruction_id == submission.tray_instruction_id
            and send.harness == "codex_engine" and _waiting(send=send)
        )


def reopening_send(*, db_uri: str, session_id: str, submission: EngineSubmission) -> bool:
    """Whether ``submission`` delivers the send whose go reopened the ended engine writer ``session_id``, on the
    reopen's own launch (``tray.retry_send`` with ``reopen``). End agent cancelled the writer's task, and Code refuses
    a Library send to a cancelled task until the user resumes it; the user's Reopen and Send are that resume."""
    from cowork.factory.tray_reopen import reopen_go_used

    with read_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, submission.tray_send_id)
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        return (
            send is not None and launch is not None and launch.seq == submission.launch_seq
            and launch.harness == "codex_engine" and send.session_id == session_id
            and SessionLaunchingData.model_validate(launch.data).relaunch == "reopen"
            and reopen_go_used(session=db, send=send)
        )


def _open_question(*, db: Session, send: LibraryTraySendRow) -> bool:
    from cowork.factory.session_state import SessionProjection

    row = db.get(FactorySessionRow, send.session_id)
    if row is None or (row.user_id, row.project_id) != (send.owner_user_id, send.project_id):
        return False
    projection = SessionProjection.model_validate(row.projection)
    return bool(projection.blocking_asks or projection.state in {"needs_you", "waiting_on_approval", "waiting_on_trust"})


def factory_question_pending(*, db_uri: str, send_id: str) -> bool:
    with read_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, send_id)
        return send is not None and _open_question(db=db, send=send)


def _held(*, send: LibraryTraySendRow) -> bool:
    return send.state == "next_step" and send.reason == "needs_you" and send.engine_instruction_id is None


def _hold(*, db: Session, send: LibraryTraySendRow) -> None:
    if not _held(send=send):
        send.state, send.reason, send.engine_instruction_id = "next_step", "needs_you", None
        send.entered_at, send.check_due_at = None, None
        send.updated_at = datetime.now(UTC)
        _changed(db=db, send=send)


def hold_engine_instruction(*, db_uri: str, submission: EngineSubmission) -> None:
    with write_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, submission.tray_send_id)
        if send is not None and send.engine_instruction_id == submission.tray_instruction_id and _waiting(send=send):
            _hold(db=db, send=send)
    notifier_for(db_uri=db_uri).publish()


def wake_engine_sends(*, db_uri: str) -> None:
    """Resume the recipient's oldest held send first, once its human question has closed."""
    from cowork.factory.engine_plan_go import desktop_code_service
    from cowork.factory.tray import TrayError

    with read_transaction(db_uri=db_uri) as db:
        held = db.exec(select(LibraryTraySendRow).where(
            LibraryTraySendRow.harness == "codex_engine", LibraryTraySendRow.state == "next_step",
            LibraryTraySendRow.reason == "needs_you", col(LibraryTraySendRow.engine_instruction_id).is_(None),
            col(LibraryTraySendRow.closed_at).is_(None),
        ).order_by(col(LibraryTraySendRow.created_at), col(LibraryTraySendRow.send_id))).all()
        ready = [(send.send_id, send.session_id) for send in held if not _open_question(db=db, send=send)]
    if not ready:
        return
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    for send_id, session_id in ready:
        try:
            task = service.get_session(session_id)
        except (KeyError, ValueError, RuntimeError, OSError):
            task = None  # The normal dispatch rechecks the session and returns its notes if it disappeared.
        if task is not None and (task.pending_question or task.pending_approval):
            continue
        try:
            deliver_engine_send(db_uri=db_uri, send_id=send_id)
        except TrayError:
            # Dispatch has persisted the refusal, or the send was returned or moved.
            continue


def _waiting(*, send: LibraryTraySendRow) -> bool:
    return send.closed_at is None and (
        send.state in {"sending", "next_step", "typed"}
        or (send.state == "read" and send.reading_turn_index is None)
        or (send.state == "needs_attention" and send.reason in {"queued_too_long", "typed_not_sent"})
    )


def native_input_pending(*, send: LibraryTraySendRow) -> bool:
    """Both native harnesses can still consume timed-out input. A started engine turn
    is already admitted even while its turn-start event is on its way."""
    return (send.harness in {"anton", "codex_engine"} and send.reading_turn_index is None
            and send.state != "read" and _waiting(send=send))


def deliver_engine_send(*, db_uri: str, send_id: str) -> Literal["queued", "started"]:
    """Claim the send before giving Code its input. A replay reads the accepted outcome."""
    from cowork.factory.engine_plan_go import desktop_code_service
    from cowork.factory.engine_wrap_up import EngineUnavailable, send_engine_text
    from cowork.factory.tray import TrayError

    with write_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, send_id)
        if send is None or send.harness != "codex_engine":
            raise TrayError(code="not_found")
        if send.engine_instruction_id is not None:
            if send.state == "returned":
                raise TrayError(code="queue_full" if send.reason == "queue_full" else "engine_unavailable")
            return "queued" if send.writer_state == "working" else "started"
        if (send.state not in {"sending", "queued"} and not _held(send=send)) or send.closed_at is not None:
            raise TrayError(code="engine_unavailable")
        session_id = send.session_id
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        if (launch is None or launch.harness != "codex_engine"
                or (launch.user_id, launch.project_id) != (send.owner_user_id, send.project_id)):
            return_send(send=send, reason="not_delivered", at=datetime.now(UTC))
            _changed(db=db, send=send)
            launch_seq = None
        else:
            launch_seq = launch.seq
            instruction_id = str(uuid4())
            submission = EngineSubmission(
                launch_seq=launch_seq, spans=[], tray_send_id=send_id, tray_instruction_id=instruction_id,
            )
            text = _message(send=send)
            send.engine_instruction_id = instruction_id
            send.entered_at = send.updated_at = datetime.now(UTC)
            # Leave a claim the sidecar loses before Code accepts it on the existing sending timeout.
            send.state, send.writer_state = "sending", "working"
            send.reason, send.check_due_at = None, None
            _changed(db=db, send=send)
    if launch_seq is None:
        notifier_for(db_uri=db_uri).publish()
        raise TrayError(code="engine_unavailable")

    failure: Literal["queue_full", "engine_unavailable"] | None = None
    delivered: Literal["queued", "started"] = "queued"
    try:
        service = desktop_code_service(db_uri=db_uri)
        if service is None:
            raise EngineUnavailable("the desktop engine is unavailable")
        try:
            service.queue_turn(session_id, text, factory_input=submission)
        except NoActiveTurn:
            task = service.get_session(session_id)
            if (task.pending_question is not None or task.pending_approval is not None
                    or factory_question_pending(db_uri=db_uri, send_id=send_id)):
                raise TrayQuestionPending
            send_engine_text(db_uri=db_uri, session_id=session_id, text=text, factory_input=submission)
            delivered = "started"
    except TrayQuestionPending:
        hold_engine_instruction(db_uri=db_uri, submission=submission)
        return "queued"
    except InstructionQueueFull:
        failure = "queue_full"
    except (KeyError, ValueError, RuntimeError, OSError):
        failure = "engine_unavailable"

    with write_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, send_id)
        if send is not None and send.engine_instruction_id == instruction_id:
            if failure is not None and _waiting(send=send):
                return_send(send=send, reason="queue_full" if failure == "queue_full" else "not_delivered",
                            at=datetime.now(UTC))
                _changed(db=db, send=send)
            elif failure is None and delivered == "queued" and send.state == "sending":
                # A turn end racing the handoff may already have set the ten-minute check.
                send.state, send.updated_at = "next_step", datetime.now(UTC)
                _changed(db=db, send=send)
            elif failure is None and delivered == "started":
                send.writer_state = "idle"
                if send.state == "sending" and send.reading_turn_index is None:
                    send.state, send.reason, send.check_due_at = "read", None, None
                    send.read_at = send.updated_at = datetime.now(UTC)
                    _changed(db=db, send=send)
                else:
                    db.add(send)
    notifier_for(db_uri=db_uri).publish()
    if failure is not None:
        raise TrayError(code=failure)
    return delivered


def _read(*, db: Session, send: LibraryTraySendRow, started: FactoryEventRow, turn_id: str, at: datetime) -> None:
    send.reading_turn_index = TurnStartedData.model_validate(started.data).turn_index
    send.reading_prompt_id = turn_id
    send.state, send.reason, send.check_due_at = "read", None, None
    send.read_at = send.updated_at = at
    _changed(db=db, send=send)


def read_anton_input(*, db: Session, key: TrayInput, started: FactoryEventRow, turn_id: str) -> bool:
    send = db.get(LibraryTraySendRow, key.send_id)
    if (send is None or send.harness != "anton" or send.session_id != started.session_id
            or send.owner_user_id != started.user_id or send.project_id != started.project_id
            or send.release_attempt_id != key.attempt_id
            or not _waiting(send=send) or not key.matches(text=_message(send=send))):
        return False
    _read(db=db, send=send, started=started, turn_id=turn_id, at=started.at)
    return True


def read_engine_receipt(*, db: Session, launch: FactoryEventRow, raw: CodingEvent) -> None:
    send_id = raw.data.get("factory_tray_send")
    instruction_id = raw.data.get("factory_tray_instruction")
    if not isinstance(send_id, str) or not isinstance(instruction_id, str):
        return
    send = db.get(LibraryTraySendRow, send_id)
    if (send is None or send.engine_instruction_id != instruction_id or send.harness != "codex_engine"
            or (send.session_id, send.owner_user_id, send.project_id) != (launch.session_id, launch.user_id, launch.project_id)
            or not _waiting(send=send)):
        return
    if (raw.type, raw.title) in {
        (EventType.session, "Queued instruction removed"), (EventType.error, "Follow-up not delivered"),
    }:
        reason = "removed_by_user" if raw.type == EventType.session else "not_delivered"
        return_send(send=send, reason=reason, at=raw.timestamp)
        _changed(db=db, send=send)
        return
    if (raw.type, raw.title) in {(EventType.error, "Coding agent failed"), (EventType.session, "Task stopped")}:
        # The runtime can fail to open before it has a native turn id.
        reason = "turn_error" if raw.type == EventType.error else "writer_stopped"
        attend(send=send, reason=reason, at=raw.timestamp)
        _changed(db=db, send=send)
        return
    if is_confirmed_steer(raw):
        turn_id = raw.data["factory_steer_turn_id"]
    elif raw.type == EventType.session and raw.title == "Agent started" and raw.phase == "started":
        turn_id = raw.turn_id
    else:
        return
    if not isinstance(turn_id, str) or not turn_id:
        return
    events = select(FactoryEventRow).where(FactoryEventRow.session_id == launch.session_id,
                                           FactoryEventRow.seq > launch.seq, FactoryEventRow.source == "engine")
    started = db.exec(events.where(FactoryEventRow.kind == "turn.started",
                                    col(FactoryEventRow.data)["engine_turn_id"].as_string() == turn_id)
                      .order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if started is None:
        return
    _read(db=db, send=send, started=started, turn_id=turn_id, at=raw.timestamp)
    # Codex can confirm a Steer after its target turn has already ended.
    ended = db.exec(events.where(FactoryEventRow.kind == "turn.ended", FactoryEventRow.seq > started.seq,
                                  col(FactoryEventRow.data)["turn_index"].as_integer() == send.reading_turn_index)
                    .limit(1)).first()
    if ended is not None:
        from cowork.factory.tray_joins import settle_native_send
        result = TurnEndedData.model_validate(ended.data)
        if is_confirmed_steer(raw) and not result.reply and isinstance(raw.data.get("factory_tray_reply"), str):
            result = result.model_copy(update={"reply": raw.data["factory_tray_reply"]})
        settle_native_send(session=db, send=send, ended=result, at=ended.at)
