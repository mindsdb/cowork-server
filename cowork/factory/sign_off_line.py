"""Carry a person's Sign off to an agent whose own work goes on after its sign-off.

Review goes on to Ask for reviews and PR review to Post after Your sign-off, and so do Build and Debug to their draft
PR requests when ``pr_create_draft`` is offered to them. Their Sign off opens no next agent
(``cowork.factory.handoffs.sign_off_successor``), so the answer marks the hand-off's ``continue_line``
(``cowork.factory.handoff_answers``), and Cowork sends the agent ``SIGN_OFF_LINE`` as the person's own input: the
person's click carried to the agent, never a turn Cowork starts on its own. A hosted tab gets the line through desktop
main's send queue, box ``sign_off_delivery`` (``cowork.factory.send_records``), which holds it while the tab shows a
dialog or runs a turn. A Codex engine agent gets it as a Code turn, queued behind a running one, which the answer route
starts after its response (``cowork.factory.ask_routes.answer_ask``).

Each send claims the ask's ``go_used_at`` first, as a compare-and-set, so one Sign off sends one line. A Codex engine
send that fails clears its claim, so the line stays due: the sweep after the desktop's next MindsHub credential push
sends it (send_due_sign_off_lines).
"""

import logging
from datetime import UTC, datetime

from typing import Protocol

from sqlmodel import Session, col, select

from cowork.coding.contracts import CodingSession, SessionStatus
from cowork.coding.control_errors import NoActiveTurn
from cowork.coding.engines.base import EngineCredentials
from cowork.factory.ask_records import Ask, Handoff
# The writer's sender lock serializes this send with a build turn's (``cowork.factory.engine_plan_go``).
from cowork.factory.engine_plan_go import _sender_lock, desktop_code_service, desktop_credentials
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.send_record_contracts import SIGN_OFF_LINE
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: A task in either state still runs its turn, so the line queues behind it.
_TURN_RUNNING = {SessionStatus.running, SessionStatus.awaiting_approval}


def continues(ask: Ask) -> bool:
    """Whether the answer signed off an agent whose own work goes on after its sign-off."""
    return (ask.kind == "sign_off" and ask.state == "answered" and ask.decision == "sign_off"
            and ask.handoff is not None and ask.handoff.continue_line)


def _due(*, row: AskRow) -> bool:
    """Whether the answered sign-off ``row`` still owes its agent the line."""
    if (row.kind != "sign_off" or row.state != "answered" or row.decision != "sign_off" or row.handoff is None
            or row.session_id is None or row.go_used_at is not None):
        return False
    return Handoff.model_validate(row.handoff).continue_line


def claim_typed_line(*, session: Session, owner: str, project_id: str, ask_id: str, session_id: str) -> bool:
    """Claim the line of the owner's answered sign-off ``ask_id`` for a send into the hosted tab of ``session_id``,
    inside the send record's write transaction. False when the ask is not that agent's due sign-off, or another send
    already claimed it."""
    row = session.get(AskRow, ask_id)
    if (row is None or (row.user_id, row.project_id) != (owner, project_id) or row.session_id != session_id
            or not _due(row=row)):
        return False
    row.go_used_at = datetime.now(UTC)
    session.add(row)
    return True


def _engine_agent_waits(*, db: Session, session_id: str) -> bool:
    """Whether a Codex engine agent can't take the line now: it ended, or a Stop is stopping or stopped it. A stopped
    agent reads its sign-off when the person resumes it, as its frame says."""
    state = last_launch_state_in_transaction(session=db, session_id=session_id)
    if state is None or not state[1] or state[0].harness != "codex_engine":
        return True
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return False
    projection = SessionProjection.model_validate(stored.projection)
    return projection.stop_attempt is not None or projection.state == "stopped"


def _claim_engine_line(*, db_uri: str, ask_id: str) -> tuple[str, datetime] | None:
    """Claim a Codex engine agent's due line, as a compare-and-set in one write: its session id and the claim's mark,
    or None when nothing is due or the agent can't take it now."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None or row.harness != "codex_engine" or not _due(row=row):
            return None
        assert row.session_id is not None
        if _engine_agent_waits(db=db, session_id=row.session_id):
            return None
        row.go_used_at = datetime.now(UTC)
        db.add(row)
        return row.session_id, row.go_used_at


def _clear_claim(*, db_uri: str, ask_id: str, used_at: datetime) -> None:
    """Clear a claim whose turn didn't start, so the line stays due. A mark that is no longer this claim's stays."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is not None and row.go_used_at == used_at:
            row.go_used_at = None
            db.add(row)


class LineTurns(Protocol):
    """The part of Code's service that reads a task, and starts its next turn or queues one behind it, as the Chat's
    composer does (``cowork.api.v1.endpoints.coding``)."""

    def get_session(self, session_id: str) -> CodingSession: ...

    def submit_turn(self, session_id: str, prompt: str, credentials: EngineCredentials) -> CodingSession: ...

    def queue_turn(self, session_id: str, prompt: str) -> CodingSession: ...


def send_engine_line(*, db_uri: str, ask_id: str, service: LineTurns, credentials: EngineCredentials) -> bool:
    """Send a Codex engine agent its due line: a new turn when its task runs none, or a queued turn behind the running
    one. True when the line went to Code. With no MindsHub key the engine can't open, so the line stays due. A send
    that raises clears its claim, so the line stays due for the next sweep. It holds the writer's sender lock, as a
    build turn's send does (``cowork.factory.engine_plan_go``)."""
    if not credentials.minds_api_key:
        return False
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        session_id = row.session_id if row is not None else None
    if session_id is None:
        return False
    with _sender_lock(session_id):
        claim = _claim_engine_line(db_uri=db_uri, ask_id=ask_id)
        if claim is None:
            return False
        _, used_at = claim
        try:
            try:
                task = service.get_session(session_id)
            except KeyError:
                # The task was deleted through Code's API, which leaves the agent nothing to read.
                return False
            if task.status in _TURN_RUNNING:
                try:
                    service.queue_turn(session_id, SIGN_OFF_LINE)
                    return True
                except NoActiveTurn:
                    pass
            service.submit_turn(session_id, SIGN_OFF_LINE, credentials)
            return True
        except Exception:
            _clear_claim(db_uri=db_uri, ask_id=ask_id, used_at=used_at)
            raise


def send_engine_sign_off_line_now(*, db_uri: str, ask_id: str) -> None:
    """Send a Codex engine agent its line with the desktop's own Code service and credentials. The answer route runs
    it after its response; a failure is logged, and the line stays due for the next sweep."""
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    try:
        send_engine_line(db_uri=db_uri, ask_id=ask_id, service=service, credentials=desktop_credentials())
    except Exception as error:  # noqa: BLE001 - the claim is cleared, and the next sweep sends the line.
        logger.warning("Could not send a Factory agent the line of its sign-off",
                       extra={"ask_id": ask_id, "error_type": type(error).__name__})


def send_due_sign_off_lines(*, db_uri: str) -> None:
    """Send each Codex engine agent the line a Sign off left due, such as one answered while the desktop had no
    MindsHub key. The desktop's credential push runs it after its response
    (``cowork.api.v1.endpoints.runtime_credential``)."""
    with read_transaction(db_uri=db_uri) as db:
        due = db.exec(select(AskRow.ask_id).where(
            AskRow.kind == "sign_off", AskRow.state == "answered", AskRow.decision == "sign_off",
            AskRow.harness == "codex_engine", col(AskRow.go_used_at).is_(None),
            col(AskRow.handoff)["continue_line"].as_boolean().is_(True),
        )).all()
    for ask_id in due:
        send_engine_sign_off_line_now(db_uri=db_uri, ask_id=ask_id)
