"""Carry a person's Sign off to an agent whose own work goes on after its sign-off.

Review goes on to Ask for reviews and PR review to Post after Your sign-off, and so do Build and Debug to their draft
PR requests when ``pr_create_draft`` is offered to them. Their Sign off opens no next agent
(``cowork.factory.handoffs.sign_off_successor``), so the answer marks the hand-off's ``continue_line``
(``cowork.factory.handoff_answers``) on a harness Cowork has a sender for (LINE_HARNESSES), and Cowork sends the agent
``SIGN_OFF_LINE`` as the person's own input: the person's click carried to the agent, never a turn Cowork starts on its
own. A hosted tab gets the line through desktop main's send queue, box ``sign_off_delivery``
(``cowork.factory.send_records``), which holds it while the tab shows a dialog. A Codex engine agent gets it as a Code
turn, queued behind a running one, which the answer route starts after its response
(``cowork.factory.ask_routes.answer_ask``).

Each send claims the ask's ``go_used_at`` first, as a compare-and-set, so one Sign off sends one line. A Codex engine
send that fails clears its claim, so the line stays due: the answer route tries again after each of
``engine_plan_go.REFUSED_MOVE_WAITS``, and the sweep after the desktop's next MindsHub credential push sends it
(send_due_sign_off_lines). A claim that a process which ended mid-send left is claimed again by the rule a plan go's
send uses (``engine_plan_go.claim_stranded``). A Codex engine agent that ended, or that a Stop is stopping or stopped,
can't take the line, so its send sets the claim and sends nothing: no line fires late, after a Resume. Such a claim
never reads as stranded, since an agent leaves Stopped only through a turn, which moves its task past the claim. Its
frame tells it to read its sign-off first whatever starts its next turn (``cowork.factory.launch_frame``).
"""

import logging
import time
from datetime import UTC, datetime

from sqlmodel import Session, col, select

from cowork.coding.control_errors import EngineRecordsDeleted, NoActiveTurn, StateConflict
from cowork.coding.engines.base import EngineCredentials
from cowork.factory.ask_records import Harness
from cowork.factory.contract import HOSTED_HARNESSES
from cowork.factory.engine_plan_go import (
    REFUSED_MOVE_WAITS,
    TURN_RUNNING,
    GoClaim,
    claim_stranded,
    clear_claim,
    desktop_code_service,
    desktop_credentials,
    sender_lock,
)
from cowork.factory.engine_wrap_up import EngineTexts
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.send_record_contracts import SIGN_OFF_LINE
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: The harnesses Cowork has a sender of the line for: desktop main types it into a hosted tab, and the sidecar gives
#: it to a Codex engine agent. An Anton agent has none, so its Sign off asks for no line.
LINE_HARNESSES: frozenset[Harness] = frozenset({*HOSTED_HARNESSES, "codex_engine"})


def _line_asks():
    """The conditions that pick a Sign off whose agent's own work goes on after it: an answered sign-off the person
    signed off, whose hand-off ``handoff_answers._decide`` marked ``continue_line``. The answer's receipt, both claims
    and the sweep read them."""
    return (AskRow.kind == "sign_off", AskRow.state == "answered", AskRow.decision == "sign_off",
            col(AskRow.session_id).is_not(None), col(AskRow.handoff)["continue_line"].as_boolean().is_(True))


def _engine_line_asks():
    """The line asks (_line_asks) of Codex engine agents, which the sidecar sends."""
    return (*_line_asks(), AskRow.harness == "codex_engine")


def continues(*, db_uri: str, ask_id: str) -> bool:
    """Whether the answer to ``ask_id`` signed off an agent whose own work goes on after its sign-off, read after the
    answer committed."""
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(AskRow.ask_id).where(AskRow.ask_id == ask_id, *_line_asks())).first() is not None


def claim_typed_line(*, session: Session, owner: str, project_id: str, ask_id: str, session_id: str) -> bool:
    """Claim the line of the owner's answered sign-off ``ask_id`` for a send into the hosted tab of ``session_id``,
    inside the send record's write transaction. False when the ask is not that agent's due sign-off, or another send
    already claimed it."""
    row = session.exec(select(AskRow).where(
        AskRow.ask_id == ask_id, AskRow.user_id == owner, AskRow.project_id == project_id,
        AskRow.session_id == session_id, col(AskRow.go_used_at).is_(None), *_line_asks(),
    )).first()
    if row is None:
        return False
    row.go_used_at = datetime.now(UTC)
    session.add(row)
    return True


def _engine_agent_waits(*, db: Session, session_id: str) -> bool:
    """Whether a Codex engine agent can't take the line: it ended, or a Stop is stopping or stopped it."""
    state = last_launch_state_in_transaction(session=db, session_id=session_id)
    if state is None or not state[1] or state[0].harness != "codex_engine":
        return True
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return False
    projection = SessionProjection.model_validate(stored.projection)
    return projection.stop_attempt is not None or projection.state == "stopped"


def _engine_line(*, db: Session, ask_id: str) -> AskRow | None:
    return db.exec(select(AskRow).where(AskRow.ask_id == ask_id, *_engine_line_asks())).first()


def _consume_lines(*, db_uri: str, ask_ids: list[str]) -> None:
    """Set the claim of each due line whose agent can't take it, in one write, so it never goes."""
    if not ask_ids:
        return
    with write_transaction(db_uri=db_uri) as db:
        for row in db.exec(select(AskRow).where(col(AskRow.ask_id).in_(ask_ids), *_engine_line_asks())).all():
            assert row.session_id is not None
            if row.go_used_at is None and _engine_agent_waits(db=db, session_id=row.session_id):
                row.go_used_at = datetime.now(UTC)
                db.add(row)


def _claim_engine_line(*, db_uri: str, ask_id: str, stranded: datetime | None) -> GoClaim | None:
    """Claim a Codex engine agent's line, as a compare-and-set in one write. None when the line is no longer due, or
    the agent can't take it now. With ``stranded``, the claim replaces that mark (``engine_plan_go.claim_stranded``)."""
    with write_transaction(db_uri=db_uri) as db:
        row = _engine_line(db=db, ask_id=ask_id)
        if row is None or row.go_used_at != stranded:
            return None
        assert row.session_id is not None
        if _engine_agent_waits(db=db, session_id=row.session_id):
            return None
        row.go_used_at = datetime.now(UTC)
        db.add(row)
        return GoClaim(ask_id=row.ask_id, used_at=row.go_used_at)


def _give_line(*, service: EngineTexts, session_id: str, credentials: EngineCredentials) -> None:
    """Queue the line behind the agent's running turn, or start a turn on it when none runs, as a Stop's wrap-up text
    goes (``cowork.factory.engine_wrap_up``). Code refuses a new turn while a turn holds the task even when its status
    still reads idle, and takes a queued one then, so the queue goes first."""
    try:
        service.queue_turn(session_id, SIGN_OFF_LINE)
    except NoActiveTurn:
        service.submit_turn(session_id, SIGN_OFF_LINE, credentials)


def send_engine_line(*, db_uri: str, ask_id: str, service: EngineTexts, credentials: EngineCredentials) -> bool:
    """Send a Codex engine agent its due line: a turn queued behind its running one, or a new turn (_give_line). True
    when the line went to Code.

    An agent that can't take the line (_engine_agent_waits) gets none, and its due line is claimed, so it never goes.
    With no MindsHub key the engine can't open, so the line stays due. A send that raises clears its claim, so the
    line stays due for the next sender. A claim that nothing changed the task after, on a task that runs no turn, comes
    from a process that ended mid-send, and is claimed again (``engine_plan_go.claim_stranded``). The send holds the
    agent's sender lock from its first read to its clear, as a build turn's send does
    (``cowork.factory.engine_plan_go.sender_lock``).
    """
    with read_transaction(db_uri=db_uri) as db:
        row = _engine_line(db=db, ask_id=ask_id)
        session_id = row.session_id if row is not None else None
    if session_id is None:
        return False
    with sender_lock(session_id):
        with read_transaction(db_uri=db_uri) as db:
            row = _engine_line(db=db, ask_id=ask_id)
            if row is None:
                return False
            mark = row.go_used_at
            waits = _engine_agent_waits(db=db, session_id=session_id)
        if waits:
            _consume_lines(db_uri=db_uri, ask_ids=[ask_id])
            return False
        if mark is not None:
            try:
                task = service.get_session(session_id)
            except KeyError:
                # The task was deleted through Code's API, which leaves the agent nothing to read.
                return False
            if task.status in TURN_RUNNING or not claim_stranded(mark=mark, task=task):
                return False
        if not credentials.minds_api_key:
            return False
        claim = _claim_engine_line(db_uri=db_uri, ask_id=ask_id, stranded=mark)
        if claim is None:
            return False
        try:
            _give_line(service=service, session_id=session_id, credentials=credentials)
        except KeyError:
            # The task was deleted through Code's API, which leaves the agent nothing to read, so the claim stays.
            return False
        except Exception:
            clear_claim(db_uri=db_uri, claim=claim)
            raise
        return True


def _log_line_failure(*, ask_id: str, error: Exception) -> None:
    logger.warning("Could not send a Factory agent the line of its sign-off",
                   extra={"ask_id": ask_id, "error_type": type(error).__name__})


def send_engine_sign_off_line_now(*, db_uri: str, ask_id: str) -> None:
    """Send a Codex engine agent its line with the desktop's own Code service and credentials. The answer route runs
    it after its response.

    A send that Code refuses for a moment, while a reservation holds the task or because the task just changed, is
    tried again after each of the ``engine_plan_go.REFUSED_MOVE_WAITS``, as a plan go's send is
    (``engine_plan_go.reconcile_writer_now``). A failure after that is logged, and the line stays due for the sweep.
    """
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    credentials = desktop_credentials()
    for wait in (*REFUSED_MOVE_WAITS, None):
        try:
            send_engine_line(db_uri=db_uri, ask_id=ask_id, service=service, credentials=credentials)
            return
        except (RuntimeError, StateConflict) as error:
            if wait is None or isinstance(error, EngineRecordsDeleted):
                _log_line_failure(ask_id=ask_id, error=error)
                return
        except Exception as error:  # noqa: BLE001 - the claim is cleared, and the next sweep sends the line.
            _log_line_failure(ask_id=ask_id, error=error)
            return
        time.sleep(wait)


def send_due_sign_off_lines(*, db_uri: str) -> None:
    """Send each Codex engine agent the line a Sign off left due, such as one answered while the desktop had no
    MindsHub key, or whose claim a process that ended mid-send left. The desktop's credential push runs it after its
    response (``cowork.api.v1.endpoints.runtime_credential``).

    One read sorts the line asks: a due line whose agent can't take it is claimed with the others in one write, and
    sends nothing; a claimed line of such an agent is skipped. Only an agent that can take its line reaches Code.
    """
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(select(AskRow.ask_id, AskRow.session_id, AskRow.go_used_at).where(*_engine_line_asks())).all()
        waiting: list[str] = []
        owed: list[str] = []
        for ask_id, session_id, mark in rows:
            assert session_id is not None
            if not _engine_agent_waits(db=db, session_id=session_id):
                owed.append(ask_id)
            elif mark is None:
                waiting.append(ask_id)
    _consume_lines(db_uri=db_uri, ask_ids=waiting)
    if not owed:
        return
    credentials = desktop_credentials()
    for ask_id in owed:
        try:
            send_engine_line(db_uri=db_uri, ask_id=ask_id, service=service, credentials=credentials)
        except Exception as error:  # noqa: BLE001 - one agent's failed send leaves the other agents' lines.
            _log_line_failure(ask_id=ask_id, error=error)
