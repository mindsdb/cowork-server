"""Carry a person's Sign off to an agent whose own work goes on after its sign-off.

Review goes on to its closing note and PR review to Post after Your sign-off, and so do Build and Debug to their draft
PR requests when ``pr_create_draft`` is offered to them (``cowork.factory.handoffs.sign_off_successor``). Plan goes on
to create its Linear ticket when its draft's Sign off leaves one due (``Handoff.linear_ticket_due``). Such a Sign off
opens no next agent, so the answer marks the hand-off's ``continue_line`` (``cowork.factory.handoff_answers``) on a
harness Cowork has a sender for (LINE_HARNESSES), and Cowork sends the agent ``SIGN_OFF_LINE`` as the person's own
input: the person's click carried to the agent, never a turn Cowork starts on its own. A hosted tab gets the line
through desktop main's send queue, box ``sign_off_delivery`` (``cowork.factory.send_records``), which holds it while
the tab shows a dialog. A Codex engine agent gets it as a Code turn, queued behind a running one, which the answer
route starts after its response (``cowork.factory.ask_routes.answer_ask``). An Anton agent's Sign off asks for no such
line, since this module has no sender for it. ``cowork.factory.anton_ticket_line`` sends an Anton Plan whose ticket is
due a line of its own.

Each send claims the ask's ``go_used_at`` first, as a compare-and-set, so one Sign off sends one line. A Codex engine
send that fails clears its claim, so the line stays due: the answer route tries again after each of
``engine_plan_go.REFUSED_MOVE_WAITS``, and the sweep after the desktop's next MindsHub credential push sends it
(send_due_sign_off_lines). A claim that a process which ended mid-send left is claimed again
(``engine_plan_go.claim_stranded``). A Codex engine agent that ended, or that a Stop is stopping or stopped,
can't take the line, so its send sets the claim and sends nothing: no line fires late, after a Resume. Such a claim
never reads as stranded, since an agent leaves Stopped only through a turn, which moves its task past the claim. Its
frame tells it to read its sign-off first whatever starts its next turn (``cowork.factory.launch_frame``).

A person's answer to a stop that the stage's skill declares (``cowork.factory.skill_stops``) goes the same ways, as
``SKILL_STEP_LINE``. That line names no step, so it goes only while the agent still waits where the answer left it
(_carried_answer), and never reaches a later stop. Cowork sends it by itself only while no Stop and no end of the
agent followed the answer (skill_line_due), and a queued one is checked again before it types
(queued_line_still_due), so a line from before a Stop never goes out by itself after Resume. A line that can no longer
go by itself is claimed with nothing sent, once no Stop is still under way (skill_line_gone).

Continue, on the agent's page, carries the same click again when the line never reached the agent
(``cowork.factory.contract.SESSION_CONTINUE_PATH``). The line is due while the agent's newest sign-off is a Sign off
that asked for it, and no turn that moved the agent on started past that answer's ``ask.answered``
(``plan_line.moved_on_since``, continue_due): such a turn means the line, or the person in the tab, already moved the
agent on, while a turn that the person's chat message or another agent's mail started leaves the line due. Continue
checks again at the click. For a hosted tab it clears the ask's ``go_used_at`` in the write that checks, so the
window's next ``sign_off_delivery`` send record claims the line again (claim_typed_line). Desktop main is the only
sender of a hosted line, so nothing else takes that claim. A declared stop's answer is due for Continue after a Stop
and Resume too, so the click is kept as the ask's ``go_recorded_at``, and the window's claim then counts only a Stop
that came after the click. The claim is the one guard that keeps a hosted line to one send, since desktop main queues
every ``sign_off_delivery`` record it gets. So Continue leaves the claim while the line is still on its way in the
agent's newest launch: a ``sign_off_delivery`` record waits in desktop main's queue, or Cowork's Enter typed one so
recently that the hook may not have reported its turn yet (_hosted_line_on_its_way).
For a Codex engine agent, Continue claims the line and gives it under the agent's sender lock (send_continue_line),
so neither the answer route's retries nor the sweep send it a second time.

Continue, on the agent's page and on its work item's page, carries a Codex tab writer's plan answer the same way when
no sign-off line is due (``cowork.factory.plan_line``): it clears that plan's claim, and the window's next
``plan_delivery`` send record claims it again (``plan_line.claim_plan_line``).
"""

import logging
import time
from datetime import UTC, datetime
from typing import Literal, NamedTuple

from sqlalchemy import ColumnElement, and_, or_
from sqlmodel import Session, col, select

from cowork.coding.control_errors import EngineRecordsDeleted, NoActiveTurn, StateConflict
from cowork.coding.engines.base import EngineCredentials
from cowork.factory.ask_records import Harness
from cowork.factory.contract import HOSTED_HARNESSES, ContinueLine, SessionContinue, SessionContinueSent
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
from cowork.factory.event_stream import UnknownSession
from cowork.factory.lifecycle_contracts import AgentDoing
from cowork.factory.models import AskRow, FactoryEventRow, FactorySendRecordRow, FactorySessionRow
from cowork.factory.plan_line import answered_seq, carries_line, due_plan_line, moved_on_since, plan_line_asks
from cowork.factory.send_record_contracts import SIGN_OFF_LINE, SKILL_STEP_LINE
from cowork.factory.session_launches import (
    active_launch_in_transaction, last_launch_state_in_transaction, stored_projection,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.tray_joins import SUBMIT_CHECK
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: The harnesses Cowork has a sender of the line for: desktop main types it into a hosted tab, and the sidecar gives
#: it to a Codex engine agent. An Anton agent has none, so its Sign off asks for no line. The one line an Anton agent
#: does get, a Plan's for its due Linear ticket, goes by its own sender (``cowork.factory.anton_ticket_line``).
LINE_HARNESSES: frozenset[Harness] = frozenset({*HOSTED_HARNESSES, "codex_engine"})


def _line_asks():
    """The conditions that pick a Sign off whose agent's own work goes on after it: an answered sign-off the person
    signed off, whose hand-off ``handoff_answers._decide`` marked ``continue_line``. The answer's receipt, both claims,
    the sweep and Continue read them."""
    return (AskRow.state == "answered", col(AskRow.session_id).is_not(None), or_(
        and_(AskRow.kind == "sign_off", AskRow.decision == "sign_off", col(AskRow.handoff)["continue_line"].as_boolean().is_(True)),
        and_(AskRow.kind == "skill_stop", AskRow.decision == "continue_step", AskRow.answered_in == "inbox",
             AskRow.source == "sidecar", col(AskRow.skill_step_id).is_not(None), col(AskRow.harness).in_(LINE_HARNESSES)),
    ))


def _engine_line_asks():
    """The line asks (_line_asks) of Codex engine agents, which the sidecar sends."""
    return (*_line_asks(), AskRow.harness == "codex_engine")


def continues(*, db_uri: str, ask_id: str) -> bool:
    """Whether the answer to ``ask_id`` signed off an agent whose own work goes on after its sign-off, or answered a
    Codex tab writer's plan (``cowork.factory.plan_line``), so a line carries it to the agent, read after the answer
    committed."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.exec(select(AskRow).where(AskRow.ask_id == ask_id, *_line_asks())).first()
        if row is not None:
            return row.kind != "skill_stop" or skill_line_due(db=db, row=row)
        return carries_line(db=db, ask_id=ask_id)


#: The boxes of desktop main's send queue that carry a line Continue carries again.
_LINE_BOXES = ("sign_off_delivery", "plan_delivery")


def _line_of(row: AskRow) -> ContinueLine:
    """Which line the answered ask ``row`` carries: a Sign off's, or the approval or Keep planning of a plan."""
    if row.kind == "skill_stop":
        return "skill_stop"
    if row.kind != "plan_review":
        return "sign_off"
    return "plan_approved" if row.decision == "approve_review_edits" else "keep_planning"


def _text(row: AskRow) -> str:
    return SKILL_STEP_LINE if row.kind == "skill_stop" else SIGN_OFF_LINE


def claim_typed_line(*, session: Session, owner: str, project_id: str, ask_id: str, session_id: str,
                     text: str | None = SIGN_OFF_LINE) -> bool:
    """Claim the line of the owner's answered sign-off ``ask_id`` for a send into the hosted tab of ``session_id``,
    inside the send record's write transaction. False when the ask is not that agent's due sign-off, or another send
    already claimed it. The line of a declared stop is claimed the same way: from the answer while no Stop followed it,
    or from the person's Continue (send_continue_line) while no Stop followed that click."""
    row = session.exec(select(AskRow).where(
        AskRow.ask_id == ask_id, AskRow.user_id == owner, AskRow.project_id == project_id,
        AskRow.session_id == session_id, col(AskRow.go_used_at).is_(None), *_line_asks(),
    )).first()
    if row is None or text != _text(row):
        return False
    if row.kind == "skill_stop":
        clicked = row.go_recorded_at
        due = (skill_line_due(db=session, row=row) if clicked is None
               else _skill_line_due_since(db=session, row=row, at=clicked))
        if not due:
            return False
    row.go_used_at = datetime.now(UTC)
    session.add(row)
    return True


def engine_line_block(*, db: Session, session_id: str) -> Literal["ended", "stopped"] | None:
    """Why a Codex engine agent can't take a line: it ended, or a Stop is stopping or stopped it. None when it can."""
    state = last_launch_state_in_transaction(session=db, session_id=session_id)
    if state is None or not state[1] or state[0].harness != "codex_engine":
        return "ended"
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return None
    projection = SessionProjection.model_validate(stored.projection)
    return "stopped" if projection.stop_attempt is not None or projection.state == "stopped" else None


def _engine_agent_waits(*, db: Session, session_id: str) -> bool:
    """Whether a Codex engine agent can't take the line (engine_line_block)."""
    return engine_line_block(db=db, session_id=session_id) is not None


def _takes_skill_line(*, db: Session, session_id: str) -> bool:
    """Whether the agent can take a declared stop's line, as it could a Sign off's: its launch is open, and no Stop is
    stopping it or stopped it. A failed agent can, since the line starts its next turn."""
    state = stored_projection(session=db, session_id=session_id)
    return (active_launch_in_transaction(session=db, session_id=session_id) is not None and state is not None
            and state.stop_attempt is None and state.state != "stopped")


def _carried_answer(*, db: Session, row: AskRow) -> int | None:
    """The stream ``seq`` of the person's answer to the declared stop ``row`` while its line can still carry it to the
    agent, read in the caller's transaction, or None. The agent can take the line now, it still runs the work item's
    stage at that step, no later plan, stop or Sign-off exists, and no turn moved it on after the answer. Continue goes
    by this rule alone, since the person's click says that the line goes now."""
    from cowork.factory.handoffs import current_flow_session
    from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction

    if not row.session_id or not row.work_item_id or not _takes_skill_line(db=db, session_id=row.session_id):
        return None
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return None
    if (item.state != "in_progress" or item.agent_step != row.skill_step_id or item.project_id != row.project_id
            or current_flow_session(session=db, item=item) != row.session_id):
        return None
    latest = db.exec(select(AskRow.ask_id).where(
        AskRow.session_id == row.session_id, AskRow.user_id == row.user_id,
        col(AskRow.kind).in_(("plan_review", "skill_stop", "sign_off")), AskRow.opened_seq > row.opened_seq,
    ).limit(1)).first()
    if latest is not None:
        return None
    seq = answered_seq(db=db, row=row)
    return None if seq is None or moved_on_since(db=db, row=row, seq=seq) else seq


def _stopped(*, db: Session, row: AskRow, after: ColumnElement[bool]) -> bool:
    """Whether a Stop of ``row``'s agent was asked for or done, or the agent ended, in the events ``after`` picks."""
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == row.session_id, after,
        col(FactoryEventRow.kind).in_(("stop.requested", "stopped", "session.ended")),
    ).limit(1)).first() is not None


def skill_line_due(*, db: Session, row: AskRow) -> bool:
    """Whether Cowork sends the line of the answered stop ``row`` by itself, read in the caller's transaction: the line
    can still carry the answer (_carried_answer), and no Stop and no end of the agent followed the answer."""
    seq = _carried_answer(db=db, row=row)
    return seq is not None and not _stopped(db=db, row=row, after=col(FactoryEventRow.seq) > seq)


def _skill_line_due_since(*, db: Session, row: AskRow, at: datetime) -> bool:
    """Whether the line of the answered stop ``row`` that was sent on its way at ``at`` is still due: it can still
    carry the answer (_carried_answer), and no Stop and no end of the agent reached Cowork after ``at``."""
    return (_carried_answer(db=db, row=row) is not None
            and not _stopped(db=db, row=row, after=col(FactoryEventRow.received_at) > at))


def skill_line_gone(*, db: Session, row: AskRow) -> bool:
    """Whether the line of the answered stop ``row`` can never go by itself again: it isn't due (skill_line_due), and
    no Stop is under way. A Stop under way can still be dropped with the agent at work, so its line is kept."""
    if row.session_id is not None and active_launch_in_transaction(session=db, session_id=row.session_id) is not None:
        state = stored_projection(session=db, session_id=row.session_id)
        if state is not None and state.stop_attempt is not None:
            return False
    return not skill_line_due(db=db, row=row)


def _changed_conversation(*, db: Session, row: AskRow, answered: int) -> bool:
    """A sign-off stores no conversation id. The tab's hooks record both ids when the person changes conversations."""
    if row.harness not in HOSTED_HARNESSES:
        return False
    previous = col(FactoryEventRow.data)["previous_harness_session_id"].as_string()
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == row.user_id, FactoryEventRow.session_id == row.session_id,
        FactoryEventRow.kind == "conversation.started", FactoryEventRow.source == "hook",
        FactoryEventRow.seq > answered,
        previous.is_distinct_from(col(FactoryEventRow.harness_session_id)),
    ).limit(1)).first() is not None


def queued_line_still_due(*, session: Session, record: FactorySendRecordRow, typing: bool) -> bool:
    """A Sign off waits in the queue during Stop. Before typing it, check whether Resume already carried the agent
    past the answer. A declared stop's line can go by itself only while due since the record was made."""
    row = session.get(AskRow, record.ask_id) if record.ask_id is not None else None
    if typing and row is not None and row.kind == "sign_off":
        answered = answered_seq(db=session, row=row)
        if answered is None:
            return True
        if _changed_conversation(db=session, row=row, answered=answered):
            return False
        # The next prompt can itself confirm the interrupt, so its turn precedes the stopped event.
        if _stopped(db=session, row=row, after=col(FactoryEventRow.seq) > row.opened_seq):
            return not moved_on_since(db=session, row=row, seq=answered)
    if row is None or row.kind != "skill_stop":
        return True
    return row.go_used_at is not None and _skill_line_due_since(db=session, row=row, at=record.created_at)


def _engine_line(*, db: Session, ask_id: str) -> AskRow | None:
    row = db.exec(select(AskRow).where(AskRow.ask_id == ask_id, *_engine_line_asks())).first()
    return row if row is None or row.kind != "skill_stop" or skill_line_due(db=db, row=row) else None


def _engine_line_never_goes(*, db: Session, row: AskRow) -> bool:
    """Whether a Codex engine agent's line is claimed with nothing sent: its agent can't take it (_engine_agent_waits),
    or, for a declared stop's, it can never go by itself again (skill_line_gone)."""
    if row.kind == "skill_stop":
        return skill_line_gone(db=db, row=row)
    assert row.session_id is not None
    return _engine_agent_waits(db=db, session_id=row.session_id)


def _consume_lines(*, db_uri: str, ask_ids: list[str]) -> None:
    """Set the claim of each unclaimed line that never goes (_engine_line_never_goes), in one write."""
    if not ask_ids:
        return
    with write_transaction(db_uri=db_uri) as db:
        for row in db.exec(select(AskRow).where(col(AskRow.ask_id).in_(ask_ids), *_engine_line_asks())).all():
            if row.go_used_at is None and _engine_line_never_goes(db=db, row=row):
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


def give_engine_line(*, service: EngineTexts, session_id: str, text: str, credentials: EngineCredentials) -> None:
    """Queue ``text`` behind the agent's running turn, or start a turn on it when none runs, as a Stop's wrap-up text
    goes (``cowork.factory.engine_wrap_up``). Code refuses a new turn while a turn holds the task even when its status
    still reads idle, and takes a queued one then, so the queue goes first."""
    try:
        service.queue_turn(session_id, text)
    except NoActiveTurn:
        service.submit_turn(session_id, text, credentials)


def send_engine_line(*, db_uri: str, ask_id: str, service: EngineTexts, credentials: EngineCredentials) -> bool:
    """Send a Codex engine agent its due line: a turn queued behind its running one, or a new turn (give_engine_line). True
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
            text = _text(row)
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
            give_engine_line(service=service, session_id=session_id, credentials=credentials, text=text)
        except KeyError:
            # The task was deleted through Code's API, which leaves the agent nothing to read, so the claim stays.
            return False
        except Exception:
            clear_claim(db_uri=db_uri, claim=claim)
            raise
        return True


def _log_line_failure(*, ask_id: str, error: Exception) -> None:
    logger.warning("Could not send a Factory agent the line of its answered ask",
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

    One read sorts the line asks: an unclaimed line that never goes (_engine_line_never_goes) is claimed with the
    others in one write, and sends nothing; any other line of an agent that can't take one is skipped. Only an agent
    that can take its line reaches Code.
    """
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    with read_transaction(db_uri=db_uri) as db:
        never: list[str] = []
        owed: list[str] = []
        for row in db.exec(select(AskRow).where(*_engine_line_asks())).all():
            assert row.session_id is not None
            if row.go_used_at is None and _engine_line_never_goes(db=db, row=row):
                never.append(row.ask_id)
            elif not _engine_agent_waits(db=db, session_id=row.session_id):
                owed.append(row.ask_id)
    _consume_lines(db_uri=db_uri, ask_ids=never)
    if not owed:
        return
    credentials = desktop_credentials()
    for ask_id in owed:
        try:
            send_engine_line(db_uri=db_uri, ask_id=ask_id, service=service, credentials=credentials)
        except Exception as error:  # noqa: BLE001 - one agent's failed send leaves the other agents' lines.
            _log_line_failure(ask_id=ask_id, error=error)


class ContinueNotDue(Exception):
    """Continue's line is no longer due at the click (``cowork.factory.contract.CONTINUE_NOT_DUE``)."""


class ContinueOnItsWay(Exception):
    """A hosted tab's line is still on its way at Continue's click (_hosted_line_on_its_way,
    ``cowork.factory.contract.CONTINUE_ON_ITS_WAY``)."""


class ContinueUnavailable(Exception):
    """The sidecar can't give a Codex engine agent Continue's line now
    (``cowork.factory.contract.CONTINUE_UNAVAILABLE``)."""


class _ContinueClaim(NamedTuple):
    """The line Continue claimed for a Codex engine agent: its sign-off, the mark the claim set, and the mark it
    replaced, which a failed send puts back."""

    ask_id: str
    used_at: datetime
    earlier: datetime | None
    line: ContinueLine


def _due_line(*, db: Session, owner: str, session_id: str) -> AskRow | None:
    """The answered ask whose line Continue carries to ``owner``'s agent in ``session_id`` now, read in the caller's
    transaction: a sign-off, or else a Codex tab writer's plan (``plan_line.due_plan_line``). None when no line is due.

    A sign-off's line is due while the agent's newest sign-off is a Sign off that asked for it (_line_asks), on a
    harness Cowork has a sender for (LINE_HARNESSES), and no turn that moved the agent on (``plan_line.moved_on_since``)
    has a ``seq`` past that answer's ``ask.answered``. Every event kind takes the stream's ``seq``, so the order holds
    whatever the events' own clocks say, and a restore, which moves the agent's ``state_since``, changes nothing. Both
    lines can't be due at once, since the agent's turns after one answer are what bring it to the other. A declared
    stop's line is due while it can still carry the answer (_carried_answer), after a Stop and Resume too. Raises
    ``UnknownSession`` for a session that isn't one of ``owner``'s agents.
    """
    agent = db.get(FactorySessionRow, session_id)
    if agent is None or agent.user_id != owner:
        raise UnknownSession(session_id)
    newest = select(AskRow.ask_id).where(
        AskRow.user_id == owner, AskRow.session_id == session_id, col(AskRow.kind).in_(("sign_off", "skill_stop")),
    ).order_by(col(AskRow.opened_seq).desc(), col(AskRow.opened_at).desc()).limit(1).scalar_subquery()
    row = db.exec(select(AskRow).where(AskRow.ask_id == newest, *_line_asks())).first()
    if row is None or row.harness not in LINE_HARNESSES:
        return due_plan_line(db=db, owner=owner, session_id=session_id)
    if row.kind == "skill_stop":
        carried = _carried_answer(db=db, row=row) is not None
        return row if carried else due_plan_line(db=db, owner=owner, session_id=session_id)
    answered = answered_seq(db=db, row=row)
    if answered is None:
        return None
    if (not moved_on_since(db=db, row=row, seq=answered)
            and not _changed_conversation(db=db, row=row, answered=answered)):
        return row
    return due_plan_line(db=db, owner=owner, session_id=session_id)


def continue_due(*, db_uri: str, owner: str, session_id: str) -> SessionContinue:
    """Whether Continue's line is due for ``owner``'s agent in ``session_id`` (_due_line), and which line, for the
    window to show Continue. Raises ``UnknownSession`` for a session that isn't one of ``owner``'s agents."""
    with read_transaction(db_uri=db_uri) as db:
        row = _due_line(db=db, owner=owner, session_id=session_id)
        if row is None:
            return SessionContinue(due=False, ask_id=None)
        return SessionContinue(due=True, ask_id=row.ask_id, line=_line_of(row))


def _claim_continue_line(*, db_uri: str, owner: str, session_id: str) -> _ContinueClaim:
    """Claim a Codex engine agent's due line for Continue, in one write that checks it again. The claim replaces any
    earlier mark, such as one a send left whose turn never ran. Raises ``ContinueNotDue`` when the line is no longer
    due, or the agent can't take it now (_engine_agent_waits)."""
    with write_transaction(db_uri=db_uri) as db:
        row = _due_line(db=db, owner=owner, session_id=session_id)
        if row is None or _engine_agent_waits(db=db, session_id=session_id):
            raise ContinueNotDue
        earlier = row.go_used_at
        row.go_used_at = datetime.now(UTC)
        db.add(row)
        return _ContinueClaim(ask_id=row.ask_id, used_at=row.go_used_at, earlier=earlier, line=_line_of(row))


def _restore_mark(*, db_uri: str, claim: _ContinueClaim) -> None:
    """Put back the mark Continue's claim replaced, once its send failed. A mark that is no longer this claim's
    stays."""
    with write_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, claim.ask_id)
        if ask is not None and ask.go_used_at == claim.used_at:
            ask.go_used_at = claim.earlier
            db.add(ask)


def _send_engine_continue(*, db_uri: str, owner: str, session_id: str) -> SessionContinueSent:
    """Give a Codex engine agent Continue's line as a Code turn, with the desktop's own Code service and credentials,
    and return the sign-off's ask id.

    The send holds the agent's sender lock from its first read to a failed send's restore, as send_engine_line does,
    and claims the line before it gives it (_claim_continue_line). The task changes after that claim, so neither a
    retry of the answer route's send nor the sweep reads the line as due or stranded (claim_stranded), and neither
    sends it again. An agent that can't take the line (_engine_agent_waits), or whose task runs a turn, raises
    ``ContinueNotDue``. With no Code service for this store or no MindsHub key, nothing is claimed, and it raises
    ``ContinueUnavailable``. A task Code deleted, or whose records were deleted, keeps the claim, since nothing will
    read the line, and raises ``EngineRecordsDeleted``. Any other failed send puts the earlier mark back and raises
    ``ContinueUnavailable``.
    """
    with sender_lock(session_id):
        with read_transaction(db_uri=db_uri) as db:
            due = _due_line(db=db, owner=owner, session_id=session_id)
            if due is None or _engine_agent_waits(db=db, session_id=session_id):
                raise ContinueNotDue
        service = desktop_code_service(db_uri=db_uri)
        if service is None:
            raise ContinueUnavailable
        try:
            task = service.get_session(session_id)
        except KeyError:
            raise EngineRecordsDeleted() from None
        if task.status in TURN_RUNNING:
            raise ContinueNotDue
        credentials = desktop_credentials()
        if not credentials.minds_api_key:
            raise ContinueUnavailable
        claim = _claim_continue_line(db_uri=db_uri, owner=owner, session_id=session_id)
        try:
            give_engine_line(service=service, session_id=session_id, credentials=credentials,
                       text=SKILL_STEP_LINE if claim.line == "skill_stop" else SIGN_OFF_LINE)
        except (KeyError, EngineRecordsDeleted):
            raise EngineRecordsDeleted() from None
        except Exception as error:
            _restore_mark(db_uri=db_uri, claim=claim)
            _log_line_failure(ask_id=claim.ask_id, error=error)
            raise ContinueUnavailable from error
        return SessionContinueSent(delivery="sent", ask_id=claim.ask_id, line=claim.line)


def _hosted_line_on_its_way(*, db: Session, session_id: str, answered_at: datetime | None) -> bool:
    """Whether a hosted tab's line may still reach the agent without Continue, read in the caller's transaction.

    It may while a send record of the line's box (_LINE_BOXES) in the session's newest launch waits in desktop
    main's queue,
    held for unsent text or a dialog, or while Cowork's Enter typed one after the answer less than ``SUBMIT_CHECK``
    ago, so the hook may not have reported the turn it starts yet. A line typed longer ago that started no turn never
    reached the agent, as a tray send that reads "typed, not sent". A record of an earlier launch counts for nothing,
    so a restore's new launch never waits on a record that a quit left ``queued``.
    """
    latest = last_launch_state_in_transaction(session=db, session_id=session_id)
    if latest is None:
        return False
    typed_since = datetime.now(UTC) - SUBMIT_CHECK
    if answered_at is not None:
        typed_since = max(typed_since, answered_at)
    record = FactorySendRecordRow
    return db.exec(select(record.record_id).where(
        record.session_id == session_id, col(record.box).in_(_LINE_BOXES), record.launch_seq == latest[0].seq,
        or_(col(record.state) == "queued", and_(col(record.state) == "written", col(record.written_at) >= typed_since)),
    ).limit(1)).first() is not None


def agents_with_line_on_its_way(*, db: Session, owner: str) -> dict[str, str]:
    """``owner``'s agents whose due line (_due_line) is on its way to them now, each session with its work item, read
    in the caller's transaction: the Sign off was answered, or its line claimed, under ``SUBMIT_CHECK`` ago, or a hosted
    tab's line waits in desktop main's queue or was typed that recently (_hosted_line_on_its_way). The agent's next
    turn ends the wait, and a line that never arrives stops counting once those times pass, when Continue carries it.
    """
    recent = datetime.now(UTC) - SUBMIT_CHECK
    record = FactorySendRecordRow
    held = select(record.session_id).where(
        record.owner_user_id == owner, col(record.box).in_(_LINE_BOXES),
        or_(col(record.state) == "queued", and_(col(record.state) == "written", col(record.written_at) >= recent)),
    )
    lately = or_(col(AskRow.answered_at) >= recent, col(AskRow.go_used_at) >= recent, col(AskRow.session_id).in_(held))
    candidates = {*db.exec(select(AskRow.session_id).where(AskRow.user_id == owner, *_line_asks(), lately)).all(),
                  *db.exec(select(AskRow.session_id).where(AskRow.user_id == owner, *plan_line_asks(), lately)).all()}
    agents: dict[str, str] = {}
    for session_id in candidates:
        assert session_id is not None
        try:
            row = _due_line(db=db, owner=owner, session_id=session_id)
        except UnknownSession:
            continue
        if row is not None and row.work_item_id is not None and _on_its_way(db=db, session_id=session_id, row=row):
            agents[session_id] = row.work_item_id
    return agents


def _on_its_way(*, db: Session, session_id: str, row: AskRow) -> bool:
    """Whether the due line of ``row`` is on its way to the agent now (``agents_with_line_on_its_way``)."""
    recent = datetime.now(UTC) - SUBMIT_CHECK
    return any(at is not None and at >= recent for at in (row.answered_at, row.go_used_at)) or _hosted_line_on_its_way(
        db=db, session_id=session_id, answered_at=row.answered_at)


def line_hold(*, db: Session, owner: str, session_id: str) -> AgentDoing | None:
    """What a due line (_due_line) makes of ``owner``'s Idle agent, read in the caller's transaction: ``working`` while
    the line is on its way, ``needs_you`` once only Continue is sure to carry it, and None with no line due."""
    try:
        row = _due_line(db=db, owner=owner, session_id=session_id)
    except UnknownSession:
        return None
    if row is None:
        return None
    return "working" if _on_its_way(db=db, session_id=session_id, row=row) else "needs_you"


def lines_on_their_way(*, db: Session, owner: str) -> set[str]:
    """The work items of ``owner``'s agents whose line is on its way to them now (``agents_with_line_on_its_way``)."""
    return set(agents_with_line_on_its_way(db=db, owner=owner).values())


def send_continue_line(*, db_uri: str, owner: str, session_id: str) -> SessionContinueSent:
    """Carry the person's Continue to ``owner``'s agent in ``session_id`` once its line is due at the click
    (_due_line).

    A hosted tab's line goes through desktop main's send queue: the write that checks the line again clears the ask's
    ``go_used_at``, so the window's ``sign_off_delivery`` or ``plan_delivery`` send record claims it again
    (claim_typed_line, ``plan_line.claim_plan_line``). The answer names the line (_line_of). That write
    keeps the claim while the line is still on its way (_hosted_line_on_its_way), since the claim is the only guard
    that keeps the line to one send. A Codex engine agent's line goes from here (_send_engine_continue). Raises
    ``ContinueNotDue`` when the line isn't due, ``ContinueOnItsWay`` when a hosted line is still on its way, and
    ``UnknownSession`` for a session that isn't one of ``owner``'s agents.
    """
    with read_transaction(db_uri=db_uri) as db:
        row = _due_line(db=db, owner=owner, session_id=session_id)
        if row is None:
            raise ContinueNotDue
        engine = row.harness == "codex_engine"
    if engine:
        return _send_engine_continue(db_uri=db_uri, owner=owner, session_id=session_id)
    with write_transaction(db_uri=db_uri) as db:
        row = _due_line(db=db, owner=owner, session_id=session_id)
        if row is None:
            raise ContinueNotDue
        if _hosted_line_on_its_way(db=db, session_id=session_id, answered_at=row.answered_at):
            raise ContinueOnItsWay
        row.go_used_at = None
        if row.kind == "skill_stop":
            # A Stop before this click no longer keeps the line back (claim_typed_line).
            row.go_recorded_at = datetime.now(UTC)
        db.add(row)
        return SessionContinueSent(delivery="window", ask_id=row.ask_id, line=_line_of(row))
