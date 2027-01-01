"""Move a Codex · MindsHub writer from its plan to building once its plan has the go.

A writer starts in Code's plan task mode, which keeps its sandbox read-only and
refuses every escalation (``cowork.coding.engines.codex_config.prepare_launch``).
It saves its plan page and opens its Plan ask (``cowork.factory.handoffs``), then
ends its turn. The go on that ask sends Code's mode turn to build. The build runs
in the permission the person picked in the agent's Chat, or with no pick in Ask
for approval, or in Read only on a Read only Project, whatever the work item's
Mode (``cowork.factory.go_records.engine_build_mode``). The send claims the go it uses
in the ask's ``go_used_at``, so each go starts one build turn. A plan the writer
revises after its go opens a new Plan ask without that mark, so the task moves
back to plan once no turn runs, or at the latest when its next turn starts, and
the revised plan needs a go of its own before the writer builds again.
"""

import logging
import threading
import time
import weakref
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, NamedTuple, Protocol

from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.coding.contracts import CodingSession, ModeTurnRequest, PermissionMode, SessionStatus
from cowork.coding.control_errors import EngineRecordsDeleted, StateConflict
from cowork.coding.engines.base import EngineCredentials
from cowork.factory import session_wrap_up, skill_stops
from cowork.factory.engine_events import desktop_code_store, serves_desktop_store
from cowork.factory.events import SessionLaunchingData
from cowork.factory.go_records import engine_build_mode
from cowork.factory.handoffs import WRITER_PLANS, build_step_label
from cowork.factory.models import AskRow, FactoryEventRow, FactorySessionRow
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.stage_steps import BUILD_STEPS, StageStep
from cowork.factory.work_item_contracts import DETACHED_AGENTS, FlowAgent, WorkItem
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: A task in either state still runs its turn, so its mode waits for the turn to end.
TURN_RUNNING = {SessionStatus.running, SessionStatus.awaiting_approval}
#: The decision the person's go records on a Plan ask (``cowork.factory.handoff_answers.FactoryPlanAnswer``).
_GO = "approve_review_edits"
#: One sender lock per Code task, kept while a sender holds it, as Code keeps its session locks
#: (``cowork.coding.runtime.RuntimeManager.session_lock``).
_sender_locks: weakref.WeakValueDictionary[str, threading.RLock] = weakref.WeakValueDictionary()
_sender_locks_guard = threading.Lock()
#: The waits before each new try of a move a Code reservation or a changed task refused (reconcile_writer_now), and
#: of a Sign off line's send (``cowork.factory.sign_off_line.send_engine_sign_off_line_now``).
REFUSED_MOVE_WAITS = (0.5, 1.0, 2.0)


def sender_lock(session_id: str) -> threading.RLock:
    """The writer's sender lock: each sender holds it for the whole of its hold or its send, the claim, the submit
    and the clear included, so a sender waits for one in flight and then reads again. It comes before Code's session
    lock and the Factory write lock, so no caller of a sender holds either one."""
    with _sender_locks_guard:
        return _sender_locks.setdefault(session_id, threading.RLock())


if TYPE_CHECKING:
    from cowork.coding.service import CodingService


class ModeTurns(Protocol):
    """The part of Code's service that reads a task and changes its mode."""

    def get_session(self, session_id: str) -> CodingSession: ...

    def submit_mode_turn(self, session_id: str, request: ModeTurnRequest,
                         credentials: EngineCredentials, *, permission_mode: PermissionMode | None = None,
                         ) -> CodingSession: ...

    def return_to_plan(self, session_id: str) -> CodingSession: ...


def build_line(flow_agent: FlowAgent, *, owed: StageStep | None = None, steps: Sequence[StageStep] = ()) -> str:
    """The line a plan's go starts the writer's build turn with. It names ``owed``, the skill's stop that comes
    before the build step (``owed_before_build``), in place of the build step, which that stop still holds. The build
    step has its name in ``steps``, the writer's own.

    The go moves the task to build either way, as an approval takes a Claude Code writer out of plan mode, so one go
    starts one turn, and the answer to the stop finds the task ready to build. Until a person answers it, Cowork
    refuses the agent's report of the build step, its Sign-off and its hand-off (``skill_stops.owed``)."""
    build_step = build_step_label(flow_agent=flow_agent, steps=steps)
    if owed is None:
        return f"Your plan is approved. Go on to {build_step}."
    return (f"Your plan is approved. Before {build_step}, report {owed.id} with step_done and a summary, end your turn "
            "and wait for the person's answer. Change no file until then.")


def _plan_item(*, db: Session, plan: AskRow) -> WorkItem | None:
    """The work item ``plan``'s writer builds, or None for a plan on none, which has no stage."""
    if plan.work_item_id is None or plan.session_id is None:
        return None
    try:
        return get_work_item_in_transaction(session=db, owner_user_id=plan.user_id, work_item_id=plan.work_item_id)
    except WorkItemNotFound:
        return None


class _WriterStage(NamedTuple):
    """The steps of the writer that opened a plan, and the first stop before its build step that no person answered."""

    steps: list[StageStep]
    owed: StageStep | None


def _writer_stage(*, db: Session, plan: AskRow, flow_agent: FlowAgent) -> _WriterStage:
    item = _plan_item(db=db, plan=plan)
    if item is None:
        return _WriterStage(steps=[], owed=None)
    steps = skill_stops.stage_steps(db=db, item=item, session_id=plan.session_id)
    return _WriterStage(steps=steps, owed=skill_stops.owed(
        db=db, item=item, session_id=plan.session_id, before=BUILD_STEPS[flow_agent], steps=steps))


def owed_before_build(*, db: Session, plan: AskRow, flow_agent: FlowAgent) -> StageStep | None:
    """The first stop that the skill of ``plan``'s writer puts before its build step, and that no person has answered
    yet, or None. A plan on no work item owes none."""
    return _writer_stage(db=db, plan=plan, flow_agent=flow_agent).owed


def plan_go_line(*, db: Session, plan: AskRow, flow_agent: FlowAgent) -> str:
    """``build_line`` for the go on ``plan``, with the steps its writer's launch pinned."""
    stage = _writer_stage(db=db, plan=plan, flow_agent=flow_agent)
    return build_line(flow_agent, owed=stage.owed, steps=stage.steps)


def _flow_agent(launch: FactoryEventRow) -> FlowAgent | None:
    """The agent the launch started, or None when its data doesn't read as a launch."""
    try:
        return SessionLaunchingData.model_validate(launch.data).flow_agent
    except ValidationError:
        return None


def _open_writer(*, db: Session, session_id: str) -> FlowAgent | None:
    """The writer the session's open launch started, or None for an ended agent or one that writes no code."""
    state = last_launch_state_in_transaction(session=db, session_id=session_id)
    if state is None:
        return None
    launch, active = state
    flow_agent = _flow_agent(launch)
    return flow_agent if active and flow_agent in WRITER_PLANS else None


def _held_by_wrap_up(*, db: Session, session_id: str) -> bool:
    """Whether Stop's wrap-up is under way for the agent, or stopped it. Its go then waits for its Resume. After a
    Stop now, or Code's own Stop of a turn, the go stays with its senders (reconcile_writer_now)."""
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return False
    projection = SessionProjection.model_validate(stored.projection)
    attempt = projection.stop_attempt
    if attempt is not None:
        return attempt.how == "wrap_up"
    return projection.state == "stopped" and projection.line_code in session_wrap_up.STOPPED_LINES


def _plan_ask():
    """The conditions that pick the Plan asks the sidecar opens for a writer's plan (``cowork.factory.handoffs``)."""
    return (AskRow.source == "sidecar", AskRow.kind == "plan_review",
            col(AskRow.handoff)["kind"].as_string() == "plan")


def _newest_plan_ask(*, db: Session, session_id: str) -> AskRow | None:
    """The newest Plan ask the agent opened. A revised plan's ask comes after the one it replaced."""
    return db.exec(select(AskRow).where(*_plan_ask(), AskRow.session_id == session_id)
                   .order_by(col(AskRow.opened_seq).desc()).limit(1)).first()


def _holds_the_build(ask: AskRow) -> bool:
    """Whether a writer's newest Plan ask keeps it from building: every ask but an approved one whose go started a
    build turn. send_build_turn claims the go it uses, and a plan revised after that go opens a new ask without the
    claim. That ask holds while it waits for its go, once the person approves it, even while the revising turn still
    runs, and once the end of an interrupted, stopped or failed turn withdraws it
    (``cowork.factory.ask_broker.withdraw_for_session_event``)."""
    return ask.decision != _GO or ask.go_used_at is None


def build_turn_due(*, db: Session, session_id: str) -> bool:
    """Whether an open writer's approved plan still waits for its build turn, read in the caller's transaction: no
    send used its go yet, as while no MindsHub key is in (send_build_turn), or a send claimed it and no turn started
    since, as when the process ended in between (claim_stranded). A go that a Stop holds waits for its Resume."""
    newest = _newest_plan_ask(db=db, session_id=session_id)
    if (newest is None or newest.harness != "codex_engine" or newest.decision != _GO
            or _open_writer(db=db, session_id=session_id) is None or _held_by_wrap_up(db=db, session_id=session_id)):
        return False
    return newest.go_used_at is None or db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started",
        col(FactoryEventRow.at) >= newest.go_used_at,
    ).limit(1)).first() is None


def plan_holds_build(*, db_uri: str, session_id: str) -> bool:
    """Whether an open writer's newest Plan ask keeps its task from building (_holds_the_build), in one read. False for
    a task with no launch, an ended agent, an agent that writes no code, and a writer that never opened a Plan ask.

    hold_revised_plan reads it at a turn's end, after a go or a Stop, and in the sweep. Code's turn start reads it
    too (``cowork.coding.service_turns.CodingTurnOperations._hold_factory_plan_at_start``), so the rule lives here.
    """
    with read_transaction(db_uri=db_uri) as db:
        if _open_writer(db=db, session_id=session_id) is None:
            return False
        newest = _newest_plan_ask(db=db, session_id=session_id)
        return newest is not None and _holds_the_build(newest)


def _code_task(service: ModeTurns, session_id: str) -> CodingSession | None:
    """The Code task, or None when it was deleted through Code's API, which leaves its agent nothing to change."""
    try:
        return service.get_session(session_id)
    except KeyError:
        return None


def build_turn_allowed(*, db_uri: str | None, session_id: str) -> bool:
    """Whether a Factory task may move from plan to build.

    A writer moves only once its newest Plan ask no longer holds the build (_holds_the_build), the rule Code's
    turn start holds by (plan_holds_build). The go's own send claims the go before its mode turn (send_build_turn),
    so that turn passes, and the Chat's Plan control can't skip the go. A move to build on a go that no send claimed
    yet is refused, since Cowork starts that build itself. An agent that writes no code stays Read only in either
    mode (``cowork.coding.session_factory.CodingSessionFactory.begin``). A task with no launch, or with a launch that
    doesn't read as one, stays in plan.
    """
    if db_uri is None:
        return False
    with read_transaction(db_uri=db_uri) as db:
        state = last_launch_state_in_transaction(session=db, session_id=session_id)
        if state is None:
            return False
        launch, _active = state
        flow_agent = _flow_agent(launch)
        if flow_agent is None:
            return False
        # A sub-session that may write works under its parent's approved plan, so it has none of its own.
        if flow_agent in DETACHED_AGENTS:
            return True
        newest = _newest_plan_ask(db=db, session_id=session_id)
        return newest is not None and not _holds_the_build(newest)


class GoClaim(NamedTuple):
    """The go a build turn's send claimed: its Plan ask, and the mark the claim set there."""

    ask_id: str
    used_at: datetime


def _claim_go(*, db_uri: str, session_id: str, stranded: datetime | None = None) -> GoClaim | None:
    """Mark the writer's newest Plan ask's go as the one its next build turn uses, as a compare-and-set in one write.
    None when that ask has no go, or another send already used it.

    The claim comes before the turn starts, so the turn can't end before the mark exists, and the turn-start hold
    reads the go as used (plan_holds_build). With ``stranded``, the claim replaces that mark, which a process that
    ended mid-send left (_build_unsent).
    """
    with write_transaction(db_uri=db_uri) as db:
        newest = _newest_plan_ask(db=db, session_id=session_id)
        if newest is None or newest.decision != _GO or newest.go_used_at != stranded:
            return None
        newest.go_used_at = datetime.now(UTC)
        db.add(newest)
        return GoClaim(ask_id=newest.ask_id, used_at=newest.go_used_at)


def clear_claim(*, db_uri: str, claim: GoClaim) -> None:
    """Clear a claim whose build turn did not start, so its go stays due. A mark that is no longer this claim's stays."""
    with write_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, claim.ask_id)
        if ask is not None and ask.go_used_at == claim.used_at:
            ask.go_used_at = None
            db.add(ask)


def hold_revised_plan(*, db_uri: str, session_id: str, service: ModeTurns) -> bool:
    """Move an open writer's idle task from build back to plan while its newest Plan ask holds the build. True when
    the task moved.

    A plan the writer revises after its go needs a go of its own. From the writer's next turn on, plan task mode
    keeps its sandbox read-only, and the revised plan's go sends its build turn again (send_build_turn). A writer
    that never opened a Plan ask keeps its mode. It holds the writer's sender lock (sender_lock).
    """
    with sender_lock(session_id):
        if not plan_holds_build(db_uri=db_uri, session_id=session_id):
            return False
        task = _code_task(service, session_id)
        if task is None or task.task_mode != "build" or task.status in TURN_RUNNING:
            return False
        service.return_to_plan(session_id)
        return True


def claim_stranded(*, mark: datetime, task: CodingSession) -> bool:
    """Whether a Sign off line's claim outlived the send that made it, on a task that runs no turn. The send queues or
    starts the line's turn (``cowork.factory.sign_off_line.send_engine_line``), and clears its claim when it does
    neither. So a claim that nothing changed the task after comes from a process that ended in between, such as an app
    quit right after the click. A plan go's claim has a rule of its own (_build_unsent). Every change but Code's own bookkeeping moves the task's ``updated_at``
    (``cowork.coding.store``'s ``touch_updated_at``)."""
    return task.updated_at < mark


def _build_unsent(*, mark: datetime, task: CodingSession) -> bool:
    """Whether the go claimed at ``mark`` started no turn, on a task that runs none. Its send clears the claim when the
    build turn doesn't start (send_build_turn), so such a claim comes from a process that ended in between, before or
    after it moved the task to build. A permission the person picks since then leaves the go unsent. A task whose last
    turn an older build ran holds no turn start, so any change to it since the claim counts as one."""
    return (task.turn_started_at or task.updated_at) < mark


def plan_builds_in(*, session: Session, ask: AskRow, flow_agent: FlowAgent) -> PermissionMode | None:
    """The permission the writer builds in once the plan ``ask`` holds is approved, as send_build_turn sets it: the
    person's pick in its Chat, one made while its turn still runs included, else engine_build_mode. None when the
    Project no longer exists. Raises OSError or ValueError when the task can't be read."""
    builds_in = engine_build_mode(session=session, project_id=ask.project_id, flow_agent=flow_agent)
    store = desktop_code_store(db=session)
    if builds_in is None or store is None or ask.session_id is None:
        return builds_in
    try:
        return store.load_session(ask.session_id).picked_permission_mode or builds_in
    except FileNotFoundError:
        return builds_in


def send_build_turn(*, db_uri: str, session_id: str, service: ModeTurns, credentials: EngineCredentials) -> bool:
    """Start an open Codex writer's build turn once its newest Plan ask has a go that no build turn used yet. True
    when the turn started.

    Only a Codex writer's Plan ask takes a go (``cowork.factory.handoff_answers``), so the go names the writer. A
    task that still runs a turn waits: Code calls this again when that turn ends
    (``cowork.coding.turns.TurnExecutor``). A task already building, unless its build turn never started
    (_build_unsent), an ended agent or a deleted task has nothing to do, and a go for an agent that Stop's wrap-up is
    stopping, or stopped, waits for its Resume (_held_by_wrap_up). With no MindsHub key the engine can't open, so the
    go stays due until the desktop pushes its key (send_due_build_turns). A writer whose Code Project is gone has no
    permission to build in, so its go stays due. Code's mode turn puts the person's own pick, if any, in place of the
    permission this passes.

    The send claims the go before it submits (_claim_go), so a go starts one build turn. A person's own move to plan
    after the go stands: the go is used, so neither a turn's end nor the sweep moves the task back to build. A submit
    that raises, such as one a Stop's reservation refuses, clears the claim, so the go stays due for the next sender.
    A process that ends between the claim and the mode write leaves its claim on a task still in plan, and one that
    ends between the mode write and the turn leaves a task in build with no turn. The next send claims either go again
    (_build_unsent). The send holds the writer's sender lock (sender_lock) from its
    first read to its clear, so a Stop's reconcile that comes while a turn end's refused send still holds its claim
    waits for the clear, and then reads the go as due.
    """
    with sender_lock(session_id):
        with read_transaction(db_uri=db_uri) as db:
            flow_agent = _open_writer(db=db, session_id=session_id)
            newest = _newest_plan_ask(db=db, session_id=session_id)
            if flow_agent is None or newest is None or newest.decision != _GO:
                return False
            if _held_by_wrap_up(db=db, session_id=session_id):
                return False
            mark = newest.go_used_at
            permission_mode = engine_build_mode(session=db, project_id=newest.project_id, flow_agent=flow_agent)
            line = plan_go_line(db=db, plan=newest, flow_agent=flow_agent)
        if permission_mode is None:
            return False
        task = _code_task(service, session_id)
        if task is None or task.status in TURN_RUNNING:
            return False
        sent = task.task_mode == "build" if mark is None else not _build_unsent(mark=mark, task=task)
        if sent:
            return False
        if not credentials.minds_api_key:
            return False
        claim = _claim_go(db_uri=db_uri, session_id=session_id, stranded=mark)
        if claim is None:
            return False
        try:
            # Code refuses the mode turn when the task changed since the read above (its event-count precondition).
            service.submit_mode_turn(session_id, ModeTurnRequest(
                task_mode="build", prompt=line, expected_event_count=task.event_count,
            ), credentials, permission_mode=permission_mode)
        except Exception:
            clear_claim(db_uri=db_uri, claim=claim)
            raise
        return True


def reconcile_writer(*, db_uri: str, session_id: str, service: ModeTurns, credentials: EngineCredentials) -> None:
    """Hold a plan the writer revised after its go, then send the build turn a go made due.

    Each step reads the ask and the task again, so a go that lands while the hold moves the task to plan is sent.
    The writer's sender lock (sender_lock) covers both steps.
    """
    with sender_lock(session_id):
        hold_revised_plan(db_uri=db_uri, session_id=session_id, service=service)
        send_build_turn(db_uri=db_uri, session_id=session_id, service=service, credentials=credentials)


def log_build_turn_failure(*, session_id: str, error: Exception) -> None:
    """Log a writer's move between its plan and its build that raised. The go stays recorded for a later sender."""
    logger.warning("Could not move a Factory writer between its plan and its build",
                   extra={"session_id": session_id, "error_type": type(error).__name__})


def desktop_credentials() -> EngineCredentials:
    """The credentials a Code turn the desktop starts runs with, as a Factory start reads them."""
    from cowork.api.v1.endpoints.coding import engine_credentials
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.scoped import LOCAL_SCOPE

    return engine_credentials(get_user_settings(LOCAL_SCOPE), LOCAL_SCOPE)


def reconcile_writer_now(*, db_uri: str, session_id: str) -> None:
    """Reconcile the writer with the desktop's own Code service and credentials, as a Factory start reads them.

    The answer route runs it after a Plan ask's go (``cowork.factory.ask_routes.answer_ask``), and Code's cancel
    route runs it after a Stop whose turn ended under the Stop's reservation
    (``cowork.api.v1.endpoints.coding.cancel``), each after its response. The go is already recorded, so a failure
    here is logged and the go stays due. Two points try again: the task's next ended turn
    (``cowork.coding.turns.TurnExecutor``), and the sweep after the desktop's next MindsHub credential push
    (send_due_build_turns). A hold that fails here also runs when the task's next turn starts (plan_holds_build).

    A move that Code refuses for a moment, while a reservation holds the task or because the task just changed, is
    tried again after each of the REFUSED_MOVE_WAITS: an idle writer has no turn whose end would try again soon.
    """
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    credentials = desktop_credentials()
    for wait in (*REFUSED_MOVE_WAITS, None):
        try:
            reconcile_writer(db_uri=db_uri, session_id=session_id, service=service, credentials=credentials)
            return
        except (RuntimeError, StateConflict) as error:
            if wait is None or isinstance(error, EngineRecordsDeleted):
                log_build_turn_failure(session_id=session_id, error=error)
                return
        except Exception as error:  # noqa: BLE001 - the recorded go stays due, and a later sender tries again.
            log_build_turn_failure(session_id=session_id, error=error)
            return
        time.sleep(wait)


def desktop_code_service(*, db_uri: str, start: bool = True) -> "CodingService | None":
    """The desktop's own Code service, when this process serves the desktop's Factory store and that service writes
    to it. None for an org deployment's store, whose writers this process doesn't run, and, unless ``start``, None
    when this process hasn't started Code."""
    if not serves_desktop_store(db_uri=db_uri):
        return None
    from cowork.coding.service import get_coding_service, running_coding_service

    service = get_coding_service() if start else running_coding_service()
    return service if service is not None and service.factory_db_uri == db_uri else None


def writers_with_plans(*, db_uri: str) -> list[str]:
    """The sessions of open Codex writers that opened a Plan ask, read in one transaction."""
    with read_transaction(db_uri=db_uri) as db:
        planned = db.exec(select(AskRow.session_id).where(
            *_plan_ask(), AskRow.harness == "codex_engine", col(AskRow.session_id).is_not(None),
        ).distinct()).all()
        return [session_id for session_id in planned if _open_writer(db=db, session_id=session_id)]


def send_due_build_turns(*, db_uri: str) -> None:
    """Reconcile each open Codex writer with the desktop's Code service and key: hold a revised plan, and send a
    build turn whose go was recorded but never sent.

    The desktop's MindsHub credential push runs this after its response
    (``cowork.api.v1.endpoints.runtime_credential.put_minds_credential``). Code's engine opens only with the key
    that push carries, so a go that an earlier process recorded, or that came while the desktop had no key, waits
    for it. An app shutdown skips the hold at its turn's end (``cowork.coding.turns.TurnExecutor``), so a plan
    revised in that turn is held here. Every push runs the sweep again, and a task that already matches its plan,
    still runs or is gone changes nothing.
    """
    service = desktop_code_service(db_uri=db_uri)
    if service is None:
        return
    session_ids = writers_with_plans(db_uri=db_uri)
    if not session_ids:
        return
    credentials = desktop_credentials()
    for session_id in session_ids:
        try:
            reconcile_writer(db_uri=db_uri, session_id=session_id, service=service, credentials=credentials)
        except Exception as error:  # noqa: BLE001 - one writer's failed move leaves the other writers' moves.
            log_build_turn_failure(session_id=session_id, error=error)

