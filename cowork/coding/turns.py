from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.engine_branch_use import engine_workspace_use
from cowork.factory.prompt_origins import save_engine_input
from cowork.factory.reply_waits import ReplyQuestion, last_question
from cowork.factory.project_extra_folders import ExtraFolderUnavailable
from cowork.coding.context import EngineFailure, classify_engine_failure, safe_engine_error
from cowork.coding.contracts import CodingEvent, CodingSession, EventType, PermissionMode, SessionStatus, utc_now
from cowork.coding.engines.base import (
    EngineCredentials,
    EngineInputReference,
    EngineSession,
)
from cowork.coding.runtime import RuntimeManager
from cowork.coding.store import CodingStore

logger = logging.getLogger(__name__)


def _release(access: ExitStack, session_id: str) -> None:
    """Folder grants end with the turn. Removal refuses rather than overwrite a
    concurrent ACL change; that is logged, never a reason to fail the turn."""
    try:
        access.close()
    except Exception:  # noqa: BLE001 - Win32 and journal errors alike.
        logger.warning("Windows Local grant cleanup failed for %s", session_id, exc_info=True)

_TERMINAL_STATUSES = {
    "completed": SessionStatus.completed,
    "interrupted": SessionStatus.interrupted,
    "cancelled": SessionStatus.cancelled,
    "failed": SessionStatus.failed,
}


def terminal_status(reported: str, cancel_requested: bool) -> SessionStatus:
    if cancel_requested:
        return SessionStatus.cancelled
    return _TERMINAL_STATUSES.get(reported, SessionStatus.completed)


@dataclass
class RunningTurn:
    engine: EngineSession | None
    turn_id: str
    thread: threading.Thread
    cancel_requested: bool = False
    interruption_requested: bool = False
    # Reserves a new task while its workspace prepares, before any engine exists.
    preparing: bool = False
    # A /compact's turn, which the engine refuses to steer.
    compaction: bool = False
    # The task was deleted while preparing; its thread releases what it made.
    delete_requested: threading.Event = field(default_factory=threading.Event)
    pending_steers: list[tuple[str, tuple[EngineInputReference, ...], EngineSubmission | None]] = field(default_factory=list)
    tray_input: bool = False
    # A reply may arrive before Codex acknowledges the steer. Only a confirmed receipt may persist it.
    pending_tray_steers: set[str] = field(default_factory=set)
    final_tray_reply: str | None = None
    #: The question a Factory agent's turn ended on in its reply (``cowork.factory.reply_waits``).
    final_question: ReplyQuestion | None = None

    def route_steer(
        self,
        prompt: str,
        attachments: tuple[EngineInputReference, ...],
        *,
        require_ready: bool, factory_input: EngineSubmission | None = None,
    ) -> tuple[EngineSession | None, str]:
        """Resolve a steer against the runtime state without leaking its startup race."""
        if require_ready and (self.engine is None or not self.turn_id):
            raise RuntimeError("The coding runtime is still starting. Try this command again in a moment")
        if self.turn_id:
            if self.engine is None:
                raise RuntimeError("Coding agent state is inconsistent")
            return self.engine, self.turn_id
        self.pending_steers.append((prompt, attachments, factory_input))
        return None, ""


def mark_running(session: CodingSession) -> None:
    session.status = SessionStatus.running
    # Never earlier than the turn before it, so a clock set back leaves a go that already started its turn as sent.
    session.turn_started_at = max(utc_now(), session.turn_started_at or session.created_at)
    session.last_error = None
    # Consume the choice while reserving this turn. Later edits belong to the next one.
    if session.next_permission_mode is None:
        return
    session.permission_mode = session.next_permission_mode
    session.next_permission_mode = None
    session.command_approval_grants = []
    if session.permission_mode == PermissionMode.full_access:
        session.network_access = True


def record_engine_session(session: CodingSession, engine_session_id: str) -> None:
    session.engine_session_id = engine_session_id


def record_active_turn(session: CodingSession, turn_id: str) -> None:
    session.active_turn_id = turn_id


def finish_turn(session: CodingSession, status: SessionStatus) -> None:
    session.status = status
    session.active_turn_id = None
    session.pending_approval = None
    session.pending_question = None


def fail_turn(session: CodingSession, cancelled: bool, message: str) -> None:
    session.status = SessionStatus.cancelled if cancelled else SessionStatus.failed
    session.active_turn_id = None
    session.pending_approval = None
    session.pending_question = None
    session.last_error = None if cancelled else message


def interrupt_turn(session: CodingSession) -> None:
    session.status = SessionStatus.interrupted
    session.active_turn_id = None
    session.pending_approval = None
    session.pending_question = None
    session.last_error = None


class EventBuffer:
    """Coalesce wire-level token deltas into useful, still-live UI events."""

    def __init__(self, emit: Callable[[CodingEvent], None]) -> None:
        self._emit = emit
        self._pending: CodingEvent | None = None
        self._since = time.monotonic()

    def add(self, event: CodingEvent) -> None:
        pending = self._pending
        mergeable = event.type in {
            EventType.agent_message,
            EventType.reasoning,
            EventType.command,
            EventType.file_change,
        } or (
            # Plan snapshots and completion events must remain distinct;
            # only the streamed text uses the bounded coalescing path.
            event.type == EventType.plan
            and event.phase == "progress"
            and bool(event.text)
            and not event.data
        )
        if (
            mergeable
            and pending is not None
            and pending.type == event.type
            and pending.item_id == event.item_id
            and pending.turn_id == event.turn_id
            and len(pending.text) + len(event.text) <= 4_000
            and time.monotonic() - self._since < 0.15
        ):
            pending.text += event.text
            pending.title = event.title or pending.title
            pending.phase = event.phase or pending.phase
            pending.timestamp = event.timestamp
            if event.data:
                pending.data = event.data
            return
        self.flush()
        if mergeable:
            self._pending = event
            self._since = time.monotonic()
        else:
            self._emit(event)

    def flush(self) -> None:
        if self._pending is not None:
            self._emit(self._pending)
            self._pending = None


class TurnExecutor:
    """Run one reserved engine operation and settle its persisted task state."""

    def __init__(
        self,
        runtimes: RuntimeManager,
        store: CodingStore,
        running: dict[str, RunningTurn],
        state_lock: Any,
        get_session: Callable[[str], CodingSession],
        emit: Callable[..., CodingSession],
        run_next_queued: Callable[[str, EngineCredentials], CodingSession],
        deliver_pending_steer: Callable[[CodingSession, EngineSession, str, str, tuple[EngineInputReference, ...], EngineSubmission | None], None],
        factory_db_uri: str | None = None,
        hold_factory_plan: Callable[[str], None] | None = None,
        send_factory_build: Callable[[str, EngineCredentials], None] | None = None,
        withdraw_wrap_up: Callable[[str], object] | None = None,
        close_approvals: Callable[[str], None] = lambda _session_id: None,
    ) -> None:
        self._runtimes = runtimes
        self._store = store
        self._running = running
        self._state_lock = state_lock
        self._get_session = get_session
        self._emit = emit
        self._run_next_queued = run_next_queued
        self._deliver_pending_steer = deliver_pending_steer
        self._factory_db_uri = factory_db_uri
        self._hold_factory_plan = hold_factory_plan
        self._send_factory_build = send_factory_build
        self._withdraw_wrap_up = withdraw_wrap_up
        self._close_approvals = close_approvals

    def execute(
        self,
        session_id: str,
        prompt: str,
        credentials: EngineCredentials,
        goal_objective: str | None = None,
        attachments: tuple[EngineInputReference, ...] = (),
        review: bool = False,
        goal_resume: bool = False,
        *, factory_input: EngineSubmission | None = None,
        compaction: bool = False,
        restart_runtime: bool = False,
    ) -> None:
        access = ExitStack()
        engine_session: EngineSession | None = None
        turn_id = ""
        finished_status: SessionStatus | None = None
        reservation_released = False
        model = ""
        branch_use = ExitStack()
        with self._state_lock:
            # The turn's own reservation keeps the app shutdown's mark after the turn releases it.
            reservation = self._running.get(session_id)
        try:
            if restart_runtime:
                # The sandbox can be fixed at process launch.
                self._runtimes.close_session(session_id)
            session = self._get_session(session_id)
            branch_use.enter_context(engine_workspace_use(db_uri=self._factory_db_uri, task=session))
            model = session.model
            if session.windows_local_identity:
                access.enter_context(self._runtimes.turn_access(session))
            engine_session = self._runtimes.open_for_turn(session, credentials)
            self._store.update_session(
                session_id,
                lambda current: record_engine_session(current, engine_session.session_id),
            )
            self._attach_runtime(session_id, engine_session)
            turn_id = self._start_operation(
                engine_session,
                prompt,
                attachments,
                goal_objective,
                review,
                goal_resume,
                compaction,
            )
            if factory_input and self._factory_db_uri:
                save_engine_input(db_uri=self._factory_db_uri, session_id=session_id, submission=factory_input,
                                  turn_id=turn_id, prompt=prompt)
            cancel_requested, pending_steers = self._activate_turn(session, turn_id, compaction=compaction,
                                                                   factory_input=factory_input)
            if cancel_requested:
                engine_session.cancel(turn_id)
            else:
                for pending_prompt, pending_attachments, pending_origin in pending_steers:
                    self._deliver_pending_steer(session, engine_session, turn_id, pending_prompt, pending_attachments, pending_origin)

            status, terminal_event, error_text = self._collect_events(
                session_id, engine_session, turn_id, start_recorded=session.factory_owned,
            )
            _release(access, session_id)
            with self._state_lock:
                if self._interruption_requested(session_id):
                    status = SessionStatus.interrupted
                    terminal_event = None
                else:
                    tray_reply = reservation.final_tray_reply if reservation and reservation.tray_input else None
                    if terminal_event is None and (session.factory_owned or tray_reply):
                        terminal_event = CodingEvent(type=EventType.session, title="Turn finished", turn_id=turn_id,
                                                     phase="completed")
                    if terminal_event is not None:
                        # The engine can report "completed" after the user pressed Stop.
                        if session.factory_owned:
                            terminal_event.data["factory_terminal_status"] = status.value
                            if reservation and reservation.final_question is not None:
                                terminal_event.data["factory_question"] = reservation.final_question.model_dump(mode="json")
                        if tray_reply:
                            terminal_event.data["factory_tray_reply"] = tray_reply
                finished_status = status
                finish: Callable[[CodingSession], None] = lambda current: finish_turn(current, status)
                if status == SessionStatus.failed and terminal_event is not None:
                    failure = classify_engine_failure(error_text or terminal_event.text, credentials, model)
                    terminal_event = terminal_event.model_copy(
                        update={"text": failure.message, "data": {**terminal_event.data, **failure.event_data()}},
                    )
                    finish = lambda current: fail_turn(current, False, failure.message)
                # Make the terminal status and turn-slot release one observable
                # transition. Otherwise the UI can see "Completed" and offer
                # fork/archive immediately while the reservation still rejects it.
                if terminal_event is not None:
                    self._emit(session_id, terminal_event, finish)
                else:
                    self._store.update_session(session_id, lambda current: finish_turn(current, status))
                self._running.pop(session_id, None)
                reservation_released = True
        except Exception as exc:  # noqa: BLE001 - engine adapters may surface arbitrary SDK failures.
            try:
                if engine_session is not None:
                    try:
                        # Once an adapter operation has failed, its protocol
                        # state is no longer safe to reuse. Closing the owned
                        # runtime also terminates commands that could otherwise
                        # continue after Cowork has marked the turn failed.
                        self._runtimes.close_session(session_id, expected_runtime=engine_session)
                    except Exception:
                        # Preserve the original, user-visible turn failure. A
                        # Codex adapter has its own process watchdog as the
                        # final teardown fallback.
                        pass
            finally:
                _release(access, session_id)
                failure = (
                    exc.failure() if isinstance(exc, ExtraFolderUnavailable)
                    else classify_engine_failure(str(exc), credentials, model)
                )
                with self._state_lock:
                    self._record_failure(session_id, failure, factory_input)
                    self._running.pop(session_id, None)
                    reservation_released = True
        finally:
            if not reservation_released:
                with self._state_lock:
                    self._running.pop(session_id, None)
            # A command the turn left behind can still be waiting on a site's card. This goes before anything that can
            # start the task's next turn, whose cards it must not close.
            try:
                self._close_approvals(session_id)
            except Exception:  # noqa: BLE001 - the turn has ended, and the queue must still move on.
                logger.exception("Could not close the approvals of coding task %s", session_id)
            with branch_use:
                if engine_session is not None:
                    self._runtimes.discard_if_closed(session_id, engine_session)
            with self._state_lock:
                # An app shutdown closes Code under this turn, so it leaves a Factory writer's plan as it is. The sweep
                # after the desktop's next MindsHub credential push holds or sends it
                # (cowork.factory.engine_plan_go.send_due_build_turns).
                shutdown = reservation is not None and reservation.interruption_requested
            # A Factory Stop's wrap-up turn is the agent's last: neither a go nor the queue runs after it, and the
            # go stays for the agent's Resume.
            wrap_up_turn = factory_input is not None and factory_input.wrap_up_attempt_id is not None
            if finished_status != SessionStatus.completed:
                # Factory drops a Stop's wrap-up when the turn it waits on fails, is interrupted or is stopped
                # (cowork.factory.session_wrap_up.follow, on the row session_state makes of such an engine turn's
                # end), so its queued text goes too.
                self._withdraw_queued_wrap_up(session_id)
            if not shutdown and self._hold_factory_plan is not None:
                # A plan the writer revised during this turn moves its task back to plan before a queued instruction
                # runs, so that instruction runs read-only.
                self._continue_factory_plan(session_id, partial(self._hold_factory_plan, session_id))
            if (not shutdown and self._send_factory_build is not None and not wrap_up_turn
                    and not self._wrap_up_queued_next(session_id)):
                # A go that came while this turn ran starts the writer's build turn, however the turn ended. It goes
                # before the queue, so an instruction queued after the go runs in build, at that turn's end. A Stop's
                # wrap-up text at the queue's head goes before the go, which then waits for Resume.
                self._continue_factory_plan(session_id, partial(self._send_factory_build, session_id, credentials))
            if finished_status == SessionStatus.completed and not wrap_up_turn:
                self._continue_queue(session_id, credentials)

    def interrupt(self, session_ids: list[str]) -> int:
        """Persist app-shutdown interruptions before closing owned runtimes."""
        interrupted: list[str] = []
        with self._state_lock:
            for session_id in session_ids:
                running = self._running.get(session_id)
                if running is None or running.interruption_requested:
                    continue
                running.interruption_requested = True
                interrupted.append(session_id)
        for session_id in interrupted:
            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.session,
                    title="Task interrupted",
                    text="Cowork closed while this task was running. Send a follow-up to resume from the saved working copy.",
                    phase="failed",
                ),
                interrupt_turn,
            )
        return len(interrupted)

    def _attach_runtime(self, session_id: str, engine_session: EngineSession) -> None:
        with self._state_lock:
            reserved = self._running.get(session_id)
            if reserved is None:
                raise RuntimeError("coding turn reservation disappeared")
            reserved.engine = engine_session

    def _activate_turn(
        self,
        session: CodingSession,
        turn_id: str,
        *, compaction: bool,
        factory_input: EngineSubmission | None,
    ) -> tuple[bool, list[tuple[str, tuple[EngineInputReference, ...], EngineSubmission | None]]]:
        def activate(current: CodingSession) -> None:
            record_active_turn(current, turn_id)

        with self._state_lock:
            reserved = self._running.get(session.id)
            if reserved is None or reserved.interruption_requested:
                # The native start may return after shutdown checkpointed this
                # task. The exception path closes the runtime without reopening it.
                raise RuntimeError("coding turn was interrupted before it started")
            reserved.turn_id = turn_id
            if factory_input and factory_input.tray_send_id:
                reserved.tray_input = True
            if session.factory_owned:
                # Some engines return the turn ID without sending turn/started.
                # Stop now must see the same ID that cancel() will validate.
                data: dict[str, str] = {"command": "compact"} if compaction else {}
                if factory_input:
                    data.update(factory_input.tray_receipt())
                if factory_input and factory_input.wrap_up_attempt_id:
                    # Factory reads this turn as a Stop's wrap-up (cowork.factory.engine_event_map).
                    data["factory_wrap_up_attempt"] = factory_input.wrap_up_attempt_id
                self._store.append_event(session.id, CodingEvent(
                    type=EventType.session, title="Agent started", phase="started", turn_id=turn_id, data=data,
                ), activate)
            else:
                self._store.update_session(session.id, activate)
            return reserved.cancel_requested, list(reserved.pending_steers)

    @staticmethod
    def _start_operation(
        engine_session: EngineSession,
        prompt: str,
        attachments: tuple[EngineInputReference, ...],
        goal_objective: str | None,
        review: bool,
        goal_resume: bool,
        compaction: bool,
    ) -> str:
        if compaction:
            return engine_session.start_compaction()
        if goal_resume:
            return engine_session.resume_goal()
        if goal_objective:
            return engine_session.start_goal(goal_objective)
        if review:
            return engine_session.start_review()
        return engine_session.start_turn(prompt, attachments)

    def _collect_events(
        self,
        session_id: str,
        engine_session: EngineSession,
        turn_id: str,
        *, start_recorded: bool,
    ) -> tuple[SessionStatus, CodingEvent | None, str]:
        """Stream the turn's events; return its terminal status, the terminal event and the last error text."""
        buffer = EventBuffer(lambda event: self._emit(session_id, event))
        final_status = "completed"
        terminal_event: CodingEvent | None = None
        error_text = ""
        last_reply = None
        for event in engine_session.events(turn_id):
            if (event.type == EventType.agent_message and event.phase == "completed" and event.turn_id == turn_id
                    and event.data.get("phase") in (None, "final_answer")):
                last_reply = event.data.get("text") or event.text
            if (start_recorded and event.type == EventType.session and event.title == "Agent started"
                    and event.phase == "started" and event.turn_id in (None, turn_id)):
                continue
            if event.type == EventType.session and event.data.get("status"):
                final_status = str(event.data["status"])
                terminal_event = event
            else:
                if event.type == EventType.error and event.text and event.data.get("willRetry") is not True:
                    error_text = event.text
                buffer.add(event)
        buffer.flush()
        with self._state_lock:
            running = self._running.get(session_id)
            cancelled = bool(running and running.cancel_requested)
            if (running and (running.tray_input or running.pending_tray_steers)
                    and isinstance(last_reply, str) and last_reply.strip()):
                from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS, redact_text

                running.final_tray_reply = redact_text(last_reply)[:MAX_SANITIZED_STRING_CHARS]
            if running and start_recorded and isinstance(last_reply, str):
                running.final_question = last_question(last_reply)
        return terminal_status(final_status, cancelled), terminal_event, error_text

    def _record_failure(
        self, session_id: str, failure: EngineFailure, factory_input: EngineSubmission | None = None,
    ) -> None:
        with self._state_lock:
            running = self._running.get(session_id)
            cancelled = bool(running and running.cancel_requested)
            interrupted = bool(running and running.interruption_requested)
        # The app's shutdown sets both flags (CodingService.prepare_shutdown),
        # and closing the runtime makes the stream raise; the task is
        # interrupted, as on the normal return path, not stopped by its user.
        if interrupted:
            self._store.update_session(session_id, interrupt_turn)
            return
        data = {} if cancelled else failure.event_data()
        if factory_input is not None:
            data = {**data, **factory_input.tray_receipt()}
        self._emit(
            session_id,
            CodingEvent(
                type=EventType.session if cancelled else EventType.error,
                title="Task stopped" if cancelled else "Coding agent failed",
                text="The active coding turn was cancelled." if cancelled else failure.message,
                phase="completed" if cancelled else "failed",
                data=data,
            ),
            lambda current: fail_turn(current, cancelled, failure.message),
        )

    def _interruption_requested(self, session_id: str) -> bool:
        with self._state_lock:
            running = self._running.get(session_id)
            return bool(running and running.interruption_requested)

    @staticmethod
    def _continue_factory_plan(session_id: str, step: Callable[[], None]) -> None:
        """Run one step that lets a Factory writer's plan take effect after its turn ended. The step skips a task
        that already runs another turn (cowork.factory.engine_plan_go)."""
        try:
            step()
        except Exception as error:  # noqa: BLE001 - the worker thread outlives a failed step, and the go stays recorded.
            from cowork.factory.engine_plan_go import log_build_turn_failure

            log_build_turn_failure(session_id=session_id, error=error)

    def _wrap_up_queued_next(self, session_id: str) -> bool:
        """Whether a Factory Stop's wrap-up text is at the head of the task's queue."""
        try:
            queue = self._get_session(session_id).queued_instructions
        except Exception:  # noqa: BLE001 - a task that can't be read has no queue to run.
            return False
        return bool(queue) and queue[0].wrap_up_attempt_id is not None

    def _withdraw_queued_wrap_up(self, session_id: str) -> None:
        if self._withdraw_wrap_up is None:
            return
        try:
            self._withdraw_wrap_up(session_id)
        except Exception as error:  # noqa: BLE001 - the queue's run checks the wrap-up again before its text runs.
            logger.warning("Could not withdraw a Stop's queued wrap-up text from its engine agent",
                           extra={"session_id": session_id, "error_type": type(error).__name__})

    def _continue_queue(self, session_id: str, credentials: EngineCredentials) -> None:
        try:
            # An approval answered during a fork can finish the parent turn
            # before the fork releases its maintenance reservation.
            with self._runtimes.session_lock(session_id):
                with self._state_lock:
                    if session_id in self._running:
                        # Another turn took the task after this one ended, such as a Factory writer's build turn.
                        # That turn's own end continues the queue.
                        return
                self._run_next_queued(session_id, credentials)
        except Exception as exc:  # noqa: BLE001 - queued work must fail visibly without killing the worker.
            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.error,
                    title="Queued instruction could not start",
                    text=safe_engine_error(str(exc), credentials),
                    phase="failed",
                ),
            )
