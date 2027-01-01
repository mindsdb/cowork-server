from __future__ import annotations

import dataclasses
import logging
import threading
import uuid
from collections.abc import Collection, Iterable
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import NamedTuple

from cowork.coding.commands import CommandIntent
from cowork.coding.connector_capabilities import ConnectorCapability
from cowork.coding.context import message_attachments, require_attachments_exist, validate_references
from cowork.coding.contracts import (
    STOPPING_TASK,
    CodingEvent,
    CodingSession,
    EventType,
    InputReference,
    QueuedInstruction,
    SessionCreateRequest,
    SessionStatus,
    TaskCapability,
    WorkspaceMode,
    utc_now,
)
from cowork.coding.control_errors import InstructionQueueFull, NoActiveTurn, StateConflict, TrayQuestionPending, UnconfirmedCancellation, WrapUpInstruction
from cowork.coding.control_models import TERMINAL_RUN_STATUSES, RunStatus, RuntimeCommand, RuntimeEvent, TaskRun
from cowork.coding.engines.base import EngineCredentials, EngineInputReference, EngineSession
from cowork.coding.project_activity import project_activity
from cowork.coding.reasoning import ModelLevels
from cowork.coding.session_factory import FactoryTaskWorkspace, PendingLocalSession
from cowork.coding.skill_layers import SkillUnavailable, log_skill_unavailable
from cowork.coding.turns import RunningTurn, fail_turn, mark_running
from cowork.coding.workspace import WorkspaceError
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.engine_branch_use import guard_engine_operation
from cowork.factory.prompt_origins import save_engine_input
from cowork.factory.records import count_engine_steer
from cowork.services.skills import CodeSkillService


logger = logging.getLogger(__name__)


IN_PLACE_BUSY = (
    "Another task is working in this folder. Wait for it to finish, or choose Worktree to run them side by side"
)
FOLDER_BEING_UPDATED = "Another task is changing files in this folder. Try again when it finishes"


class FolderBusy(RuntimeError):
    """Another task holds a folder this task would work in; the message says which kind of hold."""


class StoppedTurn(NamedTuple):
    """What a Stop left: the task as it read after the Stop, and whether the turn ended under the Stop's reservation."""

    session: CodingSession
    #: Only a Stop that names its engine turn holds the task until the engine confirms the interrupt. True when the
    #: turn ended under that reservation and no app shutdown ended it. The reservation refused the mode change a
    #: Factory writer's turn end makes, so the cancel route reconciles the writer after its response
    #: (``cowork.api.v1.endpoints.coding.cancel``).
    turn_ended_under_stop: bool


def _overlaps(left: Iterable[Path], right: Iterable[Path]) -> bool:
    """Whether any folder in ``left`` is, contains, or is inside one in ``right``."""
    right = tuple(right)
    return any(
        first == second or first in second.parents or second in first.parents
        for first in left
        for second in right
    )


def _await_first_turn(current: CodingSession) -> None:
    # The placeholder is ``running`` so the task reads as active while it
    # prepares; the first turn's own start marks it running again.
    current.status = SessionStatus.ready


class CodingTurnOperations:
    """Task-turn lifecycle shared by local and connected-computer runs."""

    def create_session(
        self,
        request: SessionCreateRequest,
        credentials: EngineCredentials,
        default_engine: str,
        default_model: str,
        code_skills: CodeSkillService | None = None,
        model_levels: ModelLevels | None = None,
        *,
        factory_workspace: FactoryTaskWorkspace | None = None,
        routers: Collection[str] = (),
    ) -> CodingSession:
        """Record a task and return it; a local task prepares in the background."""

        def folder_busy(roots: set[Path]) -> bool:
            with self._lock:
                return self._shared_folder_conflict("", roots) is not None

        # Resolve aliases before reserving; begin re-reads the live setup under the
        # reservation, then persists the task before releasing it.
        admission = nullcontext()
        if request.project_id:
            canonical_id = self.project_store.canonical_id(request.project_id)
            admission = project_activity(canonical_id, deleting=False)
        with admission:
            begun = self.session_factory.begin(
                request,
                credentials,
                default_engine,
                default_model,
                code_skills,
                model_levels=model_levels,
                folder_busy=folder_busy,
                factory_workspace=factory_workspace,
                routers=routers,
            )
        if isinstance(begun, CodingSession):
            intent = self._validated_command_intent(begun, request.prompt, request.attachments)
            self.remote.queue_turn(begun, request.prompt, request.attachments, intent)
            return self.get_session(begun.id)
        try:
            self._validated_command_intent(self.get_session(begun.session_id), request.prompt, request.attachments)
            require_attachments_exist(request.attachments)
            if factory_workspace is not None:
                in_place_roots = {Path(folder.workspace_path) for folder in factory_workspace.folders}
            else:
                in_place_roots = (
                    self.session_factory.in_place_roots(begun.project, request.resource_ids, request.path)
                    if begun.workspace_mode == WorkspaceMode.in_place
                    else set()
                )
            thread = threading.Thread(
                target=self._prepare_and_start,
                args=(begun, credentials),
                name=f"coding-prepare-{begun.session_id[:8]}",
                daemon=True,
            )
            with self._lock:
                busy = self._shared_folder_conflict(begun.session_id, in_place_roots)
                if busy:
                    raise FolderBusy(busy)
                self._running[begun.session_id] = RunningTurn(engine=None, turn_id="", thread=thread, preparing=True)
            if factory_workspace is not None:
                # The prompt is stored. Commit its Factory identity before the
                # preparation thread or the engine may run.
                factory_workspace.before_start(begun.pinned_skills.factory_bundle_digest if begun.pinned_skills else None)
            thread.start()
        except Exception:
            with self._lock:
                self._running.pop(begun.session_id, None)
            if factory_workspace is not None:
                # Reopen a bound launch before removing its durable recovery record.
                factory_workspace.start_failed()
            self.session_factory.abandon(begun)
            raise
        return self.get_session(begun.session_id)

    def _prepare_and_start(self, pending: PendingLocalSession, credentials: EngineCredentials) -> None:
        session_id = pending.session_id
        request = pending.request

        def cancelled() -> bool:
            with self._lock:
                running = self._running.get(session_id)
                return running is not None and running.cancel_requested

        # Project rollback checks this event while holding its workspace lock.
        with self._lock:
            deleted = self._running[session_id].delete_requested.is_set

        try:
            prepared = self.session_factory.complete(pending, cancelled, deleted=deleted)
        except Exception as exc:
            with self._lock:
                preparing = self._running.pop(session_id, None)
            if preparing is not None and deleted():
                # Rollback has finished, so it cannot recreate recovery files
                # after this removal (including partial preparation failures).
                self._discard_deleted_recovery(session_id)
                return
            if preparing is not None and preparing.interruption_requested:
                return
            logger.warning("Coding task %s could not prepare its workspace", session_id, exc_info=True)
            if pending.factory_workspace is not None and isinstance(exc, SkillUnavailable):
                # The event the hosted go and the relaunch log for the same refusal.
                log_skill_unavailable(error=exc, session_id=session_id)
            # Reopen the approved Factory ask before a terminal Code event can
            # end its launch. Workspace cleanup runs outside the Code lock.
            if pending.factory_workspace is not None and self._discard_unprepared_factory_start(
                pending.control_snapshot.run,
            ):
                return
            message = f"The task workspace could not be prepared: {exc}"
            self._emit(
                session_id,
                CodingEvent(type=EventType.error, title="Task did not start", text=message, phase="failed"),
                lambda current: fail_turn(current, False, message),
            )
            return
        # Setup commands may have written into the workspace since it was
        # first published.
        self.workspace_usage.invalidate()
        with ExitStack() as reservation:
            try:
                with self._lock:
                    preparing = self._running.pop(session_id, None)
                    if preparing is not None and deleted():
                        try:
                            self.session_factory.release(prepared, request)
                        finally:
                            self._discard_deleted_recovery(session_id)
                        return
                    if preparing is not None and preparing.interruption_requested:
                        return
                    if preparing is None or preparing.cancel_requested:
                        self._emit(
                            session_id,
                            CodingEvent(
                                type=EventType.session,
                                title="Task stopped",
                                text="Stopped before the agent started.",
                                phase="completed",
                            ),
                            lambda current: fail_turn(current, True, ""),
                        )
                        return
                    self.store.update_session(session_id, _await_first_turn)
                    if not CommandIntent.parse(request.prompt).runs_immediately:
                        self._submit_turn(session_id, request.prompt, credentials, request.attachments, announced=True)
                        self._running[session_id].pending_steers.extend(preparing.pending_steers)
                        return
                    reservation.enter_context(self._maintenance_session(session_id, IN_PLACE_BUSY))
                # Opening a runtime may take the Factory writer. Keep the
                # folder reservation, but release the global Code lock.
                self._submit_turn(session_id, request.prompt, credentials, request.attachments,
                                  announced=True, maintenance_reserved=True)
            except Exception as exc:
                logger.warning("Coding task %s could not start its first turn", session_id, exc_info=True)
                message = str(exc)
                self._emit(
                    session_id,
                    CodingEvent(type=EventType.error, title="Task did not start", text=message, phase="failed"),
                    lambda current: fail_turn(current, False, message),
                )
                return

            # An immediate first command starts no turn to service pending work.
            try:
                if not preparing.pending_steers:
                    self._run_reserved_queue(session_id, credentials)
                    return
                (prompt, attachments, origin), *rest = preparing.pending_steers
                with self._lock:
                    reservation.close()
                    self._submit_turn(
                        session_id, prompt, credentials,
                        [InputReference(**dataclasses.asdict(item)) for item in attachments], announced=True, factory_input=origin,
                    )
                    self._running[session_id].pending_steers.extend(rest)
            except Exception as exc:
                logger.warning("Coding task %s could not start its waiting work", session_id, exc_info=True)
                self._emit(
                    session_id,
                    CodingEvent(type=EventType.error, title="Follow-up did not start", text=str(exc), phase="failed"),
                )

    def submit_turn(
        self,
        session_id: str,
        prompt: str,
        credentials: EngineCredentials,
        attachments: list[InputReference] | tuple[InputReference, ...] = (),
        *, factory_input: EngineSubmission | None = None,
    ) -> CodingSession:
        session = self.get_session(session_id)
        if self._is_remote(session):
            intent = self._validated_command_intent(session, prompt, attachments)
            if not intent.runs_immediately:
                session = self._continue_completed_task(session)
            return self.remote.queue_turn(session, prompt, attachments, intent)
        return self._submit_turn(session_id, prompt, credentials, attachments, continue_completed=True, factory_input=factory_input)

    def _continue_completed_task(self, session: CodingSession) -> CodingSession:
        if not session.run_id:
            return session
        run = self.control.store.get_run(session.run_id)
        finished = run.status in TERMINAL_RUN_STATUSES or (
            run.status == RunStatus.interrupted and run.computer_id == self.control.local_computer.id
        )
        if not finished:
            return session
        continued = self.control.continue_task(session.task_id or session.id, run.id)

        def link(current: CodingSession) -> None:
            current.run_id = continued.id
            current.runtime_epoch = continued.epoch
            current.status = SessionStatus.ready
            current.last_error = None

        self.store.update_session(session.id, link)
        return self.get_session(session.id)

    def accept_runtime_event(self, event: RuntimeEvent) -> TaskRun:
        return self.remote.accept_event(event)

    def acknowledge_runtime_command(
        self,
        run_id: str,
        command_id: str,
        computer_id: str,
        lease_id: str,
        epoch: int,
        result: dict[str, object] | None = None,
        error: str | None = None,
    ) -> RuntimeCommand:
        return self.remote.acknowledge_command(run_id, command_id, computer_id, lease_id, epoch, result, error)

    def _shared_folder_conflict(self, session_id: str, roots: Iterable[Path]) -> str | None:
        """Why ``session_id`` may not change ``roots`` now, or None if it may.

        Folders another task can work in are changed by one task at a time:
        an active in-place turn (including one still preparing) or a
        maintenance operation such as discard, commit or apply holds every
        folder it works in, and any overlapping folder, parent or child, is
        refused to everyone else. Call with ``self._lock`` held so two starts
        cannot both pass. Changes made outside Cowork, such as in an editor or
        a task terminal, are not coordinated.
        """
        targets = {root.resolve() for root in roots}
        if not targets:
            return None
        for other_id, other_roots in self._maintenance_roots.items():
            if other_id != session_id and _overlaps(targets, other_roots):
                return FOLDER_BEING_UPDATED
        for other_id in self._running:
            if other_id == session_id:
                continue
            try:
                other = self.store.load_session(other_id)
            except (FileNotFoundError, KeyError, ValueError):
                continue
            if other.workspace_mode != WorkspaceMode.in_place:
                continue
            try:
                if _overlaps(targets, self._in_place_roots(other)):
                    return IN_PLACE_BUSY
            except (KeyError, WorkspaceError):
                continue
        return None

    def _shared_roots(self, session: CodingSession, *, touches_source: bool = False) -> frozenset[Path]:
        """Folders outside the task's own workspace that changing it may change."""
        roots: set[Path] = set()
        if session.workspace_mode == WorkspaceMode.in_place:
            roots |= self._in_place_roots(session)
        if touches_source:
            sources = [item.source_path for item in session.workspaces] or [session.source_path]
            roots |= {Path(source).resolve() for source in sources if source}
        return frozenset(roots)

    def _in_place_roots(self, session: CodingSession) -> set[Path]:
        """The repositories an in-place task works in."""
        if session.workspaces:
            return {Path(item.workspace_path).resolve() for item in session.workspaces}
        if session.workspace_path:
            return {Path(session.workspace_path).resolve()}
        # Still preparing: its folders resolve to the repositories its
        # workspaces will be.
        if session.factory_owned:
            return {Path(path).resolve() for path in (session.source_path, *session.additional_dirs) if path}
        project = self.projects.get(session.project_id) if session.project_id else None
        resource_ids = None if session.scope_all_project_resources else session.resource_ids
        return {root.resolve() for root in self.session_factory.in_place_roots(project, resource_ids, session.source_path)}

    def _is_remote(self, session: CodingSession) -> bool:
        return self.remote.is_remote(session)

    def runtime_connector_capabilities(self, session: CodingSession) -> list[ConnectorCapability]:
        return self.remote.connector_capabilities(session)

    @guard_engine_operation
    def _submit_turn(
        self,
        session_id: str,
        prompt: str,
        credentials: EngineCredentials,
        attachments: list[InputReference] | tuple[InputReference, ...],
        *,
        maintenance_reserved: bool = False,
        continue_completed: bool = False,
        announced: bool = False,
        factory_input: EngineSubmission | None = None,
    ) -> CodingSession:
        """Validate and launch one turn, optionally inside a service reservation.

        ``announced`` means the prompt is already in the timeline, as it is for
        a new task's first turn.
        """
        self._refuse_deleted_engine_thread(session_id)
        requested = self.get_session(session_id)
        intent = self._validated_command_intent(requested, prompt, attachments)
        # Reject invalid commands before rebuilding a released workspace.
        self.ensure_workspace(session_id, reserved=maintenance_reserved)
        if intent.runs_immediately:
            if maintenance_reserved:
                return self.commands.run_immediate(session_id, intent, prompt, credentials, announced=announced)
            with self._maintenance_session(
                session_id,
                "Wait for the active turn to finish before running this command",
            ):
                return self.commands.run_immediate(session_id, intent, prompt, credentials, announced=announced)
        if not announced:
            # A new task's first turn has no plan to hold yet, and its starter can hold self._lock, under which the
            # hold must not take the session lock.
            self._hold_factory_plan_at_start(session=requested, maintenance_reserved=maintenance_reserved)
        with self._lock:
            if not self._tray_instruction_current(session_id=session_id, origin=factory_input):
                raise StateConflict("This Library send is no longer addressed to this agent.")
            session = self.get_session(session_id)
            if factory_input and factory_input.tray_send_id and session.status in {
                SessionStatus.cancelled, SessionStatus.interrupted, SessionStatus.failed,
            } and not self._tray_reopening(session_id=session_id, origin=factory_input):
                raise StateConflict("Resume the stopped agent before sending it Library notes.")
            self._require_tray_question_closed(session=session, origin=factory_input)
            if session_id in self._maintenance and not maintenance_reserved:
                raise RuntimeError("This coding task is being updated. Try again in a moment")
            if session_id in self._running or session.status in {
                SessionStatus.running,
                SessionStatus.awaiting_approval,
            }:
                raise RuntimeError("This coding task already has a running turn")
            if not session.workspace_path:
                raise RuntimeError("This task did not start because its workspace could not be prepared. Start a new task.")
            busy = self._shared_folder_conflict(session_id, self._shared_roots(session))
            if busy:
                raise RuntimeError(busy)
            if factory_input and factory_input.tray_send_id:
                self.runtimes.check_factory_turn_terminal(session_id, factory_input.launch_seq)
            restart_runtime = session.next_permission_mode is not None
            if restart_runtime and self.runtimes.terminal_is_running(session_id):
                raise RuntimeError("Stop the task terminal to use the new permissions")
            engine_attachments = validate_references(session, attachments)
            # Mode changes must finish preflight before allocating a new run.
            if continue_completed:
                self._continue_completed_task(session)
            if session.next_permission_mode is not None:
                # This turn takes the mode picked during the last one (mark_running), as a pick on an idle task does.
                changed = self._settings_event(session, {"permission_mode": session.next_permission_mode})
                if changed is not None:
                    self.store.append_event(session_id, changed)
            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.session,
                    title="Starting agent",
                    phase="started",
                )
                if announced
                else CodingEvent(
                    type=EventType.user_message,
                    title="You",
                    text=prompt,
                    phase="completed",
                    data=message_attachments(attachments),
                ),
                mark_running,
            )
            thread = threading.Thread(
                target=self.turns.execute,
                args=(
                    session_id,
                    intent.engine_prompt(prompt),
                    credentials,
                    intent.goal_objective,
                    engine_attachments,
                    intent.is_review,
                    intent.resumes_goal,
                ),
                kwargs={
                    "compaction": intent.is_compaction,
                    "restart_runtime": restart_runtime,
                    **({"factory_input": factory_input} if factory_input and not intent.name else {}),
                },
                name=f"coding-turn-{session_id[:8]}",
                daemon=True,
            )
            self._running[session_id] = RunningTurn(engine=None, turn_id="", thread=thread,
                                                    compaction=intent.is_compaction)
            response = self.get_session(session_id)
            try:
                thread.start()
            except Exception as exc:
                self._running.pop(session_id, None)
                message = f"The coding worker could not start: {exc}"
                self._emit(
                    session_id,
                    CodingEvent(type=EventType.error, title="Coding agent failed", text=message, phase="failed"),
                    lambda current: fail_turn(current, False, message),
                )
                raise RuntimeError(message) from exc
        return response

    def _hold_factory_plan_at_start(self, *, session: CodingSession, maintenance_reserved: bool) -> None:
        """Move a Factory writer's task back to plan before its turn starts while its newest Plan ask holds the build
        (cowork.factory.engine_plan_go.plan_holds_build), so the turn runs read-only.

        The end of each turn holds a plan the writer revised after its go (TurnExecutor.execute), but another
        reservation or a shared-folder conflict refuses that hold, and its refusal is only logged. This start holds
        it instead. The go's own mode turn passes: its send claims the go before it submits, so the plan no longer
        holds. Closing the runtime ends the task's terminals, as the turn end's hold does
        (CodingPlanningOperations.return_to_plan). Only the Factory read below runs for a Code task that no Factory
        writer owns, and Code writes no Factory row while it holds its locks (cowork.factory.engine_branch_use).
        """
        if self.factory_db_uri is None or session.task_mode != "build":
            return
        from cowork.factory.engine_plan_go import plan_holds_build

        if not plan_holds_build(db_uri=self.factory_db_uri, session_id=session.id):
            return
        with self.runtimes.session_lock(session.id):
            # Read again under the lock the go's mode turn holds while it moves the task to build, so a build turn
            # the go started since keeps its mode.
            if not plan_holds_build(db_uri=self.factory_db_uri, session_id=session.id):
                return
            with self._lock:
                if (session.id in self._running or (session.id in self._maintenance and not maintenance_reserved)
                        or self.get_session(session.id).task_mode != "build"):
                    # The start refuses a task that runs a turn or another operation holds, and a task already in
                    # plan keeps its runtime.
                    return
                self.store.update_session(session.id, lambda current: setattr(current, "task_mode", "plan"))
            # A turn that starts now opens its runtime under this lock, after the close, so it opens in plan.
            self.runtimes.close_locked(session.id)

    def _validated_command_intent(
        self,
        session: CodingSession,
        prompt: str,
        attachments: list[InputReference] | tuple[InputReference, ...],
    ) -> CommandIntent:
        intent = CommandIntent.parse(prompt)
        if session.task_mode == "plan" and intent.name in {"goal", "review"}:
            raise ValueError("Finish planning before starting a goal or review")
        self.commands.validate(session, intent.name)
        intent.validate_arguments()
        intent.validate_attachments(bool(attachments))
        if intent.name and self._is_remote(session):
            self._require_task_capability(session, TaskCapability.slash_commands)
        return intent

    def _refuse_deleted_engine_thread(self, session_id: str) -> None:
        """Refuse a turn, a steer or a queued instruction of a Factory Codex agent whose records were deleted
        (``cowork.factory.records_delete.refuse_deleted_engine_thread``). Here as well as where the runtime
        opens: the refusal then answers the request, before the prompt reaches the task's timeline."""
        if self.factory_db_uri:
            from cowork.factory.records_delete import refuse_deleted_engine_thread

            refuse_deleted_engine_thread(db_uri=self.factory_db_uri, session_id=session_id)

    def steer(
        self,
        session_id: str,
        prompt: str,
        attachments: list[InputReference] | tuple[InputReference, ...] = (),
        *, factory_input: EngineSubmission | None = None,
    ) -> CodingSession:
        self._refuse_deleted_engine_thread(session_id)
        session = self.get_session(session_id)
        if session.pending_question is not None:
            raise StateConflict("Answer the pending question first; the instruction can be queued meanwhile")
        if session.pending_approval is not None:
            # Codex does not accept turn/steer while the turn waits on an
            # approval, so the request would hang until the decision arrives.
            raise StateConflict("Resolve the pending approval first; the instruction can be queued meanwhile")
        if self._is_remote(session):
            if not session.run_id:
                raise RuntimeError("Remote task is missing its Task Run")
            if attachments:
                raise RuntimeError("File attachments cannot steer a task on another computer yet")
            run = self.control.store.get_run(session.run_id)
            if run.status not in {RunStatus.running, RunStatus.awaiting_approval}:
                raise RuntimeError("There is no active turn to steer")
            intent = self._validated_command_intent(session, prompt, attachments)
            intent.validate_while_running()
            command_kind = "agent_command" if intent.runs_immediately else "steer"
            command = self.control.queue_command(
                session.run_id,
                command_kind,
                intent.runtime_payload(prompt),
                f"steer-{uuid.uuid4().hex}",
            )
            self.store.append_event(
                session.id,
                CodingEvent(
                    type=EventType.user_message,
                    title="Steering now",
                    text=prompt,
                    phase="pending",
                    data={"commandId": command.id},
                ),
            )
            return self.get_session(session.id)
        intent = CommandIntent.parse(prompt)
        intent.validate_arguments()
        intent.validate_attachments(bool(attachments))
        intent.validate_while_running()
        engine: EngineSession | None = None
        turn_id = ""
        with self._lock:
            session = self.get_session(session_id)
            self.commands.validate(session, intent.name)
            if attachments and not session.workspace_path:
                raise RuntimeError("Attach files once the task workspace is ready")
            engine_attachments = validate_references(session, attachments)
            running = self._running.get(session_id)
            if running is None:
                raise RuntimeError("There is no active turn to steer")
            if running.compaction and not intent.runs_immediately:
                raise StateConflict("Wait for the compaction to finish; the instruction can be queued meanwhile")
            if factory_input and factory_input.tray_send_id:
                if not self._tray_instruction_current(session_id=session_id, origin=factory_input):
                    raise StateConflict("This Library send is no longer addressed to this agent.")
                self._require_tray_question_closed(session=session, origin=factory_input)
            engine, turn_id = running.route_steer(
                prompt,
                engine_attachments,
                require_ready=intent.runs_immediately, factory_input=factory_input if not intent.name else None,
            )
            if factory_input and factory_input.tray_instruction_id:
                running.pending_tray_steers.add(factory_input.tray_instruction_id)
        if intent.runs_immediately:
            if engine is None:
                raise RuntimeError("Coding agent state is inconsistent")
            self._emit(
                session.id,
                CodingEvent(
                    type=EventType.user_message,
                    title="You",
                    text=prompt,
                    phase="completed",
                    data=message_attachments(attachments),
                ),
            )
            if intent.name == "status":
                self.commands.emit_status(session, engine)
            else:
                self.commands.emit_goal_result(
                    session.id,
                    engine,
                    intent.goal_action,
                    intent.goal_objective,
                )
            return self.get_session(session_id)
        receipt = self._factory_steer_receipt(session, turn_id, intent, factory_input)
        try:
            outcome = engine.steer(turn_id, prompt, engine_attachments) if engine is not None else None
        except Exception:
            self._settle_tray_steer(running, receipt, accepted=False)
            raise
        if not intent.name and session.engine_id != "codex":
            # Older non-Codex adapters keep their existing measurement path.
            count_engine_steer(db_uri=self.factory_db_uri, session_id=session_id)
        if outcome is None:
            if receipt and factory_input and self.factory_db_uri:
                self._settle_tray_steer(running, receipt, accepted=True)
                save_engine_input(db_uri=self.factory_db_uri, session_id=session_id, submission=factory_input,
                                  turn_id=turn_id, prompt=prompt, steer=True)
            self._emit(
                session.id,
                CodingEvent(
                    type=EventType.user_message,
                    title="Follow-up",
                    text=prompt,
                    phase="completed",
                    data={**message_attachments(attachments), **receipt},
                ),
            )
            return self.get_session(session_id)
        # Codex has not answered within its deadline. The instruction is in
        # flight and may still land, so record it as unconfirmed rather than
        # rejecting it (which would invite the user to send it twice), and
        # report the result when the engine finally answers.
        self._emit(
            session.id,
            CodingEvent(
                type=EventType.user_message,
                title="Follow-up (unconfirmed)",
                text=prompt,
                phase="pending",
                data={"delivery": "unconfirmed", **message_attachments(attachments)},
            ),
        )
        outcome.on_settled(lambda ok, detail: self._record_late_steer(
            session_id, prompt, ok, detail, receipt, factory_input, running,
        ))
        return self.get_session(session_id)

    def _factory_steer_receipt(self, session: CodingSession, turn_id: str, intent: CommandIntent,
                               factory_input: EngineSubmission | None = None) -> dict[str, str]:
        if not turn_id or intent.name or session.engine_id != "codex" or self.engine_events is None:
            return {}
        if not session.factory_owned and not self.engine_events.owns(session_id=session.id):
            return {}
        # A delayed acknowledgement retains the turn and time at which the user
        # steered, including when the worker projects the turn after the steer.
        return {"factory_steer_turn_id": turn_id, "factory_steer_sent_at": utc_now().isoformat(),
                **(factory_input.tray_receipt() if factory_input else {})}

    def _deliver_pending_steer(
        self, task: CodingSession, engine: EngineSession, turn_id: str, prompt: str,
        attachments: tuple[EngineInputReference, ...], factory_input: EngineSubmission | None = None,
    ) -> None:
        receipt = self._factory_steer_receipt(task, turn_id, CommandIntent.parse(prompt), factory_input)
        with self._lock:
            running = self._running.get(task.id)
        try:
            outcome = engine.steer(turn_id, prompt, attachments)
        except Exception as exc:
            if not factory_input or not factory_input.tray_send_id:
                raise
            # The steer left the queue before the new turn's runtime existed.
            self._record_late_steer(task.id, prompt, False, str(exc), receipt, factory_input, running)
            return
        if not receipt:
            return
        if outcome is None:
            if factory_input and self.factory_db_uri:
                self._settle_tray_steer(running, receipt, accepted=True)
                save_engine_input(db_uri=self.factory_db_uri, session_id=task.id, submission=factory_input,
                                  turn_id=turn_id, prompt=prompt, steer=True)
            self._emit(task.id, CodingEvent(type=EventType.command_result, title="Follow-up delivered",
                                            text="Codex accepted the queued instruction.", phase="completed", data=receipt))
        else:
            outcome.on_settled(lambda ok, detail: self._record_late_steer(
                task.id, prompt, ok, detail, receipt, factory_input, running,
            ))

    def _settle_tray_steer(self, running: RunningTurn | None, receipt: dict[str, str], *, accepted: bool) -> None:
        instruction = receipt.get("factory_tray_instruction")
        if running is not None and instruction:
            with self._lock:
                running.pending_tray_steers.discard(instruction)
                if not accepted:
                    if not running.tray_input and not running.pending_tray_steers:
                        running.final_tray_reply = None
                    return
                running.tray_input = True
                if running.final_tray_reply:
                    receipt["factory_tray_reply"] = running.final_tray_reply

    def _record_late_steer(self, session_id: str, prompt: str, ok: bool, detail: str, receipt: dict[str, str],
                           factory_input: EngineSubmission | None = None, running: RunningTurn | None = None) -> None:
        self._settle_tray_steer(running, receipt, accepted=ok)
        if ok:
            if factory_input and self.factory_db_uri and receipt.get("factory_steer_turn_id"):
                save_engine_input(db_uri=self.factory_db_uri, session_id=session_id, submission=factory_input,
                                  turn_id=receipt["factory_steer_turn_id"], prompt=prompt, steer=True)
            event = CodingEvent(
                type=EventType.command_result,
                title="Follow-up delivered",
                text="Codex accepted the instruction after the deadline; it is now guiding the turn.",
                phase="completed",
                data={"delivery": "confirmed", "prompt": prompt[:200], **receipt},
            )
        else:
            event = CodingEvent(
                type=EventType.error,
                title="Follow-up not delivered",
                text=f"Codex did not accept the instruction ({detail or 'no reason given'}). Send it again.",
                phase="failed",
                data={"delivery": "failed", "prompt": prompt[:200], **(factory_input.tray_receipt() if factory_input else {})},
            )
        try:
            self._emit(session_id, event)
        except Exception:  # noqa: BLE001 - a settled steer must never take the worker thread down.
            pass

    def queue_turn(
        self,
        session_id: str,
        prompt: str,
        attachments: list[InputReference] | tuple[InputReference, ...] = (),
        *, factory_input: EngineSubmission | None = None,
        first: bool = False,
    ) -> CodingSession:
        """Queue ``prompt`` to run as its own turn after the running one, behind the queue, or with ``first`` at its
        head, as a Factory Stop's wrap-up text goes (``cowork.factory.engine_wrap_up``). Raises ``NoActiveTurn``
        when the task runs no turn."""
        self._refuse_deleted_engine_thread(session_id)
        intent = CommandIntent.parse(prompt)
        intent.validate_arguments()
        intent.validate_attachments(bool(attachments))
        with self._lock:
            session = self.get_session(session_id)
            self.commands.validate(session, intent.name)
            if attachments and not session.workspace_path and not self._is_remote(session):
                raise RuntimeError("Attach files once the task workspace is ready")
            validate_references(session, attachments)
            instruction = QueuedInstruction(
                id=(factory_input.tray_instruction_id if factory_input else None) or str(uuid.uuid4()),
                factory_input=factory_input,
                prompt=prompt,
                attachments=list(attachments),
            )
            if self._is_remote(session):
                if attachments:
                    raise RuntimeError("File attachments cannot be queued to another computer yet")
                if not session.run_id or self.control.store.get_run(session.run_id).status not in {
                    RunStatus.running,
                    RunStatus.awaiting_approval,
                }:
                    raise NoActiveTurn
            elif session_id not in self._running:
                raise NoActiveTurn
            if len(session.queued_instructions) >= 20:
                raise InstructionQueueFull("This coding task already has 20 queued instructions")

            def enqueue(current: CodingSession) -> None:
                if first:
                    current.queued_instructions.insert(0, instruction)
                else:
                    current.queued_instructions.append(instruction)

            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.user_message,
                    title="Queued next",
                    text=prompt,
                    phase="pending",
                    data={"queueId": instruction.id, **message_attachments(attachments)},
                ),
                enqueue,
            )
        return self.get_session(session_id)

    def remove_queued_turn(self, session_id: str, instruction_id: str) -> CodingSession:
        with self._lock:
            session = self.get_session(session_id)
            instruction = next((item for item in session.queued_instructions if item.id == instruction_id), None)
            if instruction is None:
                raise KeyError("queued instruction not found")
            if instruction.wrap_up_attempt_id is not None:
                raise WrapUpInstruction
            self._emit_queued_removal(session_id, instruction_id, origin=instruction.factory_input)
        return self.get_session(session_id)

    def withdraw_wrap_up(self, session_id: str) -> CodingSession:
        """Remove every queued text of a Factory Stop's wrap-up from the task, as Factory does when the wrap-up
        ends before its text runs (``cowork.factory.engine_wrap_up``) and Code does when the turn it waits on
        ends any way but completed (``cowork.coding.turns.TurnExecutor``)."""
        with self._lock:
            for item in self.get_session(session_id).queued_instructions:
                if item.wrap_up_attempt_id is not None:
                    self._emit_queued_removal(session_id, item.id)
        return self.get_session(session_id)

    def _emit_queued_removal(self, session_id: str, instruction_id: str, *, origin: EngineSubmission | None = None) -> None:
        self._emit(
            session_id,
            CodingEvent(
                type=EventType.session,
                title="Queued instruction removed",
                text="The instruction will not run after the active turn.",
                phase="completed",
                data={"queueId": instruction_id, **(origin.tray_receipt() if origin else {})},
            ),
            lambda current: self._remove_queued_instruction(current, instruction_id),
        )

    def _require_tray_question_closed(self, *, session: CodingSession, origin: EngineSubmission | None) -> None:
        if origin is None or origin.tray_send_id is None:
            return
        from cowork.factory.tray_native import factory_question_pending

        if session.pending_question or session.pending_approval or factory_question_pending(
            db_uri=self.factory_db_uri, send_id=origin.tray_send_id,
        ):
            raise TrayQuestionPending("Answer the agent's pending question first.")

    def _tray_instruction_current(self, *, session_id: str, origin: EngineSubmission | None) -> bool:
        if origin is None or origin.tray_send_id is None:
            return True
        from cowork.factory.tray_native import current_instruction

        return self.factory_db_uri is not None and current_instruction(
            db_uri=self.factory_db_uri, session_id=session_id, submission=origin,
        )

    def _tray_reopening(self, *, session_id: str, origin: EngineSubmission) -> bool:
        """A Library send on the user's reopen launch, including a retry after a failed first delivery."""
        from cowork.factory.tray_native import reopening_send

        return self.factory_db_uri is not None and reopening_send(
            db_uri=self.factory_db_uri, session_id=session_id, submission=origin,
        )

    def steer_queued_turn(self, session_id: str, instruction_id: str) -> CodingSession:
        """Promote one persisted queued instruction into the active turn."""
        queue_index = 0
        with self._lock:
            session = self.get_session(session_id)
            try:
                queue_index, instruction = next(
                    (index, item)
                    for index, item in enumerate(session.queued_instructions)
                    if item.id == instruction_id
                )
            except StopIteration as exc:
                raise KeyError("queued instruction not found") from exc
            if instruction.wrap_up_attempt_id is not None:
                raise WrapUpInstruction
            if not self._tray_instruction_current(session_id=session_id, origin=instruction.factory_input):
                self._emit_queued_removal(session_id, instruction_id)
                raise StateConflict("This Library send is no longer addressed to this agent.")
            remote = self._is_remote(session)
            if not remote and session_id not in self._running:
                raise RuntimeError("There is no active turn to steer")
            self.store.update_session(
                session_id,
                lambda current: self._remove_queued_instruction(current, instruction_id),
            )
        try:
            return self.steer(session_id, instruction.prompt, instruction.attachments, factory_input=instruction.factory_input)
        except Exception:
            with self._lock:
                self.store.update_session(
                    session_id,
                    lambda current: self._restore_queued_instruction(current, instruction, queue_index),
                )
            raise

    def run_next_queued(
        self,
        session_id: str,
        credentials: EngineCredentials,
        instruction_id: str | None = None,
        *,
        user_requested: bool = False,
    ) -> CodingSession:
        """Start the oldest persisted instruction once the task is idle.

        When the caller names the instruction it expects to start, a queue
        whose head has moved on (typically because the same request already
        succeeded) is a conflict and nothing runs.
        """
        session = self.get_session(session_id)
        self._require_queue_head(session, instruction_id, user_requested)
        if not session.queued_instructions:
            return session
        if self._is_remote(session):
            return self.remote.start_next_queued(session)
        with self._maintenance_session(
            session_id,
            "Wait for the active turn to finish before resuming queued work",
        ):
            return self._run_reserved_queue(session_id, credentials, instruction_id, user_requested=user_requested)

    def _run_reserved_queue(
        self, session_id: str, credentials: EngineCredentials, instruction_id: str | None = None,
        *, user_requested: bool = False,
    ) -> CodingSession:
        expected_instruction_id = instruction_id
        while True:
            session = self.get_session(session_id)
            self._require_queue_head(session, expected_instruction_id, user_requested)
            user_requested = False
            expected_instruction_id = None
            if not session.queued_instructions:
                return session
            instruction = session.queued_instructions[0]
            target_id = instruction.id
            attempt_id = instruction.wrap_up_attempt_id
            if not self._tray_instruction_current(session_id=session_id, origin=instruction.factory_input):
                with self._lock:
                    self._emit_queued_removal(session_id, target_id)
                continue
            if attempt_id is not None and not self._wrap_up_is_current(session_id, attempt_id):
                # A Stop's wrap-up that ended before its text ran, as when Stop now replaced it.
                with self._lock:
                    self._emit_queued_removal(session_id, target_id)
                continue
            self.store.update_session(
                session_id,
                lambda current, target_id=target_id: self._remove_queued_instruction(current, target_id),
            )
            try:
                try:
                    result = self._submit_turn(
                        session_id, instruction.prompt, credentials, instruction.attachments,
                        factory_input=instruction.factory_input, maintenance_reserved=True, continue_completed=True,
                    )
                except TrayQuestionPending:
                    from cowork.factory.tray_native import hold_engine_instruction

                    hold_engine_instruction(db_uri=self.factory_db_uri, submission=instruction.factory_input)
                    return self.get_session(session_id)
            except Exception:
                queued_instruction = instruction
                self.store.update_session(
                    session_id,
                    lambda current, queued=queued_instruction: current.queued_instructions.insert(0, queued),
                )
                raise
            # A Stop's wrap-up turn is the agent's last, so nothing queued runs after it.
            if attempt_id is not None or result.status in {
                SessionStatus.running, SessionStatus.awaiting_approval, SessionStatus.cancelled, SessionStatus.failed,
            }:
                return result

    def _wrap_up_is_current(self, session_id: str, attempt_id: str) -> bool:
        """Whether ``attempt_id`` is still the Factory agent's current Stop wrap-up
        (``cowork.factory.engine_wrap_up.wrap_up_is_current``). A task with no Factory store has none."""
        if self.factory_db_uri is None:
            return False
        from cowork.factory.engine_wrap_up import wrap_up_is_current

        return wrap_up_is_current(db_uri=self.factory_db_uri, session_id=session_id, attempt_id=attempt_id)

    @staticmethod
    def _require_queue_head(session: CodingSession, instruction_id: str | None, user_requested: bool) -> None:
        # Automatic retries also name the head for idempotency. Only Send can
        # restart a stopped queue, and only for the item the user saw.
        if session.queued_instructions and session.status in {SessionStatus.cancelled, SessionStatus.failed}:
            if not user_requested or not instruction_id:
                raise StateConflict("Choose Send to resume queued work after a stopped or failed turn")
        if instruction_id is None:
            return
        head = session.queued_instructions[0].id if session.queued_instructions else None
        if head != instruction_id:
            raise StateConflict("That queued instruction is no longer next in the queue")

    def cancel(self, session_id: str, *, expected_turn_id: str | None = None) -> StoppedTurn:
        """Stop the task's running turn. With ``expected_turn_id``, the engine turn the caller shows, the Stop holds
        the task until the engine confirms the interrupt, and reports whether the turn ended under that hold."""
        session = self.get_session(session_id)
        if self._is_remote(session):
            if expected_turn_id is not None:
                raise StateConflict("The remote runtime cannot confirm the expected engine turn")
            if not session.run_id:
                raise RuntimeError("Remote task is missing its Task Run")
            run = self.control.store.get_run(session.run_id)
            if run.status not in {RunStatus.running, RunStatus.awaiting_approval}:
                raise RuntimeError("There is no active turn to stop")
            self.control.queue_command(
                session.run_id,
                "cancel",
                {},
                f"cancel-{run.epoch}-{run.last_event_seq}",
            )
            return StoppedTurn(session=session, turn_ended_under_stop=False)
        engine: EngineSession | None = None
        turn_id = ""
        with self._lock:
            running = self._running.get(session_id)
            if expected_turn_id is not None:
                if running is None or running.turn_id != expected_turn_id or running.engine is None:
                    raise StateConflict("The expected engine turn is no longer active")
                if running.cancel_requested:
                    return StoppedTurn(session=session, turn_ended_under_stop=False)
                if session_id in self._maintenance:
                    raise StateConflict("This coding task is being updated")
                # The brokers release input by session. Keep a successor out until
                # this turn's questions and approvals have actually been released.
                self._maintenance.add(session_id)
            if running is None:
                raise RuntimeError("There is no active turn to stop")
            running.cancel_requested = True
            if running.turn_id and running.engine is not None:
                engine = running.engine
                turn_id = running.turn_id
            preparing = running.preparing
        turn_ended_under_stop = False
        unconfirmed: Exception | None = None
        try:
            self._cancel_local_turn(session_id, preparing, engine, turn_id)
            stopped = self.get_session(session_id)
        except Exception as exc:
            if expected_turn_id is None:
                raise
            # Raised once the reservation is released below, so the error carries what the turn did under it.
            unconfirmed = exc
        finally:
            if expected_turn_id is not None:
                with self._lock:
                    self._maintenance.discard(session_id)
                    # An app shutdown closes Code under the turn, so a turn it ended leaves a Factory writer's plan as
                    # it is, as the turn's own end does (TurnExecutor.execute). prepare_shutdown marks this reservation,
                    # and the sweep after the desktop's next MindsHub credential push holds or sends the plan.
                    turn_ended_under_stop = session_id not in self._running and not running.interruption_requested
        if unconfirmed is not None:
            raise UnconfirmedCancellation("The engine cancellation could not be confirmed",
                                          turn_ended_under_stop=turn_ended_under_stop) from unconfirmed
        return StoppedTurn(session=stopped, turn_ended_under_stop=turn_ended_under_stop)

    def _cancel_local_turn(self, session_id: str, preparing: bool, engine: EngineSession | None, turn_id: str) -> None:
        # Release questions and approvals before asking the engine to stop.
        # Every step still runs when an earlier notification fails to persist.
        with ExitStack() as release:
            if engine is not None:
                release.callback(engine.cancel, turn_id)
            release.callback(self.approvals.cancel_session, session_id)
            release.callback(self.questions.cancel_session, session_id)
            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.session,
                    title=STOPPING_TASK,
                    text=(
                        "Cancellation requested. The task stops once its current preparation step ends."
                        if preparing
                        else "Cancellation requested. The agent is cleaning up the active turn."
                    ),
                    phase="pending",
                ),
            )
