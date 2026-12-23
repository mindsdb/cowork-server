from __future__ import annotations

import dataclasses
import logging
import threading
import uuid
from collections.abc import Collection, Iterable
from pathlib import Path

from cowork.coding.commands import CommandIntent
from cowork.coding.connector_capabilities import ConnectorCapability
from cowork.coding.context import message_attachments, require_attachments_exist, validate_references
from cowork.coding.contracts import (
    CodingEvent,
    CodingSession,
    EventType,
    InputReference,
    QueuedInstruction,
    SessionCreateRequest,
    SessionStatus,
    TaskCapability,
    WorkspaceMode,
)
from cowork.coding.control_errors import StateConflict
from cowork.coding.control_models import TERMINAL_RUN_STATUSES, RunStatus, RuntimeCommand, RuntimeEvent, TaskRun
from cowork.coding.engines.base import EngineCredentials, EngineInputReference, EngineSession
from cowork.coding.reasoning import ModelLevels
from cowork.coding.session_factory import PendingLocalSession
from cowork.coding.turns import RunningTurn, fail_turn, mark_running
from cowork.coding.workspace import WorkspaceError
from cowork.services.skills import CodeSkillService


logger = logging.getLogger(__name__)


IN_PLACE_BUSY = (
    "Another task is working in this folder. Wait for it to finish, or choose Worktree to run them side by side"
)
FOLDER_BEING_UPDATED = "Another task is changing files in this folder. Try again when it finishes"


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
        routers: Collection[str] = (),
    ) -> CodingSession:
        """Record a task and return it; a local task prepares in the background."""

        def folder_busy(roots: set[Path]) -> bool:
            with self._lock:
                return self._shared_folder_conflict("", roots) is not None

        begun = self.session_factory.begin(
            request,
            credentials,
            default_engine,
            default_model,
            code_skills,
            model_levels=model_levels,
            folder_busy=folder_busy,
            routers=routers,
        )
        if isinstance(begun, CodingSession):
            intent = self._validated_command_intent(begun, request.prompt, request.attachments)
            self.remote.queue_turn(begun, request.prompt, request.attachments, intent)
            return self.get_session(begun.id)
        try:
            self._validated_command_intent(self.get_session(begun.session_id), request.prompt, request.attachments)
            require_attachments_exist(request.attachments)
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
                    raise RuntimeError(busy)
                self._running[begun.session_id] = RunningTurn(engine=None, turn_id="", thread=thread, preparing=True)
            thread.start()
        except Exception:
            with self._lock:
                self._running.pop(begun.session_id, None)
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
            logger.warning("Coding task %s could not prepare its workspace", session_id, exc_info=True)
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
        with self._lock:
            preparing = self._running.pop(session_id, None)
            if preparing is not None and deleted():
                try:
                    self.session_factory.release(prepared, request)
                finally:
                    self._discard_deleted_recovery(session_id)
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
            try:
                self._submit_turn(session_id, request.prompt, credentials, request.attachments, announced=True)
            except Exception as exc:
                logger.warning("Coding task %s could not start its first turn", session_id, exc_info=True)
                message = str(exc)
                self._emit(
                    session_id,
                    CodingEvent(type=EventType.error, title="Task did not start", text=message, phase="failed"),
                    lambda current: fail_turn(current, False, message),
                )
                return
            started = self._running.get(session_id)
            if started is not None:
                # Instructions sent while the workspace was preparing reach the
                # first turn as soon as it is ready for steering.
                started.pending_steers.extend(preparing.pending_steers)
                return
            # A first prompt such as /status runs at once and starts no turn,
            # so work sent while the task prepared would wait for one forever.
            try:
                self._start_waiting_work(session_id, credentials, preparing.pending_steers)
            except Exception as exc:
                logger.warning("Coding task %s could not start its waiting work", session_id, exc_info=True)
                self._emit(
                    session_id,
                    CodingEvent(type=EventType.error, title="Follow-up did not start", text=str(exc), phase="failed"),
                )

    def _start_waiting_work(
        self,
        session_id: str,
        credentials: EngineCredentials,
        steers: list[tuple[str, tuple[EngineInputReference, ...]]],
    ) -> None:
        if not steers:
            if self.get_session(session_id).queued_instructions:
                self.run_next_queued(session_id, credentials)
            return
        # The first follow-up becomes the turn, and the rest steer it. Each is
        # already in the timeline as a follow-up.
        (prompt, attachments), *rest = steers
        self._submit_turn(
            session_id,
            prompt,
            credentials,
            [InputReference(**dataclasses.asdict(item)) for item in attachments],
            announced=True,
        )
        started = self._running.get(session_id)
        if started is not None:
            started.pending_steers.extend(rest)

    def submit_turn(
        self,
        session_id: str,
        prompt: str,
        credentials: EngineCredentials,
        attachments: list[InputReference] | tuple[InputReference, ...] = (),
    ) -> CodingSession:
        session = self.get_session(session_id)
        if self._is_remote(session):
            intent = self._validated_command_intent(session, prompt, attachments)
            if not intent.runs_immediately:
                session = self._continue_completed_task(session)
            return self.remote.queue_turn(session, prompt, attachments, intent)
        return self._submit_turn(session_id, prompt, credentials, attachments, continue_completed=True)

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
        project = self.projects.get(session.project_id) if session.project_id else None
        resource_ids = None if session.scope_all_project_resources else session.resource_ids
        return {root.resolve() for root in self.session_factory.in_place_roots(project, resource_ids, session.source_path)}

    def _is_remote(self, session: CodingSession) -> bool:
        return self.remote.is_remote(session)

    def runtime_connector_capabilities(self, session: CodingSession) -> list[ConnectorCapability]:
        return self.remote.connector_capabilities(session)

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
    ) -> CodingSession:
        """Validate and launch one turn, optionally inside a service reservation.

        ``announced`` means the prompt is already in the timeline, as it is for
        a new task's first turn.
        """
        intent = self._validated_command_intent(self.get_session(session_id), prompt, attachments)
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
        with self._lock:
            session = self.get_session(session_id)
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
            restart_runtime = session.next_permission_mode is not None
            if restart_runtime and self.runtimes.terminal_is_running(session_id):
                raise RuntimeError("Stop the task terminal to use the new permissions")
            engine_attachments = validate_references(session, attachments)
            # Mode changes must finish preflight before allocating a new run.
            if continue_completed:
                self._continue_completed_task(session)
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
                kwargs={"restart_runtime": restart_runtime},
                name=f"coding-turn-{session_id[:8]}",
                daemon=True,
            )
            self._running[session_id] = RunningTurn(engine=None, turn_id="", thread=thread)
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

    def steer(
        self,
        session_id: str,
        prompt: str,
        attachments: list[InputReference] | tuple[InputReference, ...] = (),
    ) -> CodingSession:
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
            engine, turn_id = running.route_steer(
                prompt,
                engine_attachments,
                require_ready=intent.runs_immediately,
            )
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
        outcome = engine.steer(turn_id, prompt, engine_attachments) if engine is not None else None
        if outcome is None:
            self._emit(
                session.id,
                CodingEvent(
                    type=EventType.user_message,
                    title="Follow-up",
                    text=prompt,
                    phase="completed",
                    data=message_attachments(attachments),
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
        outcome.on_settled(lambda ok, detail: self._record_late_steer(session_id, prompt, ok, detail))
        return self.get_session(session_id)

    def _record_late_steer(self, session_id: str, prompt: str, ok: bool, detail: str) -> None:
        if ok:
            event = CodingEvent(
                type=EventType.command_result,
                title="Follow-up delivered",
                text="Codex accepted the instruction after the deadline; it is now guiding the turn.",
                phase="completed",
                data={"delivery": "confirmed", "prompt": prompt[:200]},
            )
        else:
            event = CodingEvent(
                type=EventType.error,
                title="Follow-up not delivered",
                text=f"Codex did not accept the instruction ({detail or 'no reason given'}). Send it again.",
                phase="failed",
                data={"delivery": "failed", "prompt": prompt[:200]},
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
    ) -> CodingSession:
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
                id=str(uuid.uuid4()),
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
                    raise RuntimeError("There is no active turn. Send this as a new turn instead")
            elif session_id not in self._running:
                raise RuntimeError("There is no active turn. Send this as a new turn instead")
            if len(session.queued_instructions) >= 20:
                raise RuntimeError("This coding task already has 20 queued instructions")
            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.user_message,
                    title="Queued next",
                    text=prompt,
                    phase="pending",
                    data={"queueId": instruction.id, **message_attachments(attachments)},
                ),
                lambda current: current.queued_instructions.append(instruction),
            )
        return self.get_session(session_id)

    def remove_queued_turn(self, session_id: str, instruction_id: str) -> CodingSession:
        with self._lock:
            session = self.get_session(session_id)
            if not any(item.id == instruction_id for item in session.queued_instructions):
                raise KeyError("queued instruction not found")
            self._emit(
                session_id,
                CodingEvent(
                    type=EventType.session,
                    title="Queued instruction removed",
                    text="The instruction will not run after the active turn.",
                    phase="completed",
                    data={"queueId": instruction_id},
                ),
                lambda current: self._remove_queued_instruction(current, instruction_id),
            )
        return self.get_session(session_id)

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
            remote = self._is_remote(session)
            if not remote and session_id not in self._running:
                raise RuntimeError("There is no active turn to steer")
            self.store.update_session(
                session_id,
                lambda current: self._remove_queued_instruction(current, instruction_id),
            )
        try:
            return self.steer(session_id, instruction.prompt, instruction.attachments)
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
                self.store.update_session(
                    session_id,
                    lambda current, target_id=target_id: self._remove_queued_instruction(current, target_id),
                )
                try:
                    result = self._submit_turn(
                        session_id,
                        instruction.prompt,
                        credentials,
                        instruction.attachments,
                        maintenance_reserved=True,
                        continue_completed=True,
                    )
                except Exception:
                    queued_instruction = instruction
                    self.store.update_session(
                        session_id,
                        lambda current, queued=queued_instruction: current.queued_instructions.insert(0, queued),
                    )
                    raise
                if result.status in {
                    SessionStatus.running, SessionStatus.awaiting_approval, SessionStatus.cancelled, SessionStatus.failed,
                }:
                    return result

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

    def cancel(self, session_id: str) -> CodingSession:
        session = self.get_session(session_id)
        if self._is_remote(session):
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
            return session
        engine: EngineSession | None = None
        turn_id = ""
        with self._lock:
            running = self._running.get(session_id)
            if running is None:
                raise RuntimeError("There is no active turn to stop")
            running.cancel_requested = True
            if running.turn_id and running.engine is not None:
                engine = running.engine
                turn_id = running.turn_id
            preparing = running.preparing
        self._emit(
            session_id,
            CodingEvent(
                type=EventType.session,
                title="Stopping task",
                text=(
                    "Cancellation requested. The task stops once its current preparation step ends."
                    if preparing
                    else "Cancellation requested. The agent is cleaning up the active turn."
                ),
                phase="pending",
            ),
        )
        try:
            try:
                self.questions.cancel_session(session_id)
            finally:
                self.approvals.cancel_session(session_id)
        finally:
            if engine is not None:
                engine.cancel(turn_id)
        return self.get_session(session_id)
