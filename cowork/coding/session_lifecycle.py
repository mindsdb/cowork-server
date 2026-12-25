from __future__ import annotations

import threading
import uuid
from contextlib import ExitStack
from pathlib import Path

from cowork.coding.contracts import (
    CodingEvent,
    CodingSession,
    EventType,
    SessionStatus,
    TaskWorkspace,
    WorkspaceKind,
    WorkspaceMode,
    utc_now,
)
from cowork.coding.control_errors import StateConflict
from cowork.coding.session_factory import IN_PLACE_PROJECT_INSTRUCTION, ISOLATED_PROJECT_INSTRUCTION
from cowork.coding.engines.base import EngineCredentials
from cowork.coding.control_models import RunStatus
from cowork.coding.control_service import ControlPlaneService
from cowork.coding.operation_types import EventEmitter, GetExecutionProject, MaintenanceSession
from cowork.coding.project_workspaces import ProjectWorkspaceManager
from cowork.coding.runtime import RuntimeManager
from cowork.coding.skill_runtime import SkillRuntimeResolver
from cowork.coding.store import CodingStore
from cowork.coding.turns import RunningTurn
from cowork.coding.workspace import WorkspaceManager


class SessionLifecycleOperations:
    """Exclusive lifecycle changes for persisted coding sessions."""

    def __init__(
        self,
        *,
        maintenance_session: MaintenanceSession,
        emit: EventEmitter,
        store: CodingStore,
        workspaces: WorkspaceManager,
        project_workspaces: ProjectWorkspaceManager,
        execution_project: GetExecutionProject,
        control: ControlPlaneService,
        skill_runtime: SkillRuntimeResolver,
        runtimes: RuntimeManager,
        running: dict[str, RunningTurn],
        lock: threading.RLock,
    ) -> None:
        self.maintenance_session = maintenance_session
        self.emit = emit
        self.store = store
        self.workspaces = workspaces
        self.project_workspaces = project_workspaces
        self.execution_project = execution_project
        self.control = control
        self.skill_runtime = skill_runtime
        self.runtimes = runtimes
        self.running = running
        self.lock = lock

    def delete_session(self, session_id: str) -> None:
        runtime_lock = self.runtimes.session_lock(session_id)
        with runtime_lock, self.maintenance_session(
            session_id,
            "Stop the active turn before deleting this coding task",
            # Deleting leaves a Factory direct folder in place, so it needs no branch.
            writes_workspace=False,
        ) as session:
            self.runtimes.close_locked(session_id)
            if session.workspaces:
                self.project_workspaces.cleanup(session.id, session.workspaces, keep_recovery=False)
            else:
                self.workspaces.cleanup(
                    session.id,
                    session.source_path,
                    session.workspace_path,
                    session.workspace_kind,
                    session.base_revision,
                    keep_recovery=False,
                )
            self.store.delete_session(session.id)
            self.skill_runtime.cleanup(session.id)

    def rename_session(self, session_id: str, title: str) -> CodingSession:
        normalized = " ".join(title.split())
        if not normalized:
            raise ValueError("Task name cannot be empty")
        return self.store.update_session(
            session_id,
            lambda current: setattr(current, "title", normalized[:200]),
        )

    def set_archived(self, session_id: str, archived: bool) -> CodingSession:
        with self.lock:
            if session_id in self.running:
                raise RuntimeError("Stop the active turn before archiving this coding task")
            return self.store.update_session(
                session_id,
                lambda current: setattr(current, "archived", archived),
            )

    def set_pinned(self, session_id: str, pinned: bool) -> CodingSession:
        """Persist navigation metadata without making the task look newly active."""
        return self.store.update_session(
            session_id,
            lambda current: setattr(current, "pinned", pinned),
            touch_updated_at=False,
        )

    def fork_session(self, session_id: str, credentials: EngineCredentials) -> CodingSession:
        parent_lock = self.runtimes.session_lock(session_id)
        with parent_lock:  # noqa: SIM117 - the maintenance reservation must be acquired second.
            with self.maintenance_session(
                session_id,
                "Wait for the active turn to finish before forking this coding task",
                fork_while_awaiting_approval=True,
            ) as parent:
                if self.runtimes.terminal_is_running(parent.id):
                    raise StateConflict("Stop running terminals before forking this coding task")
                if parent.pending_approval and any(
                    item.workspace_kind == WorkspaceKind.direct_folder and not item.base_revision
                    for item in parent.workspaces or [parent]
                ):
                    raise StateConflict(
                        "Finish the active turn before forking a folder with no starting commit. "
                        "Its fork shares the original folder."
                    )
                with ExitStack() as rollback:
                    child = self._fork_reserved(parent, credentials, rollback)
                    rollback.pop_all()
                    return child

    def _fork_reserved(
        self, parent: CodingSession, credentials: EngineCredentials, rollback: ExitStack,
    ) -> CodingSession:
        # Standalone folder copies predate worktree-only isolation. A fork would
        # duplicate the whole folder and its baseline, including ignored files.
        if parent.workspace_kind == WorkspaceKind.local_copy and not parent.project_id:
            raise StateConflict(
                "Fork isn't available for a legacy folder copy. "
                "Apply your changes and start a new task in the original folder."
            )
        new_id = str(uuid.uuid4())
        project = self.execution_project(parent)
        parent_task = self.control.store.get_task(parent.task_id) if parent.task_id else None
        control_snapshot = self.control.create_task_run(
            task_id=new_id,
            title=f"{parent.title} (fork)"[:200],
            prompt=parent_task.prompt if parent_task else "",
            project=project,
            owner_project_id=parent.project_id,
            execution_project_saved_at=(
                parent_task.execution_project_saved_at or parent_task.created_at if parent_task else None
            ),
            requested_resource_ids=None,
            computer_id=parent.computer_id,
            engine_id=parent.engine_id,
            standalone_computer_id=self.control.local_computer.id if project is None else None,
        )
        rollback.callback(self.control.delete_task, control_snapshot.run.id)
        rollback.callback(self.workspaces.discard_recovery, new_id)
        rollback.callback(self.store.delete_session, new_id, missing_ok=True)
        self.control.set_run_status(control_snapshot.run.id, RunStatus.preparing)
        if project and parent.workspaces:
            prepared_project = self.project_workspaces.fork(
                new_id, project.name, parent.workspaces, list(parent.allocated_ports), rollback=rollback,
            )
            prepared = prepared_project.primary
            child_workspaces = list(prepared_project.workspaces)
            rollback.callback(self.project_workspaces.cleanup, new_id, child_workspaces, keep_recovery=False)
            child_ports = prepared_project.ports
            inherited_environment = {
                name: value
                for name, value in parent.environment.items()
                if name not in parent.allocated_ports
            }
            child_environment = {
                **inherited_environment,
                **{name: str(port) for name, port in child_ports.items()},
            }
            instructions = self._forked_instructions(parent, child_workspaces)
        else:
            prepared = self.workspaces.fork(
                new_id, parent.source_path, parent.workspace_path, parent.workspace_kind, parent.base_revision,
            )
            rollback.callback(
                self.workspaces.cleanup, new_id, str(prepared.source_path), str(prepared.workspace_path),
                prepared.kind, prepared.base_revision, keep_recovery=False,
            )
            child_workspaces = []
            child_ports = {}
            child_environment = parent.environment
            instructions = parent.developer_instructions
        if project and parent.factory_owned and not parent.skill_instructions:
            # A Factory agent reads the team's instruction files at each open and saves none, and its fork is a Code
            # task, which reads only its own saved instructions. An older agent's task still saves them.
            from cowork.factory.standards import with_team_instructions
            from cowork.factory.team_guidance import read_team_guidance

            instructions = with_team_instructions(
                instructions=instructions, team=read_team_guidance(bindings=project.skill_sources),
            )

        prepared_kind = prepared.workspace_kind if isinstance(prepared, TaskWorkspace) else prepared.kind
        prepared_warning = None if isinstance(prepared, TaskWorkspace) else prepared.warning
        control_workspaces = child_workspaces or [
            TaskWorkspace(
                folder_id=parent.resource_ids[0] if parent.resource_ids else "folder",
                folder_name=Path(parent.source_path).name or "Folder",
                source_path=str(prepared.source_path),
                workspace_path=str(prepared.workspace_path),
                workspace_kind=prepared_kind,
                repository_root=str(prepared.repository_root) if prepared.repository_root else None,
                base_revision=prepared.base_revision,
                source_dirty=prepared.source_dirty,
            )
        ]
        rollback.callback(self.skill_runtime.cleanup, new_id)
        child_skill_roots = self.skill_runtime.clone(parent.id, new_id)
        child = self.store.load_session(parent.id).model_copy(
            update={
                "id": new_id,
                "factory_owned": False,
                "project_id": parent.project_id,
                "title": f"{parent.title} (fork)"[:200],
                "task_id": control_snapshot.task.id,
                "run_id": control_snapshot.run.id,
                "computer_id": control_snapshot.computer.id,
                "runtime_epoch": control_snapshot.run.epoch,
                "resource_ids": (
                    [item.id for item in project.resources]
                    if project
                    else [control_workspaces[0].folder_id]
                ),
                "scope_all_project_resources": True,
                "workspace_path": str(prepared.workspace_path),
                "workspace_kind": prepared_kind,
                # An in-place task forks into a worktree of its changes.
                "workspace_mode": (
                    WorkspaceMode.worktree
                    if parent.workspace_mode == WorkspaceMode.in_place
                    and prepared_kind != WorkspaceKind.direct_folder
                    else parent.workspace_mode
                ),
                "repository_root": str(prepared.repository_root) if prepared.repository_root else None,
                "base_revision": prepared.base_revision,
                "source_dirty": prepared.source_dirty,
                "workspace_warning": prepared_warning,
                "workspaces": child_workspaces,
                "additional_dirs": self._forked_directories(parent, child_workspaces),
                "allocated_ports": child_ports,
                "environment": child_environment,
                "developer_instructions": instructions,
                "skill_roots": child_skill_roots,
                "engine_session_id": None,
                "active_turn_id": None,
                "pending_approval": None,
                "pending_question": None,
                "command_approval_grants": [],
                "queued_instructions": [],
                "terminal_tabs": [],
                "pinned": False,
                "archived": False,
                "status": SessionStatus.completed,
                "last_error": None,
                "created_at": utc_now(),
                "updated_at": utc_now(),
            }
        )
        with self.runtimes.fork_thread(parent=parent, child=child, credentials=credentials) as thread_id:
            child.engine_session_id = thread_id
            # If the parent progressed during workspace preparation or thread/fork,
            # its latest timeline no longer describes the state the child copied.
            self.store.copy_event_history(parent.id, child, waiting_parent=parent if parent.pending_approval else None)
            self.control.attach_prepared_workspaces(control_snapshot.run.id, control_workspaces)
            self.control.set_run_status(control_snapshot.run.id, RunStatus.ready)
            self.control.set_run_status(control_snapshot.run.id, RunStatus.completed)
            self.emit(
                child.id,
                CodingEvent(
                    type=EventType.session,
                    title="Task forked",
                    text=f"Forked from {parent.title} with its conversation and working changes.",
                    phase="completed",
                    data={"parentSessionId": parent.id},
                ),
            )
            return self.store.load_session(child.id)

    @staticmethod
    def _forked_directories(parent: CodingSession, children: list[TaskWorkspace]) -> list[str]:
        """The child already has each copied workspace and all its subdirectories."""
        parent_roots = [Path(item.workspace_path).resolve() for item in parent.workspaces or [parent]]
        copied_roots = parent_roots if children else [Path(parent.workspace_path).resolve()]
        child_dirs = [item.workspace_path for item in children[1:]]
        for directory in parent.additional_dirs:
            path = Path(directory).resolve()
            if any(path.is_relative_to(root) for root in copied_roots):
                continue
            if parent.pending_approval and any(
                root.is_relative_to(path) or path.is_relative_to(root) for root in parent_roots
            ):
                raise StateConflict(
                    "Finish the active turn before forking with an additional directory that overlaps its workspace."
                )
            child_dirs.append(str(path))
        return list(dict.fromkeys(child_dirs))

    @staticmethod
    def _forked_instructions(
        parent: CodingSession,
        child_workspaces: list[TaskWorkspace],
    ) -> str:
        """Retarget the parent's frozen instructions without rereading live project state."""

        instructions = parent.developer_instructions
        # A fork of an in-place task is isolated, whatever its parent was told.
        if all(workspace.workspace_kind != WorkspaceKind.direct_folder for workspace in child_workspaces):
            instructions = instructions.replace(IN_PLACE_PROJECT_INSTRUCTION, ISOLATED_PROJECT_INSTRUCTION)
        child_by_id = {workspace.folder_id: workspace for workspace in child_workspaces}
        for workspace in parent.workspaces:
            child = child_by_id.get(workspace.folder_id)
            if child is not None:
                instructions = instructions.replace(workspace.workspace_path, child.workspace_path)
        return instructions
