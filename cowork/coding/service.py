from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from cowork.coding import windows_setup
from cowork.coding.approvals import ApprovalBroker, ApprovalOutcome, read_only_refusal
from cowork.coding.questions import QuestionBroker
from cowork.coding.service_questions import CodingQuestionOperations
from cowork.coding.service_planning import CodingPlanningOperations
from cowork.coding.commands import CodingCommandHandler
from cowork.coding.context import (
    validate_directories,
)
from cowork.coding.contracts import (
    APPROVAL_RESOLVED,
    ApprovalDecision,
    ApprovalRecordData,
    CodingEvent,
    CodingSession,
    EngineCapabilities,
    EventPage,
    EventType,
    PendingApproval,
    QueuedInstruction,
    PermissionMode,
    QueuedInstruction,
    RuntimePlatformStatus,
    SessionPage,
    SessionStatus,
    SessionUpdateRequest,
    TaskCapabilities,
    TaskCapability,
    WorkspaceInspection,
    WorkspaceMode,
    WorkspaceReasonCode,
    WorkspaceModeOptions,
    WorkspaceUsagePage,
)
from cowork.coding.control_errors import CardNoLongerPending, StateConflict
from cowork.db.scoped import ScopedSession
from cowork.coding.control_models import TERMINAL_RUN_STATUSES, CodeTask, RunStatus, TaskRun
from cowork.coding.control_service import ControlPlaneService
from cowork.coding.control_store import ControlPlaneStore
from cowork.coding.delivery import ProjectDeliveryService
from cowork.coding.integrations import local_repository_credentials
from cowork.coding.engines.base import EngineCredentials
from cowork.coding.engines.codex_config import persistent_home
from cowork.coding.engines.registry import CodingEngineRegistry, engine_registry
from cowork.coding.playbooks import PlaybookService
from cowork.coding.project_service import CodeProjectService
from cowork.coding.project_actions import ProjectActionService
from cowork.coding.project_models import (
    CodeProject,
    ProjectActionPage,
    ProjectActionRunRequest,
    ProjectActionRunResponse,
    ProjectCommandRefresh,
)
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.project_tasks import ProjectTaskOperations
from cowork.coding.project_workspaces import ProjectWorkspaceManager
from cowork.coding.remote_execution import RemoteExecutionCoordinator
from cowork.coding.run_state import InvalidRunTransition, close_abandoned_local_run
from cowork.coding.runtime import RuntimeManager
from cowork.coding.service_delivery import CodingDeliveryOperations
from cowork.coding.service_terminals import CodingTerminalOperations
from cowork.coding.service_turns import CodingTurnOperations
from cowork.coding.service_workspace_files import CodingWorkspaceFilesOperations
from cowork.coding.project_activity import project_activity
from cowork.coding.session_factory import CodingSessionFactory
from cowork.coding.session_lifecycle import SessionLifecycleOperations
from cowork.coding.shells import shell_inventory
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_runtime import SkillRuntimeResolver
from cowork.coding.store import CodingStore
from cowork.coding.task_delivery import TaskDeliveryService
from cowork.coding.terminal_service import TaskTerminalService
from cowork.coding.turns import RunningTurn, TurnExecutor, finish_turn, interrupt_turn
from cowork.coding.windows_local import local_home
from cowork.coding.workspace import GitUnavailableError, WorkspaceError, WorkspaceManager, _org_mode
from cowork.coding.workspace_mode import without_in_place, without_worktree, workspace_mode_options
from cowork.coding.workspace_retention import RetentionPolicy, WorkspaceRetention
from cowork.coding.workspace_usage import WorkspaceUsage
from cowork.common.paths import desktop_coding_root
from cowork.common.settings.app_settings import get_app_settings
from cowork.services.skills import CodeSkillService

logger = logging.getLogger(__name__)


class CodingService(
    CodingPlanningOperations,
    CodingQuestionOperations,
    CodingWorkspaceFilesOperations,
    CodingDeliveryOperations,
    CodingTerminalOperations,
    CodingTurnOperations,
):
    EXPIRY_INTERVAL_SECONDS = 5.0
    RETENTION_INTERVAL_SECONDS = 3600.0

    def __init__(
        self,
        root: Path,
        registry: CodingEngineRegistry | None = None,
        store: CodingStore | None = None,
        workspaces: WorkspaceManager | None = None,
        control_store: ControlPlaneStore | None = None,
        expiry_interval_seconds: float = EXPIRY_INTERVAL_SECONDS,
        factory_db_uri: str | None = None,
    ) -> None:
        self.root = root
        if os.name == "nt" and not _org_mode():
            from cowork.coding.windows_ancestors import recover
            recover()
        self.root.mkdir(parents=True, exist_ok=True)
        #: The desktop's factory store, resolved once at start; None elsewhere.
        self.factory_db_uri = factory_db_uri
        self.registry = registry or engine_registry
        self.store = store or CodingStore(root)
        self.workspaces = workspaces or WorkspaceManager(root)
        self.workspace_usage = WorkspaceUsage(
            self.workspaces.usage_roots,
            lambda: [session.id for session in self.store.list_sessions()],
        )
        # Folders waiting for removal count as removed-task storage until they are gone.
        self.workspaces.pending_removals.on_drained = self.workspace_usage.invalidate
        shell_options = [item.id.value for item in shell_inventory().items]
        available_engines = [item.id for item in self.registry.capabilities() if item.available]
        self.control = ControlPlaneService(
            root,
            ControlPlaneService.default_capabilities(available_engines, shell_options),
            control_store,
        )
        self.project_store = CodeProjectStore(root, self.control.local_computer.id)
        self._rebind_retired_local_projects()
        self.skill_library = SkillLibraryService(root, self.project_store, self.workspaces.git)
        self.projects = CodeProjectService(
            root,
            self.project_store,
            self.workspaces,
            self.skill_library.validate_project,
            self.control.local_computer.id,
        )
        self.playbooks = PlaybookService(root, self.project_store, self.workspaces.git)
        self.skill_runtime = SkillRuntimeResolver(self.skill_library)
        from cowork.factory.engine_branch_use import register_engine_service
        from cowork.factory.worktree_ports import code_port_allocator

        self.project_workspaces = ProjectWorkspaceManager(
            self.workspaces, repository_credentials=local_repository_credentials, computer_id=self.control.local_computer.id,
            ports=code_port_allocator(db_uri=factory_db_uri),
        )
        self.delivery = ProjectDeliveryService(self.workspaces.git)
        self._lock = threading.RLock()
        self._running: dict[str, RunningTurn] = {}
        self._maintenance: set[str] = set()
        # Folders outside a task's own workspace that a maintenance operation
        # is changing, so no other task's turn or operation changes them too.
        self._maintenance_roots: dict[str, frozenset[Path]] = {}
        self.approvals = ApprovalBroker(
            self._approval_opened, self._approval_closed,
            self._active_command_grants,
            is_read_only=lambda session_id: (
                self.store.load_session(session_id).permission_mode == PermissionMode.read_only
            ),
            on_refuse=lambda session_id, pending: self._emit(session_id, read_only_refusal(
                pending, factory_reads_only=self.store.load_session(session_id).factory_reads_only,
            )),
            # Read without the service lock: the broker calls this under its
            # own lock, and Stop takes the two in the other order.
            is_stopping=self._stop_requested,
        )
        self.questions = QuestionBroker(self._question_opened, self._question_closed)
        self.runtimes = RuntimeManager(root, self.registry, self._requests_for_session, factory_db_uri=factory_db_uri)
        register_engine_service(self)
        self.retention = WorkspaceRetention(
            store=self.store,
            workspaces=self.workspaces,
            runtimes=self.runtimes,
            lock=self._lock,
            running=self._running,
            maintenance=self._maintenance,
            is_remote=self._is_remote,
            control_view=self._control_view,
            on_disk_change=self.workspace_usage.invalidate,
        )
        self.lifecycle = SessionLifecycleOperations(
            maintenance_session=self._maintenance_session,
            emit=self._emit,
            store=self.store,
            workspaces=self.workspaces,
            project_workspaces=self.project_workspaces,
            execution_project=self._execution_project,
            control=self.control,
            skill_runtime=self.skill_runtime,
            runtimes=self.runtimes,
            running=self._running,
            lock=self._lock,
        )
        self.project_tasks = ProjectTaskOperations(
            get_session=self._prepared_session,
            maintenance_session=self._maintenance_session,
            emit=self._emit,
            store=self.store,
            workspaces=self.workspaces,
            project_workspaces=self.project_workspaces,
            execution_project=self._execution_project,
            delivery=self.delivery,
        )
        self.session_factory = CodingSessionFactory(
            self.registry,
            self.store,
            self.workspaces,
            self.projects,
            self.playbooks,
            self.skill_runtime,
            self.project_workspaces,
            self._emit,
            self.control,
            on_workspace_ready=self.workspace_usage.invalidate,
        )
        self.commands = CodingCommandHandler(
            self.registry,
            self.runtimes,
            self.get_session,
            self._emit,
            self._lock,
        )
        self.remote = RemoteExecutionCoordinator(
            self.control,
            self.store,
            self.projects,
            self.get_session,
            self.session_factory,
        )
        self.task_delivery = TaskDeliveryService(
            self.store,
            self.control,
            self._execution_project,
            self.project_tasks,
            self.remote,
            self.get_session,
        )
        self.task_terminals = TaskTerminalService(
            self.store,
            self.runtimes,
            self.remote,
            self._prepared_session,
        )
        self.project_actions = ProjectActionService(
            get_session=self._prepared_session,
            projects=self.projects,
            terminals=self.task_terminals,
            get_computer=self.control.store.get_computer,
            local_computer_id=self.control.local_computer.id,
            execution_project=self._execution_project,
        )
        self.turns = TurnExecutor(
            self.runtimes,
            self.store,
            self._running,
            self._lock,
            self.get_session,
            self._emit,
            self.run_next_queued,
            self._deliver_pending_steer,
            factory_db_uri=factory_db_uri,
            hold_factory_plan=self._hold_factory_plan,
            send_factory_build=self._send_factory_build,
            withdraw_wrap_up=self.withdraw_wrap_up,
            close_approvals=self.approvals.end_turn,
        )
        sessions_by_run: dict[str, CodingSession] = {}
        for session in self.store.list_sessions():
            if session.computer_id in self.control.retired_local_computer_ids:
                session.computer_id = self.control.local_computer.id
                self.store.save_session(session, touch_updated_at=False)
            snapshot = self.control.migrate_session(session, self.project_store)
            if not session.task_id or not session.run_id or not session.computer_id:
                session.task_id = snapshot.task.id
                session.run_id = snapshot.run.id
                session.computer_id = snapshot.computer.id
                session.runtime_epoch = snapshot.run.epoch
                if not session.resource_ids:
                    session.resource_ids = [item.resource_id for item in snapshot.workspaces]
                self.store.save_session(session, touch_updated_at=False)
            sessions_by_run[snapshot.run.id] = session
            self.project_workspaces.restore_ports(session.id, session.allocated_ports)
        self._reconcile_local_runs(sessions_by_run)
        self._expiry_stop = threading.Event()
        # The first retention pass waits one expiry interval so startup is not delayed.
        self._next_retention_at = time.monotonic()
        self._expiry_thread = threading.Thread(
            target=self._expire_periodically,
            args=(expiry_interval_seconds,),
            name="coding-expiry",
            daemon=True,
        )
        self._expiry_thread.start()
        from cowork.factory.engine_asks import EngineAsks
        from cowork.factory.engine_events import EngineEventAdapter

        self.engine_events = EngineEventAdapter(
            db_uri=factory_db_uri, store=self.store,
            observe_ask=EngineAsks(approvals=self.approvals, questions=self.questions).observe,
        ) if factory_db_uri else None
        if self.engine_events is not None:
            self.engine_events.start()

    def _rebind_retired_local_projects(self) -> None:
        """Point project folders recorded against a retired local computer at the live one."""
        retired = self.control.retired_local_computer_ids
        if not retired:
            return
        local_id = self.control.local_computer.id

        def rebind(project: CodeProject) -> None:
            for resource in project.resources:
                if resource.computer_id in retired:
                    resource.computer_id = local_id

        affected = {
            project.id: rebind
            for project in self.project_store.list()
            if any(resource.computer_id in retired for resource in project.resources)
        }
        if affected:
            self.project_store.update_many(affected)

    def expire_stale_state(self) -> None:
        """Mark silent computers offline and abandoned leases recovering."""
        self.control.expire_stale_computers()
        self.control.expire_leases()

    def _expire_periodically(self, interval_seconds: float) -> None:
        while not self._expiry_stop.wait(interval_seconds):
            try:
                self.expire_stale_state()
            except Exception:
                logger.exception("Could not expire stale coding control-plane state")
            if time.monotonic() >= self._next_retention_at:
                self._next_retention_at = time.monotonic() + self.RETENTION_INTERVAL_SECONDS
                try:
                    self.run_workspace_retention()
                except Exception:
                    logger.exception("Could not release idle coding task workspaces")

    def run_workspace_retention(self) -> list[str]:
        """Release workspaces of archived and long-idle tasks to reclaim disk."""
        if _org_mode():
            return []
        settings = get_app_settings().coding
        return self.retention.run_policy(RetentionPolicy(
            enabled=settings.workspace_retention_enabled,
            keep_count=settings.workspace_keep_count,
            min_idle=timedelta(hours=settings.workspace_min_idle_hours),
        ))

    def ensure_workspace(self, session_id: str, *, reserved: bool = False) -> None:
        """Rebuild a task's released workspace, with its changes, before use."""
        self.retention.ensure_restored(session_id, reserved=reserved)

    def workspace_usage_page(self, session_id: str | None = None) -> WorkspaceUsagePage:
        """Approximate storage Cowork manages for each task, measured in the background."""
        return self.workspace_usage.snapshot(session_id)

    def capabilities(self) -> list[EngineCapabilities]:
        return self.registry.capabilities()

    def workspace_mode_options(
        self, project_id: str | None, computer_id: str | None, path: str | None = None,
    ) -> WorkspaceModeOptions:
        """The workspace modes a new task on this project and computer could use.

        A task with no computer chosen is shown as running here, matching the
        composer's default target. For a project, or given the folder a
        folder task would use, the answer also reflects what those folders
        allow, checked the same way creating the task checks them: any
        existing folder can be worked in, and a worktree needs a Git
        repository with a commit.
        """
        project = self.projects.get(project_id) if project_id else None
        runs_locally = computer_id in {None, self.control.local_computer.id}
        setup = ready = False
        if sys.platform == "win32" and runs_locally and not _org_mode() and (project or path):
            try:
                folder = self.session_factory.windows_folder(project, path)
                ready = self.session_factory.windows_local.configured(folder)
                setup = not ready
            except (ValueError, WorkspaceError, OSError):
                pass
        options = workspace_mode_options(
            project.default_workspace_mode if project else None,
            runs_locally=runs_locally,
            org_mode=_org_mode(), windows_ready=ready,
        )
        options.windows_local_setup = setup
        options.windows_local_ready = ready
        if not runs_locally:
            return options
        if sys.platform == "win32" and not _org_mode():
            try:
                self.workspaces.git.run(self.root, "--version", timeout=10)
            except GitUnavailableError as exc:
                # Initialization cannot repair a missing executable. Keep this
                # separate from a folder that merely needs a repository.
                problem = WorkspaceError(str(exc), reason=WorkspaceReasonCode.git_unavailable)
                return without_worktree(options, problem)
            if windows_setup.required(self.workspaces.sandbox_home):
                # Reading a folder's Git status already needs the sandbox.
                return without_worktree(options, windows_setup.problem())
        if WorkspaceMode.in_place in options.supported and (project is not None or path):
            try:
                self.session_factory.in_place_roots(project, None, path)
            except (WorkspaceError, ValueError) as exc:
                options = without_in_place(options, exc)
        if project is not None:
            problem = self.project_workspaces.worktree_problem(project)
            if not problem:
                return options
            fixable = not _org_mode() and self.project_workspaces.folders_to_initialize(project) is not None
            return without_worktree(options, problem, can_initialize_git=fixable)
        if not path:
            return options
        try:
            self.workspaces.check_source(path)
        except WorkspaceError as exc:
            options = without_worktree(
                options, exc, can_initialize_git=not _org_mode() and self.workspaces.can_initialize_git(path),
            )
        return options

    def _run_windows_setup(self) -> None:
        windows_setup.run(self.workspaces.sandbox_home, persistent_home(local_home(self.root)))

    def setup_windows_worktrees(self, path: str | None, project_id: str | None) -> WorkspaceModeOptions:
        if sys.platform != "win32" or _org_mode():
            raise ValueError("Windows sandbox setup is only available on this Windows computer.")
        self._run_windows_setup()
        return self.workspace_mode_options(project_id, None, path)

    def setup_windows_local(self, path: str | None, project_id: str | None) -> WorkspaceModeOptions:
        if sys.platform != "win32" or _org_mode() or bool(path) == bool(project_id):
            raise ValueError("Choose one folder on this Windows computer.")
        project = self.projects.get(project_id) if project_id else None
        folder = self.session_factory.windows_folder(project, path)
        self.session_factory.windows_local.enable(folder)
        return self.workspace_mode_options(project_id, None, path)

    def initialize_git(self, path: str | None, project_id: str | None = None) -> WorkspaceModeOptions:
        """Make a folder, or a project's folders, ready for a worktree task, then say what they allow."""
        if project_id:
            self.project_workspaces.initialize_git(self.projects.get(project_id))
            return self.workspace_mode_options(project_id, None)
        if not path:
            raise ValueError("Choose a folder or a project")
        self.workspaces.initialize_git(path)
        return self.workspace_mode_options(None, None, path)

    def inspect_workspace(self, path: str) -> WorkspaceInspection:
        return self.workspaces.inspect(path)

    def list_sessions(self, include_archived: bool = False) -> SessionPage:
        sessions = self.store.list_sessions()
        visible = sessions if include_archived else [item for item in sessions if not item.archived]
        ids = self.project_store.saved_ids((item.project_id, item.created_at) for item in visible if item.project_id)
        return SessionPage(items=[
            self._control_view(item, project_id=ids.get((item.project_id, item.created_at))) for item in visible
        ])

    def get_session(self, session_id: str) -> CodingSession:
        try:
            return self._control_view(self.store.load_session(session_id))
        except (FileNotFoundError, ValueError) as exc:
            raise KeyError("coding session not found") from exc

    def _prepared_session(self, session_id: str) -> CodingSession:
        """Return a task whose workspace exists, refusing one still preparing."""
        self.ensure_workspace(session_id)
        session = self.get_session(session_id)
        if not session.workspace_path and not self._is_remote(session):
            raise RuntimeError("The task workspace is still being prepared")
        return session

    def _reconcile_local_runs(self, sessions_by_run: dict[str, CodingSession]) -> None:
        """A process can die between writing the run, session and event history."""
        local_id = self.control.local_computer.id
        for run in self.control.store.list_runs():
            if run.computer_id != local_id:
                continue
            session = sessions_by_run.get(run.id)
            # A Factory start claims the task ID before its approval is consumed.
            # Recovery runs before its adapter starts reading local events.
            legacy_placeholder = (
                session is not None and session.factory_owned and not session.workspace_path
                and session.status in (SessionStatus.running, SessionStatus.interrupted)
                and run.started_at is None and run.status not in TERMINAL_RUN_STATUSES
            )
            if (run.factory_start_pending or legacy_placeholder) and self._discard_unprepared_factory_start(run):
                continue
            if run.status not in TERMINAL_RUN_STATUSES:
                run = self.control.store.update_run(
                    run.id, lambda current: close_abandoned_local_run(current, local_id, session),
                )
            if session is None or run.computer_id != local_id:
                continue
            if run.status == RunStatus.interrupted:
                self._record_startup_interruption(session, run)
            elif run.status in TERMINAL_RUN_STATUSES and session.status.value != run.status.value:
                self.store.update_session(session.id, lambda current: finish_turn(current, SessionStatus(run.status.value)))

    def _discard_unprepared_factory_start(self, run: TaskRun) -> bool:
        from cowork.factory.engine_launch import recover_unprepared_engine_launch

        if not self.factory_db_uri or not recover_unprepared_engine_launch(
            db_uri=self.factory_db_uri, session_id=run.task_id, pending=run.factory_start_pending,
        ):
            return False
        if not run.factory_start_pending:
            self.control.store.update_run(run.id, lambda current: setattr(current, "factory_start_pending", True))
        self.store.delete_session(run.task_id, missing_ok=True)
        self.control.store.delete_task(run.task_id)
        return True

    def _record_startup_interruption(self, session: CodingSession, run: TaskRun) -> None:
        message = "The app stopped before the task workspace was ready. Start the task again."
        if session.status == SessionStatus.interrupted and (session.workspace_path or session.last_error == message):
            return

        def mark_interrupted(current: CodingSession) -> None:
            interrupt_turn(current)
            if not current.workspace_path:
                current.last_error = message

        self.store.append_event(
            session.id,
            CodingEvent(
                type=EventType.session if session.workspace_path else EventType.error,
                title="Task interrupted" if session.workspace_path else "Task did not start",
                text=(
                    "The app stopped while this task was running. Send a follow-up to resume the same coding session."
                    if session.workspace_path else message
                ),
                phase="failed",
                source_event_id=f"startup-interruption:{run.id}:{run.epoch}",
            ),
            mark_interrupted,
        )

    def _control_view(self, session: CodingSession, *, project_id: str | None = None) -> CodingSession:
        """Project canonical Task Run state onto the compatibility session."""
        session = self.skill_runtime.session_view(session)
        if session.project_id:
            project_id = project_id or self.project_store.resolve_saved_id(session.project_id, session.created_at)
            if project_id != session.project_id:
                session = session.model_copy(update={"project_id": project_id})

        if not session.run_id:
            return session
        try:
            run = self.control.store.get_run(session.run_id)
            computer = self.control.store.get_computer(run.computer_id)
        except KeyError:
            return session
        is_local = computer.id == self.control.local_computer.id
        available = set(computer.capabilities.task_capabilities)
        return session.model_copy(update={
            "computer_id": computer.id,
            "run_status": run.status.value,
            "computer_name": computer.name,
            "computer_status": computer.status.value,
            "computer_is_local": is_local,
            "task_capabilities": TaskCapabilities(**{
                capability.value: is_local or capability in available
                for capability in TaskCapability
            }),
            "runtime_epoch": run.epoch,
            "last_error": run.last_error or session.last_error,
        })

    def project_has_tasks(self, project_id: str, *, session: ScopedSession | None = None) -> bool:
        try:
            records = [*self.store.list_sessions(strict=True), *self.control.store.list_tasks(strict=True)]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            raise StateConflict("Could not verify this project's coding tasks. Try again before removing it.") from exc
        refs = ((item.project_id, item.created_at) for item in records if item.project_id)
        return project_id in self.project_store.saved_ids(refs, session=session).values()

    def delete_project(self, project_id: str) -> None:
        canonical_id = self.project_store.canonical_id(project_id)
        with project_activity(canonical_id, deleting=True):
            self.projects.delete(canonical_id, self.project_has_tasks(canonical_id))
            self.playbooks.cleanup(canonical_id)

    def delete_session(self, session_id: str) -> None:
        session = self.get_session(session_id)
        with self._lock:
            preparing = self._running.get(session_id)
            if preparing is not None and preparing.preparing:
                # Deleting stops preparation. The preparation thread releases
                # any workspace it has already made once its current step ends.
                preparing.cancel_requested = True
                preparing.delete_requested.set()
            else:
                preparing = None
        if preparing is not None:
            with suppress(FileNotFoundError):
                self.store.delete_session(session.id)
            self.skill_runtime.cleanup(session.id)
            if session.run_id:
                self.control.delete_task(session.run_id)
            return
        if self._is_remote(session):
            self.remote.require_idle(session, "deleting this coding task")
            self.remote.release_workspace(session)
            self.store.delete_session(session.id)
            self.skill_runtime.cleanup(session.id)
            if session.run_id:
                self.control.delete_task(session.run_id)
            return
        self.lifecycle.delete_session(session_id)
        self.retention.discard(session)
        self._discard_deleted_recovery(session.id)
        if session.run_id:
            self.control.delete_task(session.run_id)

    def _discard_deleted_recovery(self, session_id: str) -> None:
        try:
            self.workspaces.discard_recovery(session_id)
        except (OSError, WorkspaceError) as exc:
            # The task is already gone; leftover recovery files must not fail the delete.
            logger.warning("Could not remove recovery data for deleted coding task %s: %s", session_id, exc)
        finally:
            self.workspace_usage.invalidate()

    def rename_session(self, session_id: str, title: str) -> CodingSession:
        return self.lifecycle.rename_session(session_id, title)

    def set_archived(self, session_id: str, archived: bool) -> CodingSession:
        session = self.get_session(session_id)
        if archived and self._is_remote(session):
            self.remote.release_workspace(session)
        updated = self.lifecycle.set_archived(session_id, archived)
        if archived and not self._is_remote(session) and not _org_mode():
            # Archiving is an explicit "done for now", so its disk is reclaimed
            # straight away. The workspace comes back if the task is reopened.
            try:
                self.retention.release(session_id)
            except Exception:
                logger.exception("Could not release the workspace of archived coding task %s", session_id)
            # Released, or kept with the reason recorded.
            updated = self.get_session(session_id)
        return updated

    def set_pinned(self, session_id: str, pinned: bool) -> CodingSession:
        return self.lifecycle.set_pinned(session_id, pinned)

    def fork_session(self, session_id: str, credentials: EngineCredentials) -> CodingSession:
        session = self._prepared_session(session_id)
        self._require_task_capability(session, TaskCapability.fork)
        return self.get_session(self.lifecycle.fork_session(session_id, credentials).id)

    def events(self, session_id: str, after: int = 0) -> EventPage:
        self.get_session(session_id)
        items = self.store.events_after(session_id, max(0, after))
        return EventPage(items=items, next_seq=items[-1].seq if items else max(0, after))

    def watch_events(self, *, session_id: str, callback: Callable[[], None]) -> Callable[[], None]:
        """Call ``callback`` after each event appended to the task and when it is deleted.

        The callback runs on the writing thread and must return quickly.
        Returns a function that stops the calls.
        """
        return self.store.watch(session_id=session_id, callback=callback)

    def recovery_plan(self, session_id: str):
        return self.remote.recovery_plan(session_id)

    def recover(
        self,
        session_id: str,
        computer_id: str | None = None,
        *,
        allow_recreate: bool = False,
        code_skills: CodeSkillService | None = None,
    ) -> CodingSession:
        # Mode changes and recovery must agree on where this task may run.
        with self.runtimes.session_lock(session_id):
            return self.remote.recover(
                session_id, computer_id, allow_recreate=allow_recreate, code_skills=code_skills,
            )

    def resolve_approval(self, session_id: str, approval_id: str, decision: ApprovalDecision) -> CodingSession:
        session = self.get_session(session_id)
        if self._is_remote(session):
            if not session.run_id or not session.pending_approval or session.pending_approval.id != approval_id:
                raise KeyError("approval is no longer pending")
            self.control.queue_command(
                session.run_id,
                "approve",
                {"approvalId": approval_id, "decision": decision.value},
                f"approval-{approval_id}",
            )
            return session
        self.approvals.resolve(session_id, approval_id, decision)
        return self.get_session(session_id)

    def git_state(self, session_id: str):
        session = self.get_session(session_id)
        if self._is_remote(session):
            return self.remote.operation(session, "git_state")
        self.ensure_workspace(session_id)
        return self.project_tasks.git_state(session_id)

    def git_states(self, session_id: str):
        session = self.get_session(session_id)
        if self._is_remote(session):
            return list(self.remote.operation(session, "git_states").get("items") or [])
        self.ensure_workspace(session_id)
        return self.project_tasks.git_states(session_id)

    def diff(self, session_id: str):
        session = self.get_session(session_id)
        if self._is_remote(session):
            return list(self.remote.operation(session, "diff").get("files") or [])
        self.ensure_workspace(session_id)
        return self.project_tasks.diff(session_id)

    def review_file_action(
        self, session_id: str, folder_id: str | None, path: str, action: str, review_version: str | None = None,
    ):
        session = self.get_session(session_id)
        if self._is_remote(session):
            self.remote.require_idle(session, "changing review state")
            return list(self.remote.operation(session, "review_file", {
                "folder_id": folder_id,
                "path": path,
                "action": action,
                "review_version": review_version,
            }).get("files") or [])
        self.ensure_workspace(session_id)
        return self.project_tasks.review_file_action(session_id, folder_id, path, action, review_version)

    def create_branch(self, session_id: str, name: str):
        session = self.get_session(session_id)
        if self._is_remote(session):
            self.remote.require_idle(session, "changing task branches")
            return self.remote.operation(session, "branch", {"name": name})
        self.ensure_workspace(session_id)
        return self.project_tasks.create_branch(session_id, name)

    def commit(self, session_id: str, message: str):
        session = self.get_session(session_id)
        if self._is_remote(session):
            self.remote.require_idle(session, "committing task changes")
            return self.remote.operation(session, "commit", {"message": message})
        self.ensure_workspace(session_id)
        return self.project_tasks.commit(session_id, message)

    def apply_to_source(
        self, session_id: str, review_versions: dict[str, str] | None = None,
    ) -> dict[str, str | None]:
        session = self.get_session(session_id)
        if self._is_remote(session):
            raise RuntimeError("Publish remote task changes with a branch or pull request")
        self.ensure_workspace(session_id)
        return self.project_tasks.apply_to_source(session_id, review_versions)

    def validate_project(self, session_id: str) -> list[dict]:
        session = self.get_session(session_id)
        if self._is_remote(session):
            self.remote.require_idle(session, "running project validation")
            return list(self.remote.operation(session, "validate", timeout=610).get("items") or [])
        self.ensure_workspace(session_id)
        return self.project_tasks.validate_project(session_id)

    def discover_models(self, engine_id: str, credentials: EngineCredentials) -> list[str]:
        return self.registry.get(engine_id).discover_models(credentials)

    def extension_inventory(self, session_id: str, credentials: EngineCredentials):
        session = self._prepared_session(session_id)
        self._require_task_capability(session, TaskCapability.extensions)
        runtime = self.runtimes.open(session, credentials)
        return runtime.extension_inventory()

    def platform_status(self, session_id: str, credentials: EngineCredentials):
        session = self._prepared_session(session_id)
        self._require_task_capability(session, TaskCapability.platform_settings)
        if session.windows_local_identity:
            status = self.session_factory.windows_local.status()
            return RuntimePlatformStatus(platform=sys.platform, windows_sandbox=status)
        return self.runtimes.open(session, credentials).platform_status()

    def setup_windows_sandbox(self, session_id: str, credentials: EngineCredentials):
        session = self._prepared_session(session_id)
        self._require_task_capability(session, TaskCapability.platform_settings)
        if session.windows_local_identity:
            # A runtime that requires readiness cannot be the way to repair it.
            if _org_mode() or self._is_remote(session):
                raise ValueError("Windows Local requires the Windows desktop app.")
            self.session_factory.windows_local.enable(
                Path(session.workspace_path), expected_identity=session.windows_local_identity,
            )
            return RuntimePlatformStatus(platform=sys.platform, windows_sandbox="ready")
        if sys.platform == "win32" and not _org_mode() and not self._is_remote(session):
            self._run_windows_setup()
        return self.runtimes.open(session, credentials).setup_windows_sandbox()

    def update_session_config(self, session_id: str, updates: SessionUpdateRequest) -> CodingSession:
        current = self.get_session(session_id)
        self._require_task_capability(current, TaskCapability.task_controls)
        if current.windows_local_identity:
            from cowork.coding.windows_local import check_controls
            if updates.web_search:
                raise ValueError("Web search is unavailable for Windows Local tasks.")
            check_controls(updates.permission_mode or current.permission_mode,
                           updates.network_access or False, updates.additional_dirs or [])
        if current.factory_reads_only and updates.permission_mode not in {None, PermissionMode.read_only}:
            # Factory starts an agent that writes no code in Read only. In
            # build task mode, nothing else keeps it from writing in a
            # project folder it works in place.
            raise ValueError("A Factory agent that writes no code stays Read only")
        with self.runtimes.session_lock(session_id):
            if updates.model_fields_set == {"permission_mode"} and updates.permission_mode is not None:
                with self._lock:
                    if session_id in self._running:
                        return self._set_next_permission(session_id, updates.permission_mode)
            with self._maintenance_session(
                session_id,
                "Wait for the active turn to finish before changing task controls",
                writes_workspace=False,
            ) as session:
                if self.runtimes.terminal_is_running(session_id):
                    raise RuntimeError("Stop the task terminal before changing task controls")
                values = updates.model_dump(exclude_none=True)
                # None is a real effort (the model's own default), so an explicit null clears it.
                if "reasoning_effort" in updates.model_fields_set and updates.reasoning_effort is None:
                    values["reasoning_effort"] = None
                if "additional_dirs" in values:
                    values["additional_dirs"] = validate_directories(values["additional_dirs"])
                if updates.permission_mode is not None:
                    values["permission_picked"] = True
                if (updates.permission_mode or session.permission_mode) == PermissionMode.full_access:
                    values["network_access"] = True
                self.runtimes.close_locked(session_id)
                return self._save_config(session, values, lambda current: self._apply_config_update(current, values))

    def _save_config(
        self, session: CodingSession, values: dict, update: Callable[[CodingSession], None],
    ) -> CodingSession:
        """Save a settings change that sets ``values`` on ``session`` in one store update. A Factory agent's change
        of its model, effort or permission also adds the event its records follow (``settings_event``)."""
        changed = self._settings_event(session, values)
        if changed is not None:
            self.store.append_event(session.id, changed, update)
            return self.store.load_session(session.id)
        return self.store.update_session(session.id, update)

    def _settings_event(self, session: CodingSession, values: dict) -> CodingEvent | None:
        """The event a Factory agent's records follow when ``values`` change its model, effort or permission. None for
        any other task, and for a change of none of the three."""
        if self.engine_events is None or not self.engine_events.owns(session_id=session.id):
            return None
        from cowork.factory.engine_event_map import settings_event

        return settings_event(task=session, values=values)

    def _set_next_permission(self, session_id: str, permission_mode: PermissionMode) -> CodingSession:
        """Keep a mode chosen during a turn for the next one: Codex fixes a turn's permissions when it starts."""
        # Applying it restarts the runtime, which would end the terminal.
        if self.runtimes.terminal_is_running(session_id):
            raise RuntimeError("Stop the task terminal before changing task controls")

        def choose(current: CodingSession) -> None:
            current.next_permission_mode = None if permission_mode == current.permission_mode else permission_mode
            current.permission_picked = True

        return self.store.update_session(session_id, choose)

    def run_project_action(
        self,
        session_id: str,
        request: ProjectActionRunRequest,
        credentials: EngineCredentials,
    ) -> ProjectActionRunResponse:
        self.ensure_workspace(session_id)
        return self.project_actions.run(session_id, request, credentials)

    def project_action_page(self, session_id: str) -> ProjectActionPage:
        return self.project_actions.list(session_id)

    def refresh_project_commands(self, session_id: str) -> ProjectCommandRefresh:
        """Let an existing task adopt the commands now saved in Project settings.

        A task freezes its project at creation, so commands added later reach
        only new tasks. This is the explicit opt-in for an older task; it
        touches commands alone and leaves the task's resource scope frozen.
        """

        session = self.get_session(session_id)
        if not session.project_id or not session.task_id:
            raise WorkspaceError("This task is not linked to a Code Project")
        project = self.projects.get(session.project_id)
        task = self.control.refresh_task_commands(session.task_id, project, project_store=self.project_store)
        self._push_commands_to_active_lease(session, task)
        # The snapshot holds only the resources in the task's scope, so its
        # commands are exactly the ones this task can be offered.
        commands = [
            command
            for resource in (task.execution_project.resources if task.execution_project else [])
            for command in resource.commands
        ]
        summary = ProjectCommandRefresh(
            validate_count=sum(command.phase == "validate" for command in commands),
            run_count=sum(command.phase == "run" for command in commands),
        )
        self._emit(
            session.id,
            CodingEvent(
                type=EventType.session,
                title="Project commands updated",
                text=(
                    f"This task now uses the commands saved in Project settings: "
                    f"{summary.validate_count} validation, {summary.run_count} run."
                ),
                phase="completed",
            ),
        )
        return summary

    def _push_commands_to_active_lease(self, session: CodingSession, task: CodeTask) -> None:
        """A leased remote worker holds its own copy of the project, so hand it the new commands.

        A run that has not been leased yet reads the refreshed snapshot when
        it is, and a finished run cannot run checks at all, so only an active
        lease needs the push. If the worker does not take it, the saved
        commands stay saved and the caller hears that the computer lagged,
        rather than a success it would contradict on the next Run checks.
        """

        if not self._is_remote(session) or not session.run_id or task.execution_project is None:
            return
        run = self.control.store.get_run(session.run_id)
        if not run.lease_id or run.status in {RunStatus.completed, RunStatus.cancelled, RunStatus.failed}:
            return
        commands = {
            resource.id: [command.model_dump(mode="json") for command in resource.commands]
            for resource in task.execution_project.resources
        }
        try:
            self.remote.operation(session, "refresh_project", {"commands": commands})
        except RuntimeError as exc:
            raise WorkspaceError(
                "The commands were saved, but the selected computer has not picked them up yet "
                f"({exc}). Retry once it is online."
            ) from exc

    def _execution_project(self, session: CodingSession) -> CodeProject | None:
        if not session.task_id:
            return None
        try:
            return self.control.store.get_task(session.task_id).execution_project
        except KeyError:
            return None

    @staticmethod
    def _require_task_capability(session: CodingSession, capability: TaskCapability) -> None:
        if not getattr(session.task_capabilities, capability.value):
            label = capability.value.replace("_", " ")
            computer = session.computer_name or "this computer"
            raise RuntimeError(f"{label.capitalize()} isn't available for tasks running on {computer}")

    def close_all(self) -> None:
        """Stop every task-owned engine runtime during application shutdown."""
        self._expiry_stop.set()
        self.prepare_shutdown()
        self.runtimes.close_all()
        self._expiry_thread.join(timeout=1)
        if self.engine_events is not None:
            self.engine_events.close()

    def _stop_requested(self, session_id: str) -> bool:
        running = self._running.get(session_id)
        return running is not None and running.cancel_requested

    def prepare_shutdown(self) -> int:
        """Checkpoint active turns before the desktop terminates the sidecar tree."""
        with self._lock:
            active_sessions = list(self._running)
            for running in self._running.values():
                running.cancel_requested = True
            interrupted = self.turns.interrupt(active_sessions)
        for session_id in active_sessions:
            try:
                try:
                    self.questions.cancel_session(session_id)
                finally:
                    self.approvals.cancel_session(session_id, shutdown=True)
            except Exception:
                # Shutdown must continue releasing the remaining tasks and
                # runtimes even if one persisted approval cannot be updated.
                logger.exception("Could not cancel pending input while shutting down task %s", session_id)
        return interrupted

    def _require_active_approval_turn(self, *, session_id: str) -> None:
        running = self._running.get(session_id)
        if running is None or running.cancel_requested:
            raise RuntimeError("This turn is no longer accepting approvals")

    def _active_command_grants(self, session_id: str) -> list[str]:
        # A request held behind a question may reach the broker after Stop.
        # Check under the same lock Stop uses before consulting remembered rules.
        with self._lock:
            self._require_active_approval_turn(session_id=session_id)
            return self.store.load_session(session_id).command_approval_grants

    def _approval_opened(self, session_id: str, pending: PendingApproval) -> None:
        event = CodingEvent(
            type=EventType.approval,
            title=pending.title,
            text=pending.detail,
            phase="pending",
            data=ApprovalRecordData(
                approval_id=pending.id, kind=pending.kind, cwd=pending.cwd, risk=pending.risk, scope=pending.scope,
                allow_session=pending.allow_session, session_rule=pending.session_rule, command_only=pending.command_only,
            ).record(),
        )
        # A turn finishes and releases its slot under the same lock. The
        # pending card must be written while this turn still owns the slot.
        with self._lock:
            self._require_active_approval_turn(session_id=session_id)
            self._emit(session_id, event, lambda current: self._open_approval(current, pending))

    def _approval_closed(
        self, session_id: str, pending: PendingApproval, outcome: ApprovalOutcome,
        command_grant: str | None = None,
    ) -> None:
        system_outcome = not isinstance(outcome, ApprovalDecision)

        def close_and_remember(current: CodingSession) -> None:
            if current.pending_approval is None or current.pending_approval.id != pending.id:
                if system_outcome:
                    return
                raise CardNoLongerPending("approval is no longer pending")
            self._close_approval(current)
            if command_grant and command_grant not in current.command_approval_grants:
                current.command_approval_grants = [*current.command_approval_grants[-255:], command_grant]

        if outcome == "cancelled":
            # Stop's own deny reads as a deny in the Chat. Its status tells the
            # Factory's adapter that no one answered (EngineAsks._approval_resolved).
            event = CodingEvent(
                type=EventType.approval,
                title=APPROVAL_RESOLVED,
                text=ApprovalDecision.deny.value.capitalize(),
                phase="completed",
                data=ApprovalRecordData(
                    approval_id=pending.id, decision=ApprovalDecision.deny.value, status="cancelled",
                ).record(),
                source_event_id=f"approval-cancelled:{pending.id}",
            )
        elif system_outcome:
            # The desktop renders failed command results in the task's history.
            # A completed approval is folded into the work it authorized.
            event = CodingEvent(
                type=EventType.command_result,
                title=f"Approval {outcome}",
                text={
                    "expired": "The approval expired without an answer. Codex declined the requested action.",
                    "withdrawn": "This approval is no longer active. The requested action was not approved.",
                    "failed": "Cowork could not start the approval timer. The requested action was not approved.",
                }[outcome],
                phase="failed",
                data=ApprovalRecordData(approval_id=pending.id, status=outcome).record(),
                source_event_id=f"approval-{outcome}:{pending.id}",
            )
        else:
            event = CodingEvent(
                type=EventType.approval,
                title=APPROVAL_RESOLVED,
                text=outcome.value.replace("_", " ").capitalize(),
                phase="completed",
                data=ApprovalRecordData(approval_id=pending.id, decision=outcome.value).record(),
            )
        try:
            self._emit(session_id, event, close_and_remember)
        except OSError:
            if not system_outcome:
                raise
            # append_event can write history before saving the cleared card.
            # The source_event_id makes one retry safe at either point.
            self._emit(session_id, event, close_and_remember)

    def _emit(
        self,
        session_id: str,
        event: CodingEvent,
        update: Callable[[CodingSession], None] | None = None,
    ) -> CodingEvent:
        stored = self.store.append_event(session_id, event, update)
        try:
            self.control.sync_session(self.store.load_session(session_id))
        except InvalidRunTransition as exc:
            logger.error("Could not synchronize Task Run state for coding task %s: %s", session_id, exc)
        except (KeyError, StateConflict, OSError):
            # The event and session are already durable. The next event
            # reconciles the Task Run against the latest saved session.
            logger.exception("Could not synchronize Task Run state for coding task %s", session_id)
        return stored

    @staticmethod
    def _open_approval(session: CodingSession, pending: PendingApproval) -> None:
        session.status = SessionStatus.awaiting_approval
        session.pending_approval = pending

    @staticmethod
    def _close_approval(session: CodingSession) -> None:
        session.pending_approval = None
        if session.status == SessionStatus.awaiting_approval and session.pending_question is None:
            session.status = SessionStatus.running

    @staticmethod
    def _apply_config_update(session: CodingSession, values: dict) -> None:
        if any(
            name in values and values[name] != getattr(session, name)
            for name in ("permission_mode", "network_access", "additional_dirs", "writes_allowed")
        ):
            session.command_approval_grants = []
        if "permission_mode" in values:
            session.next_permission_mode = None
        for name, value in values.items():
            setattr(session, name, value)

    @staticmethod
    def _remove_queued_instruction(session: CodingSession, instruction_id: str) -> None:
        session.queued_instructions = [
            item for item in session.queued_instructions if item.id != instruction_id
        ]

    @staticmethod
    def _restore_queued_instruction(
        session: CodingSession,
        instruction: QueuedInstruction,
        index: int,
    ) -> None:
        if any(item.id == instruction.id for item in session.queued_instructions):
            return
        session.queued_instructions.insert(min(index, len(session.queued_instructions)), instruction)

    @contextmanager
    def _maintenance_session(
        self,
        session_id: str,
        active_turn_error: str,
        *,
        touches_source: bool = False,
        fork_while_awaiting_approval: bool = False,
        writes_workspace: bool = True,
    ) -> Iterator[CodingSession]:
        """Reserve a task for a potentially slow lifecycle operation.

        The reservation also covers every folder the operation may change that
        another task can work in: an in-place task's folders, and the source
        folders when ``touches_source``. It is refused while another task's
        turn or operation is changing an overlapping folder.
        """
        with self._lock:
            session = self.get_session(session_id)
            running = self._running.get(session_id)
            if fork_while_awaiting_approval and session.pending_approval is not None:
                if (
                    session.engine_id != "codex" or self._is_remote(session)
                    or session.status != SessionStatus.awaiting_approval or not session.engine_session_id
                    or session.pending_question is not None
                    or running is None or running.cancel_requested
                ):
                    raise RuntimeError(active_turn_error)
            elif running is not None:
                raise RuntimeError(active_turn_error)
            if session_id in self._maintenance:
                raise RuntimeError("This coding task is already being updated")
            roots = self._shared_roots(session, touches_source=touches_source)
            busy = self._shared_folder_conflict(session_id, roots)
            if busy:
                raise RuntimeError(busy)
            self._maintenance.add(session_id)
            self._maintenance_roots[session_id] = roots
        try:
            from cowork.factory.engine_branch_use import engine_workspace_use

            # Only an operation that writes the folder needs the branch's worktree.
            with engine_workspace_use(db_uri=self.factory_db_uri if writes_workspace else None, task=session):
                yield session
        finally:
            with self._lock:
                self._maintenance.discard(session_id)
                self._maintenance_roots.pop(session_id, None)


_coding_service_lock = threading.Lock()


@lru_cache(maxsize=1)
def _cached_coding_service() -> CodingService:
    from cowork.factory.engine_mcp import desktop_engine_store

    return CodingService(desktop_coding_root(), factory_db_uri=desktop_engine_store())


def get_coding_service() -> CodingService:
    # lru_cache does not serialize a miss: concurrent first requests would each
    # build a CodingService, each with its own local computer and expiry thread
    # that marks the other's local computer offline.
    with _coding_service_lock:
        return _cached_coding_service()


def desktop_project_has_tasks(project_id: str, session: ScopedSession) -> bool:
    """A chat-only desktop can delete a Project without starting a coding runtime."""
    root = desktop_coding_root()
    for directory in (root / "sessions", root / "control"):
        try:
            directory.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise StateConflict("Could not verify this project's coding tasks. Try again before removing it.") from exc
        break
    else:
        return False
    return get_coding_service().project_has_tasks(project_id, session=session)


def running_coding_service() -> CodingService | None:
    """The coding service when this process already started it, else None.

    For a caller that changes the Code store only when it is there, such as
    a records delete, which must not start a runtime to remove a task.
    """
    with _coding_service_lock:
        if not _cached_coding_service.cache_info().currsize:
            return None
        return _cached_coding_service()


def close_cached_coding_service() -> None:
    """A server that never served Code mode has no coding runtime to close."""
    with _coding_service_lock:
        if not _cached_coding_service.cache_info().currsize:
            return
        service = _cached_coding_service()
        _cached_coding_service.cache_clear()
    service.close_all()


get_coding_service.cache_clear = _cached_coding_service.cache_clear  # type: ignore[attr-defined]
