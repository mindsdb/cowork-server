from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from cowork.coding.check_sandbox import CheckPolicy
from cowork.coding.contracts import (
    DeliveryRecord,
    PermissionMode,
    TerminalPage,
    TerminalShellPreference,
    WorkspaceKind,
)
from cowork.coding.control_models import RuntimeCommand
from cowork.coding.delivery import ProjectDeliveryService
from cowork.coding.engines.base import EngineSession
from cowork.coding.git_transport import validate_git_source
from cowork.coding.project_models import CodeProject, ProjectCommand
from cowork.coding.project_workspaces import (
    PreparedProjectWorkspace,
    ProjectWorkspaceManager,
)
from cowork.coding.runtime_protocol import CHECK_POLICY_OPERATIONS, UNSUPPORTED_OPERATION, RuntimeLease
from cowork.coding.terminal import TerminalBuffer
from cowork.coding.workspace import WorkspaceError

_MAX_COMPLETED_RESULTS = 256


class RuntimeWorkspaceOperations:
    """Execute workspace-owned commands behind the fenced runtime protocol."""

    def __init__(
        self,
        lease: RuntimeLease,
        manager: ProjectWorkspaceManager,
        prepared: PreparedProjectWorkspace,
        engine: EngineSession,
    ) -> None:
        if lease.project is None:
            raise RuntimeError("Runtime workspace operations require a Code Project")
        self.lease = lease
        self.project = lease.project
        self.manager = manager
        self.prepared = prepared
        self.engine = engine
        self._lock = threading.RLock()
        self._terminals: dict[str, TerminalBuffer] = {}
        self._completed: dict[str, tuple[dict[str, object] | None, str | None]] = {}
        self._handlers: dict[str, Callable[[dict[str, object]], dict[str, object]]] = {
            "git_state": self._git_state,
            "git_states": self._git_states,
            "diff": self._diff,
            "review_file": self._review_file,
            "branch": self._branch,
            CHECK_POLICY_OPERATIONS["commit"]: self._commit,
            CHECK_POLICY_OPERATIONS["validate"]: self._validate,
            "refresh_project": self._refresh_project,
            "delivery_plan": self._delivery_plan,
            "push_confirmed_commit": self._push_confirmed_commit,
            "terminal_page": self._terminal_page,
            "terminal_start": self._terminal_start,
            "terminal_input": self._terminal_input,
            "terminal_resize": self._terminal_resize,
            "terminal_stop": self._terminal_stop,
            "terminal_remove": self._terminal_remove,
        }

    def execute(self, command: RuntimeCommand) -> tuple[dict[str, object] | None, str | None]:
        """Run each command ID once, even when an acknowledgement is retried."""

        with self._lock:
            cached = self._completed.get(command.id)
            if cached is not None:
                return cached
            operation = str(command.payload.get("operation") or "")
            handler = self._handlers.get(operation)
            if operation in CHECK_POLICY_OPERATIONS:
                result = (None, "Update the Cowork server before validating or committing this remote task")
            elif handler is None:
                result = (None, UNSUPPORTED_OPERATION)
            else:
                try:
                    result = (handler(command.payload), None)
                except Exception as exc:  # noqa: BLE001 - crosses a typed process boundary.
                    result = (None, str(exc)[:4_000])
            self._completed[command.id] = result
            while len(self._completed) > _MAX_COMPLETED_RESULTS:
                del self._completed[next(iter(self._completed))]
            return result

    def reopen_engine(self, reopen: Callable[[], EngineSession]) -> EngineSession | None:
        """Swap in ``reopen()``'s agent under the lock, so no operation uses the closing one; None while a terminal runs."""
        with self._lock:
            if self.has_running_terminal():
                return None
            self.engine = reopen()
            return self.engine

    def has_running_terminal(self) -> bool:
        with self._lock:
            return any(terminal.is_running for terminal in self._terminals.values())

    def release(self) -> None:
        with self._lock:
            for terminal in self._terminals.values():
                if terminal.is_running:
                    try:
                        self.engine.stop_terminal(terminal.process_id)
                    except Exception:  # noqa: BLE001 - cleanup is best effort before workspace removal.
                        pass
            self._terminals.clear()
        self.manager.cleanup(self.lease.task.id, list(self.prepared.workspaces))

    def _git_state(self, _payload: dict[str, object]) -> dict[str, object]:
        states = self.manager.git_states(list(self.prepared.workspaces))
        if not states:
            raise WorkspaceError("This task does not contain a Git repository")
        return states[0].model_dump(mode="json")

    def _git_states(self, _payload: dict[str, object]) -> dict[str, object]:
        return {"items": [item.model_dump(mode="json") for item in self.manager.git_states(list(self.prepared.workspaces))]}

    def _diff(self, _payload: dict[str, object]) -> dict[str, object]:
        return {"files": [item.model_dump(mode="json") for item in self.manager.diff(list(self.prepared.workspaces))]}

    def _review_file(self, payload: dict[str, object]) -> dict[str, object]:
        folder_id = str(payload.get("folder_id") or "")
        workspace = next((item for item in self.prepared.workspaces if item.folder_id == folder_id), None)
        if workspace is None:
            raise WorkspaceError("Choose a file from this task")
        if workspace.workspace_kind != WorkspaceKind.git_worktree:
            raise WorkspaceError("Review actions require a Git task workspace")
        version = payload.get("review_version")
        self.manager.review_file_action(
            workspace, str(payload.get("path") or ""), str(payload.get("action") or ""),
            str(version) if version is not None else None,
        )
        return self._diff({})

    def _branch(self, payload: dict[str, object]) -> dict[str, object]:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise WorkspaceError("A branch name is required")
        states = []
        for workspace in self.prepared.workspaces:
            if workspace.workspace_kind != WorkspaceKind.git_worktree:
                continue
            state = self.manager.workspaces.create_branch(workspace.workspace_path, name)
            states.append(state.model_copy(update={
                "folder_id": workspace.folder_id,
                "folder_name": workspace.folder_name,
            }))
        if not states:
            raise WorkspaceError("This task does not contain a Git repository")
        return states[0].model_dump(mode="json")

    def _commit(self, payload: dict[str, object]) -> dict[str, object]:
        message = str(payload.get("message") or "").strip()
        if not message:
            raise WorkspaceError("A commit message is required")
        states = self.manager.commit(list(self.prepared.workspaces), message, self._check_policy(payload))
        if not states:
            raise WorkspaceError("This task does not contain a Git repository")
        return states[0].model_dump(mode="json")

    def _validate(self, payload: dict[str, object]) -> dict[str, object]:
        results = self.manager.run_commands(
            self.project,
            list(self.prepared.workspaces),
            "validate",
            self.prepared.ports,
            policy=self._check_policy(payload),
        )
        return {"items": [asdict(item) for item in results]}

    def _check_policy(self, payload: dict[str, object]) -> CheckPolicy:
        execution = self.lease.execution
        # Both the lease and the current task must permit the operation.
        if not isinstance(payload.get("network_access"), bool) or payload.get("permission_mode") is None:
            raise WorkspaceError("The Cowork server must send the current task permissions before validating or committing")
        current = PermissionMode(payload["permission_mode"])
        mode = current
        if PermissionMode.read_only in (current, execution.permission_mode):
            mode = PermissionMode.read_only
        elif current == PermissionMode.full_access:
            mode = execution.permission_mode
        network_access = execution.network_access and payload["network_access"] is True
        return self.manager.check_policy(self.project.id, mode, network_access)

    def _refresh_project(self, payload: dict[str, object]) -> dict[str, object]:
        """Adopt commands the control plane copied onto the task after this lease began.

        Only ``commands`` change. The prepared workspaces, and every other
        fact about the leased project, stay as they were at lease time.
        """

        raw = payload.get("commands")
        if not isinstance(raw, dict):
            raise WorkspaceError("A project command refresh needs a commands map")
        resources = []
        updated = 0
        for resource in self.project.resources:
            items = raw.get(resource.id)
            if isinstance(items, list):
                resource = resource.model_copy(update={
                    "commands": [ProjectCommand.model_validate(item) for item in items],
                })
                updated += 1
            resources.append(resource)
        # Re-validate rather than model_copy: ``ProjectCommandRunner`` reads the
        # ``folders`` projection, which only the model validator rebuilds.
        self.project = CodeProject.model_validate({
            **self.project.model_dump(mode="python"),
            "resources": resources,
        })
        return {"resources": updated}

    def _delivery_plan(self, payload: dict[str, object]) -> dict[str, object]:
        raw_deliveries = payload.get("deliveries")
        deliveries = [
            DeliveryRecord.model_validate(item)
            for item in raw_deliveries
        ] if isinstance(raw_deliveries, list) else []
        return ProjectDeliveryService(self.manager.workspaces.git).plan_workspaces(
            list(self.prepared.workspaces),
            deliveries,
        ).model_dump(mode="json")

    def _push_confirmed_commit(self, payload: dict[str, object]) -> dict[str, object]:
        folder_id = str(payload.get("folder_id") or "")
        workspace = next(
            (item for item in self.prepared.workspaces if item.folder_id == folder_id),
            None,
        )
        if workspace is None or workspace.workspace_kind != WorkspaceKind.git_worktree:
            raise WorkspaceError("The selected project resource is not a Git workspace")
        root = Path(workspace.workspace_path)
        revision = str(payload.get("revision") or "")
        branch = str(payload.get("task_branch") or "")
        remote_url = str(payload.get("remote_url") or "")
        if not all((revision, branch, remote_url)):
            raise WorkspaceError("Review the commit, branch and repository before publishing")
        validate_git_source(remote_url)
        git = self.manager.workspaces.git
        if (
            revision != git.run(root, "rev-parse", "--verify", "HEAD").stdout.strip()
            or branch != git.run(root, "branch", "--show-current").stdout.strip()
            or remote_url != git.run(root, "remote", "get-url", "origin").stdout.strip()
        ):
            raise WorkspaceError("This folder changed after you confirmed its draft pull request. Review it and confirm again.")
        # Authenticate with the runtime's own Git credentials. Keep the task's
        # configuration out of the push, including remote-specific push URLs.
        ProjectDeliveryService(git).push_commit(workspace.workspace_path, revision, branch, remote_url, {})
        return {"folder_id": folder_id, "task_branch": branch}

    def _terminal_page(self, payload: dict[str, object]) -> dict[str, object]:
        terminal = self._terminals.get(self._terminal_id(payload))
        after = max(0, int(payload.get("after") or 0))
        wait = min(15.0, max(0.0, float(payload.get("wait") or 0)))
        page = terminal.wait(after, wait) if terminal is not None and wait else (
            terminal.page(after) if terminal is not None else TerminalPage()
        )
        return page.model_dump(mode="json")

    def _terminal_start(self, payload: dict[str, object]) -> dict[str, object]:
        terminal_id = self._terminal_id(payload)
        current = self._terminals.get(terminal_id)
        if current is not None and current.is_running:
            return current.page().model_dump(mode="json")
        terminal = TerminalBuffer(str(uuid.uuid4()))
        self._terminals[terminal_id] = terminal
        try:
            shell = TerminalShellPreference(str(payload.get("shell") or "auto"))
            self.engine.start_terminal(
                terminal.process_id,
                int(payload.get("cols") or 120),
                int(payload.get("rows") or 30),
                shell,
                terminal.append,
                terminal.finish,
            )
        except Exception:
            terminal.finish(None, "Terminal process failed to start")
            raise
        return terminal.page().model_dump(mode="json")

    def _terminal_input(self, payload: dict[str, object]) -> dict[str, object]:
        terminal = self._active_terminal(payload)
        self.engine.write_terminal(terminal.process_id, str(payload.get("data_base64") or ""))
        return terminal.page().model_dump(mode="json")

    def _terminal_resize(self, payload: dict[str, object]) -> dict[str, object]:
        terminal = self._active_terminal(payload)
        self.engine.resize_terminal(
            terminal.process_id,
            int(payload.get("cols") or 120),
            int(payload.get("rows") or 30),
        )
        return terminal.page().model_dump(mode="json")

    def _terminal_stop(self, payload: dict[str, object]) -> dict[str, object]:
        terminal = self._active_terminal(payload)
        self.engine.stop_terminal(terminal.process_id)
        return terminal.page().model_dump(mode="json")

    def _terminal_remove(self, payload: dict[str, object]) -> dict[str, object]:
        terminal = self._terminals.pop(self._terminal_id(payload), None)
        if terminal is not None and terminal.is_running:
            self.engine.stop_terminal(terminal.process_id)
        return {}

    def _active_terminal(self, payload: dict[str, object]) -> TerminalBuffer:
        terminal = self._terminals.get(self._terminal_id(payload))
        if terminal is None or not terminal.is_running:
            raise RuntimeError("There is no running terminal for this coding task")
        return terminal

    @staticmethod
    def _terminal_id(payload: dict[str, object]) -> str:
        terminal_id = str(payload.get("terminal_id") or "")
        if not terminal_id:
            raise ValueError("A terminal ID is required")
        return terminal_id
