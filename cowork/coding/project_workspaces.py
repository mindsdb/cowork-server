from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.coding import windows_setup
from cowork.coding.check_sandbox import (
    CheckPolicy,
    check_environment,
    git_metadata,
    refuse_excluded_folder,
    sandbox_environment,
    sandboxed_argv,
)
from cowork.coding.contracts import DiffFile, GitState, PermissionMode, TaskWorkspace, WorkspaceKind, WorkspaceReasonCode
from cowork.coding.control_models import ExecutionWorkspace, WorkspaceStatus
from cowork.coding.git_transport import validate_git_source
from cowork.coding.project_models import (
    CodeProject,
    LocalFolderResource,
    ProjectCommand,
    ProjectFolder,
    ProjectResource,
    RepositoryResource,
    resource_folder,
)
from cowork.coding.workspace import (
    ApplyPlan,
    PreparedWorkspace,
    RecordedCommit,
    UnsafeGitMetadata,
    WorkspaceError,
    WorkspaceManager,
    _org_mode,
)
from cowork.coding.workspace_key import managed_key
from cowork.coding.repository_setup_models import TaskRepositorySetup
from cowork.coding.repository_setup import inspect_repository_checkout
from cowork.factory.project_branch_checkout import switch_to_task_branch

if TYPE_CHECKING:
    from cowork.coding.integrations import GitPushCredentials


@dataclass(frozen=True)
class CommandResult:
    command_id: str
    label: str
    folder_id: str
    phase: str
    return_code: int
    output: str


@dataclass(frozen=True)
class PreparedProjectWorkspace:
    primary: TaskWorkspace
    workspaces: tuple[TaskWorkspace, ...]
    ports: dict[str, int]


class PortAllocator:
    """Allocate collision-free task ports and retain ownership across restarts."""

    def __init__(self, first: int = 41_000, last: int = 49_999) -> None:
        self.first = first
        self.last = last
        self._lock = threading.RLock()
        self._owned: dict[int, str] = {}

    def restore(self, session_id: str, ports: dict[str, int]) -> None:
        with self._lock:
            for port in ports.values():
                self._owned.setdefault(port, session_id)

    def allocate(self, session_id: str, names: list[str]) -> dict[str, int]:
        with self._lock:
            allocated: dict[str, int] = {}
            for name in names:
                allocated[name] = self._next_available(session_id)
            return allocated

    def release(self, session_id: str) -> None:
        with self._lock:
            self._owned = {port: owner for port, owner in self._owned.items() if owner != session_id}

    def _next_available(self, session_id: str) -> int:
        for port in range(self.first, self.last + 1):
            if port in self._owned or not self._bindable(port):
                continue
            self._owned[port] = session_id
            return port
        raise WorkspaceError("No task development ports are currently available")

    @staticmethod
    def _bindable(port: int) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def is_git_workspace(workspace: TaskWorkspace) -> bool:
    """Whether review, branch and commit actions can run in this task folder.

    An in-place folder is the user's own repository, recorded with the commit
    the task started from.
    """
    return workspace.workspace_kind == WorkspaceKind.git_worktree or (
        workspace.workspace_kind == WorkspaceKind.direct_folder and workspace.base_revision is not None
    )


class ProjectCommandRunner:
    """Execute structured project commands without platform shell parsing."""

    def run(
        self,
        project: CodeProject,
        workspaces: tuple[TaskWorkspace, ...],
        phase: str,
        ports: dict[str, int],
        on_start: Callable[[ProjectCommand, TaskWorkspace], None] | None = None,
        on_result: Callable[[CommandResult], None] | None = None,
        stop: Callable[[], bool] | None = None,
        policy: CheckPolicy | None = None,
        environment: dict[str, str] | None = None,
    ) -> list[CommandResult]:
        """Run a phase's commands in order, reporting each as it starts and ends.

        ``stop`` is checked before each command, so a cancelled task skips the
        rest of its commands. With a ``policy`` the commands run inside the
        task's sandbox, since they run code the agent may have written.
        ``environment``, when given, replaces this process's own as the base.
        """
        if _org_mode():
            raise WorkspaceError("Local Code Project commands are not available on this deployment")
        by_id = {workspace.folder_id: workspace for workspace in workspaces}
        base = environment if environment is not None else os.environ
        if policy is None:
            environment = dict(base)
            environment.update(project.environment.variables)
            environment.update({name: str(value) for name, value in ports.items()})
        else:
            environment = check_environment(
                base,
                variables=project.environment.variables,
                ports=ports,
                cache_root=policy.cache_root,
            )
        writable = [Path(workspace.workspace_path) for workspace in workspaces]
        results: list[CommandResult] = []
        for folder in project.folders:
            workspace = by_id[folder.id]
            for command in (item for item in folder.commands if item.phase == phase):
                if stop is not None and stop():
                    return results
                if on_start is not None:
                    on_start(command, workspace)
                result = self._run_one(command, workspace, environment, policy, writable)
                results.append(result)
                if on_result is not None:
                    on_result(result)
        return results

    @staticmethod
    def _run_one(
        command: ProjectCommand,
        workspace: TaskWorkspace,
        environment: dict[str, str],
        policy: CheckPolicy | None = None,
        writable: list[Path] | None = None,
    ) -> CommandResult:
        argv = list(command.argv)
        if policy is not None:
            if policy.sandboxed:
                refuse_excluded_folder(workspace.workspace_path)
            roots = writable or [Path(workspace.workspace_path)]
            protected = [path for root in roots for path in git_metadata(root)]
            argv = sandboxed_argv(argv, policy, roots, read_only=protected)
            environment = sandbox_environment(environment, policy)
        try:
            completed = subprocess.run(
                argv,
                cwd=workspace.workspace_path,
                env=environment,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                check=False,
                shell=False,
                timeout=600,
            )
            if policy is not None and policy.sandboxed:
                windows_setup.note_output(policy.sandbox_home, completed.stderr)
            output = "\n".join(part.strip() for part in (completed.stdout, completed.stderr) if part.strip())
            return CommandResult(
                command_id=command.id,
                label=command.label,
                folder_id=workspace.folder_id,
                phase=command.phase,
                return_code=completed.returncode,
                output=output[:32_000],
            )
        except subprocess.TimeoutExpired as exc:
            # The end of what the command printed before it was stopped, then why.
            printed = [
                part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part
                for part in (exc.stdout, exc.stderr) if part
            ]
            output = "\n".join([*(part.strip() for part in printed if part.strip()), str(exc)])
            return CommandResult(
                command_id=command.id,
                label=command.label,
                folder_id=workspace.folder_id,
                phase=command.phase,
                return_code=-1,
                output=output[-32_000:],
            )
        except OSError as exc:
            return CommandResult(
                command_id=command.id,
                label=command.label,
                folder_id=workspace.folder_id,
                phase=command.phase,
                return_code=-1,
                output=str(exc)[:32_000],
            )


class ProjectWorkspaceManager:
    """Coordinate one independent task workspace across all project folders."""

    def __init__(
        self,
        workspaces: WorkspaceManager,
        ports: PortAllocator | None = None,
        commands: ProjectCommandRunner | None = None,
        repository_credentials: Callable[[CodeProject, RepositoryResource], GitPushCredentials] | None = None,
        computer_id: str | None = None,
    ) -> None:
        self.workspaces = workspaces
        self.ports = ports or PortAllocator()
        self.commands = commands or ProjectCommandRunner()
        self.repository_credentials = repository_credentials
        self.computer_id = computer_id
        self._lock = threading.RLock()

    def prepare(
        self, session_id: str, project: CodeProject, setup: TaskRepositorySetup | None = None,
        *, deleted: Callable[[], bool] = lambda: False,
    ) -> PreparedProjectWorkspace:
        with self._lock:
            prepared: list[TaskWorkspace] = []
            try:
                for resource in project.resources:
                    include_local_changes = bool(
                        setup and setup.include_local_changes and isinstance(resource, RepositoryResource)
                        and resource.local_path
                    )
                    folder = self._runtime_folder(resource, project, require_local=include_local_changes)
                    key = self._key(session_id, folder.id)
                    if setup is not None and isinstance(resource, RepositoryResource):
                        inspection = inspect_repository_checkout(self.workspaces, Path(folder.path))
                        if not inspection.revision and (setup.branch or not setup.include_local_changes):
                            raise WorkspaceError(f"{resource.name} has no commits. Make an initial commit, or leave the task branch blank and include local changes")
                    try:
                        item = self.workspaces.prepare(
                            key, folder.path, folder.base_branch,
                            include_local_changes=include_local_changes,
                        )
                    except WorkspaceError as exc:
                        raise WorkspaceError(f"{folder.name}: {exc}") from exc
                    prepared.append(self._task_workspace(
                        session_id, project.name, folder, item, task_branch=setup.branch if setup else None,
                        deleted=deleted,
                    ))
                ports = self.ports.allocate(session_id, project.environment.port_names)
                return PreparedProjectWorkspace(primary=prepared[0], workspaces=tuple(prepared), ports=ports)
            except Exception:
                for workspace in reversed(prepared):
                    self._cleanup_one(session_id, workspace, keep_recovery=not deleted())
                    if setup and setup.branch and workspace.task_branch == setup.branch:
                        # Only branches successfully created by this preparation.
                        self.rollback_task_branch(workspace)
                self.ports.release(session_id)
                raise

    def _local_worktree_folders(self, project: CodeProject) -> Iterator[ProjectFolder]:
        for resource in project.resources:
            if isinstance(resource, LocalFolderResource):
                yield resource_folder(resource)
            elif (
                not _org_mode() and resource.local_path and resource.computer_id in {None, self.computer_id}
                and (Path(resource.local_path).expanduser() / ".git").exists()
            ):
                # Only an actual checkout on this computer is eligible for setup.
                # A missing or replaced checkout follows the normal reconnect/clone path.
                yield resource_folder(resource)

    def worktree_problem(self, project: CodeProject) -> WorkspaceError | None:
        """Why a worktree task cannot use this project's folders, if it cannot.

        A local checkout needs a commit or staged files for the worktree baseline.
        A remote-only repository is cloned when the task starts.
        """
        for folder in self._local_worktree_folders(project):
            try:
                self.workspaces.check_source(folder.path)
            except WorkspaceError as exc:
                return WorkspaceError.in_folder(folder.name, exc)
        return None

    def folders_to_initialize(self, project: CodeProject) -> list[str] | None:
        """The local folders Initialize Git would make ready for a worktree.

        None when Initialize Git cannot clear every folder's problem, so the
        action is only offered when it unblocks the whole project.
        """
        paths: list[str] = []
        for folder in self._local_worktree_folders(project):
            path = folder.path
            try:
                self.workspaces.check_source(path)
            except WorkspaceError as exc:
                fixable = exc.reason in {WorkspaceReasonCode.not_a_repository, WorkspaceReasonCode.no_commits}
                if not fixable or not self.workspaces.ready_after_initialize_git(path):
                    return None
                paths.append(path)
        return paths or None

    def initialize_git(self, project: CodeProject) -> None:
        """Run Initialize Git on each project folder that needs it."""
        for path in self.folders_to_initialize(project) or []:
            self.workspaces.initialize_git(path)

    def in_place_roots(self, project: CodeProject) -> list[tuple[ProjectFolder, Path]]:
        """Each project folder and the repository an in-place task would work in.

        In place means the user's own checkouts, so every resource needs one
        on this computer, in a Git repository with a commit; nothing is cloned.
        """
        roots: list[tuple[ProjectFolder, Path]] = []
        for resource in project.resources:
            if isinstance(resource, RepositoryResource) and not (
                resource.local_path and Path(resource.local_path).expanduser().is_dir()
            ):
                raise WorkspaceError(
                    f"{resource.name} has no checkout on this computer to work in; choose Worktree",
                    reason=WorkspaceReasonCode.no_local_checkout,
                    folder=resource.name,
                )
            folder = resource_folder(resource)
            try:
                root = self.workspaces.in_place_root(folder.path)
            except WorkspaceError as exc:
                raise WorkspaceError.in_folder(folder.name, exc) from exc
            roots.append((folder, root))
        if len({root for _, root in roots}) != len(roots):
            raise WorkspaceError(
                "Two project folders are in the same repository, so they cannot both work in place; choose Worktree",
                reason=WorkspaceReasonCode.shared_repository,
            )
        return roots

    def prepare_in_place(self, session_id: str, project: CodeProject) -> PreparedProjectWorkspace:
        """Point every project folder at the user's own repository.

        No worktree, copy or task branch is made: the task works on whatever
        branch each checkout is on, and review compares against where it was.
        """
        with self._lock:
            prepared: list[TaskWorkspace] = []
            for folder, root in self.in_place_roots(project):
                item = self.workspaces.prepare_in_place(str(root))
                prepared.append(TaskWorkspace(
                    folder_id=folder.id,
                    folder_name=folder.name,
                    source_path=str(item.source_path),
                    workspace_path=str(item.workspace_path),
                    workspace_kind=item.kind,
                    repository_root=str(item.repository_root) if item.repository_root else None,
                    base_revision=item.base_revision,
                    base_branch=self.workspaces.inspect(str(root)).branch,
                    source_dirty=item.source_dirty,
                ))
            ports = self.ports.allocate(session_id, project.environment.port_names)
            return PreparedProjectWorkspace(primary=prepared[0], workspaces=tuple(prepared), ports=ports)

    def rollback_task_branch(self, workspace: TaskWorkspace) -> None:
        """Delete only our still-unmodified branch after failed preparation."""
        if workspace.task_branch and workspace.base_revision and not workspace.reused_task_branch:
            self.workspaces.git.run(
                Path(workspace.source_path), "update-ref", "-d", f"refs/heads/{workspace.task_branch}",
                workspace.base_revision, check=False,
            )

    def restore(
        self,
        session_id: str,
        project: CodeProject,
        records: list[ExecutionWorkspace],
    ) -> PreparedProjectWorkspace:
        """Reopen only the runtime-owned workspaces recorded for this task run."""
        with self._lock:
            by_resource = {record.resource_id: record for record in records}
            expected_ids = {resource.id for resource in project.resources}
            if set(by_resource) != expected_ids:
                raise WorkspaceError("The recoverable workspace does not match this task's resource scope")
            restored: list[TaskWorkspace] = []
            for resource in project.resources:
                record = by_resource[resource.id]
                if record.status != WorkspaceStatus.ready or not record.path:
                    raise WorkspaceError(f"The workspace for {resource.name} is no longer available")
                folder = self._runtime_folder(resource, project)
                expected = (self.workspaces.worktrees_root / managed_key(self._key(session_id, folder.id))).resolve()
                actual = Path(record.path).expanduser().resolve()
                if actual != expected or not actual.is_dir():
                    raise WorkspaceError(f"The workspace for {resource.name} could not be restored safely")
                inspection = self.workspaces.inspect(str(actual))
                if record.workspace_kind == WorkspaceKind.git_worktree and not inspection.is_git:
                    raise WorkspaceError(f"The Git workspace for {resource.name} is no longer valid")
                restored.append(TaskWorkspace(
                    folder_id=folder.id,
                    folder_name=folder.name,
                    source_path=str(Path(folder.path).expanduser().resolve()),
                    workspace_path=str(actual),
                    workspace_kind=record.workspace_kind or WorkspaceKind.local_copy,
                    repository_root=(
                        str(Path(folder.path).expanduser().resolve())
                        if record.workspace_kind == WorkspaceKind.git_worktree
                        else None
                    ),
                    base_revision=record.base_revision,
                    base_branch=folder.base_branch,
                    task_branch=record.task_branch or inspection.branch,
                    source_dirty=False,
                ))
            ports = self.ports.allocate(session_id, project.environment.port_names)
            return PreparedProjectWorkspace(primary=restored[0], workspaces=tuple(restored), ports=ports)

    def _runtime_folder(
        self, resource: ProjectResource, project: CodeProject, *, require_local: bool = False,
    ) -> ProjectFolder:
        if isinstance(resource, LocalFolderResource):
            return resource_folder(resource)
        path = Path(resource.local_path).expanduser() if resource.local_path else None
        if path is None or not path.is_dir():
            if require_local:
                raise WorkspaceError(
                    f"The local checkout for {resource.name} is unavailable. Reconnect it or choose Start from committed code"
                )
            if not resource.source_url:
                raise WorkspaceError(f"Repository is unavailable on this computer: {resource.name}")
            credentials = None
            if resource.use_connector_for_clone and self.repository_credentials:
                credentials = self.repository_credentials(project, resource)
            path = self._repository_cache(resource, credentials)
        return resource_folder(resource.model_copy(update={"local_path": str(path)}))

    def _repository_cache(self, resource: RepositoryResource, credentials: GitPushCredentials | None = None) -> Path:
        assert resource.source_url is not None
        try:
            source_url = validate_git_source(resource.source_url)
        except ValueError as exc:
            raise WorkspaceError(str(exc)) from exc
        key = hashlib.sha256(source_url.encode()).hexdigest()[:24]
        environment = None
        if credentials:
            source_url = validate_git_source(credentials.remote_url)
            environment = credentials.environment
        root = self.workspaces.root / "repositories" / key
        if root.is_dir():
            self._refresh_repository_cache(root, resource, environment)
            return root
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary = root.with_name(f".{root.name}.tmp")
        if temporary.exists():
            shutil.rmtree(temporary)
        try:
            result = self.workspaces.git.run(
                root.parent,
                "clone",
                "--no-tags",
                source_url,
                str(temporary),
                check=False,
                environment=environment,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "Git clone failed").strip()
                raise WorkspaceError(f"Could not prepare {resource.name}: {detail[:2_000]}")
            os.replace(temporary, root)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return root

    def _refresh_repository_cache(
        self, root: Path, resource: RepositoryResource, environment: dict[str, str] | None = None,
    ) -> None:
        fetched = self.workspaces.git.run(
            root,
            "fetch",
            "--no-tags",
            "--prune",
            "origin",
            check=False,
            environment=environment,
        )
        if fetched.returncode != 0:
            detail = (fetched.stderr or fetched.stdout or "Git fetch failed").strip()
            raise WorkspaceError(f"Could not refresh {resource.name}: {detail[:2_000]}")

        current = self.workspaces.git.run(
            root,
            "symbolic-ref",
            "--short",
            "-q",
            "HEAD",
            check=False,
        ).stdout.strip()
        branch = resource.default_branch or self._remote_default_branch(root) or current
        if not branch:
            return
        valid = self.workspaces.git.run(
            root,
            "check-ref-format",
            "--branch",
            branch,
            check=False,
        )
        if valid.returncode != 0:
            raise WorkspaceError(f"Base branch is invalid: {branch}")
        remote_ref = f"refs/remotes/origin/{branch}"
        available = self.workspaces.git.run(
            root,
            "rev-parse",
            "--verify",
            remote_ref,
            check=False,
        )
        if available.returncode != 0:
            raise WorkspaceError(f"Base branch is unavailable after refresh: {branch}")
        if branch == current:
            self.workspaces.git.run(root, "reset", "--hard", remote_ref)
        else:
            self.workspaces.git.run(root, "branch", "--force", branch, remote_ref)

    def _remote_default_branch(self, root: Path) -> str | None:
        result = self.workspaces.git.run(
            root,
            "symbolic-ref",
            "--short",
            "refs/remotes/origin/HEAD",
            check=False,
        )
        value = result.stdout.strip()
        return value.removeprefix("origin/") if value else None

    def fork(
        self,
        session_id: str,
        project_name: str,
        parent_workspaces: list[TaskWorkspace],
        port_names: list[str],
        *,
        rollback: ExitStack | None = None,
    ) -> PreparedProjectWorkspace:
        """Copy every project workspace while preserving each original baseline."""
        with self._lock, ExitStack() as branches:
            prepared: list[TaskWorkspace] = []
            try:
                for parent in parent_workspaces:
                    folder = ProjectFolder(
                        id=parent.folder_id,
                        name=parent.folder_name,
                        path=parent.source_path,
                        base_branch=parent.base_branch,
                    )
                    key = self._key(session_id, folder.id)
                    item = self.workspaces.fork(
                        key,
                        parent.source_path,
                        parent.workspace_path,
                        parent.workspace_kind,
                        parent.base_revision,
                    )
                    prepared.append(
                        self._task_workspace(
                            session_id,
                            project_name,
                            folder,
                            item,
                            parent.base_branch,
                            fork_branches=branches,
                        )
                    )
                ports = self.ports.allocate(session_id, port_names)
                result = PreparedProjectWorkspace(primary=prepared[0], workspaces=tuple(prepared), ports=ports)
            except Exception:
                self.cleanup(session_id, prepared, keep_recovery=False)
                raise
            created_branches = branches.pop_all()
            if rollback is not None:
                # The caller owns these refs until the fork is published.
                rollback.callback(created_branches.close)
            return result

    def restore_ports(self, session_id: str, ports: dict[str, int]) -> None:
        self.ports.restore(session_id, ports)

    def run_commands(
        self,
        project: CodeProject,
        workspaces: list[TaskWorkspace],
        phase: str,
        ports: dict[str, int],
        on_start: Callable[[ProjectCommand, TaskWorkspace], None] | None = None,
        on_result: Callable[[CommandResult], None] | None = None,
        stop: Callable[[], bool] | None = None,
        policy: CheckPolicy | None = None,
    ) -> list[CommandResult]:
        return self.commands.run(project, tuple(workspaces), phase, ports, on_start, on_result, stop, policy)

    def check_policy(self, owner_id: str, permission_mode: PermissionMode, network_access: bool) -> CheckPolicy:
        """The sandbox for a task's checks and hooks, with a cache per project."""
        return self.workspaces.check_policy(owner_id, permission_mode, network_access)

    def diff(self, workspaces: list[TaskWorkspace]) -> list[DiffFile]:
        files: list[DiffFile] = []
        for workspace in workspaces:
            for file in self.workspaces.diff(workspace.workspace_path, workspace.base_revision):
                files.append(file.model_copy(update={"folder_id": workspace.folder_id, "folder_name": workspace.folder_name}))
        return files

    def review_file_action(
        self, workspace: TaskWorkspace, path: str, action: str, review_version: str | None = None,
    ) -> None:
        self.workspaces.review_file_action(
            workspace.workspace_path, path, action, base_revision=workspace.base_revision, expected_version=review_version,
        )

    def git_states(self, workspaces: list[TaskWorkspace]) -> list[GitState]:
        return [
            self.workspaces.git_state(workspace.source_path, workspace.workspace_path).model_copy(
                update={"folder_id": workspace.folder_id, "folder_name": workspace.folder_name}
            )
            for workspace in workspaces
        ]

    def commit(
        self,
        workspaces: list[TaskWorkspace],
        message: str,
        policy: CheckPolicy | None = None,
    ) -> list[GitState]:
        if policy is not None and policy.read_only:
            raise WorkspaceError("This task is read-only and cannot commit changes")
        repositories = [workspace for workspace in workspaces if is_git_workspace(workspace)]
        # A missing author identity would fail every repository; ask for it
        # before touching any of them rather than after a rolled-back attempt.
        for workspace in repositories:
            self.workspaces.check_git_identity(workspace.workspace_path)
            self.workspaces.check_no_operation_in_progress(workspace.workspace_path)
        states: list[GitState] = []
        recorded: list[tuple[TaskWorkspace, RecordedCommit]] = []
        try:
            for workspace in repositories:
                state = self.workspaces.git_state(workspace.source_path, workspace.workspace_path, policy)
                if state.dirty:
                    if state.revision is None:
                        raise WorkspaceError("This task repository has no commit to checkpoint")
                    state = self.workspaces.commit(
                        workspace.workspace_path, message, policy, workspace_kind=workspace.workspace_kind,
                        on_recorded=lambda record, ws=workspace: recorded.append((ws, record)),
                    )
                states.append(state.model_copy(update={"folder_id": workspace.folder_id, "folder_name": workspace.folder_name}))
            return states
        except Exception as exc:
            failures = self._rollback_commits(recorded, exc)
            if failures:
                raise WorkspaceError(
                    "Some repository commits could not be restored; open the task workspaces to recover them: "
                    + "; ".join(failures)
                ) from exc
            reason = str(exc).strip()[:4_000]
            raise WorkspaceError(
                "No repositories were committed"
                + (f": {reason}" if reason else "")
                + ". All task changes remain available to retry."
            ) from exc

    def apply(
        self, session_id: str, workspaces: list[TaskWorkspace], review_versions: dict[str, str] | None = None,
    ) -> list[str]:
        """Preflight every folder before mutating any source folder."""
        with self._lock:
            plans = [
                self.workspaces.preflight_apply(
                    self._key(session_id, workspace.folder_id),
                    workspace.source_path,
                    workspace.workspace_path,
                    workspace.base_revision,
                )
                for workspace in workspaces
            ]
            if review_versions is not None:
                # A formerly clean folder has no row in the reviewed list.
                for workspace, plan in zip(workspaces, plans, strict=True):
                    version = review_versions.get(workspace.folder_id)
                    if plan.has_changes or version is not None:
                        self.workspaces.check_review(Path(workspace.workspace_path), workspace.base_revision, version or "")
            applied: list[str] = []
            rollback: list[tuple[TaskWorkspace, ApplyPlan]] = []
            try:
                for workspace, plan in zip(workspaces, plans, strict=True):
                    if plan.kind == WorkspaceKind.local_copy and plan.has_changes:
                        rollback.append((workspace, plan))
                    self.workspaces.apply_checked(
                        workspace.source_path,
                        workspace.workspace_path,
                        plan,
                    )
                    if plan.kind == WorkspaceKind.git_worktree and plan.has_changes:
                        rollback.append((workspace, plan))
                    if plan.has_changes:
                        applied.append(workspace.folder_name)
                return applied
            except Exception as exc:
                failures = self._rollback_handoffs(rollback)
                if failures:
                    raise WorkspaceError(
                        "Handoff failed and some source folders could not be restored; recover them from the task workspaces: "
                        + "; ".join(failures)
                    ) from exc
                raise WorkspaceError(
                    "Handoff failed before completion. Every source folder was restored; the task changes remain available to retry."
                ) from exc

    def cleanup(self, session_id: str, workspaces: list[TaskWorkspace], *, keep_recovery: bool = True) -> None:
        with self._lock:
            failures: list[str] = []
            for workspace in reversed(workspaces):
                try:
                    self._cleanup_one(session_id, workspace, keep_recovery=keep_recovery)
                except WorkspaceError as exc:
                    failures.append(f"{workspace.folder_name}: {exc}")
            self.ports.release(session_id)
            if failures:
                raise WorkspaceError("; ".join(failures))
            self.workspaces.prune_task_root(session_id)

    def _cleanup_one(self, session_id: str, workspace: TaskWorkspace, *, keep_recovery: bool = True) -> None:
        self.workspaces.cleanup(
            self._key(session_id, workspace.folder_id),
            workspace.source_path,
            workspace.workspace_path,
            workspace.workspace_kind,
            workspace.base_revision,
            keep_recovery=keep_recovery,
        )

    def _rollback_commits(self, recorded: list[tuple[TaskWorkspace, RecordedCommit]], cause: Exception) -> list[str]:
        failures: list[str] = []
        for workspace, record in reversed(recorded):
            if isinstance(cause, UnsafeGitMetadata) and record.common_dir == cause.common_dir:
                failures.append(f"{workspace.folder_name}: {cause}")
                continue
            try:
                self.workspaces.rollback_commit(workspace.workspace_path, record)
            except WorkspaceError as exc:
                failures.append(f"{workspace.folder_name}: {exc}")
        return failures

    def _rollback_handoffs(self, attempts: list[tuple[TaskWorkspace, ApplyPlan]]) -> list[str]:
        failures: list[str] = []
        for workspace, plan in reversed(attempts):
            try:
                self.workspaces.rollback_checked(
                    workspace.source_path,
                    workspace.workspace_path,
                    plan,
                )
            except WorkspaceError as exc:
                failures.append(f"{workspace.folder_name}: {exc}")
        return failures

    def _task_workspace(
        self,
        session_id: str,
        project_name: str,
        folder: ProjectFolder,
        prepared: PreparedWorkspace,
        base_branch: str | None = None,
        task_branch: str | None = None,
        *, deleted: Callable[[], bool] = lambda: False,
        fork_branches: ExitStack | None = None,
    ) -> TaskWorkspace:
        branch = None
        branch_created = False
        reused_head = None
        try:
            if prepared.kind == WorkspaceKind.git_worktree:
                branch = task_branch or self._task_branch(project_name, session_id)
                if fork_branches is not None:
                    self._create_fork_branch(prepared, branch, fork_branches)
                    branch_created = True
                elif task_branch:
                    reused_head = switch_to_task_branch(git=self.workspaces.git, folder=prepared.workspace_path, name=branch)
                    branch_created = reused_head is None
                else:
                    self.workspaces.create_branch(str(prepared.workspace_path), branch)
                    branch_created = True
            resolved_base_branch = base_branch or folder.base_branch
            if prepared.kind == WorkspaceKind.git_worktree and not resolved_base_branch:
                resolved_base_branch = self.workspaces.inspect(str(prepared.source_path)).branch
            return TaskWorkspace(
                folder_id=folder.id,
                folder_name=folder.name,
                source_path=str(prepared.source_path),
                workspace_path=str(prepared.workspace_path),
                workspace_kind=prepared.kind,
                repository_root=str(prepared.repository_root) if prepared.repository_root else None,
                base_revision=reused_head or prepared.base_revision,
                base_branch=resolved_base_branch,
                task_branch=branch,
                reused_task_branch=reused_head is not None,
                source_dirty=prepared.source_dirty,
            )
        except Exception:
            self.workspaces.cleanup(
                self._key(session_id, folder.id),
                str(prepared.source_path),
                str(prepared.workspace_path),
                prepared.kind,
                prepared.base_revision,
                keep_recovery=fork_branches is None and not deleted(),
            )
            if task_branch and branch_created and prepared.base_revision:
                self.workspaces.git.run(
                    prepared.source_path, "update-ref", "-d", f"refs/heads/{task_branch}",
                    prepared.base_revision, check=False,
                )
            raise

    def _create_fork_branch(self, prepared: PreparedWorkspace, branch: str, rollback: ExitStack) -> None:
        # The parent may have committed since its review baseline. Pin the
        # detached fork's actual HEAD before claiming the new ref.
        git = self.workspaces.git
        revision = git.run(prepared.workspace_path, "rev-parse", "--verify", "HEAD").stdout.strip()
        ref = f"refs/heads/{branch}"
        git.run(prepared.workspace_path, "update-ref", "--no-deref", ref, revision, "")
        rollback.callback(git.run, prepared.source_path, "update-ref", "--no-deref", "-d", ref, revision, check=False)
        git.run(prepared.workspace_path, "switch", "--no-guess", branch)

    @staticmethod
    def _key(session_id: str, folder_id: str) -> str:
        return f"{session_id}/{folder_id}"

    @staticmethod
    def _task_branch(project_name: str, session_id: str) -> str:
        slug = "-".join("".join(character.lower() if character.isalnum() else " " for character in project_name).split())
        return f"cowork/{slug[:48] or 'project'}/{session_id[:12]}"
