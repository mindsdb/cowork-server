from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

from cowork.coding.control_errors import StaleProjectSettings
from cowork.coding.git_transport import validate_git_source
from cowork.coding.local_copy import force_remove
from cowork.coding.processes import terminate_descendants
from cowork.coding.project_models import (
    CodeProject,
    LocalFolderResource,
    ProjectCreateRequest,
    ProjectFolder,
    ProjectPage,
    ProjectResource,
    ProjectUpdateRequest,
    RepositoryClone,
    RepositoryResource,
    repository_connections,
    same_repository,
)
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.workspace import WorkspaceError, WorkspaceManager, git_timed_out

if TYPE_CHECKING:
    from cowork.coding.contracts import WorkspaceInspection
    from cowork.coding.integrations import GitPushCredentials

logger = logging.getLogger(__name__)

# A clone of a large repository on a slow link takes minutes. The window waits
# on the request, so the bound stays finite.
CLONE_TIMEOUT_SECONDS = 900
# How long an existing checkout's update may wait for its remote. The user waits
# on it, and the checkout works without it.
UPDATE_TIMEOUT_SECONDS = 30

# A temporary clone dated earlier than this belongs to no running clone, since
# Git's timeout ends every clone sooner. The margin covers the clone's own
# start and cleanup.
_ABANDONED_CLONE_SECONDS = CLONE_TIMEOUT_SECONDS + 300

# Where Git writes a clone before it is renamed into place:
# ``.<name>.cowork-clone-<unix seconds>-<8 hex>``.
_TEMPORARY_CLONE = re.compile(r"\..+\.cowork-clone-(?P<started>[0-9]+)-[0-9a-f]{8}")

# The longest folder name macOS, Windows and Linux file systems take.
_MAX_FOLDER_NAME_BYTES = 255

# Characters no folder name may hold: control characters, the ones Windows
# refuses in a name, and lone surrogates, which no file system can encode.
_UNSAFE_FOLDER_NAME = re.compile(r'[\x00-\x1f\x7f<>:"|?*\ud800-\udfff]')

# The longest display name a repository row takes; its path keeps the whole name.
_ROW_NAME_MAX_LENGTH = 120

# The message of every log line that says a reused checkout was not updated.
# Its ``reason`` says why.
_KEPT_CHECKOUT = "Kept a reused checkout as it was"


def clone_folder_name(*, source_url: str) -> str:
    """The folder name ``git clone`` gives a repository: the last part of the
    URL or path after any ``/``, ``\\`` or ``:``, without a ``.git`` suffix.
    A path to a ``.git`` folder names the folder that holds it.

    Only a name that stays one new folder inside the picked one passes: not
    empty, ``.`` or ``..``, no leading ``-``, none of _UNSAFE_FOLDER_NAME's
    characters, and at most 255 UTF-8 bytes. A leading dot is allowed.
    """
    location = source_url.strip().rstrip("/\\")
    if location.endswith(("/.git", "\\.git")):
        location = location[:-5].rstrip("/\\")
    # Git strips the suffix only as written, so ``App.GIT`` keeps its name.
    name = re.split(r"[/\\:]", location)[-1].removesuffix(".git")
    if (
        name in {"", ".", ".."}
        or name.startswith("-")
        or _UNSAFE_FOLDER_NAME.search(name)
        or len(name.encode("utf-8")) > _MAX_FOLDER_NAME_BYTES
    ):
        raise WorkspaceError("Cowork can't name a folder after this repository URL")
    return name


class _ExistingCheckout(NamedTuple):
    """A checkout of the requested repository already at the clone's target:
    its row, and the inspection the row came from."""

    row: RepositoryResource
    inspection: WorkspaceInspection


class _CloneProcess(Protocol):
    """What stopping a clone uses of Git's process."""

    pid: int

    def poll(self) -> int | None: ...

    def kill(self) -> None: ...


@dataclass
class _RunningClone:
    """A clone in progress, as its stop route finds it. _CLONES_LOCK guards
    every field."""

    process: _CloneProcess | None = None
    stopped: bool = False
    # Git has ended, so a stop can no longer change the clone's outcome.
    settled: bool = False

    def started(self, process: _CloneProcess) -> None:
        """Record Git's process, and end it at once if a stop came first."""
        with _CLONES_LOCK:
            self.process = process
            stopped = self.stopped
        if stopped:
            _kill_clone(process=process)

    def settle(self) -> bool:
        """Close the clone to stops, and say whether one came first."""
        with _CLONES_LOCK:
            self.settled = True
            return self.stopped


# Clones running in this process, by request id, for the stop route.
_CLONES_LOCK = threading.Lock()
_RUNNING_CLONES: dict[str, _RunningClone] = {}


def stop_clone(*, clone_id: str) -> bool:
    """Stop the clone running under ``clone_id``. True when one was running
    and is now being stopped; False when none was, or Git had already
    finished it."""
    with _CLONES_LOCK:
        clone = _RUNNING_CLONES.get(clone_id)
        if clone is None or clone.settled:
            return False
        clone.stopped = True
        process = clone.process
    if process is not None:
        _kill_clone(process=process)
    return True


def _kill_clone(*, process: _CloneProcess) -> None:
    """End Git and the helpers it started. A helper such as
    ``git-remote-https`` holds Git's output pipes and keeps downloading after
    Git alone dies, so the clone's request would wait for the transfer."""
    if process.poll() is None:
        terminate_descendants(process.pid)
    process.kill()


def _temporary_clone_path(*, parent: Path, name: str) -> Path:
    """A hidden sibling for Git to clone into, its name dated so a later clone
    can tell an abandoned one. The repository name is cut so the whole fits
    one folder name."""
    suffix = f".cowork-clone-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    room = _MAX_FOLDER_NAME_BYTES - len(".") - len(suffix)
    return parent / f".{name.encode('utf-8')[:room].decode('utf-8', 'ignore')}{suffix}"


def _remove_temporary_clone(*, path: Path) -> None:
    force_remove(path)
    if path.exists() or path.is_symlink():
        logger.warning(
            "Could not remove the temporary clone %s", path,
            extra={"event": "coding_clone_folder_left_behind"},
        )


def _remove_abandoned_clones(*, parent: Path) -> None:
    """Remove the temporary clones in ``parent`` that a quit or a crash
    interrupted. A clone another process is still running is newer than
    _ABANDONED_CLONE_SECONDS, so it stays."""
    cutoff = time.time() - _ABANDONED_CLONE_SECONDS
    try:
        with os.scandir(parent) as entries:
            abandoned = [
                Path(entry.path) for entry in entries
                if (match := _TEMPORARY_CLONE.fullmatch(entry.name))
                and int(match["started"]) < cutoff
                and entry.is_dir(follow_symlinks=False)
            ]
    except OSError as exc:
        logger.warning(
            "Could not look for interrupted clones in %s: %s", parent, exc,
            extra={"event": "coding_clone_folder_left_behind"},
        )
        return
    for path in abandoned:
        _remove_temporary_clone(path=path)


class CodeProjectService:
    """Own project lifecycle and folder validity independently of coding agents."""

    def __init__(
        self,
        root: Path,
        store: CodeProjectStore | None = None,
        workspaces: WorkspaceManager | None = None,
        validator: Callable[[CodeProject, CodeProject | None], None] | None = None,
        computer_id: str = "local",
    ) -> None:
        self.store = store or CodeProjectStore(root, computer_id)
        self.workspaces = workspaces or WorkspaceManager(root)
        #: Refuses a project's configuration, given it and the saved project it replaces, None for a new one.
        self.validator = validator
        self.computer_id = computer_id

    def list(self) -> ProjectPage:
        return ProjectPage(items=self.store.list())

    def get(self, project_id: str) -> CodeProject:
        return self.store.get(project_id)

    def create(self, request: ProjectCreateRequest) -> CodeProject:
        resources = request.resources or self._resources_from_folders(request.folders or [])
        project = CodeProject(
            id=str(uuid.uuid4()),
            name=self._name(request.name),
            resources=resources,
            connections=request.connections,
            environment=request.environment,
            skill_sources=request.skill_sources,
            default_engine_id=request.default_engine_id,
            default_model=request.default_model,
            default_reasoning_effort=request.default_reasoning_effort,
            permission_mode=request.permission_mode,
            default_workspace_mode=request.default_workspace_mode,
        )
        return self.store.create(self._validated(project))

    def update(self, project_id: str, request: ProjectUpdateRequest) -> CodeProject:
        def apply(project: CodeProject) -> None:
            if request.expected_settings_revision is not None and request.expected_settings_revision != project.settings_revision:
                raise StaleProjectSettings()
            values = {name: getattr(request, name) for name in request.model_fields_set - {"expected_settings_revision"}}
            if values.get("folders") is not None:
                values["resources"] = self._resources_from_folders(values.pop("folders"), project.resources)
            if values.get("name") is not None:
                values["name"] = self._name(values["name"])
            if request.resources is not None:
                previous = {item.id: item for item in project.resources if isinstance(item, RepositoryResource)}
                resources = []
                for resource in request.resources:
                    if isinstance(resource, RepositoryResource) and resource.id in previous:
                        changes = resource.model_dump(exclude_unset=True)
                        # The resource list replaces each row, so an omitted account or remote is cleared.
                        changes.update(connector_name=resource.connector_name, source_url=resource.source_url)
                        auth = previous[resource.id].clone_preference_after(changes, replacement=True)
                        resource = resource.model_copy(update=auth)
                    resources.append(resource)
                values["resources"] = resources
                if "connections" not in values:
                    values["connections"] = repository_connections(resources, project.connections, project.resources)
            updated = CodeProject.model_validate({**project.model_dump(), **values})
            if "resources" in values:
                updated = self._normalize(updated)
            if self.validator:
                self.validator(updated, project)
            for name in values:
                setattr(project, name, getattr(updated, name))

        return self.store.update(project_id, apply)

    def delete(self, project_id: str, has_tasks: bool) -> None:
        if has_tasks:
            raise WorkspaceError("Remove this project's coding tasks before removing its Code setup")
        self.store.delete(project_id)

    def inspect_folders(self, project_id: str):
        project = self.get(project_id)
        result = []
        resources = {resource.id: resource for resource in project.resources}
        for folder in project.folders:
            resource = resources[folder.id]
            if isinstance(resource, RepositoryResource) and not resource.local_path:
                result.append({
                    "folder": folder,
                    "inspection": {
                        "path": resource.source_url or resource.name,
                        "exists": True,
                        "is_directory": True,
                        "is_git": True,
                        "dirty": False,
                    },
                    "base_branch_available": True,
                })
                continue
            inspection = self.workspaces.inspect(folder.path)
            base_branch_available = True
            if inspection.is_git and folder.base_branch:
                root = Path(inspection.repository_root or inspection.path)
                base_branch_available = self.workspaces.branch_revision(root, folder.base_branch) is not None
            result.append({
                "folder": folder,
                "inspection": inspection,
                "base_branch_available": base_branch_available,
            })
        return result

    def resolve_local_resource(self, folder: ProjectFolder) -> ProjectResource:
        """Classify a user-selected path without making the renderer Git-aware."""
        return self._resources_from_folders([folder])[0]

    def clone_repository(
        self, *, request: RepositoryClone, credentials: GitPushCredentials | None = None,
    ) -> ProjectResource:
        """Clone a repository into a new folder inside the one the user picked,
        and return its row with the checkout's path and branch.

        The new folder is ``<parent>/<repository name>``. When that folder is
        already a checkout of the same repository, its row is the answer, and
        ``update_existing`` first brings its default branch up to date
        (``_update_checkout``). Any other folder there is refused, so a clone never writes into the user's
        files. Git writes into a hidden sibling first, and only a finished
        checkout is renamed into place, so a failed or stopped clone removes
        what it wrote. A clone that a quit or a crash interrupted leaves its
        hidden sibling behind, and the next clone into the same folder removes
        it. ``stop_clone`` stops a running clone by the request's id.
        """
        try:
            picked = Path(request.parent_path).expanduser()
            parent = picked.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError("Choose an available local folder") from exc
        # A relative path would name a folder inside the server's own.
        if not picked.is_absolute() or not parent.is_dir():
            raise WorkspaceError("Choose an available local folder")
        name = clone_folder_name(source_url=request.source_url)
        target = parent / name
        source_url = credentials.remote_url if credentials else request.source_url
        try:
            validate_git_source(source_url)
        except ValueError as exc:
            raise WorkspaceError(str(exc)) from exc
        if target.exists() or target.is_symlink():
            existing = self._existing_checkout(
                clone_id=request.id, target=target, sources=(request.source_url, source_url),
            )
            if existing is None:
                raise WorkspaceError(f"{target} already exists. Choose another folder")
            if request.update_existing:
                self._update_checkout(target=target, inspection=existing.inspection, credentials=credentials)
            return existing.row
        with _CLONES_LOCK:
            if request.id in _RUNNING_CLONES:
                raise WorkspaceError(f"Cowork is already cloning {name}.")
            clone = _RUNNING_CLONES[request.id] = _RunningClone()
        temporary = _temporary_clone_path(parent=parent, name=name)
        try:
            _remove_abandoned_clones(parent=parent)
            self._clone_into(
                clone=clone, source_url=source_url, credentials=credentials, temporary=temporary, target=target,
            )
        finally:
            with _CLONES_LOCK:
                del _RUNNING_CLONES[request.id]
            _remove_temporary_clone(path=temporary)
        return self._checkout_row(clone_id=request.id, target=target, inspection=self.workspaces.inspect(str(target)))

    def _clone_into(
        self, *, clone: _RunningClone, source_url: str, credentials: GitPushCredentials | None,
        temporary: Path, target: Path,
    ) -> None:
        """Clone ``source_url`` into ``temporary``, then rename the finished
        checkout to ``target``."""
        name = target.name
        try:
            result = self.workspaces.git.run(
                temporary.parent, "clone", "--quiet", "--", source_url, str(temporary),
                check=False,
                environment=credentials.environment if credentials else None,
                timeout=CLONE_TIMEOUT_SECONDS,
                started=clone.started,
            )
        except WorkspaceError as exc:
            if clone.settle():
                raise WorkspaceError(f"Stopped cloning {name}.") from exc
            if git_timed_out(error=exc):
                raise WorkspaceError(
                    f"Cloning {name} took longer than {CLONE_TIMEOUT_SECONDS // 60} minutes.",
                ) from exc
            raise
        if clone.settle():
            raise WorkspaceError(f"Stopped cloning {name}.")
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "Git clone failed").strip()
            raise WorkspaceError(f"Could not clone {name}: {detail[:2_000]}")
        # A folder may have appeared there while Git ran.
        if target.exists() or target.is_symlink():
            raise WorkspaceError(f"{target} already exists. Choose another folder")
        try:
            temporary.rename(target)
        except OSError as exc:
            if target.exists() or target.is_symlink():
                raise WorkspaceError(f"{target} already exists. Choose another folder") from exc
            raise WorkspaceError(f"Could not move the clone into {target}: {exc.strerror or exc}") from exc

    def _existing_checkout(
        self, *, clone_id: str, target: Path, sources: tuple[str, ...],
    ) -> _ExistingCheckout | None:
        """The row and inspection of the checkout at ``target`` when
        ``target`` is a Git checkout's own folder and its ``origin`` names one
        of ``sources``; None for any other folder."""
        if target.is_symlink() or not target.is_dir():
            return None
        try:
            inspection = self.workspaces.inspect(str(target))
            if not inspection.is_git or inspection.repository_root != str(target.resolve()):
                return None
            row = self._checkout_row(clone_id=clone_id, target=target, inspection=inspection)
        except (ValueError, WorkspaceError):
            # A checkout Git can't read, or whose origin no row takes, such as
            # an HTTP remote, is not the requested repository.
            return None
        if not isinstance(row, RepositoryResource) or not row.source_url:
            return None
        if any(same_repository(first=row.source_url, second=source) for source in sources):
            return _ExistingCheckout(row=row, inspection=inspection)
        return None

    def _update_checkout(
        self, *, target: Path, inspection: WorkspaceInspection, credentials: GitPushCredentials | None,
    ) -> None:
        """Fast-forward the checkout's default branch to its ``origin``.

        ``inspection`` is the checkout as ``_existing_checkout`` read it. A
        checkout with local changes, a detached HEAD, another branch checked
        out or no ``origin/HEAD`` stays as it is. On the default branch, a
        fetch first moves ``refs/remotes/origin/<branch>``. The merge then
        moves the branch and its files only when the branch has no commit of
        its own and no file Git ignores is in the way. Otherwise the branch
        and its files stay as they are, but the remote branch has still moved.
        A checkout whose ``origin`` can't be reached within
        UPDATE_TIMEOUT_SECONDS also stays as it is, so a reused checkout still
        answers offline.
        """
        git = self.workspaces.git
        try:
            head = git.run(target, "symbolic-ref", "-q", "refs/remotes/origin/HEAD", check=False).stdout.strip()
            if inspection.dirty or inspection.branch is None or head != f"refs/remotes/origin/{inspection.branch}":
                logger.info(_KEPT_CHECKOUT, extra={
                    "event": "coding_checkout_update_kept", "reason": "not_on_clean_default_branch",
                })
                return
            git.run(
                target, "fetch", "--quiet", "--no-tags", "origin", f"+refs/heads/{inspection.branch}:{head}",
                environment=credentials.environment if credentials else None, timeout=UPDATE_TIMEOUT_SECONDS,
                # A run that hands out its process also ends the helpers Git
                # started, such as git-remote-https, when it times out.
                started=lambda _process: None,
            )
            git.run(target, "merge", "--quiet", "--ff-only", "--no-overwrite-ignore", head)
        except WorkspaceError as exc:
            logger.warning(_KEPT_CHECKOUT, extra={
                "event": "coding_checkout_update_kept",
                "reason": "timed_out" if git_timed_out(error=exc) else "git_failed",
                "error_type": type(exc).__name__,
            })

    def _checkout_row(self, *, clone_id: str, target: Path, inspection: WorkspaceInspection) -> ProjectResource:
        """The repository row of the checkout at ``target``, on the branch its
        HEAD names. A detached HEAD or a repository with no commit has none."""
        branch = inspection.branch if inspection.revision else None
        return self.resolve_local_resource(ProjectFolder(
            id=clone_id, name=target.name[:_ROW_NAME_MAX_LENGTH], path=str(target), base_branch=branch,
        ))

    def _normalize(self, project: CodeProject) -> CodeProject:
        normalized: list[ProjectResource] = []
        seen: set[str] = set()
        seen_repositories: set[str] = set()
        for resource in project.resources:
            raw_path = resource.local_path if isinstance(resource, RepositoryResource) else resource.path
            if not raw_path or resource.computer_id not in {None, self.computer_id}:
                normalized.append(resource)
                continue
            inspection = self.workspaces.inspect(raw_path)
            if not inspection.exists or not inspection.is_directory:
                raise WorkspaceError(f"Folder is unavailable: {raw_path}")
            path = str(Path(inspection.path).resolve())
            key = (resource.source_url or path).casefold() if isinstance(resource, RepositoryResource) else path.casefold()
            if key in seen:
                raise WorkspaceError("The same project resource cannot be added twice")
            seen.add(key)
            if isinstance(resource, RepositoryResource):
                if inspection.is_git:
                    repository = str(
                        Path(inspection.repository_root or inspection.path).resolve()
                    ).casefold()
                    if repository in seen_repositories:
                        raise WorkspaceError(
                            "A Git repository can only be added once; choose the repository root"
                        )
                    seen_repositories.add(repository)
                normalized.append(resource.model_copy(update={"local_path": path}))
            else:
                normalized.append(resource.model_copy(update={"path": path}))
        return CodeProject.model_validate({
            **project.model_dump(mode="python"),
            "resources": normalized,
        })

    def _validated(self, project: CodeProject) -> CodeProject:
        normalized = self._normalize(project)
        if self.validator:
            self.validator(normalized, None)
        return normalized

    @staticmethod
    def _name(value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("Code Project name cannot be empty")
        return normalized[:255]

    def _resources_from_folders(
        self,
        folders: list[ProjectFolder],
        existing: list[ProjectResource] | None = None,
    ) -> list[ProjectResource]:
        existing_by_id = {resource.id: resource for resource in existing or []}
        resources: list[ProjectResource] = []
        seen_repositories: set[str] = set()
        for folder in folders:
            current = existing_by_id.get(folder.id)
            inspection = self.workspaces.inspect(folder.path)
            if inspection.is_git:
                root = Path(inspection.repository_root or inspection.path)
                repository = str(root.resolve()).casefold()
                if repository in seen_repositories:
                    raise WorkspaceError(
                        "A Git repository can only be added once; choose the repository root"
                    )
                seen_repositories.add(repository)
                remote = self.workspaces.git.run(root, "config", "--get", "remote.origin.url", check=False).stdout.strip() or None
                resources.append(RepositoryResource(
                    id=folder.id,
                    name=folder.name,
                    source_url=remote,
                    local_path=str(root.resolve()),
                    computer_id=None if remote else self.computer_id,
                    default_branch=folder.base_branch,
                    checkout_strategy=current.checkout_strategy if isinstance(current, RepositoryResource) else "worktree",
                    commands=folder.commands,
                ))
            else:
                resources.append(LocalFolderResource(
                    id=folder.id,
                    name=folder.name,
                    path=folder.path,
                    computer_id=current.computer_id if isinstance(current, LocalFolderResource) else self.computer_id,
                    commands=folder.commands,
                ))
        return resources
