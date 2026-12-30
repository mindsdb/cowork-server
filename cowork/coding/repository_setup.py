from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from cowork.coding.contracts import DiffFile, WorkspaceInspection
from cowork.coding.git_transport import validate_git_source
from cowork.coding.integrations import GitPushCredentials
from cowork.coding.project_models import CodeProject, RepositoryResource
from cowork.coding.repository_setup_models import ProjectBranch, RepositoryStatus, TaskRepositorySetup
from cowork.coding.workspace import WorkspaceError, WorkspaceManager

LOCAL_BRANCHES = "refs/heads/"
#: The remote whose branches a bare name reaches: WorkspaceManager.branch_revision
#: looks for a name in the checkout, then on ``origin``, and on no other remote.
BASE_REMOTE = "origin"
REMOTE_BRANCHES = f"refs/remotes/{BASE_REMOTE}/"
LIST_REMOTE_TIMEOUT_SECONDS = 20


def task_project(
    project: CodeProject, setup: TaskRepositorySetup, resource_ids: list[str] | None,
    *, local_computer_id: str | None = None,
) -> CodeProject:
    """Validate scope before any task records or worktrees are created."""
    selected = (
        set(resource_ids)
        if resource_ids is not None
        else {item.id for item in project.resources}
    )
    repositories = {
        item.id
        for item in project.resources
        if isinstance(item, RepositoryResource) and item.id in selected
    }
    if set(setup.base_branches) - repositories:
        raise WorkspaceError(
            "Branch choices must refer to repositories included in this task"
        )
    if not repositories and (setup.branch or setup.include_local_changes):
        raise WorkspaceError(
            "Include a repository to choose a task branch or local changes"
        )
    resources = []
    for item in project.resources:
        updates = {}
        if item.id in setup.base_branches:
            updates["default_branch"] = setup.base_branches[item.id]
        if (
            local_computer_id is not None
            and item.id in selected
            and isinstance(item, RepositoryResource)
            and item.local_path
            and item.computer_id is None
        ):
            # A locally added Git repo with an origin remains portable in the
            # project. Bind only this local task's snapshot so runtime routing
            # preserves the checkout whose branches/changes the user inspected.
            updates["computer_id"] = local_computer_id
        resources.append(item.model_copy(update=updates))
    return CodeProject.model_validate(
        {
            **project.model_dump(),
            "resources": resources,
        }
    )


def inspect_repository_checkout(workspaces: WorkspaceManager, path: Path) -> WorkspaceInspection:
    inspection = workspaces.inspect(str(path))
    if (
        not inspection.is_git
        or Path(inspection.repository_root or path).resolve() != path.resolve()
    ):
        raise WorkspaceError(
            "This is no longer the selected Git checkout. Re-add the repository in Project settings"
        )
    return inspection


class RepositorySetupService:
    """Read local checkout state without fetching, switching branches or touching its index."""

    def __init__(self, workspaces: WorkspaceManager, computer_id: str):
        self.workspaces = workspaces
        self.computer_id = computer_id

    def _path(self, resource: RepositoryResource) -> Path | None:
        if not resource.local_path or resource.computer_id not in {
            None,
            self.computer_id,
        }:
            return None
        return Path(resource.local_path).expanduser()

    def status(self, project: CodeProject) -> list[RepositoryStatus]:
        result = []
        for resource in project.resources:
            if not isinstance(resource, RepositoryResource):
                continue
            item = RepositoryStatus(resource_id=resource.id)
            path = self._path(resource)
            if path is None or (not path.is_dir() and resource.source_url):
                item.branches = (
                    [resource.default_branch] if resource.default_branch else []
                )
                item.detail = (
                    "Downloaded when the task starts"
                    if resource.source_url
                    else "On another computer"
                )
            else:
                try:
                    inspection = inspect_repository_checkout(self.workspaces, path)
                    item.local = True
                    item.branch = inspection.branch
                    root = Path(inspection.repository_root or path)
                    item.branches = [short for _, short in self._checkout_refs(root)]
                    changes = self.workspaces.source_change_paths(root)
                    item.changes = changes[:250]
                    item.change_count = len(changes)
                    if not inspection.revision:
                        item.detail = "No commits yet — this folder will be copied"
                except WorkspaceError as exc:
                    item.available = False
                    item.detail = str(exc)
            result.append(item)
        return result

    def diff(self, project: CodeProject, resource_id: str) -> list[DiffFile]:
        resource = next(
            (item for item in project.resources if item.id == resource_id), None
        )
        if not isinstance(resource, RepositoryResource):
            raise WorkspaceError("Choose a repository in this project")
        path = self._path(resource)
        if path is None:
            raise WorkspaceError(
                "Local changes can only be reviewed on their original computer"
            )
        inspection = inspect_repository_checkout(self.workspaces, path)
        if not inspection.revision:
            raise WorkspaceError(
                "This repository has no commits yet. Review its files in the original folder"
            )
        return self.workspaces.diff(str(path), inspection.revision)

    def _checkout_refs(self, root: Path) -> list[tuple[str, str]]:
        """Each branch of the checkout and its remotes, as its full ref and
        Git's short name. A remote's ``HEAD`` only points at one of its
        branches, and Git shortens ``origin/HEAD`` to ``origin``, so it is
        left out by its full ref."""
        refs = self.workspaces.git.run(
            root, "for-each-ref", "--format=%(refname) %(refname:short)", "refs/heads", "refs/remotes",
        ).stdout.splitlines()
        return [
            (name, short) for name, _, short in (ref.partition(" ") for ref in refs)
            if name.startswith(LOCAL_BRANCHES) or not name.endswith("/HEAD")
        ]

    def _source_branches(self, source_url: str, environment: dict[str, str] | None = None) -> list[str]:
        """The branches the repository's own remote has now, by name."""
        result = self.workspaces.git.run(
            self.workspaces.root, "ls-remote", "--heads", validate_git_source(source_url),
            environment=environment, timeout=LIST_REMOTE_TIMEOUT_SECONDS,
        )
        return sorted({
            line.split("\t", 1)[1].removeprefix(LOCAL_BRANCHES)
            for line in result.stdout.splitlines()
            if f"\t{LOCAL_BRANCHES}" in line
        })

    def _checkout(self, resource: RepositoryResource) -> Path | None:
        """The repository's checkout on this computer, or None when its
        branches can only come from its remote."""
        path = self._path(resource)
        if path is not None and path.is_dir():
            inspect_repository_checkout(self.workspaces, path)
            return path
        if not resource.source_url:
            raise WorkspaceError("This repository is unavailable on this computer")
        return None

    def branches(self, project: CodeProject, resource_id: str) -> list[str]:
        resource = next(
            (item for item in project.resources if item.id == resource_id), None
        )
        if not isinstance(resource, RepositoryResource):
            raise WorkspaceError("Choose a repository in this project")
        checkout = self._checkout(resource)
        if checkout is not None:
            return [short for _, short in self._checkout_refs(checkout)]
        return self._source_branches(resource.source_url)

    def base_branches(
        self, resource: RepositoryResource, *, clone_credentials: Callable[[], GitPushCredentials | None],
    ) -> list[ProjectBranch]:
        """The branches a repository's base branch can name, once each, for a
        row that need not be saved in a project.

        A checkout answers from its own refs, with no fetch: its branches and
        ``origin``'s as last fetched, where a name both have is one branch. A
        branch on another remote is left out, since a start can't find it by
        its bare name. With no checkout here the source answers, through the
        account ``clone_credentials`` gives when the row clones through one."""
        checkout = self._checkout(resource)
        if checkout is None:
            credentials = clone_credentials()
            names = (
                self._source_branches(credentials.remote_url, credentials.environment)
                if credentials else self._source_branches(resource.source_url)
            )
            return [ProjectBranch(name=name) for name in names]
        branches: dict[str, ProjectBranch] = {}
        for ref, _ in self._checkout_refs(checkout):
            if ref.startswith(LOCAL_BRANCHES):
                name = ref.removeprefix(LOCAL_BRANCHES)
                branches.setdefault(name, ProjectBranch(name=name)).local = True
            elif ref.startswith(REMOTE_BRANCHES):
                name = ref.removeprefix(REMOTE_BRANCHES)
                branches.setdefault(name, ProjectBranch(name=name)).remote = BASE_REMOTE
        return [branches[name] for name in sorted(branches)]
