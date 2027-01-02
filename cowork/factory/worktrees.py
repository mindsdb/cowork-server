"""Working folders and setup for Factory agents.

Readers get session-owned detached Git worktrees at the work item's branch
or the selected base. A Project with no repository supplies its own folder.
Writers acquire their branch's linked worktrees through branch_worktrees.
Those folders can outlive their current agent and retain its local edits.

A new worktree gets the gitignored files of the user's checkout that match its
``.worktreeinclude``, chosen by name, and then the Project's setup commands,
run in the environment desktop main sends rather than the sidecar's own. Each
row records when that finished and what setup answered, so a later call
prepares a row that never finished and answers the stored result otherwise.

The project's coordinator works on no work item. It gets a worktree of each
of the project's repositories, detached at its default branch, with no
``.worktreeinclude`` copy and no setup, since it reads code and runs nothing.

Explicit removal moves an idle folder aside for background deletion. Releasing
a reader removes its detached folders. Releasing a writer returns its ports
and makes its branch folders available to the next agent.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pydantic import BaseModel, Field
from sqlmodel import Session, col, select, update

from cowork.coding.contracts import TaskWorkspace, WorkspaceKind, WorkspaceReasonCode
from cowork.coding.engines.codex_config import inside_private_storage
from cowork.coding.project_models import CodeProject, ProjectCommand, RepositoryResource
from cowork.coding.project_workspaces import CommandResult, ProjectCommandRunner
from cowork.coding.workspace import GitRunner, WorkspaceError, WorkspaceManager
from cowork.coding.workspace_key import managed_key
from cowork.factory.branch_names import is_factory_branch_key
from cowork.common.launch_environment import SCRUBBED_PREFIXES
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    cowork_home,
    dir_open,
    dir_unlink,
    is_child_name,
    open_fd,
    opened_subdir_nofollow,
)
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.ask_records import proposal_of
from cowork.factory.events import SessionLaunchingData
from cowork.factory.models import AskRow, FactoryBranchLease, FactoryBranchWorktree, FactoryWorkItemRow, FactoryWorktree, WorktreeKind
from cowork.factory.permission_contracts import AgentFolder
from cowork.factory.session_launches import (
    LaunchSequenceError,
    active_launch,
    active_launch_in_transaction,
    ended_by_user_in_transaction,
    is_sub_session_in_transaction,
    last_launch_state_in_transaction,
    launch_for_sequence,
    stored_projection,
)
from cowork.factory.work_item_contracts import (
    CODE_FIRST_AGENTS, DETACHED_AGENTS, WRITERS, FlowAgent, SubSessionStart, WorkItem, WorkItemRepository, WorkKind,
)
from cowork.factory.work_item_repositories import (
    NoRepositorySelected,
    WorkItemProjectNotFound,
    WorkItemRepositoryError,
    in_place_folder,
    local_project_in_transaction,
    only_repository,
    runs_as_folder,
)
from cowork.factory.work_items import WorkItemNotFound, get_work_item, retired_branch_tips
from cowork.factory.worktree_cleanup import WorktreeRemovals, prune_workspace_parent
from cowork.factory.worktree_folder_settings import folder_at_start
from cowork.factory.worktree_roots import (
    WorktreeFolderError, legacy_root, managed_directory, prepare_managed_root, private_folders, verified_managed_root,
)
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.project_repositories import ProjectRepositoryService

if TYPE_CHECKING:
    from subprocess import CompletedProcess

logger = logging.getLogger(__name__)

#: Work kinds that change code. A work item of one of these kinds that selects
#: no repository of a Project that has some is refused; any other kind, or none,
#: gets an empty private folder.
CODE_WORK_KINDS: frozenset[WorkKind] = frozenset({
    "feature", "small_fix", "debug", "pr_review", "pr_fix", "refactor", "tests", "dependency_update", "security",
})
#: The timeout ``ProjectCommandRunner._run_one`` gives each command. A command
#: that ran this long and failed with no exit code was stopped by it.
#: test_a_setup_command_that_passes_600_seconds_answers_timed_out_with_what_it_printed
#: pins the two together.
SETUP_TIMEOUT_SECONDS = 600
#: One call starts no setup command this many seconds after the call starts,
#: so its Git steps and its ``.worktreeinclude`` copy count too. Desktop main
#: waits 2,700 seconds for prepare and restore (the cowork
#: repository's src/main/factory/worktrees.ts PREPARE_DEADLINE_MS): this budget, one last
#: 600-second command, and Git's time.
SETUP_BUDGET_SECONDS = 1_800
#: The setup output keeps this many characters from its end, where an error usually is.
SETUP_OUTPUT_MAX_CHARS = 32_000
#: The folder a session gets under its workspaces folder when it works on no repository.
PRIVATE_FOLDER_NAME = "private"
_INCLUDE_FILE = ".worktreeinclude"
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
#: The settings fold variable names with ``str.lower()``, so the check folds the same way.
_SCRUBBED_FOLDED = tuple(prefix.lower() for prefix in SCRUBBED_PREFIXES)

RefusalCode = Literal[
    "base_branch_missing", "checkout_failed", "branch_taken", "agent_writes_code", "no_repository_selected",
    "no_remote_repository", "worktrees_folder_project_unavailable", "worktrees_folder_default_unavailable",
    "anton_git_source_unwritable", "anton_port_name_not_supported",
]


class WorktreeRefused(Exception):
    """A request the routes answer with 422, with Git's error when Git gave one."""

    def __init__(self, code: RefusalCode, git: str | None, *, message: str | None = None) -> None:
        super().__init__(f"{code}: {message or git}")
        self.code = code
        self.git = git


class WorktreeLocationUnavailable(WorktreeRefused, OSError):
    """A filesystem refusal whose root identifies the setting responsible for a new launch."""

    def __init__(self, root: Path) -> None:
        super().__init__("checkout_failed", "The recorded worktrees folder is unavailable")
        self.root = root


class WorktreeNotFound(LookupError):
    pass


class SessionNotFound(LookupError):
    pass


class WorktreeEntry(BaseModel):
    #: Null for the Project's own folder, which no call removes.
    worktree_id: str | None
    resource_id: str | None
    path: str
    commit: str | None
    source_dirty: bool
    reused: bool
    uncommitted: list[str] = Field(default_factory=list)


class SetupResult(BaseModel):
    ok: bool
    timed_out: bool
    output: str


class PreparedFolders(BaseModel):
    worktrees: list[WorktreeEntry]
    setup: SetupResult | None
    ports: dict[str, int] = Field(default_factory=dict)


class _Made(BaseModel):
    """A worktree made in this call, before its row is written."""

    position: int
    resource: RepositoryResource
    source_path: str
    path: str
    commit: str
    base_branch: str
    source_dirty: bool


class _Target(NamedTuple):
    """A worktree this call copies into and sets up."""

    row: FactoryWorktree
    resource: RepositoryResource


class _MadeFolder(NamedTuple):
    """A folder a call made, which a refused call removes again."""

    #: The folder's name under the session's folder.
    name: str
    #: The checkout a worktree came from; None for a private folder.
    checkout: str | None
    path: str


class _Checkout(NamedTuple):
    """The repository a restore adds a worktree from."""

    #: The repository's root, as prepare records it.
    root: str
    #: Whether the checkout has uncommitted changes the worktree lacks.
    dirty: bool


@dataclass(frozen=True)
class _RowOwner:
    """What a session's folders belong to: exactly one of a work item's row,
    or the coordinator's project when the session works on no work item.
    ``of_work_item`` and ``of_project`` make one."""

    work_item_id: str | None
    project_id: str | None

    def __post_init__(self) -> None:
        if (self.work_item_id is None) == (self.project_id is None):
            raise ValueError("a session's folders belong to exactly one of a work item or a project")

    @classmethod
    def of_work_item(cls, item: WorkItem) -> _RowOwner:
        return cls(work_item_id=item.id, project_id=None)

    @classmethod
    def of_project(cls, project_id: str) -> _RowOwner:
        return cls(work_item_id=None, project_id=project_id)


#: A prepare's refusal for a session whose folders belong to another owner.
_OTHER_OWNER = "This session already works on another work item or project"


class PlainFolder(NamedTuple):
    """A folder of the Project an agent works in in place: a listed folder or a checkout with no remote, by its
    resource id, or the Project's own folder (``resource_id`` None)."""

    resource_id: str | None
    path: str


class _ProjectFolders(NamedTuple):
    """The Project as Code mode reads it, and the Project's own folder."""

    code: CodeProject
    folder: str

    def remote_repositories(self) -> list[RepositoryResource]:
        """The Project's repositories Factory can branch in, in the Project's order: every one but a checkout
        with no remote, which is a plain folder of the Project."""
        return [resource for resource in _repositories(self.code).values() if not runs_as_folder(resource=resource)]

    def listed_folders(self) -> list[PlainFolder]:
        """Each folder the Project lists and each checkout with no remote, in the Project's order
        (``in_place_folder``)."""
        folders = []
        for resource in self.code.resources:
            if (folder := in_place_folder(resource=resource)) is not None:
                folders.append(PlainFolder(resource.id, folder))
        return folders

    def plain_folders(self, *, log: bool = True) -> list[PlainFolder]:
        """The folders a work item with no repository runs in.

        The Project's own folder first, then the listed folders. A folder
        another one already names, once links resolve, is kept once, since Code
        refuses two workspaces in one folder. The Project's own folder that is
        also a listed folder keeps that folder's resource id, so the folder's
        answers, such as its Claude Code trust, reach the agent that works in
        it. A folder inside Cowork's private storage, such as a default
        Project's own folder, is left out: no engine may work there, so a work
        item with no folder left gets a private folder instead. Preparing a run
        logs each folder it leaves out; a read that only names the folder
        passes ``log=False``.
        """
        kept: list[PlainFolder] = []
        seen: dict[str, int] = {}
        for folder in (PlainFolder(None, self.folder), *self.listed_folders()):
            real = os.path.realpath(os.path.expanduser(folder.path))
            if real in seen:
                first = kept[seen[real]]
                if first.resource_id is None and folder.resource_id is not None:
                    kept[seen[real]] = first._replace(resource_id=folder.resource_id)
                continue
            if inside_private_storage(path=folder.path):
                if log:
                    logger.warning(
                        "A Project folder inside Cowork's private storage is left out of a Factory run",
                        extra={"project_id": self.code.id, "resource_id": folder.resource_id},
                    )
                continue
            seen[real] = len(kept)
            kept.append(folder)
        return kept

    def no_repository_folders(self, *, log: bool = True) -> list[PlainFolder]:
        """The folders a work item with no repository works in now: the plain folders when the Project has no
        repository with a remote, else none, which means a private folder or a refusal (``needs_repository``)."""
        return [] if self.remote_repositories() else self.plain_folders(log=log)

    def needs_repository(self, *, work_kind: WorkKind | None) -> bool:
        """Whether a work item of this kind with no repository is refused rather than given a private folder: its
        kind changes code, and the Project has a repository it could have selected."""
        return work_kind in CODE_WORK_KINDS and bool(self.remote_repositories())

    def current_path(self, *, row: FactoryWorktree) -> str:
        """Where a ``project_folder`` row's folder is now: the Project's own folder for a row with no
        ``resource_id``, else the listed folder or checkout the row names. Raises ``WorktreeRefused``
        when that folder left the Project or now sits inside Cowork's private storage."""
        if row.resource_id is None:
            path: str | None = self.folder
        else:
            path = next((folder.path for folder in self.listed_folders() if folder.resource_id == row.resource_id), None)
        if path is None:
            raise WorktreeRefused("checkout_failed", "The Project's folder is no longer in this Project")
        if inside_private_storage(path=path):
            raise WorktreeRefused(
                "checkout_failed",
                "The Project's folder is inside Cowork's private storage, where no agent may work. Start a new session",
            )
        return path


def without_cowork_variables(environment: dict[str, str]) -> dict[str, str]:
    """``environment`` minus every variable Cowork sets or reads for itself.

    Cowork's own ``ANTHROPIC_*`` and ``OPENAI_*`` values go only into a coding
    terminal's environment (the cowork repository's src/main/coding-terminal.ts), so any
    such name here is the user's own and stays."""
    return {name: value for name, value in environment.items() if not name.lower().startswith(_SCRUBBED_FOLDED)}


_git_deadline: ContextVar[float | None] = ContextVar("factory_git_deadline", default=None)


@contextmanager
def git_deadline(deadline: float) -> Iterator[None]:
    """Share one remaining launch budget among the worktree's Git checks."""
    token = _git_deadline.set(deadline)
    try:
        yield
    finally:
        _git_deadline.reset(token)


class _FactoryGit(GitRunner):
    """Code mode's Git runner. A failed command whose only text is Git's
    progress line, as when a post-checkout hook fails ``git worktree add``,
    also names Git's exit status."""

    def run(self, cwd: Path, *args: str, check: bool = True, **options: Any) -> CompletedProcess[str]:
        deadline = _git_deadline.get()
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise WorkspaceError("Factory checkout verification timed out")
            options["timeout"] = min(left, options.get("timeout", 120))
        result = super().run(cwd, *args, check=False, **options)
        if check and result.returncode != 0:
            raise WorkspaceError(git_failure(result))
        return result


#: The most characters of Git's words for a failed command that a refusal shows.
GIT_FAILURE_MAX_CHARS = 4_000


def git_words(result: CompletedProcess[str]) -> str:
    """Git's words for a failed command, whole, for a caller that removes text from them before it caps them."""
    text = (result.stderr or result.stdout or "").strip()
    if all(line.startswith("Preparing worktree") for line in text.splitlines()):
        return f"{text}\nGit exited with status {result.returncode}".strip()
    return text


def git_failure(result: CompletedProcess[str]) -> str:
    """Git's words for a failed command, capped at ``GIT_FAILURE_MAX_CHARS``."""
    return git_words(result)[:GIT_FAILURE_MAX_CHARS]


_managers: dict[Path, WorkspaceManager] = {}
_managers_lock = threading.Lock()
_session_locks: dict[str, threading.Lock] = {}


def _row_root(row: FactoryWorktree) -> Path:
    return Path(row.root_path) if row.root_path is not None else legacy_root()


def _manager(root: Path | None = None) -> WorkspaceManager:
    root = legacy_root() if root is None else root
    try:
        with _managers_lock:
            manager = _managers.get(root)
            # Recreate missing owned directories even on a cache hit. A valid
            # user pick can outlive a deleted manager directory or a remounted drive.
            prepare_managed_root(root)
            if manager is None:
                queue = WorktreeRemovals(root) if os.name == "posix" else None
                manager = _managers[root] = WorkspaceManager(root, git=_FactoryGit(), pending_removals=queue)
            return manager
    except WorktreeFolderError as error:
        raise WorktreeLocationUnavailable(root) from error


def _private_folders(root: Path, *parts: str) -> None:
    try:
        private_folders(root, *parts)
    except WorktreeFolderError as error:
        raise WorktreeLocationUnavailable(root) from error


def verify_session_parent(root: Path, key: str) -> None:
    try:
        with managed_directory(root, "workspaces", key, create=False):
            pass
    except WorktreeFolderError as error:
        raise WorktreeLocationUnavailable(root) from error


@contextmanager
def session_worktree_lock(session_id: str) -> Iterator[None]:
    with _managers_lock:
        lock = _session_locks.setdefault(session_id, threading.Lock())
    with lock:
        yield


def _check_session_id(session_id: str) -> str:
    """The session id, once checked to be one bare name. ``basename`` then
    changes nothing; Snyk counts a returned path leaf as a sanitizer."""
    if is_factory_branch_key(session_id) or not is_child_name(session_id):
        raise ValueError("invalid Factory session ID")
    managed_key(session_id)
    return os.path.basename(session_id)


def _new_public_id() -> str:
    return f"wt_{uuid.uuid4().hex}"


def worktree_key(worktree_id: str) -> str | None:
    """The worktree id ``_new_public_id`` would have written, rebuilt from its
    number, or None for any other text.

    An id that names a row comes back unchanged. The rebuilt key holds no
    request text, which is what Snyk needs before the row it selects feeds
    git's arguments."""
    hex_part = worktree_id.removeprefix("wt_")
    if hex_part == worktree_id or len(hex_part) != 32:
        return None
    try:
        key = f"wt_{int(hex_part, 16):032x}"
    except ValueError:
        return None
    return key if key == worktree_id else None


def _session_rows(session: Session, *, owner_user_id: str, session_id: str) -> list[FactoryWorktree]:
    return list(session.exec(
        select(FactoryWorktree).where(
            FactoryWorktree.owner_user_id == owner_user_id, FactoryWorktree.session_id == session_id,
        ).order_by(col(FactoryWorktree.position))
    ).all())


def _project(session: Session, *, project_id: str) -> _ProjectFolders:
    try:
        project = local_project_in_transaction(session=session, project_id=project_id)
    except WorkItemProjectNotFound as error:
        raise WorkItemNotFound from error
    code = ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE)).code_project_for(project)
    return _ProjectFolders(code=code, folder=project.path)


def _repositories(code: CodeProject) -> dict[str, RepositoryResource]:
    return {resource.id: resource for resource in code.resources if isinstance(resource, RepositoryResource)}


def checkout_problem(resource: RepositoryResource) -> str | None:
    """Why the repository has no checkout Git can run in on this computer, or None when it has one."""
    if not resource.local_path:
        return f"Repository {resource.name} has no checkout on this computer"
    if not Path(resource.local_path).expanduser().is_dir():
        return f"The checkout of {resource.name} at {resource.local_path} is missing"
    return None


def project_repositories(session: Session, *, project_id: str) -> dict[str, RepositoryResource]:
    """The Project's repositories by resource id, with their checkouts as prepare reads them."""
    return _repositories(_project(session, project_id=project_id).code)


def _entry(row: FactoryWorktree, *, source_dirty: bool, reused: bool) -> WorktreeEntry:
    return WorktreeEntry(
        worktree_id=row.public_id, resource_id=row.resource_id, path=row.path, commit=row.commit,
        source_dirty=source_dirty, reused=reused,
    )


def _source_dirty(manager: WorkspaceManager, source_path: str | None) -> bool:
    if source_path is None:
        return False
    try:
        return manager.inspect(source_path).dirty
    except WorkspaceError:
        return False


def _managed_path(manager: WorkspaceManager, *, session_id: str, name: str) -> Path:
    return manager.worktrees_root / managed_key(f"{session_id}/{name}")


def _workspaces_root(root: Path) -> Path:
    """The manager's worktrees root, with links resolved only in the Cowork
    home's own path. A path below it that passes through a link resolves
    elsewhere, so the removal guard refuses it."""
    if root == legacy_root():
        return cowork_home().resolve() / "factory" / "worktrees" / "workspaces"
    return root / "workspaces"


def _discard(manager: WorkspaceManager, *, session_id: str, name: str, source_path: str | None, path: str) -> None:
    """Move one of the session's folders aside into Code mode's pending
    removals, which delete it in the background, then drop Git's record of a
    worktree there, a locked one included, as a ``git worktree add`` that
    failed or was killed part way leaves it.

    Only the managed path for ``<session>/<name>``, with no link in any folder
    from the Cowork home down to it, passes. A link at that path is moved
    aside itself, never what it points at. This skips
    ``WorkspaceManager.cleanup``, whose lock another session's prepare holds
    for ``git status`` and ``git worktree add``."""
    target = Path(path)
    managed = _workspaces_root(manager.root) / managed_key(f"{session_id}/{name}")
    if target.parent.resolve() / target.name != managed:
        raise WorkspaceError("Refusing to remove an unmanaged worktree path")
    try:
        verified_managed_root(manager.root)
    except WorktreeFolderError as error:
        raise WorkspaceError("Refusing to remove an unmanaged worktree path") from error
    manager.discard_folder(managed)
    if os.path.lexists(managed):
        # An open handle can prevent both the rename and its deletion fallback.
        # Leave the row present so a later release can retry the same folder.
        raise WorkspaceError("The Factory working folder could not be removed")
    if source_path is not None and Path(source_path).expanduser().is_dir():
        # With nothing at the path, Git deletes no file: it drops only this
        # path's record. Git records the path with links resolved, as
        # ``managed`` names it, so the record matches even when the session's
        # folder is gone too. A prune would also drop the record of any of the
        # user's own worktrees whose folder is away, such as one on a drive
        # that is not plugged in.
        manager.git.run(Path(source_path), "worktree", "remove", "--force", "--force", str(managed), check=False)


def _undo(manager: WorkspaceManager, *, session_id: str, made: list[_MadeFolder]) -> None:
    """Remove the folders a refused call made. A folder that fails to go is
    logged, so the call's own error still answers."""
    for folder in made:
        try:
            _discard(
                manager, session_id=session_id, name=folder.name, source_path=folder.checkout, path=folder.path,
            )
        except Exception:
            logger.warning(
                "Could not remove a Factory working folder after a refused call",
                extra={"session_id": session_id, "folder": folder.name}, exc_info=True,
            )


def _clear_leftovers(manager: WorkspaceManager, *, session_id: str, checkouts: dict[str, str | None]) -> None:
    """Remove whatever an earlier call left in the session's folder with no row
    naming it: a ``git worktree add`` that failed or was killed, a folder made
    before its row, or a link, which goes without what it points at. Call it
    with the session's lock held and no rows."""
    folder = manager.worktrees_root / managed_key(session_id)
    if not folder.is_dir() or folder.is_symlink():
        return
    for child in sorted(folder.iterdir()):
        try:
            managed_key(f"{session_id}/{child.name}")
        except ValueError:
            continue
        _discard(
            manager, session_id=session_id, name=child.name, source_path=checkouts.get(child.name), path=str(child),
        )


def _missing_branch(
    manager: WorkspaceManager, *, resource: RepositoryResource, checkout: str, base_branch: str, remote: str | None = None,
) -> WorktreeRefused | None:
    """``base_branch_missing`` naming the repository and branch, when the checkout has no such branch."""
    if manager.branch_revision(checkout, base_branch, remote=remote) is not None:
        return None
    if remote:
        return WorktreeRefused(
            "base_branch_missing", f"Repository {resource.name} has no remote-tracking branch {remote}/{base_branch}",
        )
    attempt = manager.git.run(
        Path(checkout), "rev-parse", "--verify", "--end-of-options", f"{base_branch}^{{commit}}", check=False,
    )
    # A tag or a commit resolves, but a worktree starts only from a branch.
    detail = attempt.stderr.strip() if attempt.returncode != 0 else f"{base_branch} is not a branch"
    return WorktreeRefused("base_branch_missing", f"Repository {resource.name} has no branch {base_branch}: {detail}")


def _make(
    manager: WorkspaceManager, *, session_id: str, position: int, resource: RepositoryResource, base_branch: str,
    fallback_branch: str | None = None, base_remote: str | None = None, at_commit: bool = False,
) -> _Made:
    """One worktree of the repository at ``base_branch``, or with ``at_commit`` at the commit ``base_branch`` names."""
    problem = checkout_problem(resource)
    if problem is not None:
        raise WorktreeRefused("checkout_failed", problem)
    checkout = resource.local_path
    if not base_branch:
        raise WorktreeRefused("base_branch_missing", f"Repository {resource.name} has no base branch")
    try:
        key = f"{session_id}/{resource.id}"
        if at_commit:
            prepared = manager.prepare(key, checkout, preferred_commit=base_branch)
            if prepared.base_revision != base_branch:
                raise WorkspaceError(f"Repository {resource.name} no longer has commit {base_branch}")
        elif fallback_branch is None:
            prepared = manager.prepare(key, checkout, base_branch, base_remote=base_remote)
        else:
            prepared = manager.prepare(key, checkout, fallback_branch, preferred_commit=base_branch, base_remote=base_remote)
    except WorkspaceError as error:
        if error.reason == WorkspaceReasonCode.not_a_repository:
            raise WorktreeRefused("checkout_failed", f"{checkout} is not a Git repository") from error
        path = _managed_path(manager, session_id=session_id, name=resource.id)
        _undo(manager, session_id=session_id, made=[_MadeFolder(name=resource.id, checkout=checkout, path=str(path))])
        missing = None if at_commit else _missing_branch(
            manager, resource=resource, checkout=checkout, base_branch=fallback_branch or base_branch, remote=base_remote,
        )
        raise (missing or WorktreeRefused("checkout_failed", str(error))) from error
    # prepare resolves the base branch it checks out, so this is the worktree's HEAD.
    assert prepared.base_revision is not None
    # Git makes the worktree's own folder with the umask's mode.
    _private_folders(manager.root, "workspaces", session_id, resource.id)
    return _Made(
        position=position, resource=resource, source_path=str(prepared.source_path),
        path=str(prepared.workspace_path), commit=prepared.base_revision, base_branch=base_branch, source_dirty=prepared.source_dirty,
    )


def _included_files(git: GitRunner, source: Path) -> list[str]:
    """The checkout's gitignored files that match its ``.worktreeinclude``, by name only."""
    include = source / _INCLUDE_FILE
    if not include.is_file():
        return []
    matching = git.run(
        source, "ls-files", "-z", "--others", "--ignored", f"--exclude-from={include}",
    ).stdout.split("\0")
    candidates = [name for name in matching if name]
    if not candidates:
        return []
    ignored = git.run(
        source, "check-ignore", "-z", "--stdin", input_text="\0".join(candidates) + "\0", check=False,
    )
    # 0: some names are ignored. 1: none is. Anything else is Git's own failure.
    if ignored.returncode not in (0, 1):
        raise WorkspaceError(git_failure(ignored))
    return sorted({name for name in ignored.stdout.split("\0") if name})


def _symlink(folder: PinnedDir, name: str, link: str) -> None:
    """Create a link at ``name`` in a pinned folder, refusing anything already there."""
    if folder.fd is None:
        os.symlink(link, folder.path / name)
    else:
        os.symlink(link, name, dir_fd=folder.fd)


def _copy_one(origin: Path, target: Path, relative: Path) -> str | None:
    """Copy one name of the checkout into the worktree. Answers why it was skipped, if it was.

    Each folder below the worktree is opened without following a link, and
    the copy is created where nothing exists, so nothing the base commit
    tracks there (a link, a file) is written through."""
    info = origin.lstat()
    if stat.S_ISLNK(info.st_mode):
        link = os.readlink(origin)
        with opened_subdir_nofollow(target, *relative.parent.parts, create=True) as folder:
            # Copy the link as a link, never what it points at.
            _symlink(folder, relative.name, link)
        return None
    if not stat.S_ISREG(info.st_mode):
        return "not a file or a link"
    with os.fdopen(open_fd(origin, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK), "rb") as source_file:
        if not stat.S_ISREG(os.fstat(source_file.fileno()).st_mode):
            return "not a file or a link"
        with opened_subdir_nofollow(target, *relative.parent.parts, create=True) as folder:
            created = dir_open(
                folder, relative.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, stat.S_IMODE(info.st_mode),
            )
            with os.fdopen(created, "wb") as copy:
                try:
                    shutil.copyfileobj(source_file, copy)
                except OSError:
                    dir_unlink(folder, relative.name)
                    raise
    return None


def _copy_included(git: GitRunner, *, repository: str, source_path: str, path: str) -> list[str]:
    """Copy the include list's ignored files into the worktree. Answers a line for each name skipped."""
    source, target = Path(source_path), Path(path)
    try:
        names = _included_files(git, source)
    except WorkspaceError as error:
        return [f"[{repository}] could not list the {_INCLUDE_FILE} files: {error}"]
    skipped: list[str] = []
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            continue
        try:
            reason = _copy_one(source / relative, target, relative)
        except FileExistsError:
            # The base commit has this name, so the worktree keeps its own.
            continue
        except OSError as error:
            reason = error.strerror or type(error).__name__
        if reason is not None:
            skipped.append(f"[{repository}] skipped {name}: {reason}")
    return skipped


def _setup_commands(resource: RepositoryResource) -> list[ProjectCommand]:
    return [command for command in resource.commands if command.phase == "setup"]


class _SetupRun(NamedTuple):
    results: list[CommandResult]
    #: The commands the budget stopped before they started.
    skipped: list[ProjectCommand]
    #: Whether a command ran into the runner's 600-second timeout.
    stopped: bool


def _run_target_setup(
    *, code: CodeProject, target: _Target, environment: dict[str, str], deadline: float,
    ports: dict[str, int] | None = None,
) -> _SetupRun:
    """Run one worktree's setup commands with ``PWD`` set to its own path."""
    planned = _setup_commands(target.resource)
    narrowed = CodeProject.model_validate({**code.model_dump(exclude={"folders"}), "resources": [target.resource]})
    workspace = TaskWorkspace(
        folder_id=target.resource.id, folder_name=target.resource.name, source_path=target.row.source_path,
        workspace_path=target.row.path, workspace_kind=WorkspaceKind.git_worktree,
        repository_root=target.row.source_path, base_revision=target.row.commit,
    )
    started: dict[str, float] = {}
    stopped = False

    def on_start(command: ProjectCommand, _workspace: TaskWorkspace) -> None:
        started[command.id] = time.monotonic()

    def on_result(result: CommandResult) -> None:
        nonlocal stopped
        if result.return_code == -1 and time.monotonic() - started[result.command_id] >= SETUP_TIMEOUT_SECONDS:
            stopped = True

    results = ProjectCommandRunner().run(
        narrowed, (workspace,), "setup", ports=ports or {}, on_start=on_start, on_result=on_result,
        stop=lambda: time.monotonic() >= deadline, environment={**environment, "PWD": target.row.path},
    )
    return _SetupRun(results=results, skipped=planned[len(results):], stopped=stopped)


def _run_setup(
    *, code: CodeProject, targets: list[_Target], environment: dict[str, str], notes: list[str], deadline: float,
    ports: dict[str, int] | None = None,
) -> SetupResult | None:
    """Run each worktree's setup in work item order. After ``deadline`` no
    command starts, and each one left is named in the output."""
    if not notes and not any(_setup_commands(target.resource) for target in targets):
        return None
    base = without_cowork_variables(environment)
    blocks = list(notes)
    ok, timed_out = True, False
    for target in targets:
        if not _setup_commands(target.resource):
            continue
        run = _run_target_setup(code=code, target=target, environment=base, deadline=deadline, ports=ports)
        name = target.resource.name
        blocks.extend(f"[{name}] $ {result.label}\n{result.output}".rstrip() for result in run.results)
        blocks.extend(
            f"[{name}] $ {command.label}\nskipped: setup passed its {SETUP_BUDGET_SECONDS}-second budget"
            for command in run.skipped
        )
        ok = ok and not run.skipped and all(result.return_code == 0 for result in run.results)
        timed_out = timed_out or run.stopped or bool(run.skipped)
    output = "\n".join(blocks)
    return SetupResult(ok=ok, timed_out=timed_out, output=output[-SETUP_OUTPUT_MAX_CHARS:])


def _prepare(
    *, db_uri: str, code: CodeProject, targets: list[_Target], environment: dict[str, str],
    deadline: float, ports: dict[str, int] | None = None, runs_setup: bool = True,
) -> SetupResult | None:
    """Copy the include files into each target and run its setup, then mark the rows prepared. A sub-session's setup
    never runs (``runs_setup``): its first message names the commands instead."""
    notes = [
        note for target in targets for note in _copy_included(
            _manager(_row_root(target.row)).git, repository=target.resource.name, source_path=str(target.row.source_path), path=target.row.path,
        )
    ]
    if not runs_setup:
        targets = [target._replace(resource=target.resource.model_copy(update={"commands": []})) for target in targets]
    setup = _run_setup(code=code, targets=targets, environment=environment, notes=notes, deadline=deadline, ports=ports)
    _mark_prepared(db_uri=db_uri, rows=[target.row for target in targets], setup=setup)
    return setup


def managed_engine_workspace_paths(session_id: str, folders: Sequence[TaskWorkspace], *, db_uri: str | None = None) -> tuple[str, ...]:
    """Read grants for the Factory-owned directories in the saved task preparation."""
    if not folders or is_factory_branch_key(session_id):
        return ()
    recorded: dict[str, FactoryWorktree] = {}
    if db_uri:
        from cowork.factory.branch_worktrees import branch_leases, has_branch_authority

        with read_transaction(db_uri=db_uri) as session:
            leases = branch_leases(session=session, session_id=session_id)
            if leases:
                if not has_branch_authority(session=session, session_id=session_id):
                    return ()
                rows = [entry.folder for entry in leases]
            else:
                rows = session.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == session_id)).all()
            recorded = {_folder_name(row): row for row in rows if row.kind != "project_folder" and row.removed_at is None}
            session.expunge_all()
    paths = []
    for folder in folders:
        path = Path(folder.workspace_path)
        name = folder.folder_id if folder.base_revision else PRIVATE_FOLDER_NAME
        identity = session_id
        root = legacy_root()
        row = recorded.get(name)
        if db_uri:
            if row is None:
                continue
            root = _row_root(row)
            identity = row.session_id
        # Only paths recorded for this task can acquire an external root. A
        # caller without a Factory store can recognize the built-in layout only.
        key = managed_key(f"{identity}/{name}")
        expected = _workspaces_root(root) / key
        # Detached rows can keep the configured spelling of a linked Cowork
        # home while the engine's task always records the canonical path.
        allowed = (expected, root / "workspaces" / key)
        if row is not None and Path(row.path) not in allowed:
            continue
        if path not in allowed or path != Path(folder.source_path):
            continue
        if path.resolve() != expected or not path.is_dir():
            continue
        if root != legacy_root():
            try:
                verified_managed_root(root)
            except (WorktreeFolderError, OSError):
                continue
        paths.append(str(expected))
    return tuple(paths)


def engine_writes_own_folders(*, db_uri: str | None, session_id: str) -> bool:
    """Whether the session is a sub-session that may write, so its engine may change its own detached folders. Every
    other agent with detached folders only reads them, whatever mode its task runs in."""
    if db_uri is None:
        return False
    with read_transaction(db_uri=db_uri) as session:
        row = stored_projection(session=session, session_id=session_id)
    return row is not None and row.sub_session is not None and row.sub_session.may_write


class ReaderMoved(WorktreeRefused):
    """A reader's detached checkout left the revision Factory prepared it at: another commit, or a branch."""

    def __init__(self) -> None:
        super().__init__("checkout_failed", "The reader no longer holds its recorded revision")


def _at_revision(*, row: FactoryWorktree, path: Path) -> bool:
    git = _manager(_row_root(row)).git
    at = git.run(path, "rev-parse", "--show-toplevel", "HEAD").stdout.splitlines()
    return (len(at) == 2 and Path(at[0]) == path and at[1] == row.commit
            and git.run(path, "symbolic-ref", "--quiet", "HEAD", check=False).returncode == 1)


def followup_folder_available(*, row: FactoryWorktree, commits_freely: bool = False) -> bool:
    """Recheck a recorded reader checkout before a Library follow-up, after releasing the database snapshot. A
    sub-session's checkout moves with its commits (``commits_freely``), so only its place is checked."""
    if row.removed_at is not None:
        return False
    path = Path(row.path)
    try:
        if not path.is_dir():
            return False
        if row.kind == "project_folder":
            return True
        name = row.resource_id if row.kind == "worktree" else PRIVATE_FOLDER_NAME
        if name is None:
            return False
        expected = _workspaces_root(_manager(_row_root(row)).root) / managed_key(f"{row.session_id}/{name}")
        return path.resolve() == expected and (
            row.kind != "worktree" or commits_freely or _at_revision(row=row, path=expected))
    except (WorktreeRefused, WorkspaceError, OSError, ValueError):
        return False


def reader_left_revision(*, session: Session, owner: str, session_id: str) -> bool:
    """Whether one of a reader's detached checkouts now holds another revision or a branch. A checkout Git can't
    read here is left to ``checkout_gone`` when its folder is gone, and to the turn's own check otherwise. A
    sub-session commits in its folder, so its checkout may stand anywhere."""
    if is_sub_session_in_transaction(session=session, session_id=session_id):
        return False
    for row in _session_rows(session, owner_user_id=owner, session_id=session_id):
        if row.kind != "worktree" or row.removed_at is not None or row.resource_id is None:
            continue
        try:
            path = _workspaces_root(_manager(_row_root(row)).root) / managed_key(f"{row.session_id}/{row.resource_id}")
            if path.is_dir() and not _at_revision(row=row, path=path):
                return True
        except (WorktreeRefused, WorkspaceError, OSError):
            continue
    return False


def session_folder_rows(*, session: Session, owner: str, session_id: str) -> list[FactoryWorktree]:
    """The folders the session's agent got, in their order: the branch folders it leases, or else its own folders,
    the ones ``engine_workspaces`` hands its turn. Each names its repository in ``resource_id``."""
    from cowork.factory.branch_worktrees import branch_leases

    return ([entry.folder for entry in branch_leases(session=session, session_id=session_id)]
            or _session_rows(session, owner_user_id=owner, session_id=session_id))


def checkout_gone(*, session: Session, owner: str, session_id: str) -> bool:
    """Whether a folder Cowork made for the session's agent is no longer a folder on disk, as when the person deleted
    it (``session_folder_rows``). The Project's own folders are the person's, and the turn's own check reads them."""
    rows = session_folder_rows(session=session, owner=owner, session_id=session_id)
    return any(row.kind != "project_folder" and row.removed_at is None and not Path(row.path).is_dir() for row in rows)


def engine_workspaces(
    *, session: Session, owner: str, session_id: str, item: WorkItem, flow_agent: FlowAgent, allow_failed_setup: bool,
    opening: tuple[str, int] | None,
    resumed_reader: bool = False, confined_anton_writer: bool = False,
) -> tuple[TaskWorkspace, ...]:
    """Read only the folders prepared for this owner, workspace reservation and work item."""
    from cowork.factory.branch_worktrees import session_folders, verify_folder

    branch_rows = session_folders(session=session, session_id=session_id, owner=owner)
    if any(entry.tree.work_item_id != item.id or entry.folder.work_item_id != item.id
           or (not resumed_reader and (entry.lease.ask_id, entry.lease.opened_seq) != opening) for entry in branch_rows):
        raise WorktreeRefused("checkout_failed", "The branch folders were prepared for a different opening")
    project = _project(session, project_id=item.project_id) if confined_anton_writer else None
    for entry in branch_rows:
        verify_folder(manager=_manager(_row_root(entry.folder)), row=entry.folder, branch=entry.tree.branch,
                      confined_project=Path(project.folder) if project else None)
    if bool(branch_rows) != (flow_agent in WRITERS):
        raise WorktreeRefused("checkout_failed", "The prepared Factory workspace does not match the agent's role")
    rows = [entry.folder for entry in branch_rows] if branch_rows else _session_rows(session, owner_user_id=owner, session_id=session_id)
    setup = _last_setup(rows)
    selection_changed = flow_agent != "sub_session" and not branch_rows and not resumed_reader and not _same_selection(
        rows, item, retired_branch_tips(session=session, work_item_id=item.id),
    )
    if selection_changed or (setup and not setup.ok and not allow_failed_setup):
        raise WorktreeRefused("checkout_failed", "Factory workspace setup is incomplete")
    result = []
    for row in rows:
        if row.work_item_id != item.id or row.removed_at is not None or row.prepared_at is None:
            raise WorktreeRefused("checkout_failed", "The Factory workspace is unavailable")
        path = Path(row.path)
        if row.kind == "project_folder":
            project = project or _project(session, project_id=item.project_id)
            expected_path = Path(project.current_path(row=row)).resolve()
        else:
            name = row.resource_id if row.kind == "worktree" else PRIVATE_FOLDER_NAME
            if name is None:
                raise WorktreeRefused("checkout_failed", "The Factory workspace has no repository")
            expected_path = _workspaces_root(_manager(_row_root(row)).root) / managed_key(f"{row.session_id}/{name}")
        if not path.is_dir() or path.resolve() != expected_path:
            raise WorktreeRefused("checkout_failed", "The prepared Factory folder has moved")
        if (resumed_reader and flow_agent != "sub_session" and not branch_rows and row.kind == "worktree"
                and not _at_revision(row=row, path=expected_path)):
            raise ReaderMoved()
        # Factory owns removal of its detached worktrees. Code runs in place
        # inside those folders and never uses the user's original checkout.
        result.append(TaskWorkspace(
            folder_id=row.resource_id or "folder", folder_name=path.name,
            source_path=str(expected_path), workspace_path=str(expected_path),
            workspace_kind=WorkspaceKind.direct_folder, repository_root=str(expected_path) if row.commit else None,
            base_revision=row.commit,
        ))
    return tuple(result)


def reader_revision(*, item: WorkItem, repository: WorkItemRepository, retired: dict[str, str | None] | None = None) -> str:
    """Read a retired branch at its recorded commit, an active branch by name, or the selected base."""
    if retired and repository.resource_id in retired:
        return retired[repository.resource_id] or repository.base_branch
    if item.branch and repository.branch_created_at is not None:
        return item.branch
    return repository.base_branch


def _same_selection(rows: list[FactoryWorktree], item: WorkItem, retired: dict[str, str | None] | None = None) -> bool:
    if not item.repositories:
        # The Project's folders or a private folder, however many there are.
        return bool(rows) and all(row.kind != "worktree" for row in rows)
    return [(row.resource_id, row.base_branch) for row in rows] == [
        (repo.resource_id, reader_revision(item=item, repository=repo, retired=retired)) for repo in item.repositories
    ]


def _no_repository_rows(project: _ProjectFolders) -> list[tuple[WorktreeKind, str | None]]:
    """The rows a work item with no repository gets now: the Project's plain folders when the Project has no
    repository with a remote, else a private folder."""
    return [("project_folder", folder.resource_id) for folder in project.no_repository_folders()] or [
        ("private_folder", None),
    ]


def coordinator_has_worktree(*, session: Session, project_id: str) -> bool:
    """Whether the coordinator's prepared working directory will be a Git worktree."""
    return bool(_project(session, project_id=project_id).remote_repositories())


def runs_in_project_folder(*, session: Session, project_id: str) -> bool:
    """Whether an agent started for the Project works in the Project's own folders, which preparing its folders
    records as ``project_folder`` rows: the Project has no repository with a remote, and one of its folders lies
    outside Cowork's private storage (``_ProjectFolders.no_repository_folders``). A work item there selects no
    repository, a writer refuses to start (``no_remote_repository``), and the coordinator gets the same folders.
    Raises ``WorkItemNotFound`` when the Project is gone."""
    return bool(_project(session, project_id=project_id).no_repository_folders(log=False))


def _reuse_preparation(
    *, db_uri: str, session_id: str, rows: list[FactoryWorktree], item: WorkItem, project: _ProjectFolders, retired: dict[str, str | None],
) -> bool:
    if _same_selection(rows, item, retired) and (
        bool(item.repositories) or [(row.kind, row.resource_id) for row in rows] == _no_repository_rows(project)
    ):
        return True
    # A launched session always restores its original checkout, including
    # older rows without branch names. An unlaunched reservation can prepare
    # the current selection after desktop releases its stale folders.
    with write_transaction(db_uri=db_uri) as db:
        if last_launch_state_in_transaction(session=db, session_id=session_id) is not None:
            return True
        if any(row.removed_at is None and row.kind != "project_folder" for row in rows):
            raise WorktreeRefused(
                "checkout_failed", "The repositories, base branches or folders changed after preparation. Release the folders and retry.",
            )
        for row in rows:
            db.delete(row)
    return False


def _setup_deadline() -> float:
    """When a call that starts now stops starting setup commands."""
    return time.monotonic() + SETUP_BUDGET_SECONDS


def worktree_role_supported(*, flow_agent: FlowAgent) -> bool:
    """Whether this build can supply the working folders this role needs."""
    return flow_agent in DETACHED_AGENTS or flow_agent in WRITERS


def _sub_session_opening(
    *, session: Session, owner: str, item: WorkItem, ask_id: str | None, opened_seq: int | None,
) -> SubSessionStart:
    """What the start a sub-session's launch names fixed, read from its ask with the person's go on it."""
    row = session.get(AskRow, ask_id) if ask_id is not None else None
    proposal = proposal_of(row=row) if row is not None else None
    if (row is None or row.user_id != owner or row.work_item_id != item.id or row.opened_seq != opened_seq
            or row.go_recorded_at is None or proposal is None or proposal.sub_session is None):
        raise WorktreeRefused("checkout_failed", "A session needs its approved Start")
    return proposal.sub_session


def prepare_worktrees(
    *, db_uri: str, owner_user_id: str, session_id: str, work_item_id: str | None, flow_agent: FlowAgent,
    environment: dict[str, str], retry_setup: bool = False, ask_id: str | None = None, opened_seq: int | None = None,
    part_label: str | None = None, expected_holder_session_id: str | None = None, take_background: bool = False,
) -> PreparedFolders:
    """Make the session's working folders, or answer the ones it already has.

    ``work_item_id`` is None only for the coordinator, whose open launch names its project.
    """
    deadline = _setup_deadline()
    _check_session_id(session_id)
    if not worktree_role_supported(flow_agent=flow_agent):
        raise WorktreeRefused("agent_writes_code", f"{flow_agent} needs a worktree on the work item's branch")
    if flow_agent not in DETACHED_AGENTS:
        from cowork.factory.branch_worktrees import prepare
        if work_item_id is None or ask_id is None or opened_seq is None:
            raise WorktreeRefused("checkout_failed", "A writing agent needs its approved Start")
        return prepare(db_uri=db_uri, owner=owner_user_id, session_id=session_id, work_item_id=work_item_id,
                       flow_agent=flow_agent, part_label=part_label, ask_id=ask_id, opened_seq=opened_seq,
                       expected=expected_holder_session_id, environment=environment, retry_setup=retry_setup,
                       take_background=take_background)
    if work_item_id is None:
        return _prepare_coordinator(
            db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, environment=environment,
            deadline=deadline,
        )
    with session_worktree_lock(session_id), ExitStack() as preparation:
        item = get_work_item(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id)
        with read_transaction(db_uri=db_uri) as session:
            if session.exec(select(FactoryBranchLease.worktree_id).where(FactoryBranchLease.session_id == session_id)).first():
                raise WorktreeRefused("checkout_failed", "The session already prepared a branch workspace")
            existing = _session_rows(session, owner_user_id=owner_user_id, session_id=session_id)
            retired = retired_branch_tips(session=session, work_item_id=item.id)
            project = _project(session, project_id=item.project_id)
            sub_session = _sub_session_opening(
                session=session, owner=owner_user_id, item=item, ask_id=ask_id, opened_seq=opened_seq,
            ) if flow_agent == "sub_session" else None
        root = preparation.enter_context(folder_at_start(db_uri=db_uri, owner=owner_user_id, project_id=item.project_id))
        if existing:
            if any(row.work_item_id != item.id for row in existing):
                raise WorktreeRefused("checkout_failed", _OTHER_OWNER)
            # A sub-session's folders are its start's, whatever the work item's branch and repositories became since.
            if sub_session is not None or _reuse_preparation(
                db_uri=db_uri, session_id=session_id, rows=existing, item=item, project=project, retired=retired,
            ):
                return _restore_locked(
                    db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, environment=environment,
                    deadline=deadline, retry_setup=retry_setup, sub_session=sub_session is not None,
                )
        repositories = _repositories(project.code)
        if sub_session is not None and sub_session.commits:
            picked = [repositories.get(resource_id) for resource_id in sub_session.commits]
            if None in picked:
                raise WorktreeRefused("checkout_failed", "A repository of the work item is no longer in this Project")
            return _make_worktrees(
                db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=_RowOwner.of_work_item(item),
                root=root, code=project.code, selected=[(resource, sub_session.commits[resource.id]) for resource in picked],
                environment=environment, deadline=deadline, at_commits=True, runs_setup=False,
            )
        if item.repositories and sub_session is None:
            selected: list[tuple[RepositoryResource, str]] = []
            base_remotes = {}
            for repository in item.repositories:
                resource = repositories.get(repository.resource_id)
                if resource is None:
                    raise WorktreeRefused(
                        "checkout_failed", f"Repository {repository.resource_id} is no longer in this Project",
                    )
                selected.append((resource, reader_revision(item=item, repository=repository, retired=retired)))
                if repository.resource_id in retired or not (item.branch and repository.branch_created_at):
                    base_remotes[resource.id] = resource.remote_for_branch(repository.base_branch)
            return _make_worktrees(
                db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=_RowOwner.of_work_item(item),
                root=root, code=project.code, selected=selected, environment=environment, deadline=deadline,
                fallback_branches={r.resource_id: r.base_branch for r in item.repositories if retired.get(r.resource_id)},
                base_remotes=base_remotes,
            )
        if folders := project.no_repository_folders():
            return _project_folders(
                db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=_RowOwner.of_work_item(item),
                folders=folders,
            )
        if sub_session is None and project.needs_repository(work_kind=item.work_kind):
            raise WorktreeRefused(
                "no_repository_selected", None,
                message="Select a repository for this work item: its kind changes code, so its agent needs one",
            )
        return _private_folder(
            db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=_RowOwner.of_work_item(item), root=root,
        )


#: What a sub-session works in, from its parent's work item: worktrees of its own, the Project's own folders its parent
#: works in too, or an empty private folder of its own.
ParentFolders = Literal["worktrees", "project_folders", "private_folder"]


class SubSessionSource(NamedTuple):
    """Where a sub-session's folders come from, and what its first message says about them."""

    folders: ParentFolders
    #: The commit of each repository's folder, by resource id.
    commits: dict[str, str]
    names: dict[str, str]
    #: The repositories' setup commands, which don't run in a sub-session's folder.
    setup: list[list[str]]
    parent_paths: list[str]


def _folders_kind(*, item: WorkItem, project: _ProjectFolders) -> ParentFolders:
    if item.repositories:
        return "worktrees"
    return "project_folders" if project.no_repository_folders(log=False) else "private_folder"


def parent_folders(*, session: Session, item: WorkItem) -> ParentFolders:
    """What a sub-session on ``item`` would work in."""
    return _folders_kind(item=item, project=_project(session, project_id=item.project_id))


def _listed_head(*, listing: str, folder: PurePath) -> str | None:
    """The commit ``git worktree list --porcelain -z`` names for ``folder``, or None when it lists no such folder or no
    commit. It compares paths, since Git on Windows writes a folder with forward slashes."""
    for entry in listing.split("\0\0"):
        fields = dict(line.partition(" ")[::2] for line in entry.strip("\0").split("\0"))
        if "worktree" in fields and type(folder)(fields["worktree"]) == folder:
            head = fields.get("HEAD", "")
            return head if _COMMIT.fullmatch(head) and set(head) != {"0"} else None
    return None


def _worktree_head(manager: WorkspaceManager, *, source_path: str | None, path: str) -> str | None:
    """The commit a worktree stands at, as its repository records it, which it still does for a folder that was
    deleted by hand. None when the repository is gone or no longer knows the worktree."""
    if source_path is None or not Path(source_path).expanduser().is_dir():
        return None
    listed = manager.git.run(Path(source_path), "worktree", "list", "--porcelain", "-z", check=False)
    if listed.returncode != 0:
        return None
    # Git records a worktree's path with its links resolved, and a deleted folder's parent still resolves.
    return _listed_head(listing=listed.stdout, folder=Path(path).parent.resolve() / Path(path).name)


def sub_session_commits(
    *, db_uri: str, owner: str, item: WorkItem, parent_session_id: str, own_commits: bool,
) -> SubSessionSource:
    """The commit each of a sub-session's folders is made at: where the parent's own folder stands when it holds
    commits of its own (``own_commits``: a part of a split Build, or a sub-session), else the work item's branch, or
    the base branch before there is one. Runs Git, so call it outside a transaction. Raises ``WorktreeRefused``."""
    with read_transaction(db_uri=db_uri) as session:
        project = _project(session, project_id=item.project_id)
        retired = retired_branch_tips(session=session, work_item_id=item.id)
        rows = session_folder_rows(session=session, owner=owner, session_id=parent_session_id)
        session.expunge_all()
    folders = _folders_kind(item=item, project=project)
    parent_paths = [row.path for row in rows if row.removed_at is None]
    if folders != "worktrees":
        return SubSessionSource(folders=folders, commits={}, names={}, setup=[], parent_paths=parent_paths)
    repositories = _repositories(project.code)
    held = {row.resource_id: row for row in rows if row.kind == "worktree"} if own_commits else {}
    commits: dict[str, str] = {}
    names: dict[str, str] = {}
    setup: list[list[str]] = []
    for repository in item.repositories:
        resource = repositories.get(repository.resource_id)
        if resource is None:
            raise WorktreeRefused("checkout_failed", f"Repository {repository.resource_id} is no longer in this Project")
        if (problem := checkout_problem(resource)) is not None:
            raise WorktreeRefused("checkout_failed", problem)
        manager = _manager(legacy_root())
        checkout = str(Path(resource.local_path).expanduser())
        commit = None
        if (row := held.get(resource.id)) is not None:
            commit = _worktree_head(manager, source_path=row.source_path, path=row.path) or row.commit
        if commit is None:
            ref = reader_revision(item=item, repository=repository, retired=retired)
            remote = None
            if resource.id in retired or not (item.branch and repository.branch_created_at):
                remote = resource.remote_for_branch(repository.base_branch)
            # A retired branch reads at its recorded tip, a commit. Everything else names a branch.
            commit = ref if _COMMIT.fullmatch(ref) else manager.branch_revision(checkout, ref, remote=remote)
            if commit is None:
                refused = _missing_branch(manager, resource=resource, checkout=checkout, base_branch=ref, remote=remote)
                raise refused or WorktreeRefused("checkout_failed", f"Repository {resource.name} has no commit at {ref}")
        commits[resource.id] = commit
        names[resource.id] = resource.name
        setup += [command.argv for command in _setup_commands(resource)]
    return SubSessionSource(folders=folders, commits=commits, names=names, setup=setup, parent_paths=parent_paths)


#: The most uncommitted files End agent's confirm, and the confirm of its work item's close, list for one agent.
UNCOMMITTED_FILES_MAX = 20


def folder_names(*, session: Session, project_id: str) -> dict[str, str]:
    """Each of the Project's repositories' names by its resource id, or none once the Project is deleted."""
    try:
        resources = project_repositories(session, project_id=project_id)
    except WorkItemNotFound:
        return {}
    return {resource_id: resource.name for resource_id, resource in resources.items()}


class UncommittedFiles(NamedTuple):
    #: By path. Each starts with its repository when the agent has several folders.
    files: list[str]
    #: The folders that could not be read, by repository, so nobody knows what they hold.
    unread: list[str]


def _folder_files(row: FactoryWorktree) -> list[str]:
    """What a folder Cowork made holds that no commit does: a worktree's uncommitted files, or every file of a private
    folder, which has no Git. Raises ``WorkspaceError`` or ``OSError`` for a folder that can't be read."""
    folder = Path(row.path)
    if row.kind == "worktree":
        status = _manager(_row_root(row)).git.run(
            folder, "status", "--porcelain", "--no-renames", "--untracked-files=all", "-z")
        return [entry[3:] for entry in status.stdout.split("\0") if entry]

    def unreadable(error: OSError) -> None:
        raise error

    return [(Path(parent) / name).relative_to(folder).as_posix()
            for parent, _, names in os.walk(folder, onerror=unreadable) for name in names]


def uncommitted_files(*, rows: Sequence[FactoryWorktree], names: Mapping[str, str]) -> UncommittedFiles:
    """The files that go with these folders and that no commit holds. ``names`` holds each repository's name by its
    resource id. Runs Git, so call it outside a transaction."""
    rows = [row for row in rows if row.kind != "project_folder" and row.removed_at is None and Path(row.path).is_dir()]
    files: list[str] = []
    unread: list[str] = []
    for row in rows:
        name = names.get(row.resource_id or "", Path(row.path).name)
        try:
            held = _folder_files(row)
        except (WorkspaceError, OSError):
            logger.warning("Could not read the uncommitted files of a working folder", exc_info=True)
            unread.append(name)
            continue
        files += [f"{name} · {path}" for path in held] if len(rows) > 1 else held
    return UncommittedFiles(files=sorted(files), unread=sorted(unread))


def _sub_session_ref(row: FactoryWorktree) -> str:
    """The Git ref that keeps a sub-session's commits once its folder goes. No branch holds them, so without it Git
    could delete them before the parent takes them or the sub-session comes back."""
    return f"refs/cowork/sub-sessions/{managed_key(f'{row.session_id}/{row.resource_id}')}"


def _keep_commits(manager: WorkspaceManager, *, db_uri: str, row: FactoryWorktree) -> None:
    """Before a sub-session's folder goes, keep its last commit under ``_sub_session_ref`` and record it on the row,
    so a restore brings the folder back there. A commit that can't be read or kept stops the removal."""
    if row.kind != "worktree" or row.source_path is None:
        return
    head = _worktree_head(manager, source_path=row.source_path, path=row.path)
    if head is None:
        if os.path.isdir(row.path) and not os.path.islink(row.path):
            raise WorktreeRefused("checkout_failed", f"Git could not read the last commit of {row.path}")
        # The folder is gone and its repository no longer knows it, so the row's commit is the last one known.
        return
    try:
        manager.git.run(Path(row.source_path), "update-ref", _sub_session_ref(row), head)
    except WorkspaceError as error:
        raise WorktreeRefused("checkout_failed", str(error)) from error
    if head == row.commit:
        return
    with write_transaction(db_uri=db_uri) as session:
        stored = session.get(FactoryWorktree, row.id)
        if stored is not None:
            stored.commit = head
    row.commit = head


def _sub_session_files_ref(row: FactoryWorktree) -> str:
    """The Git ref that keeps the uncommitted files of a sub-session that ended on its own."""
    return f"refs/cowork/sub-session-files/{managed_key(f'{row.session_id}/{row.resource_id}')}"


def _keep_files(manager: WorkspaceManager, row: FactoryWorktree) -> None:
    """Before the folder of a sub-session that ended on its own goes, as at ``/exit``, keep its uncommitted files under
    ``_sub_session_files_ref``, since nobody was shown what goes. A restore puts them back. Files that can't be read or
    kept stop the removal. Call it after ``_keep_commits``, which records the folder's commit on the row."""
    if row.kind != "worktree" or row.source_path is None or row.commit is None or not Path(row.path).is_dir():
        return
    try:
        if _folder_files(row):
            saved = manager.save_files(Path(row.path), row.commit)
            manager.git.run(Path(row.source_path), "update-ref", _sub_session_files_ref(row), saved)
    except WorkspaceError as error:
        raise WorktreeRefused("checkout_failed", str(error)) from error


def _put_back_files(manager: WorkspaceManager, row: FactoryWorktree) -> None:
    """Give a sub-session's restored folder the files ``_keep_files`` kept. Their ref stays until the whole restore is
    recorded, since one that fails removes the folder again."""
    if row.source_path is None:
        return
    try:
        saved = manager.git.run(
            Path(row.source_path), "rev-parse", "--verify", "--quiet", _sub_session_files_ref(row), check=False)
        if saved.returncode == 0:
            manager.put_back_files(Path(row.path), saved.stdout.strip())
    except WorkspaceError as error:
        raise WorktreeRefused("checkout_failed", str(error)) from error


def forget_kept_work(*, db_uri: str, owner_user_id: str, session_id: str) -> None:
    """Drop the refs that keep a sub-session's commits and files, once its records are deleted and nothing can bring it
    back. A folder still on disk holds its own commit and files, and a repository that is gone has no refs to drop."""
    with read_transaction(db_uri=db_uri) as session:
        rows = _session_rows(session, owner_user_id=owner_user_id, session_id=session_id)
        session.expunge_all()
    for row in rows:
        if row.kind != "worktree" or row.source_path is None or not Path(row.source_path).is_dir():
            continue
        for ref in (_sub_session_ref(row), _sub_session_files_ref(row)):
            _manager(_row_root(row)).git.run(Path(row.source_path), "update-ref", "-d", ref)


class AddedFolder(BaseModel):
    """The folder a running agent got in a repository that its ``repository_add`` added to its work item: a detached
    worktree for an agent that writes no code (``add_reader_worktree``), or the branch's folder for a writer
    (``branch_worktrees.add_branch_folder``)."""

    worktree: WorktreeEntry
    #: The branch the folder is on, or the branch or base branch it is detached at.
    ref: str


def add_reader_worktree(
    *, db_uri: str, owner_user_id: str, session_id: str, work_item_id: str, resource_id: str,
) -> AddedFolder:
    """Make a detached worktree of one of the work item's repositories for a running agent that writes no code, after
    its other folders, as ``prepare_worktrees`` makes a reader's: at the work item's branch where the branch step made
    it there, and at the repository's base branch otherwise. Its row joins the session's, so ``release_worktrees``
    removes it when the agent ends and a restore makes it again. It gets no ``.worktreeinclude`` copy and no setup
    now, since those run in desktop main's environment: the session's next restore runs both."""
    _check_session_id(session_id)
    with session_worktree_lock(session_id), ExitStack() as preparation:
        item = get_work_item(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id)
        with read_transaction(db_uri=db_uri) as session:
            if session.exec(select(FactoryBranchLease.worktree_id).where(FactoryBranchLease.session_id == session_id)).first():
                raise WorktreeRefused("checkout_failed", "The session works in its branch's folders")
            existing = _session_rows(session, owner_user_id=owner_user_id, session_id=session_id)
            retired = retired_branch_tips(session=session, work_item_id=item.id)
            project = _project(session, project_id=item.project_id)
        if any(row.work_item_id != item.id for row in existing):
            raise WorktreeRefused("checkout_failed", _OTHER_OWNER)
        repository = next((repo for repo in item.repositories if repo.resource_id == resource_id), None)
        resource = _repositories(project.code).get(resource_id)
        if repository is None or resource is None:
            raise WorktreeRefused("checkout_failed", f"Repository {resource_id} is not one of the work item's repositories")
        if any(row.resource_id == resource_id for row in existing):
            raise WorktreeRefused("checkout_failed", f"The session already has a folder of {resource.name}")
        ref = reader_revision(item=item, repository=repository, retired=retired)
        reads_base = resource_id in retired or not (item.branch and repository.branch_created_at)
        root = preparation.enter_context(folder_at_start(db_uri=db_uri, owner=owner_user_id, project_id=item.project_id))
        manager = _manager(root)
        _private_folders(root, "workspaces", session_id)
        made = _make(
            manager, session_id=session_id, position=max((row.position for row in existing), default=-1) + 1,
            resource=resource, base_branch=ref,
            fallback_branch=repository.base_branch if retired.get(resource_id) else None,
            base_remote=resource.remote_for_branch(repository.base_branch) if reads_base else None,
        )
        try:
            [row] = _record(db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id,
                            owner=_RowOwner.of_work_item(item), made=[made], root=root)
        except BaseException:
            _undo(manager, session_id=session_id, made=[
                _MadeFolder(name=resource.id, checkout=made.source_path, path=made.path),
            ])
            raise
    return AddedFolder(worktree=_entry(row, source_dirty=made.source_dirty, reused=False), ref=ref)


class AgentFolders:
    """The folder each next-agent ask's agent would work in first on Claude Code, for the ask to read the Claude
    settings that apply there. One read transaction names them all, reading each Project's folders once."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._projects: dict[str, _ProjectFolders] = {}

    def folder(self, *, item: WorkItem, flow_agent: FlowAgent, part_label: str | None = None) -> AgentFolder | None:
        """Where ``flow_agent`` would start on ``item``, as preparing its folders after its Start would put it.
        Raises ``WorkItemNotFound`` when the Project is gone.

        An agent that writes no code gets a new worktree of its first repository's checkout, made at
        ``reader_revision``. On a work item with no repository, it works in the Project's first plain folder in
        place, or else in a private folder. A writer inherits its branch's folder in its first repository as it
        is, once that folder is there, and otherwise gets a new worktree of the checkout made where
        ``branch_worktrees.writer_start`` says. A writer on a work item with none works in the Project's
        only repository, which its branch step takes (``only_repository``). This runs no Git and doesn't check that
        a folder exists, so preparing can still refuse a folder named here.

        None when preparing would refuse for want of a repository, a base branch or the work item's branch, or
        when the repository has no checkout on this computer.
        """
        project = self._projects.get(item.project_id)
        if project is None:
            project = self._projects[item.project_id] = _project(self._session, project_id=item.project_id)
        if flow_agent in DETACHED_AGENTS:
            return self._reader_folder(item=item, project=project)
        return self._writer_folder(item=item, flow_agent=flow_agent, part_label=part_label, project=project)

    def _reader_folder(self, *, item: WorkItem, project: _ProjectFolders) -> AgentFolder | None:
        if item.repositories:
            first = item.repositories[0]
            retired = retired_branch_tips(session=self._session, work_item_id=item.id)
            return _checkout_folder(
                project=project, repository=first, ref=reader_revision(item=item, repository=first, retired=retired),
                reading_base=not (item.branch and first.branch_created_at) or first.resource_id in retired,
            )
        if folders := project.no_repository_folders(log=False):
            return AgentFolder(path=str(Path(folders[0].path).expanduser()), base_ref=None)
        return None if project.needs_repository(work_kind=item.work_kind) else AgentFolder.private()

    def _writer_folder(
        self, *, item: WorkItem, flow_agent: FlowAgent, part_label: str | None, project: _ProjectFolders,
    ) -> AgentFolder | None:
        from cowork.factory.branch_worktrees import writer_start

        repositories = item.repositories
        if not repositories and flow_agent in CODE_FIRST_AGENTS:
            # Build's and Debug's branch step writes the Project's only repository into a work item with none, and
            # refuses one in a Project with several.
            try:
                repositories = only_repository(session=self._session, project_id=item.project_id)
            except (NoRepositorySelected, WorkItemRepositoryError):
                return None
        start = writer_start(
            session=self._session, item=item.model_copy(update={"repositories": repositories}),
            flow_agent=flow_agent, part_label=part_label,
        )
        if start is None or start.repository.resource_id not in _repositories(project.code):
            return None
        if start.folder is not None:
            return AgentFolder(path=start.folder, base_ref=None)
        return _checkout_folder(
            project=project, repository=start.repository, ref=start.ref, reading_base=start.ref == start.repository.base_branch,
        )


def _checkout_folder(*, project: _ProjectFolders, repository: WorkItemRepository, ref: str | None, reading_base: bool) -> AgentFolder | None:
    """A new worktree of ``repository``'s checkout made at ``ref``, or None when there is no checkout or ref."""
    resource = _repositories(project.code).get(repository.resource_id)
    if resource is None or resource.local_path is None or checkout_problem(resource) is not None or not ref:
        return None
    if reading_base and (remote := resource.remote_for_branch(ref)):
        ref = f"refs/remotes/{remote}/{ref}"
    return AgentFolder(path=str(Path(resource.local_path).expanduser()), base_ref=ref)


def _coordinator_project_id(*, db_uri: str, owner_user_id: str, session_id: str) -> str:
    """The project of the owner's open coordinator launch for this session. Raises ``SessionNotFound``."""
    launch = active_launch(db_uri=db_uri, session_id=session_id)
    if (launch is None or launch.user_id != owner_user_id or launch.work_item_id is not None
            or SessionLaunchingData.model_validate(launch.data).flow_agent != "coordinator"):
        raise SessionNotFound
    return launch.project_id


def _prepare_coordinator(
    *, db_uri: str, owner_user_id: str, session_id: str, environment: dict[str, str], deadline: float,
) -> PreparedFolders:
    """A worktree of each of the project's repositories with a remote at its default branch, else its plain folders
    or a private folder."""
    with session_worktree_lock(session_id), ExitStack() as preparation:
        project_id = _coordinator_project_id(db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id)
        with read_transaction(db_uri=db_uri) as session:
            existing = _session_rows(session, owner_user_id=owner_user_id, session_id=session_id)
            project = _project(session, project_id=project_id)
        root = preparation.enter_context(folder_at_start(db_uri=db_uri, owner=owner_user_id, project_id=project_id))
        if existing:
            if any(row.work_item_id is not None or row.project_id != project_id for row in existing):
                raise WorktreeRefused("checkout_failed", _OTHER_OWNER)
            return _restore_locked(
                db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, environment=environment,
                deadline=deadline,
            )
        owner = _RowOwner.of_project(project_id)
        repositories = project.remote_repositories()
        if not repositories:
            if folders := project.plain_folders():
                return _project_folders(
                    db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=owner, folders=folders,
                )
            return _private_folder(db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=owner, root=root)
        return _make_worktrees(
            db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=owner, root=root, code=project.code,
            selected=[(resource, resource.default_branch or "") for resource in repositories],
            base_remotes={resource.id: resource.default_branch_remote for resource in repositories},
            environment=environment, deadline=deadline,
        )


def _make_worktrees(
    *, db_uri: str, owner_user_id: str, session_id: str, owner: _RowOwner, root: Path, code: CodeProject,
    selected: list[tuple[RepositoryResource, str]], environment: dict[str, str], deadline: float,
    fallback_branches: dict[str, str] | None = None,
    base_remotes: dict[str, str | None] | None = None, at_commits: bool = False, runs_setup: bool = True,
) -> PreparedFolders:
    """Make a worktree of each selected repository at its base branch, or with
    ``at_commits`` at the commit named in its place. A work item's worktrees
    then get their include copy and setup; the coordinator's get neither, and
    a sub-session's get only the copy (``runs_setup``)."""
    manager = _manager(root)
    _private_folders(root, "workspaces", session_id)
    _clear_leftovers(
        manager, session_id=session_id, checkouts={resource.id: resource.local_path for resource, _ in selected},
    )
    made: list[_Made] = []
    try:
        for position, (resource, base_branch) in enumerate(selected):
            made.append(_make(
                manager, session_id=session_id, position=position, resource=resource, base_branch=base_branch,
                fallback_branch=fallback_branches.get(resource.id) if fallback_branches else None,
                base_remote=base_remotes.get(resource.id) if base_remotes else None, at_commit=at_commits,
            ))
        rows = _record(db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=owner, made=made, root=root)
    except BaseException:
        _undo(manager, session_id=session_id, made=[
            _MadeFolder(name=entry.resource.id, checkout=entry.source_path, path=entry.path) for entry in made
        ])
        prune_workspace_parent(manager.root, session_id)
        raise
    setup = None
    if owner.work_item_id is not None:
        setup = _prepare(
            db_uri=db_uri, code=code,
            targets=[_Target(row=row, resource=entry.resource) for row, entry in zip(rows, made, strict=True)],
            environment=environment, deadline=deadline, runs_setup=runs_setup,
        )
    return PreparedFolders(
        worktrees=[
            _entry(row, source_dirty=entry.source_dirty, reused=False) for row, entry in zip(rows, made, strict=True)
        ],
        setup=setup,
    )


def _record(
    *, db_uri: str, owner_user_id: str, session_id: str, owner: _RowOwner, made: list[_Made], root: Path,
) -> list[FactoryWorktree]:
    """Record the made worktrees. A coordinator's need no copy or setup, so each is prepared once it exists."""
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        rows = [
            FactoryWorktree(
                public_id=_new_public_id(), owner_user_id=owner_user_id, session_id=session_id,
                work_item_id=owner.work_item_id, project_id=owner.project_id, position=entry.position,
                kind="worktree", root_path=str(root), resource_id=entry.resource.id, source_path=entry.source_path, path=entry.path,
                commit=entry.commit, base_branch=entry.base_branch, created_at=now,
                prepared_at=now if owner.work_item_id is None else None,
            )
            for entry in made
        ]
        session.add_all(rows)
        session.flush()
        for row in rows:
            session.refresh(row)
        session.expunge_all()
    return rows


class _Folder(NamedTuple):
    """A folder that needs no copy or setup: one of the Project's, or a private one."""

    resource_id: str | None
    path: str
    public_id: str | None


def _record_folders(
    *, db_uri: str, owner_user_id: str, session_id: str, owner: _RowOwner, kind: WorktreeKind,
    folders: list[_Folder], root: Path | None = None,
) -> list[FactoryWorktree]:
    """Record folders that need no copy or setup, so each is prepared once it exists."""
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        rows = [
            FactoryWorktree(
                public_id=folder.public_id, owner_user_id=owner_user_id, session_id=session_id,
                work_item_id=owner.work_item_id, project_id=owner.project_id, position=position, kind=kind, resource_id=folder.resource_id,
                source_path=None, path=folder.path, root_path=str(root) if root is not None else None, commit=None, created_at=now, prepared_at=now,
            )
            for position, folder in enumerate(folders)
        ]
        session.add_all(rows)
        session.flush()
        for row in rows:
            session.refresh(row)
        session.expunge_all()
    return rows


def _current_project_folder(folder: str) -> str:
    if not Path(folder).is_dir():
        raise WorktreeRefused("checkout_failed", f"The Project's folder {folder} is missing")
    return folder


def _project_folders(
    *, db_uri: str, owner_user_id: str, session_id: str, owner: _RowOwner, folders: list[PlainFolder],
) -> PreparedFolders:
    # The Project's own folders: Cowork never removes them, so they get no public id.
    rows = _record_folders(
        db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=owner, kind="project_folder",
        folders=[_Folder(folder.resource_id, _current_project_folder(folder.path), None) for folder in folders],
    )
    return PreparedFolders(worktrees=[_entry(row, source_dirty=False, reused=False) for row in rows], setup=None)


def _make_private_folder(manager: WorkspaceManager, *, session_id: str) -> str:
    """Make the session's empty private folder, mode 0700."""
    _private_folders(manager.root, "workspaces", session_id, PRIVATE_FOLDER_NAME)
    return str(_managed_path(manager, session_id=session_id, name=PRIVATE_FOLDER_NAME))


def _private_folder(*, db_uri: str, owner_user_id: str, session_id: str, owner: _RowOwner, root: Path) -> PreparedFolders:
    manager = _manager(root)
    _private_folders(root, "workspaces", session_id)
    _clear_leftovers(manager, session_id=session_id, checkouts={})
    path = _make_private_folder(manager, session_id=session_id)
    try:
        [row] = _record_folders(
            db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, owner=owner, kind="private_folder",
            folders=[_Folder(None, path, _new_public_id())], root=root,
        )
    except BaseException:
        _undo(manager, session_id=session_id, made=[_MadeFolder(name=PRIVATE_FOLDER_NAME, checkout=None, path=path)])
        prune_workspace_parent(manager.root, session_id)
        raise
    return PreparedFolders(worktrees=[_entry(row, source_dirty=False, reused=False)], setup=None)


def restore_worktrees(*, db_uri: str, owner_user_id: str, session_id: str, environment: dict[str, str]) -> PreparedFolders:
    """Bring back each of the session's folders that is gone, at its path and commit."""
    from cowork.factory.branch_worktrees import restored_folders

    deadline = _setup_deadline()
    _check_session_id(session_id)
    with session_worktree_lock(session_id):
        restored = restored_folders(db_uri=db_uri, owner=owner_user_id, session_id=session_id)
        if restored is not None:
            return restored
        return _restore_locked(
            db_uri=db_uri, owner_user_id=owner_user_id, session_id=session_id, environment=environment,
            deadline=deadline,
        )


def _restore_source(manager: WorkspaceManager, row: FactoryWorktree, resource: RepositoryResource) -> _Checkout:
    """The repository to add the worktree from, read at its root as prepare
    reads it: the one the repository's current checkout is in, else the
    recorded one."""
    for checkout in (resource.local_path, row.source_path):
        if not checkout:
            continue
        inspection = manager.inspect(checkout)
        if inspection.is_git and inspection.repository_root is not None:
            return _Checkout(root=inspection.repository_root, dirty=inspection.dirty)
    raise WorktreeRefused("checkout_failed", f"The checkout of {resource.name} is missing")


def _readd(manager: WorkspaceManager, *, row: FactoryWorktree, resource: RepositoryResource) -> _Checkout:
    """Add a removed worktree back at its path and commit. Answers the repository it came from."""
    if (
        row.resource_id is None or row.commit is None or not _COMMIT.fullmatch(row.commit)
        or row.path != str(_managed_path(manager, session_id=row.session_id, name=row.resource_id))
    ):
        raise WorktreeRefused("checkout_failed", "The worktree's record names a path or commit Cowork did not make")
    try:
        checkout = _restore_source(manager, row, resource)
    except WorkspaceError as error:
        raise WorktreeRefused("checkout_failed", str(error)) from error
    try:
        # --force --force adds over a record Git keeps for a folder that went,
        # a locked one included.
        manager.git.run(Path(checkout.root), "worktree", "add", "--force", "--force", "--detach", row.path, row.commit)
    except WorkspaceError as error:
        _undo(manager, session_id=row.session_id, made=[
            _MadeFolder(name=resource.id, checkout=checkout.root, path=row.path),
        ])
        raise WorktreeRefused("checkout_failed", str(error)) from error
    _private_folders(manager.root, "workspaces", row.session_id, resource.id)
    return checkout


def _clear_left_folder(manager: WorkspaceManager, *, session_id: str, name: str, source_path: str | None) -> None:
    """Clear what is still at the path of a removed folder a restore makes
    again: the worktree a restore stopped after its ``git worktree add`` left,
    what a removal could not delete, or a link, which goes without what it
    points at."""
    path = str(_managed_path(manager, session_id=session_id, name=name))
    if not os.path.lexists(path):
        return
    try:
        _discard(manager, session_id=session_id, name=name, source_path=source_path, path=path)
    except WorkspaceError as error:
        raise WorktreeRefused("checkout_failed", str(error)) from error


def _restore_locked(
    *, db_uri: str, owner_user_id: str, session_id: str, environment: dict[str, str], deadline: float,
    retry_setup: bool = False, sub_session: bool = False,
) -> PreparedFolders:
    """``sub_session`` says so for one that hasn't launched yet; a launched one's launch does."""
    with read_transaction(db_uri=db_uri) as session:
        rows = _session_rows(session, owner_user_id=owner_user_id, session_id=session_id)
        if not rows:
            raise SessionNotFound
        project_id = rows[0].project_id
        if rows[0].work_item_id is not None:
            item = session.get(FactoryWorkItemRow, rows[0].work_item_id)
            if item is None:
                raise SessionNotFound
            project_id = item.project_id
        assert project_id is not None
        project = _project(session, project_id=project_id)
        sub_session = sub_session or is_sub_session_in_transaction(session=session, session_id=session_id)
        session.expunge_all()
    # A coordinator's worktrees get no include copy and no setup.
    sets_up = rows[0].work_item_id is not None
    previous_setup = _last_setup(rows) if retry_setup else None
    retry_failed = previous_setup is not None and not previous_setup.ok
    repositories = _repositories(project.code)
    entries: list[WorktreeEntry] = []
    targets: list[_Target] = []
    readded: list[tuple[WorkspaceManager, FactoryWorktree]] = []
    present: list[FactoryWorktree] = []
    try:
        for row in rows:
            if row.kind == "project_folder":
                row.path = _current_project_folder(project.current_path(row=row))
                present.append(row)
                entries.append(_entry(row, source_dirty=False, reused=True))
                continue
            manager = _manager(_row_root(row))
            _private_folders(manager.root, "workspaces", session_id)
            if Path(row.path) != _managed_path(manager, session_id=session_id, name=_folder_name(row)):
                raise WorktreeRefused("checkout_failed", "The recorded working folder has moved")
            # A folder is there only when its path is a folder itself: a link
            # there, even one to a folder, is moved aside and the folder made
            # again. A removed folder is made again even when something is at
            # its path, such as the bare worktree of a restore that stopped
            # between its git worktree add and its record.
            if row.removed_at is None and os.path.isdir(row.path) and not os.path.islink(row.path):
                present.append(row)
                if sets_up and row.kind == "worktree" and (row.prepared_at is None or retry_failed):
                    targets.append(_Target(row=row, resource=_resource(repositories, row)))
                entries.append(_entry(row, source_dirty=_source_dirty(manager, row.source_path), reused=True))
                continue
            if sub_session and row.removed_at is None:
                # The person deleted the folder by hand. Its repository still knows where it stood, and a restore that
                # stops after the row reads removed never looks again.
                _keep_commits(manager, db_uri=db_uri, row=row)
            if row.removed_at is None:
                # Recorded before the folder is made again, so a restore that
                # stops part way leaves a removed row, which the next restore
                # clears and makes again.
                assert row.id is not None
                _mark_removed(db_uri=db_uri, row_id=row.id, owner_user_id=owner_user_id, work_item_id=row.work_item_id)
            if row.kind == "private_folder":
                _clear_left_folder(manager, session_id=session_id, name=PRIVATE_FOLDER_NAME, source_path=None)
                row.path = _make_private_folder(manager, session_id=session_id)
                row.prepared_at = datetime.now(UTC)
                readded.append((manager, row))
                entries.append(_entry(row, source_dirty=False, reused=False))
                continue
            resource = _resource(repositories, row)
            _clear_left_folder(manager, session_id=session_id, name=resource.id, source_path=row.source_path)
            checkout = _readd(manager, row=row, resource=resource)
            row.source_path = checkout.root
            row.prepared_at = None if sets_up else datetime.now(UTC)
            readded.append((manager, row))
            if sub_session:
                _put_back_files(manager, row)
            if sets_up:
                targets.append(_Target(row=row, resource=resource))
            entries.append(_entry(row, source_dirty=checkout.dirty, reused=False))
        _mark_present(db_uri=db_uri, rows=present + [row for _, row in readded])
    except BaseException:
        for manager, row in readded:
            _undo(manager, session_id=session_id, made=[
                _MadeFolder(name=_folder_name(row), checkout=row.source_path, path=row.path),
            ])
        raise
    if sub_session:
        for manager, row in readded:
            if row.kind == "worktree" and row.source_path is not None:
                manager.git.run(Path(row.source_path), "update-ref", "-d", _sub_session_files_ref(row), check=False)
    if targets:
        setup = _prepare(
            db_uri=db_uri, code=project.code, targets=targets, environment=environment,
            deadline=deadline, runs_setup=not sub_session,
        )
    else:
        setup = _last_setup(rows)
    return PreparedFolders(worktrees=entries, setup=setup)


def _resource(repositories: dict[str, RepositoryResource], row: FactoryWorktree) -> RepositoryResource:
    resource = repositories.get(row.resource_id or "")
    if resource is None:
        raise WorktreeRefused("checkout_failed", f"Repository {row.resource_id} is no longer in this Project")
    return resource


def _last_setup(rows: list[FactoryWorktree]) -> SetupResult | None:
    """The setup result the session's last preparation stored."""
    prepared = [row for row in rows if row.prepared_at is not None]
    if not prepared:
        return None
    last = max(prepared, key=lambda row: row.prepared_at or datetime.min.replace(tzinfo=UTC))
    return SetupResult.model_validate_json(last.setup) if last.setup is not None else None


def _mark_present(*, db_uri: str, rows: list[FactoryWorktree]) -> None:
    """Store what a restore found or made: the folder is there, at this path and from this checkout."""
    with write_transaction(db_uri=db_uri) as session:
        for row in rows:
            stored = session.get(FactoryWorktree, row.id)
            if stored is not None:
                stored.removed_at = None
                stored.path = row.path
                stored.source_path = row.source_path
                stored.prepared_at = row.prepared_at


def _mark_prepared(*, db_uri: str, rows: list[FactoryWorktree], setup: SetupResult | None) -> None:
    now = datetime.now(UTC)
    stored_setup = setup.model_dump_json() if setup is not None else None
    with write_transaction(db_uri=db_uri) as session:
        for row in rows:
            stored = session.get(FactoryWorktree, row.id)
            if stored is not None:
                stored.prepared_at = now
                stored.setup = stored_setup


def _mark_removed(*, db_uri: str, row_id: int, owner_user_id: str, work_item_id: str | None) -> None:
    """Set the first removal time for exactly this owner's row, including a coordinator's NULL item."""
    with write_transaction(db_uri=db_uri) as session:
        session.exec(update(FactoryWorktree).where(
            FactoryWorktree.id == row_id,
            FactoryWorktree.owner_user_id == owner_user_id,
            FactoryWorktree.work_item_id == work_item_id,
            col(FactoryWorktree.removed_at).is_(None),
        ).values(removed_at=datetime.now(UTC)))


def _folder_name(row: FactoryWorktree) -> str:
    """The name of a worktree's or private folder's folder under the session's folder."""
    name = row.resource_id if row.kind == "worktree" else PRIVATE_FOLDER_NAME
    assert name is not None
    return name


def _remove(manager: WorkspaceManager, row: FactoryWorktree) -> None:
    _discard(manager, session_id=row.session_id, name=_folder_name(row), source_path=row.source_path, path=row.path)


def _clear_removed(manager: WorkspaceManager, row: FactoryWorktree) -> bool:
    """Remove what is at a removed row's path: the folder of a restore that
    stopped between its ``git worktree add`` and its record. Answers whether
    anything was there."""
    if not os.path.lexists(row.path):
        return False
    _remove(manager, row)
    return True


def remove_worktree(*, db_uri: str, owner_user_id: str, worktree_id: str) -> bool:
    """Remove one of a session's folders and keep its row.

    A folder already removed answers True again and keeps its removal time.
    What a stopped restore left at its path still goes.
    """
    with read_transaction(db_uri=db_uri) as session:
        found = session.exec(select(FactoryWorktree).where(FactoryWorktree.public_id == worktree_id)).first()
        if found is None or found.owner_user_id != owner_user_id:
            raise WorktreeNotFound
        session_id, item_id = found.session_id, found.work_item_id
        branch = session.get(FactoryBranchWorktree, found.id)
    if branch is not None:
        from cowork.factory.branch_worktrees import remove_branch_folder
        return remove_branch_folder(db_uri=db_uri, owner=owner_user_id, worktree_id=worktree_id,
                                    item_id=branch.work_item_id)
    with session_worktree_lock(session_id):
        with read_transaction(db_uri=db_uri) as session:
            row = session.exec(select(FactoryWorktree).where(FactoryWorktree.public_id == worktree_id)).first()
            if (row is None or row.owner_user_id != owner_user_id or row.work_item_id != item_id
                    or row.session_id != session_id):
                raise WorktreeNotFound
            sub_session = is_sub_session_in_transaction(session=session, session_id=session_id)
            session.expunge(row)
        manager = _manager(_row_root(row))
        if row.removed_at is None:
            if sub_session:
                _keep_commits(manager, db_uri=db_uri, row=row)
            _remove(manager, row)
            assert row.id is not None
            _mark_removed(db_uri=db_uri, row_id=row.id, owner_user_id=owner_user_id, work_item_id=item_id)
        else:
            _clear_removed(manager, row)
    return True


def release_worktrees(*, db_uri: str, owner_user_id: str, session_id: str, expected_seq: int | None = None) -> list[str]:
    """Remove every folder of the session that is still there. Answers the IDs removed now.

    What a stopped restore left at a removed folder's path goes too, unnamed
    in the answer. The Project's own folder is never removed.
    """
    session_id = _check_session_id(session_id)
    with session_worktree_lock(session_id):
        from cowork.factory.branch_worktrees import release_in_transaction
        with write_transaction(db_uri=db_uri) as session:
            rows = _session_rows(session, owner_user_id=owner_user_id, session_id=session_id)
            if expected_seq is None:
                # End agent may run where no tab holds the session's launch seq. Once End agent
                # ended the newest launch, no process can hold these folders, so its release
                # needs no seq.
                newest = last_launch_state_in_transaction(session=session, session_id=session_id)
                if newest is not None and ended_by_user_in_transaction(session=session, launch=newest[0]):
                    expected_seq = newest[0].seq
            # Keep this check inside the same session lock as prepare and restore. A retry
            # cannot remove folders the replacement process has already acquired.
            launch = launch_for_sequence(session=session, session_id=session_id, expected_seq=expected_seq)
            if expected_seq is None and launch is not None and launch.harness in ("codex_engine", "anton"):
                # An engine prepare may have queued this release before its go
                # committed. Only the confirmed launch can release it now.
                if active_launch_in_transaction(session=session, session_id=session_id) is not None:
                    raise LaunchSequenceError(status_code=428, detail="X-Cowork-Launch-Seq is required for the active engine launch")
            if launch is not None and launch.harness == "anton":
                from cowork.factory.engine_branch_use import engine_branch_busy

                if (engine_branch_busy(db_uri=db_uri, session_id=session_id)
                        or active_launch_in_transaction(session=session, session_id=session_id) is not None):
                    raise LaunchSequenceError(status_code=409, detail="The Anton agent is still using its working folders.")
            if launch is not None and launch.harness == "codex_tab":
                from cowork.factory.work_item_cleanup import remove_tab_skill_copies
                remove_tab_skill_copies(session=session, session_id=session_id, owner=owner_user_id)
            if release_in_transaction(session=session, session_id=session_id, owner=owner_user_id):
                return []
            if not rows:
                raise SessionNotFound
            sub_session = is_sub_session_in_transaction(session=session, session_id=session_id)
            # End agent and the work item's close list what they lose before the person confirms. No other end does.
            ended = last_launch_state_in_transaction(session=session, session_id=session_id)
            keeps_files = sub_session and ended is not None and not ended_by_user_in_transaction(session=session, launch=ended[0])
            session.expunge_all()
        managers_to_prune: set[WorkspaceManager] = set()
        removed: list[str] = []
        for row in rows:
            if row.kind == "project_folder":
                continue
            manager = _manager(_row_root(row))
            if row.removed_at is not None:
                if _clear_removed(manager, row):
                    managers_to_prune.add(manager)
                continue
            if sub_session:
                _keep_commits(manager, db_uri=db_uri, row=row)
            if keeps_files:
                _keep_files(manager, row)
            _remove(manager, row)
            assert row.id is not None
            _mark_removed(db_uri=db_uri, row_id=row.id, owner_user_id=owner_user_id, work_item_id=row.work_item_id)
            removed.append(str(row.public_id))
            managers_to_prune.add(manager)
        for manager in managers_to_prune:
            prune_workspace_parent(manager.root, session_id)
    return removed
