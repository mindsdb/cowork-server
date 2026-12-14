from __future__ import annotations

import difflib
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Protocol

from cowork.coding.contracts import (
    DiffFile,
    GitIdentity,
    GitState,
    WorkspaceCleanupStatus,
    WorkspaceInspection,
    WorkspaceKind,
    WorkspaceReasonCode,
)
from cowork.coding.git_transport import ALLOWED_GIT_PROTOCOLS
from cowork.coding.local_copy import LocalCopyError, LocalCopyManager, force_remove
from cowork.coding.pending_removals import PendingRemovals
from cowork.coding.workspace_key import managed_key
from cowork.common.paths import O_NOFOLLOW, open_fd
from cowork.common.settings.app_settings import get_app_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UsageRoots:
    workspace: tuple[Path, ...]
    recovery: tuple[Path, ...]


class WorkspaceError(RuntimeError):
    """A workspace cannot be prepared or used as asked.

    ``reason`` names the cases a client words itself, in the person's
    language; ``folder`` is the project folder the message is about.
    """

    def __init__(
        self, message: str = "", *, reason: WorkspaceReasonCode | None = None, folder: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.folder = folder

    @classmethod
    def in_folder(cls, folder: str, exc: Exception) -> WorkspaceError:
        """``exc`` about one of a project's folders, named so the person knows which."""
        return cls(f"{folder}: {exc}", reason=getattr(exc, "reason", None), folder=folder)


class GitUnavailableError(WorkspaceError):
    """Git is not installed or cannot be found by this runtime."""


class GitIdentityMissingError(WorkspaceError):
    """Git has no author identity for commits on this computer.

    Raised before a commit is attempted so the caller can ask for a name and
    email instead of surfacing Git's rejection after a rolled-back attempt.
    """

    code = "git_identity_missing"

    def __init__(self, missing: list[str], detail: str = "") -> None:
        fields = " and ".join(field.removeprefix("user.") for field in missing) or "identity"
        super().__init__(
            f"Git needs your {fields} before it can commit on this computer. "
            "Set them once and the commit can be retried; nothing in the task is lost."
        )
        self.missing = list(missing)
        self.detail = detail


# A worktree is a Git checkout, so isolation needs a repository with a commit.
# Tasks on other folders work in them directly.
NOT_A_REPOSITORY = "This folder isn't a Git repository. Initialize Git to use a Worktree"
NO_COMMITS = "This repository has no commits yet. Make a first commit to use a Worktree"
# Review compares against a starting commit, so an in-place task without one
# works in the folder but has nothing to compare to.
NO_REVIEW_WITHOUT_GIT = "This folder isn't a Git repository, so the task's changes cannot be reviewed. Initialize Git to review them."
NO_REVIEW_WITHOUT_COMMITS = "This repository has no commits yet, so the task's changes cannot be reviewed. Make a first commit to review them."
WRITES_HELD = "Until you allow writes, the agent can read the folder but must ask before changing it."
MAX_DIFF_FILES = 250
MAX_TEXT_DIFF_BYTES = 2 * 1024 * 1024
MAX_TOTAL_DIFF_BYTES = 4 * 1024 * 1024
SNAPSHOT_TRUNCATED_MARKER = (
    "Snapshot truncated because this task has a large combined patch. Open the worktree to recover the rest.\n"
)
_TASK_ROOT_METADATA = (".DS_Store", "Thumbs.db", "desktop.ini")
_RELEASE_METADATA = "release.json"
# Ignored folders a worktree release may drop because tools recreate them on
# their own. Anything else ignored (dependencies, .env, build output) keeps
# the workspace in place.
_SELF_REBUILDING_CACHES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})


class ReleaseRefused(WorkspaceError):
    """A workspace cannot be released without losing something."""


def _write_atomically(path: Path, text: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _org_mode() -> bool:
    return get_app_settings().tenancy_mode == "org"


@dataclass(frozen=True)
class PreparedWorkspace:
    source_path: Path
    workspace_path: Path
    kind: WorkspaceKind
    repository_root: Path | None
    base_revision: str | None
    source_dirty: bool
    warning: str | None


@dataclass(frozen=True)
class ApplyPlan:
    """A validated, typed handoff plan for one isolated workspace."""

    kind: WorkspaceKind
    git_patch: Path | None = None
    local_paths: tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        return self.git_patch is not None or bool(self.local_paths)

    def __post_init__(self) -> None:
        if self.kind == WorkspaceKind.git_worktree and self.local_paths:
            raise ValueError("a Git handoff plan cannot contain local-copy paths")
        if self.kind == WorkspaceKind.local_copy and self.git_patch is not None:
            raise ValueError("a local-copy handoff plan cannot contain a Git patch")


def _truncate_at_file_boundary(patch: Path, limit: int) -> int:
    """Cut a combined patch at the last whole-file diff that fits in ``limit`` bytes; return the kept size."""
    with patch.open("rb") as handle:
        head = handle.read(limit)
    boundary = head.rfind(b"\ndiff --git ")
    kept = boundary + 1 if boundary >= 0 else 0
    os.truncate(patch, kept)
    return kept


def _platform_config_args() -> tuple[str, ...]:
    """Per-invocation Git config the host platform needs.

    Windows paths are limited to 260 characters unless Git opts in, and deep
    dependency trees in a task worktree routinely exceed that. Passing it per
    command avoids editing the user's repository or global config.
    """
    if sys.platform == "win32":
        return ("-c", "core.longpaths=true")
    return ()


class GitRunner:
    """Shell-free Git boundary shared by macOS and Windows."""

    @staticmethod
    def _working_directory(path: Path) -> Path:
        """Resolve the user-selected local folder before giving it to Git.

        Code Mode intentionally supports repositories anywhere the desktop user
        can access.  The directory therefore cannot be restricted to one server
        root, but it must be a real directory before it crosses the process
        boundary.
        """
        try:
            resolved = path.expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError("Choose an available local folder") from exc
        if not resolved.is_dir():
            raise WorkspaceError("Choose an available local folder")
        return resolved

    @staticmethod
    def _child_environment(*, environment: dict[str, str] | None, unset: Collection[str]) -> dict[str, str]:
        """Git's environment: this process's, with no terminal prompt, the
        caller's values and removals, and the protocol allowlist last."""
        child_environment = os.environ.copy()
        child_environment["GIT_TERMINAL_PROMPT"] = "0"
        child_environment.update(environment or {})
        for name in unset:
            child_environment.pop(name, None)
        # This is deliberately assigned after caller-provided values.
        # Project configuration cannot re-enable command-capable helpers
        # such as ``ext`` at the execution boundary.
        child_environment["GIT_ALLOW_PROTOCOL"] = ALLOWED_GIT_PROTOCOLS
        return child_environment

    def open_ref_transaction(self, cwd: Path, *, git_dir: Path, unset: Collection[str]) -> subprocess.Popen[str]:
        """Open the local Git protocol used to hold a prepared reference transaction."""
        if _org_mode():
            raise WorkspaceError("Local coding workspaces are not available on this deployment")
        return subprocess.Popen(
            ["git", *_platform_config_args(), "--no-replace-objects", "-c", f"core.hooksPath={os.devnull}",
             f"--git-dir={self._working_directory(git_dir)}", "update-ref", "--no-deref", "--stdin"],
            cwd=self._working_directory(cwd), env=self._child_environment(environment={}, unset=unset),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )

    def run(
        self,
        cwd: Path,
        *args: str,
        check: bool = True,
        input_text: str | None = None,
        stdin: IO[bytes] | None = None,
        environment: dict[str, str] | None = None,
        timeout: int = 120,
        unset: Collection[str] = (),
        started: Callable[[subprocess.Popen[str]], None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run Git in ``cwd`` and return what it printed.

        ``started``, when given, receives Git's process as soon as it starts,
        so another thread can kill it. That run starts Git with the same
        arguments and environment, and a timeout ends it the same way.
        """
        if _org_mode():
            raise WorkspaceError("Local coding workspaces are not available on this deployment")
        working_directory = self._working_directory(cwd)
        try:
            child_environment = self._child_environment(environment=environment, unset=unset)
            if started is None:
                result = subprocess.run(
                    ["git", *_platform_config_args(), *args],
                    # The directory is an explicit desktop capability selected by
                    # the user and validated above. Git is fixed, arguments are an
                    # argv array, and shell execution is disabled.
                    cwd=str(working_directory),  # lgtm[py/path-injection]
                    env=child_environment,
                    input=input_text,
                    stdin=stdin,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    check=False,
                    timeout=timeout,
                    shell=False,
                )
            else:
                with subprocess.Popen(
                    ["git", *_platform_config_args(), *args],
                    # The same boundary as subprocess.run above: a validated
                    # directory, a fixed program, an argv array and no shell.
                    cwd=str(working_directory),  # lgtm[py/path-injection]
                    env=child_environment,
                    stdin=subprocess.PIPE if input_text is not None else stdin,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    shell=False,
                ) as process:
                    try:
                        started(process)
                        stdout, stderr = process.communicate(input_text, timeout=timeout)
                    except subprocess.TimeoutExpired:
                        # As subprocess.run ends a run past its timeout. On
                        # POSIX the wait reaps Git without waiting for a
                        # helper that still holds its output pipes.
                        process.kill()
                        if sys.platform == "win32":
                            process.communicate()
                        else:
                            process.wait()
                        raise
                    except BaseException:
                        process.kill()
                        raise
                result = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
        except FileNotFoundError as exc:
            raise GitUnavailableError("Git is not installed or is not available on PATH") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorkspaceError(f"Git could not run: {exc}") from exc
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout or "Git command failed").strip()
            raise WorkspaceError(detail[:4_000])
        return result


def git_timed_out(*, error: WorkspaceError) -> bool:
    """Whether GitRunner.run raised ``error`` because Git ran past its timeout."""
    return isinstance(error.__cause__, subprocess.TimeoutExpired)


class WorkspaceRemovalQueue(Protocol):
    root: Path
    on_drained: Callable[[], None]

    def discard(self, path: Path) -> bool: ...
    def status(self) -> WorkspaceCleanupStatus: ...
    def retry(self) -> WorkspaceCleanupStatus: ...
    def wait(self, timeout: float | None = None) -> bool: ...


class WorkspaceManager:
    def __init__(
        self, root: Path, git: GitRunner | None = None, *, pending_removals: WorkspaceRemovalQueue | None = None,
    ) -> None:
        self.root = root
        # Git worktrees and local folder copies share a per-task parent. Codex
        # goal turns receive only a thread-level workspace root, so this layout
        # lets one narrowly scoped root cover every folder in a Code Project.
        self.worktrees_root = root / "workspaces"
        self.legacy_worktrees_root = root / "worktrees"
        self.snapshots_root = root / "snapshots"
        self.git = git or GitRunner()
        self.local_copies = LocalCopyManager(root, self.worktrees_root)
        # Under the coding root so moving a task folder here is a same-disk rename.
        self.pending_removals = pending_removals if pending_removals is not None else PendingRemovals(root / "pending-removal")
        self._mutation_lock = threading.RLock()
        self._refusals: dict[str, str] = {}
        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        self.snapshots_root.mkdir(parents=True, exist_ok=True)

    def inspect(self, raw_path: str) -> WorkspaceInspection:
        path = self._resolve_existing(raw_path)
        if path is None:
            return WorkspaceInspection(path=str(Path(raw_path).expanduser()), exists=False, is_directory=False, is_git=False)
        if not path.is_dir():
            return WorkspaceInspection(path=str(path), exists=True, is_directory=False, is_git=False)
        root = self._git_root(path)
        if root is None:
            return WorkspaceInspection(
                path=str(path),
                exists=True,
                is_directory=True,
                is_git=False,
            )
        status = self._status_lines(root)
        branch_result = self.git.run(root, "symbolic-ref", "--short", "-q", "HEAD", check=False)
        branch = branch_result.stdout.strip() or None
        revision = self._head_revision(root)
        return WorkspaceInspection(
            path=str(path),
            exists=True,
            is_directory=True,
            is_git=True,
            repository_root=str(root),
            branch=branch,
            revision=revision,
            dirty=bool(status),
            warning=(
                "The source repository has local changes. The task starts from the current HEAD in an isolated worktree; uncommitted source changes are not copied."
                if status and revision
                else None
            ),
        )

    def check_source(self, raw_path: str) -> None:
        """Reject a folder a worktree task cannot use, without the slower Git status work."""
        path = self._resolve_existing(raw_path)
        if path is None or not path.is_dir():
            raise WorkspaceError("Choose an existing local folder")
        root = self._git_root(path)
        if root is None:
            raise WorkspaceError(NOT_A_REPOSITORY, reason=WorkspaceReasonCode.not_a_repository)
        if self._head_revision(root) is None and not self._has_staged_files(root):
            raise WorkspaceError(NO_COMMITS, reason=WorkspaceReasonCode.no_commits)

    def initialize_git(self, raw_path: str) -> None:
        """Make a folder usable for a worktree task, as far as it can be without choosing files.

        A folder outside any repository gets ``git init``; repositories already
        inside it stay separate. A repository with nothing to commit then gets
        an empty starting commit, since a worktree needs one. A folder with
        files gets no commit: a worktree from an empty commit would hide those
        files from the task, and what the first commit holds is the user's call.
        """
        path = self._resolve_existing(raw_path)
        if path is None or not path.is_dir():
            raise WorkspaceError("Choose an existing local folder")
        root = self._git_root(path)
        if root is None:
            self.git.run(path, "init")
            root = path.resolve()
        elif self._head_revision(root) is not None or not self._nothing_to_commit(root):
            raise WorkspaceError("This folder is already in a Git repository")
        if self._nothing_to_commit(root):
            self._make_starting_commit(root)

    def can_initialize_git(self, raw_path: str) -> bool:
        """Whether ``initialize_git`` would change anything for this folder."""
        path = self._resolve_existing(raw_path)
        if path is None or not path.is_dir():
            return False
        root = self._git_root(path)
        return root is None or (self._head_revision(root) is None and self._nothing_to_commit(root))

    def ready_after_initialize_git(self, raw_path: str) -> bool:
        """Whether ``initialize_git`` would leave this folder ready for a worktree."""
        path = self._resolve_existing(raw_path)
        if path is None or not path.is_dir():
            return False
        if self._git_root(path) is None:
            # Any file at all would wait for the user's first commit.
            return next(path.iterdir(), None) is None
        return self.can_initialize_git(raw_path)

    def _has_staged_files(self, root: Path, *, environment: dict[str, str] | None = None) -> bool:
        # On an unborn branch Git compares the index against the empty tree.
        diff = self.git.run(root, "diff", "--cached", "--quiet", "--no-ext-diff", environment=environment, check=False)
        if diff.returncode not in (0, 1):
            raise WorkspaceError(diff.stderr.strip() or "Could not inspect the staged files")
        return diff.returncode == 1

    def _staged_baseline(self, root: Path) -> str:
        # write-tree may update the index cache. Take one coherent snapshot and
        # only give Git the copy, leaving the user's staging area byte-identical.
        index = root / self.git.run(root, "rev-parse", "--git-path", "index").stdout.strip()
        with tempfile.TemporaryDirectory(prefix="cowork-staged-") as temporary:
            snapshot = Path(temporary) / "index"
            try:
                shutil.copyfile(index, snapshot)
            except FileNotFoundError:
                raise WorkspaceError(NO_COMMITS, reason=WorkspaceReasonCode.no_commits) from None
            environment = {"GIT_INDEX_FILE": str(snapshot)}
            if not self._has_staged_files(root, environment=environment):
                raise WorkspaceError(NO_COMMITS, reason=WorkspaceReasonCode.no_commits)
            tree = self.git.run(root, "write-tree", environment=environment).stdout.strip()
        if self._head_revision(root) is not None:
            raise WorkspaceError("The source branch changed. Refresh repositories and try again")
        return self._commit_tree(root, tree, "Snapshot staged files for Code Mode")

    def _nothing_to_commit(self, root: Path) -> bool:
        status = self.git.run(root, "status", "--porcelain", "--untracked-files=all", "-z")
        return not status.stdout.strip("\0")

    def _make_starting_commit(self, root: Path) -> None:
        # Plumbing rather than ``git commit``: no hooks run, no signing prompt,
        # and the index is never read, so nothing of the user's gets staged.
        empty_tree = self.git.run(root, "hash-object", "-t", "tree", "-w", "--stdin", input_text="").stdout.strip()
        commit = self._commit_tree(root, empty_tree, "Initial commit")
        # HEAD names the unborn branch, so this creates that branch at the commit.
        try:
            self.git.run(root, "update-ref", "HEAD", commit, "")
        except WorkspaceError:
            # Another writer may already have supplied the first usable commit.
            if self._head_revision(root) is None:
                raise

    def _commit_tree(self, root: Path, tree: str, message: str) -> str:
        try:
            self.check_git_identity(str(root))
            identity: dict[str, str] = {}
        except GitIdentityMissingError:
            # Cowork creates the worktree baseline even without a configured identity.
            identity = {
                "GIT_AUTHOR_NAME": "Cowork", "GIT_AUTHOR_EMAIL": "cowork@localhost",
                "GIT_COMMITTER_NAME": "Cowork", "GIT_COMMITTER_EMAIL": "cowork@localhost",
            }
        return self.git.run(
            root, "commit-tree", "--no-gpg-sign", tree, "-m", message, environment=identity,
        ).stdout.strip()

    def in_place_root(self, raw_path: str) -> Path:
        """Return the folder an in-place task on ``raw_path`` works in.

        Inside a Git repository that is the repository, so review and the
        one-task-per-folder check see all of it. Any other folder, including
        one holding several repositories, is worked in as it is.
        """
        path = self._resolve_existing(raw_path)
        if path is None or not path.is_dir():
            raise WorkspaceError("Choose an existing local folder")
        return self._git_root(path) or path

    def prepare_in_place(self, raw_path: str) -> PreparedWorkspace:
        """Point a task at the user's folder itself; nothing is created."""
        root = self.in_place_root(raw_path)
        inspection = self.inspect(str(root))
        if not inspection.is_git or not inspection.revision:
            return PreparedWorkspace(
                source_path=root,
                workspace_path=root,
                kind=WorkspaceKind.direct_folder,
                repository_root=root if inspection.is_git else None,
                base_revision=None,
                source_dirty=False,
                warning=NO_REVIEW_WITHOUT_COMMITS if inspection.is_git else NO_REVIEW_WITHOUT_GIT,
            )
        return PreparedWorkspace(
            source_path=root,
            workspace_path=root,
            kind=WorkspaceKind.direct_folder,
            repository_root=root,
            base_revision=inspection.revision,
            source_dirty=inspection.dirty,
            warning=(
                "The folder already had uncommitted changes. They appear in this task's review alongside the agent's."
                if inspection.dirty
                else None
            ),
        )

    def prepare(
        self,
        session_id: str,
        raw_path: str,
        base_branch: str | None = None,
        *,
        include_local_changes: bool = False,
        preferred_commit: str | None = None,
    ) -> PreparedWorkspace:
        """Create an isolated worktree for a task."""
        with self._mutation_lock:
            inspection = self.inspect(raw_path)
            if not inspection.exists or not inspection.is_directory:
                raise WorkspaceError("Choose an existing local folder")
            if not inspection.is_git:
                raise WorkspaceError(NOT_A_REPOSITORY, reason=WorkspaceReasonCode.not_a_repository)

            repo = Path(inspection.repository_root or inspection.path)
            revision = inspection.revision
            if preferred_commit and len(preferred_commit) in (40, 64) and all(c in "0123456789abcdef" for c in preferred_commit):
                resolved = self.git.run(repo, "rev-parse", "--verify", "--end-of-options", f"{preferred_commit}^{{commit}}", check=False)
                if resolved.returncode == 0 and resolved.stdout.strip() == preferred_commit:
                    revision = preferred_commit
                else:
                    preferred_commit = None
            else:
                preferred_commit = None
            if base_branch and not preferred_commit:
                revision = self.branch_revision(repo, base_branch)
                if revision is None:
                    raise WorkspaceError(f"Base branch is unavailable: {base_branch}")
            warning = inspection.warning
            if revision is None:
                # Only the new worktree points at this commit.
                revision = self._staged_baseline(repo)
                warning = "The task starts from the staged files. Unstaged changes stay in the original folder."

            worktree = self.worktrees_root / managed_key(session_id)
            if worktree.exists():
                raise WorkspaceError("A managed worktree already exists for this task")
            worktree.parent.mkdir(parents=True, exist_ok=True)
            self.git.run(repo, "worktree", "add", "--detach", str(worktree), revision)
            if include_local_changes and inspection.dirty:
                from cowork.coding.source_changes import copy_source_changes

                try:
                    copy_source_changes(
                        self, repo, worktree, inspection.revision or revision, source_head=inspection.revision,
                    )
                except Exception:
                    self.git.run(repo, "worktree", "remove", "--force", str(worktree))
                    raise
            return PreparedWorkspace(
                source_path=repo,
                workspace_path=worktree,
                kind=WorkspaceKind.git_worktree,
                repository_root=repo,
                base_revision=revision,
                source_dirty=inspection.dirty,
                warning=None if include_local_changes else warning,
            )

    def git_state(self, source_path: str, workspace_path: str) -> GitState:
        workspace = Path(workspace_path)
        root = self._git_root(workspace)
        if root is None:
            return GitState(is_git=False, worktree_path=str(workspace), source_path=source_path)
        branch_result = self.git.run(root, "symbolic-ref", "--short", "-q", "HEAD", check=False)
        branch = branch_result.stdout.strip() or None
        revision = self._head_revision(root)
        status_lines = self._status_lines(root)
        return GitState(
            is_git=True,
            branch=branch,
            revision=revision,
            detached=branch is None,
            dirty=bool(status_lines),
            status_lines=status_lines,
            worktree_path=str(root),
            source_path=source_path,
        )

    def fork(
        self,
        session_id: str,
        source_path: str,
        workspace_path: str,
        kind: WorkspaceKind,
        base_revision: str | None,
    ) -> PreparedWorkspace:
        with self._mutation_lock:
            source = Path(source_path)
            current = Path(workspace_path)
            # A legacy direct-folder task has no starting commit, so its fork
            # shares the folder. An in-place task's fork gets a worktree that
            # carries its changes; two tasks never edit the same checkout.
            if kind == WorkspaceKind.direct_folder and not base_revision:
                return PreparedWorkspace(
                    source_path=source,
                    workspace_path=current,
                    kind=kind,
                    repository_root=None,
                    base_revision=None,
                    source_dirty=False,
                    warning=None,
                )

            if kind == WorkspaceKind.local_copy:
                try:
                    prepared = self.local_copies.fork(session_id, source, current)
                except LocalCopyError as exc:
                    raise WorkspaceError(str(exc)) from exc
                return PreparedWorkspace(
                    source_path=prepared.source,
                    workspace_path=prepared.workspace,
                    kind=kind,
                    repository_root=None,
                    base_revision=None,
                    source_dirty=False,
                    warning=None,
                )

            target = self.worktrees_root / managed_key(session_id)
            if target.exists():
                raise WorkspaceError("A managed worktree already exists for this task")
            revision = self.git.run(current, "rev-parse", "HEAD").stdout.strip()
            self.git.run(source, "worktree", "add", "--detach", str(target), revision)
            try:
                snapshot = self._snapshot_changes(session_id, current, revision, "fork.patch")
                if snapshot is not None:
                    self._apply_patch(target, snapshot)
            except Exception:
                self.git.run(source, "worktree", "remove", "--force", str(target), check=False)
                self.git.run(source, "worktree", "prune", check=False)
                raise
            return PreparedWorkspace(
                source_path=source,
                workspace_path=target,
                kind=WorkspaceKind.git_worktree,
                repository_root=source,
                base_revision=base_revision,
                source_dirty=False,
                warning=None,
            )

    def diff(self, workspace_path: str, base_revision: str | None) -> list[DiffFile]:
        root = Path(workspace_path)
        if not base_revision:
            try:
                return self.local_copies.diff(root)
            except LocalCopyError:
                return []
        if self._git_root(root) is None:
            return []
        changes = self._changes_since(root, base_revision)
        working_status = {path: status for status, path in self._status_entries(root)}
        files: list[DiffFile] = []
        remaining_bytes = MAX_TOTAL_DIFF_BYTES
        for status, rel_path in changes[:MAX_DIFF_FILES]:
            path = root / rel_path
            staged, unstaged = self._review_status(working_status.get(rel_path))
            if remaining_bytes <= 0:
                files.append(
                    DiffFile(
                        path=rel_path,
                        status=status,
                        staged=staged,
                        unstaged=unstaged,
                        patch="Inline diff omitted because this task has a large combined patch. Open the worktree to review it.",
                    )
                )
                continue
            if status == "??":
                item = self._untracked_diff(root, path, rel_path).model_copy(
                    update={"staged": staged, "unstaged": unstaged}
                )
                files.append(item)
                remaining_bytes -= len(item.patch.encode("utf-8"))
                continue
            if self._tracked_file_is_large(root, path, rel_path, base_revision):
                item = DiffFile(
                    path=rel_path,
                    status=status,
                    staged=staged,
                    unstaged=unstaged,
                    patch="Large file changed. Open the worktree to review it.",
                    binary=True,
                )
                files.append(item)
                remaining_bytes -= len(item.patch)
                continue
            patch = self.git.run(
                root,
                "diff",
                "--no-ext-diff",
                "--binary",
                "--unified=3",
                base_revision,
                "--",
                rel_path,
            ).stdout
            additions, deletions = self._counts(patch)
            item = DiffFile(
                path=rel_path,
                status=status,
                staged=staged,
                unstaged=unstaged,
                additions=additions,
                deletions=deletions,
                patch=patch,
                binary="GIT binary patch" in patch or "Binary files" in patch,
            )
            files.append(item)
            remaining_bytes -= len(item.patch.encode("utf-8"))
        omitted = len(changes) - MAX_DIFF_FILES
        if omitted > 0:
            files.append(
                DiffFile(
                    path=f"… {omitted} additional files",
                    status="…",
                    patch="Cowork limits the inline review surface. Open the worktree to inspect the remaining files.",
                )
            )
        return files

    def review_file_action(self, workspace_path: str, rel_path: str, action: str) -> None:
        """Apply one bounded Git review action to a task worktree file."""

        root = Path(workspace_path)
        path = self._validated_git_path(rel_path)
        if self._git_root(root) != root.resolve():
            raise WorkspaceError("Review actions require a Git task workspace")
        with self._mutation_lock:
            if action == "stage":
                self.git.run(root, "add", "--", path)
                return
            if action == "unstage":
                result = self.git.run(root, "restore", "--staged", "--", path, check=False)
                if result.returncode != 0:
                    self.git.run(root, "reset", "HEAD", "--", path)
                return
            if action == "discard":
                status = dict((entry_path, entry_status) for entry_status, entry_path in self._status_entries(root)).get(path)
                if status == "??":
                    target = root / Path(*PurePosixPath(path).parts)
                    parent = target.parent.resolve()
                    try:
                        parent.relative_to(root.resolve())
                    except ValueError as exc:
                        raise WorkspaceError("The selected file is outside this task workspace") from exc
                    if target.is_dir() and not target.is_symlink():
                        raise WorkspaceError("Discard files individually")
                    target.unlink(missing_ok=True)
                    return
                self.git.run(root, "restore", "--source=HEAD", "--staged", "--worktree", "--", path)
                return
            raise WorkspaceError("Unsupported review action")

    @staticmethod
    def _validated_git_path(value: str) -> str:
        path = PurePosixPath(value.replace("\\", "/"))
        if value.startswith(("/", "\\")) or path.is_absolute() or not path.parts or path == PurePosixPath("."):
            raise WorkspaceError("Choose a file inside this task workspace")
        if any(part in {"", ".", ".."} for part in path.parts) or "\x00" in value:
            raise WorkspaceError("Choose a file inside this task workspace")
        return path.as_posix()

    @staticmethod
    def _review_status(status: str | None) -> tuple[bool, bool]:
        if not status:
            return False, False
        if status == "??":
            return False, True
        return status[0] not in {" ", "?"}, status[1] not in {" ", "?"}

    def _changes_since(self, root: Path, base_revision: str) -> list[tuple[str, str]]:
        """Return committed, staged, unstaged, and untracked paths vs base."""
        raw = self.git.run(
            root,
            "diff",
            "--name-status",
            "--find-renames",
            "-z",
            base_revision,
        ).stdout
        parts = raw.split("\0")
        changes: dict[str, str] = {}
        index = 0
        while index < len(parts):
            status = parts[index]
            index += 1
            if not status:
                continue
            if index >= len(parts):
                break
            path = parts[index]
            index += 1
            if status.startswith(("R", "C")):
                if index >= len(parts):
                    break
                path = parts[index]
                index += 1
            if path:
                changes[self._validated_git_path(path)] = status
        for status, path in self._status_entries(root):
            if status == "??":
                changes[path] = status
        return [(status, path) for path, status in changes.items()]

    def create_branch(self, workspace_path: str, name: str) -> GitState:
        with self._mutation_lock:
            root = Path(workspace_path)
            valid = self.git.run(root, "check-ref-format", "--branch", name, check=False)
            if valid.returncode != 0 or valid.stdout.strip() != name:
                raise WorkspaceError("Enter a valid Git branch name")
            self.git.run(root, "switch", "-c", name)
            return self.git_state(str(root), str(root))

    def branch_revision(self, repository_root: str | Path, name: str) -> str | None:
        """Resolve a validated branch name without allowing ref option injection."""
        root = Path(repository_root)
        valid = self.git.run(root, "check-ref-format", "--branch", name, check=False)
        if valid.returncode != 0 or valid.stdout.strip() != name:
            return None
        for prefix in ("refs/heads/", "refs/remotes/", "refs/remotes/origin/"):
            resolved = self.git.run(root, "rev-parse", "--verify", f"{prefix}{name}^{{commit}}", check=False)
            if resolved.returncode == 0:
                return resolved.stdout.strip()
        return None

    def commit(self, workspace_path: str, message: str) -> GitState:
        with self._mutation_lock:
            root = Path(workspace_path)
            if not message.strip():
                raise WorkspaceError("Commit message cannot be empty")
            # Before staging anything: a direct-folder task commits through
            # here without the project-level preflight.
            self.check_git_identity(str(root))
            self.git.run(root, "add", "--all")
            self.git.run(root, "commit", "-m", message.strip())
            return self.git_state(str(root), str(root))

    def check_git_identity(self, workspace_path: str) -> None:
        """Raise GitIdentityMissingError unless Git can name an author for this repository.

        ``git var GIT_AUTHOR_IDENT`` and ``GIT_COMMITTER_IDENT`` apply exactly
        the rules ``git commit`` would (environment, repository, global and
        system configuration, and Git's own guess where it allows one), so this
        never blocks a commit Git would accept and never lets one through that
        Git would reject.
        """
        root = Path(workspace_path)
        # Git needs both identities; an environment that supplies only the
        # author's would pass an author-only probe and still fail the commit.
        for ident in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
            probe = self.git.run(root, "var", ident, check=False)
            if probe.returncode != 0 or not probe.stdout.strip():
                break
        else:
            return
        missing = [
            field
            for field in ("user.name", "user.email")
            if not self.git.run(root, "config", "--get", field, check=False).stdout.strip()
        ]
        raise GitIdentityMissingError(missing, detail=(probe.stderr or probe.stdout).strip()[:1_000])

    def git_identity(self) -> GitIdentity:
        """The globally configured author identity, unset fields as None."""
        home = Path.home()
        values: dict[str, str | None] = {}
        for field in ("name", "email"):
            result = self.git.run(home, "config", "--global", "--get", f"user.{field}", check=False)
            values[field] = result.stdout.strip() or None
        return GitIdentity(**values)

    def set_git_identity(self, name: str, email: str) -> GitIdentity:
        """Write the global author identity for whichever fields are still unset.

        Values already configured are kept, so a wrong guess can never
        overwrite an identity the user set up themselves.
        """
        current = self.git_identity()
        home = Path.home()
        if not current.name:
            self.git.run(home, "config", "--global", "user.name", name.strip())
        if not current.email:
            self.git.run(home, "config", "--global", "user.email", email.strip())
        return self.git_identity()

    def commit_checkpoint(self, workspace_path: str) -> str:
        root = Path(workspace_path)
        revision = self._head_revision(root)
        if revision is None:
            raise WorkspaceError("This task repository has no commit to checkpoint")
        return revision

    def rollback_commit(self, workspace_path: str, revision: str) -> None:
        """Remove a task commit while retaining its file changes for retry."""
        self.git.run(Path(workspace_path), "reset", "--mixed", revision)

    def apply_to_source(self, session_id: str, source_path: str, workspace_path: str, base_revision: str | None) -> Path | None:
        with self._mutation_lock:
            plan = self.preflight_apply(session_id, source_path, workspace_path, base_revision)
            try:
                self.apply_checked(source_path, workspace_path, plan)
            except Exception:
                if plan.kind == WorkspaceKind.local_copy:
                    self.rollback_checked(source_path, workspace_path, plan)
                raise
            return plan.git_patch

    def preflight_apply(
        self,
        session_id: str,
        source_path: str,
        workspace_path: str,
        base_revision: str | None,
    ) -> ApplyPlan:
        if not base_revision:
            try:
                paths = self.local_copies.preflight(Path(source_path), Path(workspace_path))
                return ApplyPlan(kind=WorkspaceKind.local_copy, local_paths=tuple(paths))
            except LocalCopyError as exc:
                raise WorkspaceError(str(exc)) from exc
        source = Path(source_path)
        workspace = Path(workspace_path)
        snapshot = self._snapshot_changes(session_id, workspace, base_revision, "handoff.patch")
        if snapshot is None:
            return ApplyPlan(kind=WorkspaceKind.git_worktree)
        check = self._apply_patch(source, snapshot, "--check", check=False)
        if check.returncode != 0:
            detail = (check.stderr or check.stdout or "The changes conflict with the source working tree").strip()
            raise WorkspaceError(f"Handoff stopped before changing the source: {detail[:2_000]}")
        return ApplyPlan(kind=WorkspaceKind.git_worktree, git_patch=snapshot)

    def apply_checked(
        self,
        source_path: str,
        workspace_path: str,
        plan: ApplyPlan,
    ) -> None:
        if not plan.has_changes:
            return
        if plan.kind == WorkspaceKind.local_copy:
            try:
                self.local_copies.apply_checked(
                    Path(source_path),
                    Path(workspace_path),
                    list(plan.local_paths),
                )
            except LocalCopyError as exc:
                raise WorkspaceError(str(exc)) from exc
            return
        if plan.kind != WorkspaceKind.git_worktree or plan.git_patch is None:
            raise WorkspaceError("Invalid Git handoff plan")
        self._apply_patch(Path(source_path), plan.git_patch)

    def rollback_checked(
        self,
        source_path: str,
        workspace_path: str,
        plan: ApplyPlan,
    ) -> None:
        """Undo an applied handoff plan without discarding task workspace changes."""
        if not plan.has_changes:
            return
        if plan.kind == WorkspaceKind.local_copy:
            try:
                self.local_copies.rollback_checked(
                    Path(source_path),
                    Path(workspace_path),
                    list(plan.local_paths),
                )
            except LocalCopyError as exc:
                raise WorkspaceError(str(exc)) from exc
            return
        if plan.kind != WorkspaceKind.git_worktree or plan.git_patch is None:
            raise WorkspaceError("Invalid Git handoff plan")
        self._apply_patch(Path(source_path), plan.git_patch, "--reverse")

    def cleanup(
        self,
        session_id: str,
        source_path: str,
        workspace_path: str,
        kind: WorkspaceKind,
        base_revision: str | None,
        *,
        keep_recovery: bool = True,
    ) -> None:
        with self._mutation_lock:
            # Without recovery the task is being deleted, so its folders are
            # moved aside and removed in the background instead of holding the
            # request for as long as a large tree takes to remove.
            if kind == WorkspaceKind.local_copy:
                try:
                    self.local_copies.cleanup(
                        session_id,
                        Path(workspace_path),
                        keep_recovery=keep_recovery,
                        remove=None if keep_recovery else self._discard,
                    )
                except LocalCopyError as exc:
                    raise WorkspaceError(str(exc)) from exc
                return
            if kind != WorkspaceKind.git_worktree:
                return
            relative = managed_key(session_id)
            expected = {
                (self.worktrees_root / relative).resolve(),
                (self.legacy_worktrees_root / relative).resolve(),
            }
            actual = Path(workspace_path).resolve()
            if actual not in expected:
                raise WorkspaceError("Refusing to remove an unmanaged worktree path")
            source = Path(source_path)
            if not keep_recovery:
                self._discard(actual)
                if source.is_dir():
                    # The moved folder no longer exists where Git registered it,
                    # so prune drops the registration and frees the task branch.
                    # A failure only leaves a stale entry Git prunes itself later,
                    # which must not stop the task from being deleted.
                    self.git.run(source, "worktree", "prune", check=False)
                return
            if actual.exists():
                if base_revision and source.is_dir():
                    self._snapshot_changes(session_id, actual, base_revision, "cleanup.patch", truncate=True)
                if source.is_dir():
                    self.git.run(source, "worktree", "remove", "--force", str(actual))
                else:
                    # The user may move/delete the source checkout after the
                    # task was created. The managed path has already passed
                    # the ownership check above; removing it directly makes
                    # task deletion durable without touching arbitrary files.
                    shutil.rmtree(actual)
            if source.is_dir():
                self.git.run(source, "worktree", "prune")

    def usage_roots(self) -> UsageRoots:
        """Folders holding a ``<task>`` directory of each task's managed storage.

        These are what storage reporting measures, which is wider than what
        task cleanup prunes: recovery data outlives a task's workspace.
        """
        return UsageRoots(
            workspace=(
                # Folders waiting here belong to no task, so they count as removed.
                self.pending_removals.root,
                self.worktrees_root,
                self.legacy_worktrees_root,
                self.local_copies.legacy_copies_root,
                self.local_copies.baselines_root,
            ),
            recovery=(self.snapshots_root,),
        )

    def release(
        self,
        key: str,
        source_path: str,
        workspace_path: str,
        kind: WorkspaceKind,
    ) -> bool:
        """Remove a task workspace to reclaim disk, keeping what restores it.

        Returns False, leaving the workspace untouched, when it cannot be
        released safely; ``release_refusal`` then says why. Only worktrees
        are released. Their commits, staged state and working files (untracked
        included) are kept as commits pinned by a ref in the source
        repository, with the branch.
        """
        with self._mutation_lock:
            self._refusals.pop(key, None)
            try:
                if kind != WorkspaceKind.git_worktree:
                    raise ReleaseRefused("only worktrees can be released")
                return self._release_worktree(key, Path(source_path), workspace_path)
            except ReleaseRefused as refusal:
                self._refusals[key] = str(refusal)
                logger.info("Keeping the workspace %s: %s", key, refusal)
                return False

    def release_refusal(self, key: str) -> str | None:
        """Why the last release of ``key`` was refused, if it was."""
        return self._refusals.get(key)

    def _release_worktree(self, key: str, source: Path, workspace_path: str) -> bool:
        actual = self._managed_worktree(key, workspace_path)
        if not actual.exists():
            raise ReleaseRefused("the workspace folder is missing")
        if not source.is_dir():
            raise ReleaseRefused("the source repository is unavailable")
        head = self._head_revision(actual)
        if head is None:
            raise ReleaseRefused("the workspace has no commit to restore from")
        if self._has_nested_repository(actual):
            raise ReleaseRefused("a repository inside the workspace has history that cannot be saved")
        if self.git.run(actual, "ls-files", "--unmerged").stdout:
            raise ReleaseRefused("the workspace has unresolved merge conflicts")
        unsaved = self._unsaved_ignored(actual)
        if unsaved:
            raise ReleaseRefused(
                "ignored files would be lost (" + ", ".join(unsaved[:3]) + ("…" if len(unsaved) > 3 else "") + ")"
            )
        branch_result = self.git.run(actual, "symbolic-ref", "-q", "--short", "HEAD", check=False)
        branch = branch_result.stdout.strip() if branch_result.returncode == 0 else None
        index_commit, files_commit = self._save_worktree_state(actual, head)
        release_dir = self.snapshots_root / managed_key(key)
        release_dir.mkdir(parents=True, exist_ok=True)
        self.git.run(source, "update-ref", self._release_ref(key), files_commit)
        metadata = {
            "format": 2,
            "kind": WorkspaceKind.git_worktree.value,
            "head": head,
            "branch": branch,
            "index": index_commit,
            "files": files_commit,
        }
        try:
            _write_atomically(release_dir / _RELEASE_METADATA, json.dumps(metadata))
        except OSError as exc:
            self.git.run(source, "update-ref", "-d", self._release_ref(key), check=False)
            raise ReleaseRefused(f"the saved state could not be written: {exc}") from exc
        self.git.run(source, "worktree", "remove", "--force", str(actual))
        self.git.run(source, "worktree", "prune", check=False)
        return True

    def _unsaved_ignored(self, worktree: Path) -> list[str]:
        """Ignored entries a release would lose; caches that rebuild themselves are fine."""
        listed = self.git.run(
            worktree, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z",
        ).stdout
        return [
            path for path in filter(None, listed.split("\0"))
            if not any(part in _SELF_REBUILDING_CACHES for part in PurePosixPath(path.rstrip("/")).parts)
        ]

    def _save_worktree_state(self, worktree: Path, head: str) -> tuple[str, str]:
        """Commit the staged state and the working files without touching the task's index.

        Returns ``(index, files)``: a commit of the index whose parent is HEAD,
        and a commit of every working file Git would see, untracked included,
        whose parent is the index commit.
        """
        identity = {
            "GIT_AUTHOR_NAME": "Cowork", "GIT_AUTHOR_EMAIL": "cowork@localhost",
            "GIT_COMMITTER_NAME": "Cowork", "GIT_COMMITTER_EMAIL": "cowork@localhost",
        }
        index_path = Path(self.git.run(worktree, "rev-parse", "--path-format=absolute", "--git-path", "index").stdout.strip())
        with tempfile.TemporaryDirectory(prefix="cowork-release-") as temporary:
            private = Path(temporary) / "index"
            if index_path.is_file():
                shutil.copy2(index_path, private)
            environment = {"GIT_INDEX_FILE": str(private), "GIT_OPTIONAL_LOCKS": "0", **identity}
            index_tree = self.git.run(worktree, "write-tree", environment=environment).stdout.strip()
            index_commit = self.git.run(
                worktree, "commit-tree", index_tree, "-p", head, "-m", "Cowork: staged changes", environment=environment,
            ).stdout.strip()
            self.git.run(worktree, "add", "--all", "--", ".", environment=environment)
            files_tree = self.git.run(worktree, "write-tree", environment=environment).stdout.strip()
            files_commit = self.git.run(
                worktree, "commit-tree", files_tree, "-p", index_commit, "-m", "Cowork: working files",
                environment=environment,
            ).stdout.strip()
        return index_commit, files_commit

    def restore(
        self,
        key: str,
        source_path: str,
        workspace_path: str,
        kind: WorkspaceKind,
    ) -> None:
        """Recreate a released workspace at its original path with its changes.

        Raises, keeping the saved state, when it cannot be rebuilt exactly.
        """
        with self._mutation_lock:
            if kind != WorkspaceKind.git_worktree:
                return
            actual = self._managed_worktree(key, workspace_path)
            release_dir = self.snapshots_root / managed_key(key)
            metadata_path = release_dir / _RELEASE_METADATA
            if not metadata_path.is_file():
                raise WorkspaceError("This task's workspace was removed and has no saved copy to restore")
            source = Path(source_path)
            if not source.is_dir():
                raise WorkspaceError(
                    f"The task's repository at {source} is unavailable. Put it back to reopen this task's workspace"
                )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("format") != 2:
                raise WorkspaceError("This task's saved workspace is in a format this version cannot restore")
            branch = metadata.get("branch")
            if branch:
                self._check_branch_free(source, branch, metadata["head"])
            # An interrupted release can leave part of the folder behind. The
            # saved state is complete, so the leftover is replaced.
            if actual.exists():
                self.git.run(source, "worktree", "remove", "--force", str(actual), check=False)
                shutil.rmtree(actual, ignore_errors=True)
            if actual.exists():
                raise WorkspaceError("Part of this task's old workspace is still in use. Close programs using it and try again")
            self.git.run(source, "worktree", "prune", check=False)
            actual.parent.mkdir(parents=True, exist_ok=True)
            if branch and self.git.run(source, "rev-parse", "--verify", "-q", f"refs/heads/{branch}", check=False).returncode:
                # The branch was deleted while the task was released; nothing
                # else uses the name, so it is recreated where the task left it.
                self.git.run(source, "branch", branch, metadata["head"])
            target = branch or metadata["head"]
            self.git.run(source, "worktree", "add", *(() if branch else ("--detach",)), str(actual), target)
            try:
                # Files first, then the index on its own, so staged and
                # unstaged versions of a file both come back.
                self.git.run(actual, "read-tree", "-u", "--reset", f"{metadata['files']}^{{tree}}")
                self.git.run(actual, "read-tree", f"{metadata['index']}^{{tree}}")
            except Exception:
                self.git.run(source, "worktree", "remove", "--force", str(actual), check=False)
                self.git.run(source, "worktree", "prune", check=False)
                raise
            self.git.run(source, "update-ref", "-d", self._release_ref(key), check=False)
            metadata_path.unlink()

    def _check_branch_free(self, source: Path, branch: str, head: str) -> None:
        """Refuse to restore onto a branch that moved or that another checkout holds."""
        current = self.git.run(source, "rev-parse", "--verify", "-q", f"refs/heads/{branch}", check=False)
        if current.returncode == 0 and current.stdout.strip() != head:
            raise WorkspaceError(
                f"The task's branch {branch} has moved since its workspace was put away. "
                f"Move {branch} back to {head[:12]}, or rename it, to reopen this task"
            )
        for line in self.git.run(source, "worktree", "list", "--porcelain").stdout.splitlines():
            if line == f"branch refs/heads/{branch}":
                raise WorkspaceError(
                    f"The task's branch {branch} is checked out in another folder. "
                    "Switch that folder to another branch to reopen this task"
                )

    def is_released(self, key: str, kind: WorkspaceKind) -> bool:
        """Whether saved state exists to rebuild this workspace from."""
        if kind != WorkspaceKind.git_worktree:
            return False
        return (self.snapshots_root / managed_key(key) / _RELEASE_METADATA).is_file()

    def discard_release(self, key: str, source_path: str) -> None:
        """Forget a released workspace's saved state once its task is deleted."""
        with self._mutation_lock:
            release_dir = self.snapshots_root / managed_key(key)
            (release_dir / _RELEASE_METADATA).unlink(missing_ok=True)
            source = Path(source_path)
            if source.is_dir() and self._git_root(source) is not None:
                self.git.run(source, "update-ref", "-d", self._release_ref(key), check=False)

    def _has_nested_repository(self, worktree: Path) -> bool:
        """Whether a repository inside the worktree holds history a patch cannot carry.

        A nested repository's files and commits would be lost when the worktree
        is removed. One can sit anywhere, including in a tracked directory the
        parent still sees as clean, so every path Git lists and its parents are
        checked. A staged or committed nested repository is listed as a single
        gitlink path. Ignored directories are not checked, as their contents
        are never saved.
        """
        untracked = [path for status, path in self._status_entries(worktree) if status == "??"]
        tracked = [path for path in self.git.run(worktree, "ls-files", "-z").stdout.split("\0") if path]
        directories: set[PurePosixPath] = set()
        for path in (*untracked, *tracked):
            directories.add(PurePosixPath(path))
            directories.update(PurePosixPath(path).parents)
        directories.discard(PurePosixPath("."))
        return any((worktree / directory / ".git").exists() for directory in directories)

    def _managed_worktree(self, key: str, workspace_path: str) -> Path:
        relative = managed_key(key)
        expected = {
            (self.worktrees_root / relative).resolve(),
            (self.legacy_worktrees_root / relative).resolve(),
        }
        actual = Path(workspace_path).resolve()
        if actual not in expected:
            raise WorkspaceError("Refusing to change an unmanaged worktree path")
        return actual

    @staticmethod
    def _release_ref(key: str) -> str:
        return "refs/cowork/released/" + managed_key(key).as_posix()

    def discard_recovery(self, session_id: str) -> None:
        """Remove everything kept to recover a task, once the task is deleted.

        Recovery data outlives a released workspace on purpose, but a deleted
        task can never be reopened, so its folder would only fill the disk.
        """
        relative = managed_key(session_id)
        if len(relative.parts) != 1:
            raise WorkspaceError("Invalid task recovery key")
        with self._mutation_lock:
            task_dir = self.snapshots_root / relative
            if task_dir.is_symlink():
                task_dir.unlink()
            elif task_dir.is_dir():
                self._discard(task_dir)

    def _discard(self, path: Path) -> None:
        """Remove a managed folder in the background, or now if it cannot be moved aside."""
        if not self.pending_removals.discard(path):
            force_remove(path)

    def discard_folder(self, path: Path) -> None:
        """``_discard`` for a caller that checks ``path`` is its own and needs no wait for this manager's lock."""
        self._discard(path)

    def prune_task_root(self, session_id: str) -> None:
        """Remove an empty project-task parent without discarding task files."""
        relative = managed_key(session_id)
        if len(relative.parts) != 1:
            raise WorkspaceError("Invalid project task workspace key")
        managed_roots = (
            self.worktrees_root,
            self.legacy_worktrees_root,
            self.local_copies.legacy_copies_root,
            self.local_copies.baselines_root,
        )
        for workspace_root in managed_roots:
            task_root = workspace_root / relative
            if task_root.is_symlink() or not task_root.is_dir():
                continue
            for filename in _TASK_ROOT_METADATA:
                metadata = task_root / filename
                try:
                    if metadata.is_file() or metadata.is_symlink():
                        metadata.unlink()
                except OSError:
                    # A concurrent OS metadata write must not make task deletion fail.
                    pass
            try:
                task_root.rmdir()
            except OSError:
                # Preserve the root when it still contains any real task files.
                pass

    def _snapshot_changes(
        self,
        session_id: str,
        workspace: Path,
        base_revision: str,
        filename: str,
        *,
        truncate: bool = False,
    ) -> Path | None:
        snapshot_dir = self.snapshots_root / session_id
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot = snapshot_dir / filename
        with tempfile.TemporaryDirectory(dir=snapshot_dir) as temporary:
            private = Path(temporary) / "index"
            index_path = self.git.run(workspace, "rev-parse", "--path-format=absolute", "--git-path", "index")
            index = Path(index_path.stdout.rstrip("\r\n"))
            if index.is_file():
                shutil.copyfile(index, private)
            environment = {"GIT_INDEX_FILE": str(private.resolve()), "GIT_OPTIONAL_LOCKS": "0"}
            untracked = self.git.run(
                workspace, "ls-files", "--others", "--exclude-standard", "-z", environment=environment,
            ).stdout
            if untracked:
                # Mark new files only in the private index. Treat their names
                # literally, even when a name is also a valid Git pathspec.
                self.git.run(
                    workspace, "add", "-N", "--pathspec-from-file=-", "--pathspec-file-nul",
                    input_text=untracked, environment={**environment, "GIT_LITERAL_PATHSPECS": "1"},
                )
            patch = Path(temporary) / "snapshot.patch"
            self.git.run(
                workspace, "diff", "--binary", f"--output={patch.resolve()}", base_revision, environment=environment,
            )
            size = patch.stat().st_size
            if not size:
                return None
            if truncate and size > MAX_TOTAL_DIFF_BYTES:
                size = _truncate_at_file_boundary(patch, MAX_TOTAL_DIFF_BYTES)
                snapshot.with_name(f"{filename}.truncated").write_text(SNAPSHOT_TRUNCATED_MARKER, encoding="utf-8")
                if not size:
                    return None
            os.replace(patch, snapshot)
        return snapshot

    def _apply_patch(
        self, cwd: Path, patch: Path, *flags: str, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        with patch.open("rb") as handle:
            return self.git.run(cwd, "apply", *flags, "--whitespace=nowarn", "-", check=check, stdin=handle)

    def _status_lines(self, root: Path) -> list[str]:
        return [line for line in self.git.run(root, "status", "--porcelain=v1", "--untracked-files=all", environment={"GIT_OPTIONAL_LOCKS": "0"}).stdout.splitlines() if line]

    def source_change_paths(self, root: Path) -> list[str]:
        return [path for _, path in self._status_entries(root)]

    def _status_entries(self, root: Path) -> list[tuple[str, str]]:
        raw = self.git.run(root, "status", "--porcelain=v1", "-z", "--untracked-files=all", environment={"GIT_OPTIONAL_LOCKS": "0"}).stdout
        parts = raw.split("\0")
        entries: list[tuple[str, str]] = []
        index = 0
        while index < len(parts):
            item = parts[index]
            index += 1
            if not item:
                continue
            status, path = item[:2], item[3:]
            # In porcelain v1 -z, rename/copy records carry the destination in
            # the current record and source path in the next NUL record.
            if ("R" in status or "C" in status) and index < len(parts):
                index += 1
            entries.append((status, self._validated_git_path(path)))
        return entries

    def _git_root(self, path: Path) -> Path | None:
        try:
            result = self.git.run(path, "rev-parse", "--show-toplevel", check=False)
        except GitUnavailableError:
            # Git is an enhancement for repository-backed folders, not a
            # prerequisite for using an ordinary local folder.
            return None
        if result.returncode != 0:
            return None
        return Path(result.stdout.strip()).resolve()

    def _head_revision(self, root: Path) -> str | None:
        result = self.git.run(root, "rev-parse", "--verify", "HEAD", check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    def _prepare_local_copy(self, session_id: str, source: Path) -> PreparedWorkspace:
        try:
            prepared = self.local_copies.prepare(session_id, source)
        except LocalCopyError as exc:
            raise WorkspaceError(str(exc)) from exc
        return PreparedWorkspace(
            source_path=source,
            workspace_path=prepared.workspace,
            kind=WorkspaceKind.local_copy,
            repository_root=None,
            base_revision=None,
            source_dirty=False,
            warning=None,
        )

    @staticmethod
    def _resolve_existing(raw_path: str) -> Path | None:
        try:
            path = Path(raw_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        return path

    @staticmethod
    def _counts(patch: str) -> tuple[int, int]:
        additions = sum(1 for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++"))
        deletions = sum(1 for line in patch.splitlines() if line.startswith("-") and not line.startswith("---"))
        return additions, deletions

    def _untracked_diff(self, root: Path, path: Path, rel_path: str) -> DiffFile:
        try:
            before = path.lstat()
            if stat.S_ISLNK(before.st_mode):
                target = os.readlink(path)
                return DiffFile(
                    path=rel_path,
                    status="??",
                    patch=f"Symbolic link → {target}",
                    binary=True,
                )
            if not stat.S_ISREG(before.st_mode):
                return DiffFile(path=rel_path, status="??", patch="Special file; open the worktree to review it.", binary=True)
            if before.st_size > MAX_TEXT_DIFF_BYTES:
                return DiffFile(path=rel_path, status="??", patch="Binary or large new file", binary=True)

            descriptor = open_fd(path, os.O_RDONLY | O_NOFOLLOW)
            with os.fdopen(descriptor, "rb") as handle:
                opened = os.fstat(handle.fileno())
                # On platforms without O_NOFOLLOW, also refuse a path swapped
                # between lstat and open before reading from its descriptor.
                if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                    return DiffFile(path=rel_path, status="??", patch="File changed while Cowork was reviewing it.", binary=True)
                content = handle.read(MAX_TEXT_DIFF_BYTES + 1)
        except OSError as exc:
            return DiffFile(path=rel_path, status="??", patch=f"Unable to read file: {exc}")
        if b"\0" in content[:8_192] or len(content) > MAX_TEXT_DIFF_BYTES:
            return DiffFile(path=rel_path, status="??", patch="Binary or large new file", binary=True)
        text = content.decode("utf-8", errors="replace")
        patch = "".join(
            difflib.unified_diff(
                [],
                text.splitlines(keepends=True),
                fromfile="/dev/null",
                tofile=f"b/{rel_path}",
            )
        )
        additions, deletions = self._counts(patch)
        return DiffFile(path=rel_path, status="??", additions=additions, deletions=deletions, patch=patch)

    def _tracked_file_is_large(
        self,
        root: Path,
        path: Path,
        rel_path: str,
        base_revision: str,
    ) -> bool:
        try:
            if path.is_file() and path.stat().st_size > MAX_TEXT_DIFF_BYTES:
                return True
        except OSError:
            return True
        previous = self.git.run(
            root,
            "cat-file",
            "-s",
            f"{base_revision}:{rel_path}",
            check=False,
        )
        try:
            return previous.returncode == 0 and int(previous.stdout.strip()) > MAX_TEXT_DIFF_BYTES
        except ValueError:
            return False
