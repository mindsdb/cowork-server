"""Inspect the work item's own Git folders and local branches before retiring them."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import stat
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from cowork.coding.git_transport import is_valid_branch_name
from cowork.coding.project_models import MAX_PROJECT_RESOURCES
from cowork.coding.workspace import GitRunner, WorkspaceError, git_timed_out, _sandbox_home
from cowork.common.paths import (
    O_NOFOLLOW, PinnedDir, dir_atomic_write, dir_exists, dir_lstat, dir_open, dir_rename_exclusively,
    dir_rmdir, dir_rmtree, dir_scandir, dir_unlink,
    is_child_name, open_pinned_child, opened_subdir_nofollow, pinned_dir,
)
from cowork.common.record_files import read_record_bytes
from cowork.factory import branch_worktrees, worktrees
from cowork.factory.branch_names import is_factory_branch_key
from cowork.factory.branch_ownership import branch_generation, record_lifetime
from cowork.factory.contract import session_key
from cowork.factory.deleted_projects import stored_projects
from cowork.factory.git_worktree_list import checked_out_branches, worktree_folders
from cowork.factory.lifecycle_contracts import CompareError
from cowork.factory.models import FactoryBranchLease, FactoryBranchWorktree, FactoryHostedTab, FactoryWorkItemRepositoryRow, FactoryWorktree
from cowork.factory.work_item_branch import FETCH_TIMEOUT_SECONDS, GIT_TIMEOUT_SECONDS, REPOSITORY_VARIABLES, checkout_identity
from cowork.factory.work_item_contracts import WorkItemRepository
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.worktree_roots import WorktreeFolderError, legacy_root, managed_directory
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: How long the check waits before it asks a remote for its branches a second time, after the first ask failed.
_LS_REMOTE_RETRY_PAUSE = 0.5


class CleanupTarget(BaseModel):
    resource_id: str
    repo: str
    branch: str
    worktree_id: str | None = None
    paths: list[str] = Field(default_factory=list)
    unpushed: bool = False
    #: The branch's commits the remote lacks, or with ``compare_error`` the ones the remote-tracking refs lack.
    commits: int = 0
    compare_error: CompareError | None = None
    tip: str | None = None
    remote_tip: str | None = None
    remote_identity: str | None = None
    preserve_ref: bool = False
    #: The user chose to keep this unpushed branch: cleanup retires its folder and leaves the ref and its ownership.
    #: The stored grant carries it (``with_kept_branches``); an inspection never sets it.
    keep_ref: bool = False
    # The two parts let a retry recognize a removed folder whose local ref still needs retirement.
    ref_fingerprint: str = ""
    folder_fingerprint: str | None = None
    fingerprint: str = ""
    held_by: str | None = None
    problem: str | None = None
    #: The project was deleted and no checkout is left to check (``_missing_checkout``). A confirmed cleanup then
    #: retires the branch's records alone: it runs no Git, and leaves ``kept_folder`` on disk.
    missing: bool = False
    #: Where the missing checkout last was, or None when no worktree record of the work item names it.
    checkout_path: str | None = None
    #: The Factory worktree folder a missing checkout leaves on disk, or None when none is there.
    kept_folder: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.resource_id, self.branch


class CleanupInventory(BaseModel):
    targets: list[CleanupTarget] = Field(default_factory=list)

    @property
    def files(self) -> list[dict[str, str]]:
        return [{"repo": t.repo, "branch": t.branch, "path": path} for t in self.targets for path in t.paths]

    @property
    def branches(self) -> list[dict[str, str | int | None]]:
        return [{"repo": t.repo, "branch": t.branch, "commits": t.commits, "compare_error": t.compare_error}
                for t in self.targets if t.unpushed]

    @property
    def missing_checkouts(self) -> list[dict[str, str | None]]:
        return [{"repo": t.repo, "branch": t.branch, "path": t.checkout_path, "folder": t.kept_folder}
                for t in self.targets if t.missing]

    @property
    def unavailable(self) -> list[str]:
        return [f"{t.repo} ({t.branch}): {t.problem}" for t in self.targets if t.problem]

    def with_kept_branches(self, *, keep: bool) -> CleanupInventory:
        """The grant a confirmed close stores: each unpushed branch marked with the user's choice to keep it."""
        return CleanupInventory(targets=[t.model_copy(update={"keep_ref": keep and t.unpushed}) for t in self.targets])


class CleanupResult(BaseModel):
    status: Literal["complete", "held", "changed", "unavailable"]
    remaining: CleanupInventory


@dataclass(frozen=True)
class _Location:
    repository: WorkItemRepository
    branch: str
    source: Path | None
    row: FactoryWorktree | None
    held_by: str | None
    valid: bool
    is_main: bool
    retired: bool
    checkout_receipt: str | None
    generation: str | None
    #: The work item's project was deleted, so ``source`` comes from a worktree record, or is None when none names it.
    project_deleted: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.repository.resource_id, self.branch


def _locations(*, db_uri: str, owner: str, work_item_id: str) -> list[_Location]:
    with read_transaction(db_uri=db_uri) as session:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
        pairs = session.exec(
            select(FactoryBranchWorktree, FactoryWorktree)
            .join(FactoryWorktree, FactoryBranchWorktree.worktree_id == FactoryWorktree.id)
            .where(FactoryBranchWorktree.work_item_id == item.id)
        ).all()
        repos = {repo.resource_id: repo for repo in item.repositories}
        # A branch name on a proposed part is not a creation record. Only prepare's
        # branch-worktree row, or the main branch's creation receipt, proves ownership.
        active = session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == item.id,
        )).all()
        branches = {(repo.resource_id, item.branch) for repo in active if item.branch is not None and repo.branch_created_at is not None}
        retired = {(repo.resource_id, item.branch) for repo in active if repo.branch_retired_at}
        receipts = {repo.resource_id: repo for repo in active}
        parts = {(tree.resource_id, tree.branch): tree.branch_generation for tree, _ in pairs}
        retired.update((tree.resource_id, tree.branch) for tree, _ in pairs if tree.branch_retired_at and tree.branch != item.branch)
        folders = {(tree.resource_id, tree.branch): (row, tree.holder_session_id) for tree, row in pairs}
        branches.update(folders)
        if not branches:
            return []
        project_deleted = False
        try:
            resources = worktrees.project_repositories(session, project_id=item.project_id)
        except WorkItemNotFound:
            resources = {}
            project_deleted = stored_projects(session=session).deleted(item.project_id)
        recorded = _recorded_checkouts(session=session, owner=owner, work_item_id=item.id) if project_deleted else {}
        result = []
        for resource_id, branch in sorted(branches):
            repo = repos.get(resource_id)
            resource = resources.get(resource_id)
            row, holder = folders.get((resource_id, branch), (None, None))
            if project_deleted:
                valid, checkout = True, (row.source_path if row is not None else None) or recorded.get(resource_id)
            else:
                valid = bool(repo and resource and resource.repository == repo.repo and resource.local_path)
                checkout = resource.local_path if resource else None
            if row is not None:
                valid = valid and (row.kind == "worktree" and row.work_item_id == item.id
                                   and row.owner_user_id == owner and row.resource_id == resource_id
                                   and bool(row.public_id and row.source_path) and is_factory_branch_key(row.session_id))
            receipt = receipts.get(resource_id)
            result.append(_Location(
                repo or WorkItemRepository(resource_id=resource_id, repo=resource_id, base_branch=""),
                branch, Path(checkout).expanduser() if valid and checkout else None,
                row, holder, valid, branch == item.branch, (resource_id, branch) in retired,
                receipt.branch_checkout if receipt else None,
                receipt.branch_generation if receipt and branch == item.branch else parts.get((resource_id, branch)),
                project_deleted,
            ))
        session.expunge_all()
    return result


def _recorded_checkouts(*, session: Session, owner: str, work_item_id: str) -> dict[str, str]:
    """Where each repository's checkout was, by resource id, as the work item's newest worktree of it recorded. A
    reader's worktree counts, so a branch that never had a folder of its own still finds its checkout. The path alone
    proves nothing: ``_snapshot`` holds the Git store there to the branch's own ``checkout_receipt``."""
    rows = session.exec(select(FactoryWorktree).where(
        FactoryWorktree.owner_user_id == owner, FactoryWorktree.work_item_id == work_item_id,
    ).order_by(col(FactoryWorktree.id))).all()
    return {row.resource_id: row.source_path for row in rows if row.resource_id and row.source_path}


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _git(cwd: Path, *args: str, allowed: tuple[int, ...] = (0,), input_text: str = "", timeout: int = GIT_TIMEOUT_SECONDS):
    # GitRunner fixes the process boundary and permitted transports. Status must examine the
    # files in this checkout, even when the developer started Cowork inside another repository.
    runner = GitRunner()
    # A sandboxed status on Windows keeps Codex's account setup in the sandbox's home. Every
    # close reuses one home, the one Factory's WorkspaceManager gives the legacy root
    # (worktrees._manager), so each read doesn't set the sandbox up again.
    runner.sandbox_home = _sandbox_home(legacy_root())
    result = runner.run(
        cwd, "--no-replace-objects", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
        "-c", f"core.hooksPath={os.devnull}", *args, input_text=input_text, check=False,
        environment={"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
        # A shell's pathspec mode must not make the tracked-skill query return an empty index.
        timeout=timeout, unset=REPOSITORY_VARIABLES | {
            "GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS",
        },
    )
    if result.returncode not in allowed:
        raise WorkspaceError("Git could not verify the work item's local checkout or remote.")
    return result


def _ref_tip(source: Path, ref: str) -> str | None:
    # for-each-ref also matches refs below ref. Require the full, exact local ref.
    for line in _git(source, "for-each-ref", "--format=%(refname)%09%(objectname)%09%(symref)", ref).stdout.splitlines():
        name, oid, symref = line.split("\t")
        if name == ref:
            if symref:
                raise WorkspaceError("The recorded local branch is now a symbolic ref.")
            return oid
    return None


class _AtRisk(NamedTuple):
    count: int
    digest: str


def _local_commits(*, source: Path, tip: str, published: list[str]) -> _AtRisk:
    # Bind the consent to the exact at-risk set. A remote force-push can change it even if
    # the local tip stays still. Commit IDs are independent of timestamps and walk order.
    if not published:
        return _AtRisk(int(_git(source, "rev-list", "--count", tip).stdout), _digest("all", tip))
    revisions = "\n".join([tip, *("^" + oid for oid in published)]) + "\n"
    commits = _git(source, "rev-list", "--stdin", input_text=revisions).stdout.splitlines()
    return _AtRisk(len(commits), _digest(sorted(commits)))


class _Published(NamedTuple):
    unpushed: bool
    commits: int
    #: The at-risk commit set's digest, which the branch's fingerprint binds.
    digest: str
    remote_tip: str | None
    remote_identity: str | None
    compare_error: CompareError | None = None


def _missing_commits(*, source: Path, tips: list[str]) -> list[str]:
    """The tips this clone doesn't hold as commits."""
    if not tips:
        return []
    objects = _git(source, "cat-file", "--batch-check=%(objectname) %(objecttype)", input_text="\n".join(tips) + "\n")
    return [oid for oid, kind in (entry.split(" ", 1) for entry in objects.stdout.splitlines()) if kind != "commit"]


def _fetch_objects(*, source: Path, remote: str, oids: list[str]) -> None:
    """Fetch the objects of ``oids`` from ``remote`` alone. No ref, HEAD or FETCH_HEAD moves, and no maintenance runs.
    A failed fetch raises nothing: the caller checks which objects arrived."""
    with suppress(WorkspaceError):
        _git(source, "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-c", "fetch.writeCommitGraph=false",
             "fetch", "--no-tags", "--no-write-fetch-head", "--refmap=", "--no-recurse-submodules", "--no-prune",
             "--quiet", "--", remote, *oids, timeout=FETCH_TIMEOUT_SECONDS)


def _unverified(*, source: Path, remote: str, tip: str, remote_tip: str | None, remote_identity: str,
                error: CompareError) -> _Published:
    """An unpushed branch whose remote could not be compared, counted against the clone's remote-tracking refs."""
    # Match the remote's own refs exactly. --remotes=<name> is a glob that a name with glob characters widens.
    prefix = f"refs/remotes/{remote}/"
    tracking = [oid for name, oid in (line.split("\t") for line in _git(
        source, "for-each-ref", "--format=%(refname)%09%(objectname)", "refs/remotes/").stdout.splitlines())
                if name.startswith(prefix)]
    at_risk = _local_commits(source=source, tip=tip, published=sorted(set(tracking)))
    return _Published(True, at_risk.count, _digest("unverified", at_risk.digest), remote_tip, remote_identity, error)


def _unpublished(*, source: Path, branch: str, base: str, tip: str) -> _Published:
    # Factory creates branches with --no-track. A stale remote-tracking ref cannot prove that
    # removing the only local copy is safe. Consult the remote itself without updating local refs.
    names = _git(source, "remote").stdout.splitlines()
    if not names:
        # With no remote, commits already reachable from the user's base survive the cleanup.
        base_tip = _ref_tip(source, f"refs/heads/{base}")
        at_risk = _local_commits(source=source, tip=tip, published=[base_tip] if base_tip else [])
        return _Published(at_risk.count > 0, at_risk.count, at_risk.digest, None, None)
    preferred = _git(source, "config", "--get", f"branch.{branch}.remote", allowed=(0, 1)).stdout.strip()
    if preferred not in names:
        preferred = _git(source, "config", "--get", f"branch.{base}.remote", allowed=(0, 1)).stdout.strip()
    remote = preferred
    if remote not in names:
        remote = "origin" if "origin" in names else next(iter(names)) if len(names) == 1 else ""
    if not remote or remote.startswith("-"):
        raise WorkspaceError("The repository's remote could not be identified.")
    remote_identity = hashlib.sha256(_git(source, "remote", "get-url", "--", remote).stdout.encode()).hexdigest()
    # The user may publish HEAD under a different name without configuring an upstream.
    advertised = _remote_heads(source=source, remote=remote)
    if advertised is None:
        return _unverified(source=source, remote=remote, tip=tip, remote_tip=None, remote_identity=remote_identity,
                           error="remote_unreachable")
    heads = {name: oid for oid, name in (line.split("\t") for line in advertised) if name.startswith("refs/heads/")}
    remote_tip = heads.get(f"refs/heads/{branch}")
    if tip in heads.values():
        return _Published(False, 0, _digest([]), remote_tip, remote_identity)
    tips = sorted(set(heads.values()))
    missing = _missing_commits(source=source, tips=tips)
    at_risk = _local_commits(source=source, tip=tip, published=[oid for oid in tips if oid not in missing])
    if at_risk.count and missing:
        # Another clone pushed commits this one never fetched. They may hold the branch's commits.
        _fetch_objects(source=source, remote=remote, oids=missing)
        if _missing_commits(source=source, tips=missing):
            return _unverified(source=source, remote=remote, tip=tip, remote_tip=remote_tip, remote_identity=remote_identity,
                               error="fetch_failed")
        at_risk = _local_commits(source=source, tip=tip, published=tips)
    return _Published(at_risk.count > 0, at_risk.count, at_risk.digest, remote_tip, remote_identity)


def _remote_heads(*, source: Path, remote: str) -> list[str] | None:
    """The ``ls-remote --heads`` lines of ``remote``, or None when the remote doesn't list its branches. A failed ask is
    asked once more after ``_LS_REMOTE_RETRY_PAUSE``, since a remote that many checks ask at once may refuse one of them
    for a moment. An ask that ran past its timeout is not asked again, which would double the close's wait."""
    for attempt in range(2):
        try:
            return _git(source, "ls-remote", "--heads", "--", remote).stdout.splitlines()
        except WorkspaceError as error:
            if attempt or git_timed_out(error=error):
                return None
        time.sleep(_LS_REMOTE_RETRY_PAUSE)
    return None


def _path_parts(path: str) -> tuple[str, ...]:
    parts = PurePosixPath(path).parts
    if (not parts or path.startswith("/") or any(p in (".", "..", ".git") for p in parts)
            or any(char in path for char in ("\n", "\r", "\ufffd", "\\"))):
        raise WorkspaceError("Git reported a path that cannot be checked safely.")
    return parts


def _file_digest(root: PinnedDir, path: str) -> str:
    parts = _path_parts(path)
    try:
        with ExitStack() as parents:
            parent = root
            for part in parts[:-1]:
                parent = parents.enter_context(closing(open_pinned_child(parent, part)))
            info = dir_lstat(parent, parts[-1])
            if stat.S_ISLNK(info.st_mode):
                target = (os.readlink(parts[-1], dir_fd=parent.fd) if parent.fd is not None
                          else os.readlink(parent.path / parts[-1]))
                return _digest("link", target)
            if not stat.S_ISREG(info.st_mode):
                raise WorkspaceError("A changed entry is a nested repository, directory, or special file. Move it aside and retry.")
            with os.fdopen(dir_open(parent, parts[-1], os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | O_NOFOLLOW), "rb") as file:
                before = os.fstat(file.fileno())
                if not stat.S_ISREG(before.st_mode) or not os.path.samestat(info, before):
                    raise WorkspaceError("A changed file was replaced during the check.")
                digest = hashlib.file_digest(file, "sha256").hexdigest()
                after = os.fstat(file.fileno())
                if (before.st_size, before.st_ctime_ns) != (after.st_size, after.st_ctime_ns):
                    raise WorkspaceError("A changed file moved during the check.")
                return _digest("file", stat.S_IMODE(after.st_mode), digest)
    except FileNotFoundError:
        return _digest("missing")


def _changes(folder: PinnedDir) -> tuple[list[str], str]:
    # Porcelain v2 includes index object IDs (all three for an unresolved conflict).
    # A second edit to staged or unstaged bytes must change the authorization, even when
    # the status letters and file names are identical. Disabling rename folding names both paths.
    def inventory(*args: str) -> str:
        result = _git(folder.path, *args)
        if result.stderr.strip():
            raise WorkspaceError("Git could not inspect every entry in this worktree. Check the directory permissions.")
        return result.stdout

    flags = inventory("ls-files", "-v", "--stage", "-z").split("\0")
    for entry in flags:
        if entry and entry.split(" ", 2)[1] == "160000":
            parts = _path_parts(entry.split("\t", 1)[1])
            try:
                with ExitStack() as parents:
                    submodule = folder
                    for part in parts:
                        submodule = parents.enter_context(closing(open_pinned_child(submodule, part)))
                    with dir_scandir(submodule) as contents:
                        if next(contents, None) is not None:
                            raise WorkspaceError("Move the contents of the submodule aside before removing its worktree.")
            except FileNotFoundError:
                pass
    if any(entry and (entry[0].islower() or (entry[0] == "S" and os.path.lexists(folder.path / entry.split("\t", 1)[1])))
           for entry in flags):
        raise WorkspaceError("Git is configured to skip checking files in this worktree.")
    raw = inventory("status", "--porcelain=v2", "-z", "--no-renames", "--untracked-files=all",
                    "--ignore-submodules=none")
    records: list[tuple[str, str, str]] = []
    for entry in raw.split("\0"):
        if not entry:
            continue
        count = {"1": 8, "u": 10, "?": 1}.get(entry[0])
        if count is None:
            raise WorkspaceError("Git returned an unknown file status.")
        fields = entry.split(" ", count)
        if len(fields) != count + 1:
            raise WorkspaceError("Git returned an incomplete file status.")
        path = fields[-1]
        records.append((path, entry, _file_digest(folder, path)))
    records.sort()
    info = os.fstat(folder.fd) if folder.fd is not None else folder.path.stat()
    return [path for path, _, _ in records], _digest(info.st_dev, info.st_ino, records)


def _worktree_admins(common: Path) -> list[tuple[str, Path]]:
    admins = [("main-worktree/HEAD", common)]
    try:
        with os.scandir(common / "worktrees") as entries:
            for entry in entries:
                if not entry.is_dir(follow_symlinks=False) or not is_child_name(entry.name):
                    raise WorkspaceError("Git's worktree registry could not be checked.")
                admins.append((f"worktrees/{entry.name}/HEAD", Path(entry.path)))
    except FileNotFoundError:
        pass
    return admins


def _operation_uses_branch(admin: Path, branch: str) -> bool:
    for marker in ("rebase-merge/head-name", "rebase-apply/head-name", "rebase-merge/update-refs", "BISECT_START"):
        try:
            names = (admin / marker).read_text().splitlines()
        except FileNotFoundError:
            continue
        if f"refs/heads/{branch}" in names or (marker == "BISECT_START" and branch in names):
            return True
    return False


def _checked_out(source: Path, branch: str) -> set[Path]:
    listing = _git(source, "worktree", "list", "--porcelain", "-z").stdout
    registered = set(checked_out_branches(listing).get(branch, []))
    common = Path(_git(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
    registered.update(admin for _, admin in _worktree_admins(common) if _operation_uses_branch(admin, branch))
    return registered


def _guard_key(location: _Location) -> str:
    return _digest(location.checkout_receipt, location.repository.resource_id, location.branch, location.generation)


def _guard_path(location: _Location) -> Path:
    return legacy_root() / "close-guards" / _guard_key(location) / "checkout"


def _verify_guard(location: _Location, common: Path) -> None:
    guard = _guard_path(location)
    with managed_directory(legacy_root(), "close-guards", _guard_key(location), "checkout", create=False) as folder:
        if not stat.S_ISREG(dir_lstat(folder, ".git").st_mode):
            raise WorkspaceError("Factory's branch reservation changed.")
        store = Path(_git(guard, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
        pointer = _git(guard, "symbolic-ref", "--quiet", "HEAD", allowed=(0, 1))
        if store != common or pointer.stdout.strip() != f"refs/heads/{location.branch}":
            raise WorkspaceError("Factory's branch reservation belongs to a different checkout.")


def _guard_pending(location: _Location) -> bool:
    return os.path.lexists(_guard_path(location).with_name("releasing"))


def _release_guard(location: _Location, common: Path) -> None:
    source = location.source
    assert source is not None
    guard = _guard_path(location)
    with managed_directory(legacy_root(), "close-guards", _guard_key(location), create=False) as parent:
        if dir_exists(parent, "checkout"):
            _verify_guard(location, common)
            if not dir_exists(parent, "releasing"):
                dir_atomic_write(parent, "releasing", content=b"")
            # Keep the actual directory until Git's registration has been released. Unregister
            # only the missing name. If the sidecar exits here the receipt survives the move.
            saved = "retained-" + uuid4().hex
            dir_rename_exclusively(parent, "checkout", parent, saved)
            with closing(open_pinned_child(parent, saved)) as folder:
                dir_unlink(folder, ".git")
            try:
                dir_rmdir(parent, saved)
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
        if dir_exists(parent, "releasing"):
            listing = _git(source, "worktree", "list", "--porcelain", "-z").stdout
            if guard in worktree_folders(listing):
                if dir_exists(parent, "checkout"):
                    raise WorkspaceError("The branch reservation was replaced during cleanup.")
                _git(source, "worktree", "remove", "--force", "--force", "--", str(guard))
            dir_unlink(parent, "releasing")


class _UnsupportedHeadLock(Exception):
    """This Git version cannot reserve a symbolic HEAD without changing it."""


@contextmanager
def _ref_transaction(source: Path, admin: Path, command: str, *, commit: bool = False):
    # Closing stdin aborts an uncommitted transaction and releases Git's locks after a process exit.
    with GitRunner().open_ref_transaction(source, git_dir=admin, unset=REPOSITORY_VARIABLES) as proc:
        assert proc.stdin and proc.stdout and proc.stderr
        timer = threading.Timer(GIT_TIMEOUT_SECONDS, proc.kill)
        timer.start()
        try:
            proc.stdin.write(f"start\n{command}\nprepare\n")
            proc.stdin.flush()
            if proc.stdout.readline().strip() != "start: ok" or proc.stdout.readline().strip() != "prepare: ok":
                if "unknown command: symref-verify" in proc.stderr.read():
                    raise _UnsupportedHeadLock
                raise WorkspaceError("Git could not reserve the branch or checkout during cleanup.")
            timer.cancel()
            yield
            if commit:
                timer = threading.Timer(GIT_TIMEOUT_SECONDS, proc.kill)
                timer.start()
                proc.stdin.write("commit\n")
                proc.stdin.flush()
                if proc.stdout.readline().strip() != "commit: ok":
                    raise WorkspaceError("Git could not complete the reserved branch deletion.")
        except BrokenPipeError as exc:
            raise WorkspaceError("Git lost the reservation during cleanup.") from exc
        finally:
            timer.cancel()
            with suppress(BrokenPipeError):
                proc.stdin.close()


def _hold_head(source: Path, admin: Path, target: str, *, symbolic: bool):
    # Git accepts these HEAD transactions against each actual administrative directory.
    verb = "symref-verify" if symbolic else "verify"
    return _ref_transaction(source, admin, f"{verb} HEAD {target}")


def _delete_owned_ref(location: _Location, target: CleanupTarget) -> bool:
    """Reserve the branch with Git and hold each registered HEAD while comparing and deleting the local ref."""
    source = location.source
    assert source is not None and target.tip and location.generation
    common = Path(_git(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
    if checkout_identity(common) != location.checkout_receipt or branch_generation(common, target.branch) != location.generation:
        raise _InventoryChanged
    guard = _guard_path(location)
    ref = f"refs/heads/{target.branch}"
    with managed_directory(legacy_root(), "close-guards", _guard_key(location), create=True):
        if _guard_pending(location):
            _release_guard(location, common)
        if not os.path.lexists(guard):
            # Register a real checkout of this branch so any subsequent ordinary Git switch,
            # rebase or worktree add cannot claim it while the existing HEADs are being locked.
            _git(source, "worktree", "add", "--lock", "--no-checkout", "--", str(guard), target.branch)
            with managed_directory(legacy_root(), "close-guards", _guard_key(location), "checkout", create=True):
                pass
        _verify_guard(location, common)
        try:
            if _checked_out(source, target.branch) != {guard}:
                raise WorkspaceError("The local branch is now in use.")
            guard_admin = Path(_git(guard, "rev-parse", "--absolute-git-dir").stdout.rstrip("\n"))
            with ExitStack() as locks:
                admins = _worktree_admins(common)
                try:
                    for _, admin in admins:
                        result = _git(source, f"--git-dir={admin}", "symbolic-ref", "--quiet", "HEAD", allowed=(0, 1))
                        symbolic = result.returncode == 0
                        head = (result.stdout.strip() if symbolic else
                                _git(source, f"--git-dir={admin}", "rev-parse", "--verify", "HEAD").stdout.strip())
                        if symbolic and head == ref and admin != guard_admin:
                            raise WorkspaceError("The local branch is now in use.")
                        locks.enter_context(_hold_head(source, admin, head, symbolic=symbolic))
                except _UnsupportedHeadLock:
                    return False
                # Take Git's actual ref lock and validate the lifetime while holding it. A
                # same-commit replacement between tip comparison and deletion must survive.
                with _ref_transaction(source, common, f"delete {ref} {target.tip}", commit=True):
                    if (set(_worktree_admins(common)) != set(admins) or _checked_out(source, target.branch) != {guard}
                            or branch_generation(common, target.branch) != location.generation):
                        raise _InventoryChanged
            return True
        finally:
            _release_guard(location, common)


def _public_path(row: FactoryWorktree) -> Path:
    if not is_factory_branch_key(row.session_id) or not row.resource_id or not is_child_name(row.resource_id):
        raise WorkspaceError("The recorded Factory worktree path is unavailable.")
    expected = worktrees._workspaces_root(worktrees._row_root(row)) / row.session_id / row.resource_id
    if Path(row.path) != expected:
        raise WorkspaceError("The folder is outside its recorded Factory workspace.")
    return expected


def _review_path(row: FactoryWorktree) -> Path:
    if not row.public_id or not is_child_name(row.public_id):
        raise WorkspaceError("The worktree has no valid cleanup identity.")
    return worktrees._workspaces_root(worktrees._row_root(row)).parent / "close-review" / row.public_id


def _inspect_folder(row: FactoryWorktree, *, source: Path, common: Path, branch: str,
                    checked_out: set[Path]) -> tuple[list[str], str | None]:
    root = worktrees._row_root(row)
    public = _public_path(row)
    review = _review_path(row)
    staged = review / "checkout"
    if source == public or source.is_relative_to(public):
        raise WorkspaceError("The branch is outside its recorded Factory folder.")
    if os.path.lexists(public) and os.path.lexists(staged):
        raise WorkspaceError(f"A new folder appeared. The original worktree is preserved at {staged}.")
    if os.path.lexists(staged):
        # A sidecar restart can find the staged folder before or after Git's registration moved.
        parts, folder = ("close-review", row.public_id, "checkout"), staged
        valid_registration = checked_out in ({public}, {staged})
    elif os.path.lexists(public):
        parts, folder = ("workspaces", row.session_id, row.resource_id), public
        valid_registration = checked_out == {public}
    else:
        # Only a durable receipt written after verifying the private staged checkout can
        # stand in for a folder while its SQLite removal is still pending.
        if checked_out.issubset({staged}) and os.path.lexists(review):
            with managed_directory(root, "close-review", row.public_id, create=False) as parent:
                if dir_exists(parent, "retired"):
                    return [], None
        raise WorkspaceError("The recorded Factory folder is unavailable.")
    if not valid_registration:
        raise WorkspaceError("The branch is checked out outside its recorded Factory folder.")
    with managed_directory(root, *parts, create=False) as pinned:
        if not stat.S_ISREG(dir_lstat(pinned, ".git").st_mode):
            raise WorkspaceError("The worktree's Git pointer is unavailable.")
        identity = _git(folder, "rev-parse", "--path-format=absolute", "--show-toplevel", "--git-common-dir",
                        "--absolute-git-dir")
        top, store, admin = map(Path, identity.stdout.splitlines())
        if top != folder or store != common or admin.parent != common / "worktrees":
            raise WorkspaceError("The worktree no longer belongs to its recorded checkout.")
        if _git(folder, "symbolic-ref", "--quiet", "HEAD").stdout.strip() != f"refs/heads/{branch}":
            raise WorkspaceError("The worktree no longer holds the recorded branch.")
        return _changes(pinned)


def _present(path: Path) -> bool:
    """Whether anything is at ``path``. A path that can't be read raises, so it never reads as gone."""
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _missing_checkout(location: _Location) -> bool:
    """Whether a deleted project's branch has no checkout left to check: no worktree record names one, the work item
    never recorded the Git store its branch was made in, or no repository is at the recorded path. A repository that
    is there, even another one, is never missing."""
    return location.project_deleted and (
        location.source is None or location.checkout_receipt is None or not _present(location.source / ".git"))


def _kept_folder(row: FactoryWorktree | None) -> str | None:
    """The folder of ``row`` that a cleanup with no checkout leaves on disk: at its own path, or where a cleanup that
    stopped half-way put it aside."""
    if row is None:
        return None
    return next((str(path) for path in (_public_path(row), _review_path(row) / "checkout") if _present(path)), None)


def _snapshot(location: _Location) -> CleanupTarget | None:
    row = location.row
    if location.retired:
        return None
    target = CleanupTarget(repo=location.repository.repo, resource_id=location.repository.resource_id,
                           branch=location.branch, worktree_id=row.public_id if row else None, held_by=location.held_by)
    try:
        if not location.valid or not is_valid_branch_name(location.branch) or (
                location.source is None and not location.project_deleted):
            raise WorkspaceError("The recorded branch or its Project checkout is unavailable.")
        if _missing_checkout(location):
            target.missing = True
            target.checkout_path = str(location.source) if location.source else None
            target.kept_folder = _kept_folder(row)
            target.fingerprint = _digest("missing", target.checkout_path, target.worktree_id)
            return target
        source = Path(_git(location.source, "rev-parse", "--show-toplevel").stdout.rstrip("\n"))
        common = Path(_git(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
        ref = f"refs/heads/{location.branch}"
        if location.checkout_receipt and checkout_identity(common) != location.checkout_receipt:
            raise WorkspaceError(
                f"A different Git checkout is now at {location.source}. Restore the original checkout and retry."
                if location.project_deleted else
                "The Project now points to a different Git checkout. Restore the original checkout and retry.")
        target.tip = _ref_tip(source, ref)
        generation = branch_generation(common, location.branch) if location.generation and target.tip else None
        target.preserve_ref = not (location.checkout_receipt and generation and location.generation == generation)
        if target.preserve_ref or target.tip is None:
            # A replacement or legacy branch is outside this grant. Keep its checkout intact.
            target.preserve_ref = True
            target.fingerprint = _digest("relinquish", str(common), ref, target.tip, generation)
            return target
        checked_out = _checked_out(source, location.branch)
        guard = _guard_path(location)
        if guard in checked_out:
            if os.path.lexists(guard) or not _guard_pending(location):
                _verify_guard(location, common)
            checked_out.remove(guard)
        if row is not None and Path(row.source_path or "") != source:
            raise WorkspaceError("The Project checkout has moved since Factory created this worktree.")
        if location.branch == location.repository.base_branch:
            raise WorkspaceError("The recorded branch matches the Project's base branch.")
        published = _unpublished(source=source, branch=location.branch, base=location.repository.base_branch,
                                 tip=target.tip)
        target.unpushed, target.commits, target.compare_error = published.unpushed, published.commits, published.compare_error
        target.remote_tip, target.remote_identity = published.remote_tip, published.remote_identity
        if row is not None and row.removed_at is None:
            target.paths, target.folder_fingerprint = _inspect_folder(
                row, source=source, common=common, branch=location.branch, checked_out=checked_out,
            )
        elif checked_out:
            raise WorkspaceError("The local branch is checked out in another working folder.")
        elif row is not None and os.path.lexists(row.path):
            raise WorkspaceError("A folder appeared at the path of a removed worktree.")
        info = common.stat()
        target.ref_fingerprint = _digest(str(source), str(common), info.st_dev, info.st_ino, ref, target.tip, published.digest,
                                         target.remote_tip, target.remote_identity, generation)
        target.fingerprint = _digest(target.ref_fingerprint, target.worktree_id, target.folder_fingerprint)
    except (WorkspaceError, WorktreeFolderError, OSError, ValueError) as error:
        target.problem = str(error) or "Git could not check the worktree."
    return target


def _checkout_key(*, location: _Location) -> str:
    """The repository checkout whose thread runs ``location``: its resolved path, or its repository's resource id when
    the location has no checkout or its path doesn't resolve, as with a symlink loop. The repository's locations then
    share a thread of their own, and each one's check reports the checkout's problem."""
    if location.source is None:
        return location.repository.resource_id
    try:
        return str(location.source.resolve())
    except (OSError, RuntimeError, ValueError):
        return location.repository.resource_id


def _by_checkout[T](locations: Sequence[_Location], work: Callable[[_Location], T],
                    stop: Callable[[T], bool] = lambda _: False) -> list[T | None]:
    """Run ``work`` on each location, one thread per repository checkout. A checkout's own locations take their turns
    in order, since they share its refs and its worktree list. The answers keep the order of ``locations``. Once
    ``stop`` holds for an answer, or a ``work`` raises, no location that hasn't started starts, and its answer is None.

    Each check runs its own chain of Git processes, one of them a call to the remote, so a close waits on its slowest
    checkout, not on the sum of them. The pool runs every checkout at once, up to ``MAX_PROJECT_RESOURCES``, the most
    repositories a project holds. Every ``work`` that raises is logged, and the first of them raises here.
    """
    groups: dict[str, list[int]] = {}
    for index, location in enumerate(locations):
        groups.setdefault(_checkout_key(location=location), []).append(index)
    answers: list[T | None] = [None] * len(locations)
    halted = threading.Event()

    def run(indexes: list[int]) -> None:
        for index in indexes:
            if halted.is_set():
                return
            try:
                answers[index] = answer = work(locations[index])
            except BaseException:
                halted.set()
                raise
            if stop(answer):
                halted.set()

    with ThreadPoolExecutor(max_workers=max(1, min(len(groups), MAX_PROJECT_RESOURCES))) as pool:
        futures = {pool.submit(run, indexes): indexes for indexes in groups.values()}
    errors: list[BaseException] = []
    for future, indexes in futures.items():
        if (error := future.exception()) is not None:
            logger.error("A work item's checkout check or cleanup failed", exc_info=error,
                         extra={"resource_id": locations[indexes[0]].repository.resource_id})
            errors.append(error)
    if errors:
        raise errors[0]
    return answers


def inspect_items(*, db_uri: str, owner: str, work_item_ids: Sequence[str]) -> dict[str, CleanupInventory]:
    """The inventory of each work item in ``work_item_ids``. One pool checks every item's checkouts together
    (``_by_checkout``), so a bulk close waits on its slowest checkout, not on the sum of its items. The check holds
    each item's branch operation lock, taken in order of id, as a close takes them."""
    ordered = sorted(set(work_item_ids))
    with ExitStack() as locks:
        for work_item_id in ordered:
            locks.enter_context(branch_worktrees.branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id))
        owners: list[str] = []
        locations: list[_Location] = []
        for work_item_id in ordered:
            item_locations = _locations(db_uri=db_uri, owner=owner, work_item_id=work_item_id)
            owners.extend(work_item_id for _ in item_locations)
            locations.extend(item_locations)
        targets: dict[str, list[CleanupTarget]] = {work_item_id: [] for work_item_id in ordered}
        for work_item_id, target in zip(owners, _by_checkout(locations, _snapshot), strict=True):
            if target is not None:
                targets[work_item_id].append(target)
        return {work_item_id: CleanupInventory(targets=found) for work_item_id, found in targets.items()}


def inspect_item(*, db_uri: str, owner: str, work_item_id: str) -> CleanupInventory:
    return inspect_items(db_uri=db_uri, owner=owner, work_item_ids=[work_item_id])[work_item_id]


def _same_or_partially_removed(old: CleanupTarget, new: CleanupTarget) -> bool:
    if old.problem or new.problem:
        return False
    return (old.fingerprint == new.fingerprint
            or old.worktree_id == new.worktree_id and old.ref_fingerprint == new.ref_fingerprint
            and old.folder_fingerprint is not None and new.folder_fingerprint is None)


def _mark_retired(*, db_uri: str, work_item_id: str, location: _Location, grant: CleanupTarget | None = None) -> None:
    # Preserve the original creation time, which still identifies PRs. Once ownership
    # ends, a user can create a different local branch of the same name.
    with write_transaction(db_uri=db_uri) as session:
        now = datetime.now(UTC)
        repository = session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == work_item_id,
            FactoryWorkItemRepositoryRow.resource_id == location.repository.resource_id,
        )).one_or_none()
        if repository:
            record_lifetime(repository, location.branch, now, retiring=True)
            if location.is_main:
                repository.branch_retired_at = now
                repository.retired_tip = grant.tip if grant else None
                repository.retired_remote = grant.remote_identity if grant else None
                repository.retired_remote_tip = grant.remote_tip if grant else None
        if location.row is not None:
            tree = session.get(FactoryBranchWorktree, location.row.id)
            if tree:
                tree.branch_retired_at = now


class _InventoryChanged(Exception):
    pass


class RestoreRefused(Exception):
    """Reopen found a retained checkout that could not safely return to its recorded location."""


def _restore_folder(*, parent: PinnedDir, private: PinnedDir, location: _Location) -> None:
    row = location.row
    assert row is not None and row.source_path
    name = _public_path(row).name
    staged = private.path / "checkout"
    if dir_exists(private, "checkout"):
        if dir_exists(parent, name):
            raise RestoreRefused(f"{location.repository.repo}: both folders were kept. Move the new folder at {row.path} "
                                 f"aside to restore the retained checkout at {staged}.")
        # If the process exits after the rename, a retry can still reconnect this
        # exact inode. A replacement folder will never be handed to Git's repair.
        info = dir_lstat(private, "checkout")
        marker = f"restoring-{info.st_dev}-{info.st_ino}"
        dir_atomic_write(private, marker, content=b"")
        dir_rename_exclusively(private, "checkout", parent, name)
    if dir_exists(parent, name):
        info = dir_lstat(parent, name)
        marker = f"restoring-{info.st_dev}-{info.st_ino}"
        if dir_exists(private, marker):
            source = Path(row.source_path)
            checked_out = _checked_out(source, location.branch)
            if checked_out == {staged}:
                _git(source, "worktree", "repair", "--", row.path)
            elif checked_out != {Path(row.path)}:
                raise RestoreRefused(f"{location.repository.repo}: the retained checkout is at {row.path}, "
                                     "but its Git registration changed. Restore the original checkout and retry.")
            dir_unlink(private, marker)
            if dir_exists(private, "retired"):
                # The receipt was written, but the checkout had not yet moved into recovery.
                dir_unlink(private, "retired")
            return
    with dir_scandir(private) as entries:
        if any(entry.name.startswith("restoring-") for entry in entries):
            raise RestoreRefused(f"{location.repository.repo}: a folder changed during recovery at {row.path}. "
                                 "Restore its original directory and retry.")


def _finish_folder(*, db_uri: str, owner: str, work_item_id: str, location: _Location,
                   parent: PinnedDir, private: PinnedDir) -> None:
    row = location.row
    assert row is not None and row.source_path
    source, staged = Path(row.source_path), private.path / "checkout"
    if dir_exists(private, "checkout") or dir_exists(parent, _public_path(row).name):
        raise WorkspaceError("A folder appeared while completing the removal.")
    # Disarm the old Git pointer before unregistering. Otherwise a recovered directory
    # could accidentally use a later worktree's index if Git reuses the admin name.
    with os.fdopen(dir_open(private, "retired", os.O_RDONLY | O_NOFOLLOW), "rb") as receipt:
        bundle = receipt.read(128).decode("ascii")
    if bundle:
        if not is_child_name(bundle):
            raise WorkspaceError("The worktree recovery receipt is invalid.")
        with managed_directory(worktrees._row_root(row), "retained-worktrees", work_item_id, row.public_id,
                               bundle, create=False) as saved, closing(open_pinned_child(saved, "files")) as files:
            if dir_exists(files, ".git"):
                dir_rename_exclusively(files, ".git", saved, "git-pointer")
    checked_out = _checked_out(source, location.branch)
    if checked_out == {staged}:
        # The old working name is public again. Unregister only Git's private,
        # now empty staging path, even if an editor recreates the original folder.
        _git(source, "worktree", "remove", "--force", "--force", "--", str(staged))
    elif checked_out:
        raise WorkspaceError("The branch is now registered to another working folder.")
    assert row.id is not None
    worktrees._mark_removed(db_uri=db_uri, row_id=row.id, owner_user_id=owner, work_item_id=work_item_id)
    dir_unlink(private, "retired")


def restore_item(*, db_uri: str, owner: str, work_item_id: str, confirmed: CleanupInventory) -> None:
    """Restore interrupted staging on Reopen/Undo. Leave completed recovery bundles and local refs intact."""
    grants = {target.key: target for target in confirmed.targets}
    with branch_worktrees.branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
        for location in _locations(db_uri=db_uri, owner=owner, work_item_id=work_item_id):
            grant = grants.get(location.key)
            if not grant or location.retired:
                continue
            row = location.row
            if row and (row.work_item_id != work_item_id or row.owner_user_id != owner
                        or row.resource_id != grant.resource_id or row.public_id != grant.worktree_id):
                raise RestoreRefused(f"{location.repository.repo}: the saved worktree identity changed.")
            if row is not None and row.removed_at is None and os.path.lexists(_review_path(row)):
                try:
                    root = worktrees._row_root(row)
                    with managed_directory(root, "workspaces", row.session_id, create=False) as parent, managed_directory(
                        root, "close-review", row.public_id, create=False,
                    ) as private:
                        _restore_folder(parent=parent, private=private, location=location)
                        if dir_exists(private, "retired"):
                            _finish_folder(db_uri=db_uri, owner=owner, work_item_id=work_item_id, location=location,
                                           parent=parent, private=private)
                except (WorkspaceError, WorktreeFolderError, OSError) as error:
                    raise RestoreRefused(f"{location.repository.repo}: the retained checkout at {_review_path(row)} "
                                         "could not be restored. Check the worktree volume and retry.") from error
            # After a crash between the atomic Git deletion and recording its retirement,
            # the next Start must re-create the missing branch. Never change a present ref.
            if grant.tip and location.source:
                try:
                    common = Path(_git(location.source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
                    if location.checkout_receipt and checkout_identity(common) != location.checkout_receipt:
                        continue
                    if not grant.preserve_ref and (os.path.lexists(_guard_path(location)) or _guard_pending(location)):
                        _release_guard(location, common)
                    if _ref_tip(location.source, f"refs/heads/{location.branch}") is None:
                        _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location,
                                      grant=grant if not grant.preserve_ref else None)
                except (WorkspaceError, OSError):
                    # An untouched, unavailable checkout cannot supply evidence of a prior ref deletion.
                    continue


def _require_same_checkout(location: _Location, grant: CleanupTarget) -> None:
    current = _snapshot(location)
    if current is None or current.problem:
        raise WorkspaceError(current.problem if current and current.problem else "The local branch disappeared.")
    if current.fingerprint != grant.fingerprint:
        raise _InventoryChanged


def _remove_marked_skill(parent: PinnedDir, name: str) -> None:
    before = dir_lstat(parent, name)
    if not stat.S_ISDIR(before.st_mode) or getattr(before, "st_reparse_tag", 0):
        return
    with closing(open_pinned_child(parent, name)) as skill:
        marker = dir_lstat(skill, ".gitignore")
        if not stat.S_ISREG(marker.st_mode) or getattr(marker, "st_reparse_tag", 0):
            return
        flags = os.O_RDONLY | O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(dir_open(skill, ".gitignore", flags), "rb") as file:
            owned = os.path.samestat(marker, os.fstat(file.fileno())) and file.read(3) == b"*\n"
        if not owned or not os.path.samestat(before, dir_lstat(parent, name)):
            return
        # Work through the directory we checked. An editor can move another folder over its
        # old name. Leave the marker until the last file so an interrupted removal can retry.
        with dir_scandir(skill) as entries:
            children = [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries if entry.name != ".gitignore"]
        for child, directory in children:
            with suppress(FileNotFoundError):
                if directory:
                    dir_rmtree(skill, child)
                else:
                    dir_unlink(skill, child)
        dir_unlink(skill, ".gitignore")
    if os.path.samestat(before, dir_lstat(parent, name)):
        dir_rmdir(parent, name)


def remove_tab_skill_copies(*, session: Session, session_id: str, owner: str) -> None:
    """Find the tab's primary checkout after a restart or a transfer of its branch lease."""
    tab = session.get(FactoryHostedTab, session_id)
    if tab is None or tab.user_id != owner or tab.harness != "codex_tab" or tab.worktree is None:
        return
    key = session_key(tab.tab_id)
    worktree = worktrees.worktree_key(tab.worktree)
    if key is None or worktree is None:
        return
    row = session.exec(select(FactoryWorktree).where(
        FactoryWorktree.public_id == worktree, FactoryWorktree.owner_user_id == owner,
        FactoryWorktree.work_item_id == tab.work_item_id,
    )).one_or_none()
    if (row is None or row.removed_at is not None or row.kind != "worktree"
            or row.path != tab.cwd or not row.resource_id or not is_child_name(row.resource_id) or not row.source_path):
        return
    if row.session_id != key and session.get(FactoryBranchLease, (key, row.id)) is None:
        return
    root = worktrees._row_root(row)
    expected = worktrees._workspaces_root(root) / row.session_id / row.resource_id
    if not is_child_name(row.session_id) or Path(row.path) != expected or not os.path.lexists(expected):
        return
    with managed_directory(root, "workspaces", row.session_id, row.resource_id, create=False) as checkout:
        _remove_codex_skills(checkout, frozenset({key}), source=Path(row.source_path))


def _codex_worktree_git_dir(checkout: PinnedDir, source: Path) -> Path:
    """Find the index registered for this checkout in the recorded repository."""
    pointer = dir_lstat(checkout, ".git")
    if not stat.S_ISREG(pointer.st_mode) or getattr(pointer, "st_reparse_tag", 0):
        raise WorkspaceError("The recorded Codex worktree no longer has its Git pointer.")
    identity = _git(checkout.path, "rev-parse", "--path-format=absolute", "--show-toplevel",
                    "--git-common-dir", "--absolute-git-dir").stdout.splitlines()
    common = Path(_git(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
    if len(identity) != 3 or list(map(Path, identity[:2])) != [checkout.path, common]:
        raise WorkspaceError("The recorded Codex worktree belongs to another checkout.")
    admin = Path(identity[2])
    if admin.parent != common / "worktrees" or not is_child_name(admin.name):
        raise WorkspaceError("The recorded Codex worktree has no linked-worktree registration.")
    with opened_subdir_nofollow(common, "worktrees", admin.name) as registration:
        backlink = dir_lstat(registration, "gitdir")
        if not stat.S_ISREG(backlink.st_mode) or getattr(backlink, "st_reparse_tag", 0):
            raise WorkspaceError("The Codex worktree registration no longer identifies its checkout.")
        content = read_record_bytes(directory=registration, name="gitdir")
    # Compare against Git's absolute or relative spelling without opening a path supplied by the backlink.
    registered = Path(os.fsdecode(content).rstrip("\r\n"))
    expected = checkout.path / ".git"
    if not registered.is_absolute():
        try:
            expected = Path(os.path.relpath(expected, admin))
        except ValueError as error:
            raise WorkspaceError("The Codex worktree registration is on a different volume.") from error
    if registered != expected:
        raise WorkspaceError("The Codex worktree registration belongs to another checkout.")
    return admin


def _remove_codex_skills(checkout: PinnedDir, session_ids: frozenset[str], *, source: Path | None = None) -> None:
    """Remove this item's desktop copies, using the ownership checks in worktree-sideload.ts."""
    with ExitStack() as stack:
        folder = checkout
        try:
            for part in (".agents", "skills"):
                info = dir_lstat(folder, part)
                if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_reparse_tag", 0):
                    return
                folder = stack.enter_context(closing(open_pinned_child(folder, part)))
        except FileNotFoundError:
            return
        prefixes = tuple(f"cowork-{session_id}-" for session_id in session_ids)
        with dir_scandir(folder) as entries:
            names = [entry.name for entry in entries if entry.name.startswith(prefixes)]
        if not names:
            return
        git_options: tuple[str, ...] = ()
        if source is not None:
            admin = _codex_worktree_git_dir(checkout, source)
            git_options = (f"--git-dir={admin}", f"--work-tree={checkout.path}")
        raw = _git(checkout.path, *git_options, "ls-files", "-z", "--", ":(icase).agents/skills").stdout
        if checkout.fd is not None and not os.path.samestat(os.fstat(checkout.fd), checkout.path.lstat()):
            raise WorkspaceError("The checkout moved while Git checked its tracked skill folders.")
        tracked = set()
        for path in filter(None, raw.split("\0")):
            parts = path.split("/", 3)
            if len(parts) < 3:
                return
            tracked.add(parts[2].casefold())
        for name in names:
            if name.casefold() not in tracked:
                with suppress(FileNotFoundError):
                    _remove_marked_skill(folder, name)


def _retire_folder(*, db_uri: str, owner: str, work_item_id: str, location: _Location, grant: CleanupTarget,
                   codex_tabs: frozenset[str]) -> None:
    row, source = location.row, location.source
    assert row is not None and source is not None and row.resource_id and row.public_id
    root = worktrees._row_root(row)
    public = Path(row.path)
    review = _review_path(row)
    staged = review / "checkout"
    with managed_directory(root, "workspaces", row.session_id, create=False) as parent, managed_directory(
        root, "close-review", row.public_id, create=True,
    ) as private:
        if dir_exists(parent, public.name):
            # A concurrent edit or replacement is moved to a non-draining private location.
            # Verify the actual directory there before retaining its original files.
            dir_rename_exclusively(parent, public.name, private, "checkout")
        if dir_exists(private, "checkout"):
            try:
                _require_same_checkout(location, grant)
                if _checked_out(source, location.branch) != {staged}:
                    _git(source, "worktree", "repair", "--", str(staged))
                if _checked_out(source, location.branch) != {staged} or dir_exists(parent, public.name):
                    raise WorkspaceError("The original path or Git's worktree registration changed.")
                bundle = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex
                dir_atomic_write(private, "retired", content=bundle.encode("ascii"))
                # Editors can still write through an open file or directory handle after the
                # final check. Keep the actual inode, all ignored siblings and any late writes
                # together, off the deletion queue. Reopen can reuse the public path.
                _require_same_checkout(location, grant)
                if codex_tabs:
                    with closing(open_pinned_child(private, "checkout")) as checkout:
                        _remove_codex_skills(checkout, codex_tabs)
                with managed_directory(root, "retained-worktrees", work_item_id, row.public_id, bundle, create=True) as recovery:
                    dir_rename_exclusively(private, "checkout", recovery, "files")
            except Exception:
                # Never overwrite a new arrival if an editor recreated the original path.
                # A collision leaves BOTH folders available for inspection.
                if dir_exists(private, "checkout") and not dir_exists(parent, public.name):
                    _restore_folder(parent=parent, private=private, location=location)
                raise
        _finish_folder(db_uri=db_uri, owner=owner, work_item_id=work_item_id, location=location, parent=parent, private=private)


def _unavailable(location: _Location, why: str | BaseException) -> Literal["unavailable"]:
    """Log why a location's cleanup stops as unavailable, which the answer leaves out, and answer that status."""
    error = why if isinstance(why, BaseException) else None
    logger.warning("A work item's folder could not be cleaned up", exc_info=error, extra={
        "resource_id": location.repository.resource_id, "reason": why if error is None else type(error).__name__,
    })
    return "unavailable"


#: What retiring one location did: ``retired`` leaves the grant, ``held`` and ``skipped`` keep it, and the last two
#: stop the cleanup for fresh consent or a later retry.
_Step = Literal["retired", "held", "skipped", "changed", "unavailable"]
#: The steps that stop the cleanup.
_STOPS: frozenset[_Step] = frozenset({"changed", "unavailable"})


def apply_item(*, db_uri: str, owner: str, work_item_id: str, confirmed: CleanupInventory,
               codex_tabs: frozenset[str] = frozenset()) -> CleanupResult:
    """Recheck every target before touching the first. Keep original grants for deferred work."""
    with branch_worktrees.branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
        locations = _locations(db_uri=db_uri, owner=owner, work_item_id=work_item_id)
        original = {target.key: target for target in confirmed.targets}
        remaining = dict(original)

        def result(status: Literal["complete", "held", "changed", "unavailable"]) -> CleanupResult:
            return CleanupResult(status=status, remaining=CleanupInventory(targets=list(remaining.values())))

        checked: dict[tuple[str, str], CleanupTarget] = {}
        for location, current in zip(locations, _by_checkout(locations, _snapshot), strict=True):
            if current is None:
                remaining.pop(location.key, None)
            elif current.problem:
                return result(_unavailable(location, current.problem))
            elif location.key not in original or not _same_or_partially_removed(original[location.key], current):
                return result("changed")
            else:
                checked[location.key] = current
        if remaining.keys() - {loc.key for loc in locations}:
            return result("unavailable")

        def retire(location: _Location) -> _Step:
            # Runs on the location's checkout thread: it reads ``remaining`` and ``checked`` but never changes them.
            old = remaining.get(location.key)
            if old is None:
                return "skipped"
            first = checked[location.key]
            # A folder is rechecked after the exclusive move, including its branch tip and upstream.
            current = first if first.folder_fingerprint is not None else _snapshot(location)
            if current is None:
                _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
                return "retired"
            if current.problem:
                return _unavailable(location, current.problem)
            if not _same_or_partially_removed(old, current):
                return "changed"
            if current.held_by:
                return "held"
            if current.missing:
                _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
                return "retired"
            if current.preserve_ref:
                if location.source and (os.path.lexists(_guard_path(location)) or _guard_pending(location)):
                    try:
                        common = Path(_git(location.source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
                        if checkout_identity(common) != location.checkout_receipt:
                            return _unavailable(location, "The checkout's identity changed.")
                        _release_guard(location, common)
                    except (WorkspaceError, WorktreeFolderError, OSError) as error:
                        return _unavailable(location, error)
                _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
                return "retired"
            try:
                if location.row is not None and location.row.removed_at is None:
                    _retire_folder(db_uri=db_uri, owner=owner, work_item_id=work_item_id, location=location, grant=old,
                                   codex_tabs=codex_tabs)
                if old.keep_ref:
                    # The branch stays the work item's own, unretired, so a Reopen's Start checks it out again.
                    return "retired"
                assert location.source is not None and current.tip is not None
                deleted = _delete_owned_ref(location, current)
            except _InventoryChanged:
                return "changed"
            except (WorkspaceError, WorktreeFolderError, RestoreRefused, OSError, worktrees.WorktreeRefused, worktrees.WorktreeNotFound) as error:
                return _unavailable(location, error)
            _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location, grant=current if deleted else None)
            return "retired"

        steps = _by_checkout(locations, retire, stop=lambda step: step in _STOPS)
        for location, step in zip(locations, steps, strict=True):
            if step == "retired":
                del remaining[location.key]
        # The first location in order that ran and stopped names the result; the caller treats changed and unavailable
        # alike.
        stopped = next((step for step in steps if step in _STOPS), None)
        if stopped is not None:
            return result(stopped)
        return result("held" if remaining else "complete")
