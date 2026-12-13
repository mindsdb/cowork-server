"""Inspect the work item's own Git folders and local branches before retiring them."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlmodel import select

from cowork.coding.git_transport import is_valid_branch_name
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.common.paths import (
    O_NOFOLLOW, PinnedDir, dir_atomic_write, dir_exists, dir_lstat, dir_mkdir, dir_open, dir_rename_exclusively,
    dir_scandir, dir_unlink,
    is_child_name, open_pinned_child, pinned_dir,
)
from cowork.factory import branch_worktrees, worktrees
from cowork.factory.branch_names import is_factory_branch_key
from cowork.factory.git_worktree_list import checked_out_branches
from cowork.factory.models import FactoryBranchWorktree, FactoryWorkItemRepositoryRow, FactoryWorktree
from cowork.factory.work_item_branch import GIT_TIMEOUT_SECONDS, REPOSITORY_VARIABLES, checkout_identity
from cowork.factory.work_item_contracts import WorkItemRepository
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.worktree_roots import WorktreeFolderError, managed_directory
from cowork.factory.write_path import read_transaction, write_transaction


class CleanupTarget(BaseModel):
    resource_id: str
    repo: str
    branch: str
    worktree_id: str | None = None
    paths: list[str] = Field(default_factory=list)
    unpushed: bool = False
    tip: str | None = None
    # The two parts let a retry recognize a removed folder whose local ref still needs retirement.
    ref_fingerprint: str = ""
    folder_fingerprint: str | None = None
    fingerprint: str = ""
    held_by: str | None = None
    problem: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.resource_id, self.branch


class CleanupInventory(BaseModel):
    targets: list[CleanupTarget] = Field(default_factory=list)

    @property
    def files(self) -> list[dict[str, str]]:
        return [{"repo": t.repo, "branch": t.branch, "path": path} for t in self.targets for path in t.paths]

    @property
    def branches(self) -> list[dict[str, str]]:
        return [{"repo": t.repo, "branch": t.branch} for t in self.targets if t.unpushed]

    @property
    def unavailable(self) -> list[str]:
        return [f"{t.repo} ({t.branch}): {t.problem}" for t in self.targets if t.problem]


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
    saved_sources: frozenset[str]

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
        receipts = {repo.resource_id: repo.branch_checkout for repo in active}
        retired.update((tree.resource_id, tree.branch) for tree, _ in pairs if tree.branch_retired_at and tree.branch != item.branch)
        folders = {(tree.resource_id, tree.branch): (row, tree.holder_session_id) for tree, row in pairs}
        branches.update(folders)
        if not branches:
            return []
        saved_sources: dict[str, set[str]] = {}
        for resource_id, source_path in session.exec(select(FactoryWorktree.resource_id, FactoryWorktree.source_path).where(
            FactoryWorktree.work_item_id == item.id, FactoryWorktree.owner_user_id == owner, FactoryWorktree.kind == "worktree",
        )):
            if resource_id and source_path:
                saved_sources.setdefault(resource_id, set()).add(source_path)
        try:
            resources = worktrees.project_repositories(session, project_id=item.project_id)
        except WorkItemNotFound:
            resources = {}
        result = []
        for resource_id, branch in sorted(branches):
            repo = repos.get(resource_id)
            resource = resources.get(resource_id)
            row, holder = folders.get((resource_id, branch), (None, None))
            valid = bool(repo and resource and resource.repository == repo.repo and resource.local_path)
            if row is not None:
                valid = valid and (row.kind == "worktree" and row.work_item_id == item.id
                                   and row.owner_user_id == owner and row.resource_id == resource_id
                                   and bool(row.public_id and row.source_path) and is_factory_branch_key(row.session_id))
            result.append(_Location(
                repo or WorkItemRepository(resource_id=resource_id, repo=resource_id, base_branch=""),
                branch, Path(resource.local_path).expanduser() if valid and resource and resource.local_path else None,
                row, holder, valid, branch == item.branch, (resource_id, branch) in retired,
                receipts.get(resource_id), frozenset(saved_sources.get(resource_id, ())),
            ))
        session.expunge_all()
    return result


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _git(cwd: Path, *args: str, allowed: tuple[int, ...] = (0,)):
    # GitRunner fixes the process boundary and permitted transports. Status must examine the
    # files in this checkout, even when the developer started Cowork inside another repository.
    result = GitRunner().run(
        cwd, "--no-replace-objects", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
        "-c", f"core.hooksPath={os.devnull}", *args, input_text="", check=False,
        environment={"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
        timeout=GIT_TIMEOUT_SECONDS, unset=REPOSITORY_VARIABLES,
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


def _local_commits(source: Path, tip: str, published: list[str]) -> tuple[bool, str]:
    # Bind the consent to the exact at-risk set. A remote force-push can change it even if
    # the local tip stays still. Commit IDs are independent of timestamps and walk order.
    if not published:
        return True, _digest("all", tip)
    commits = _git(source, "rev-list", tip, "--not", *published).stdout.splitlines()
    return bool(commits), _digest(sorted(commits))


def _unpublished(source: Path, branch: str, base: str, tip: str) -> tuple[bool, str]:
    # Factory creates branches with --no-track. A stale remote-tracking ref cannot prove that
    # removing the only local copy is safe. Consult the remote itself without updating local refs.
    names = _git(source, "remote").stdout.splitlines()
    if not names:
        # With no remote, commits already reachable from the user's base survive the cleanup.
        base_tip = _ref_tip(source, f"refs/heads/{base}")
        return _local_commits(source, tip, [base_tip] if base_tip else [])
    preferred = _git(source, "config", "--get", f"branch.{branch}.remote", allowed=(0, 1)).stdout.strip()
    if preferred not in names:
        preferred = _git(source, "config", "--get", f"branch.{base}.remote", allowed=(0, 1)).stdout.strip()
    remote = preferred
    if remote not in names:
        remote = "origin" if "origin" in names else next(iter(names)) if len(names) == 1 else ""
    if not remote or remote.startswith("-"):
        raise WorkspaceError("The repository's remote could not be identified.")
    refs = [f"refs/heads/{branch}", f"refs/heads/{base}"]
    upstream = _git(source, "config", "--get", f"branch.{branch}.merge", allowed=(0, 1)).stdout.strip()
    if upstream.startswith("refs/heads/") and is_valid_branch_name(upstream.removeprefix("refs/heads/")):
        refs.append(upstream)
    advertised = _git(source, "ls-remote", "--heads", "--", remote, *refs).stdout.splitlines()
    unknown = False
    known = []
    for line in advertised:
        oid, name = line.split("\t")
        if name not in refs:
            continue
        if tip == oid:
            return False, _digest([])
        if _git(source, "cat-file", "-e", f"{oid}^{{commit}}", allowed=(0, 1, 128)).returncode:
            unknown = True
        else:
            known.append(oid)
    if unknown:
        if not known or _local_commits(source, tip, known)[0]:
            raise WorkspaceError("Fetch this repository to compare its current remote commits.")
    return _local_commits(source, tip, known)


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
    flags = _git(folder.path, "ls-files", "-v", "--stage", "-z").stdout.split("\0")
    for entry in flags:
        if entry.startswith("H 160000 ") and os.path.lexists(folder.path / entry.split("\t", 1)[1] / ".git"):
            raise WorkspaceError("Deinitialize the nested submodule before removing its worktree.")
    if any(entry and (entry[0].islower() or (entry[0] == "S" and os.path.lexists(folder.path / entry.split("\t", 1)[1])))
           for entry in flags):
        raise WorkspaceError("Git is configured to skip checking files in this worktree.")
    raw = _git(folder.path, "status", "--porcelain=v2", "-z", "--no-renames", "--untracked-files=all",
               "--ignore-submodules=none").stdout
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


def _checked_out(source: Path, branch: str) -> set[Path]:
    listing = _git(source, "worktree", "list", "--porcelain", "-z").stdout
    return set(checked_out_branches(listing).get(branch, []))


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


def _ref_generation(common: Path, ref: str) -> tuple[str, int, int, str]:
    # An interrupted delete followed by same-name/same-tip reuse is a new branch.
    # Appending to a reflog preserves its first entry. A log rewrite or a pack of
    # a ref without reflogs conservatively needs a fresh confirmation.
    parts = tuple(ref.split("/"))
    for names in (("logs", *parts), parts, ("packed-refs",)):
        try:
            with ExitStack() as stack:
                directory = stack.enter_context(pinned_dir(common, nofollow_base=True))
                for part in names[:-1]:
                    directory = stack.enter_context(closing(open_pinned_child(directory, part)))
                flags = os.O_RDONLY | O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
                with os.fdopen(dir_open(directory, names[-1], flags), "rb") as file:
                    info = os.fstat(file.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise WorkspaceError("Git's local branch metadata is unavailable.")
                    first = file.readline(64 * 1024) if names[0] == "logs" else b""
                    return names[0], info.st_ino, getattr(info, "st_birthtime_ns", 0), _digest(first.hex())
        except FileNotFoundError:
            continue
    raise WorkspaceError("Factory cannot verify the identity of this repository's local branch storage.")


def _snapshot(location: _Location) -> CleanupTarget | None:
    row = location.row
    if location.retired:
        return None
    target = CleanupTarget(repo=location.repository.repo, resource_id=location.repository.resource_id,
                           branch=location.branch, worktree_id=row.public_id if row else None, held_by=location.held_by)
    try:
        if not location.valid or location.source is None or not is_valid_branch_name(location.branch):
            raise WorkspaceError("The recorded branch or its Project checkout is unavailable.")
        source = Path(_git(location.source, "rev-parse", "--show-toplevel").stdout.rstrip("\n"))
        common = Path(_git(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.rstrip("\n"))
        ref = f"refs/heads/{location.branch}"
        if location.checkout_receipt and checkout_identity(common) != location.checkout_receipt:
            raise WorkspaceError("The Project now points to a different Git checkout. Restore the original checkout and retry.")
        if not location.checkout_receipt and location.saved_sources and str(source) not in location.saved_sources:
            raise WorkspaceError("This older work item's saved checkout differs from the Project. Restore its original checkout.")
        target.tip = _ref_tip(source, ref)
        if target.tip and not location.checkout_receipt and not location.saved_sources:
            raise WorkspaceError("Factory has no saved checkout for this older branch. Rename the local branch to keep it and retry.")
        checked_out = _checked_out(source, location.branch)
        if row is not None and Path(row.source_path or "") != source:
            raise WorkspaceError("The Project checkout has moved since Factory created this worktree.")
        published = ""
        if location.branch == location.repository.base_branch:
            raise WorkspaceError("The recorded branch matches the Project's base branch.")
        if target.tip is not None:
            target.unpushed, published = _unpublished(source, location.branch, location.repository.base_branch, target.tip)
        if row is not None and row.removed_at is None:
            target.paths, target.folder_fingerprint = _inspect_folder(
                row, source=source, common=common, branch=location.branch, checked_out=checked_out,
            )
        elif checked_out:
            raise WorkspaceError("The local branch is checked out in another working folder.")
        elif row is not None and os.path.lexists(row.path):
            raise WorkspaceError("A folder appeared at the path of a removed worktree.")
        if target.tip is None:
            if target.folder_fingerprint is not None:
                raise WorkspaceError("The worktree's recorded branch is missing.")
            return None
        info = common.stat()
        target.ref_fingerprint = _digest(str(source), str(common), info.st_dev, info.st_ino, ref, target.tip, published,
                                         _ref_generation(common, ref))
        target.fingerprint = _digest(target.ref_fingerprint, target.worktree_id, target.folder_fingerprint)
    except (WorkspaceError, WorktreeFolderError, OSError, ValueError) as error:
        target.problem = str(error) or "Git could not check the worktree."
    return target


def inspect_item(*, db_uri: str, owner: str, work_item_id: str) -> CleanupInventory:
    with branch_worktrees.branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
        locations = _locations(db_uri=db_uri, owner=owner, work_item_id=work_item_id)
        return CleanupInventory(targets=[t for location in locations if (t := _snapshot(location)) is not None])


def _same_or_partially_removed(old: CleanupTarget, new: CleanupTarget) -> bool:
    if old.problem or new.problem:
        return False
    return (old.fingerprint == new.fingerprint
            or old.worktree_id == new.worktree_id and old.ref_fingerprint == new.ref_fingerprint
            and old.folder_fingerprint is not None and new.folder_fingerprint is None)


def _mark_retired(*, db_uri: str, work_item_id: str, location: _Location) -> None:
    # Preserve the original creation time, which still identifies PRs. Once ownership
    # ends, a user can create a different local branch of the same name.
    with write_transaction(db_uri=db_uri) as session:
        now = datetime.now(UTC)
        if location.is_main:
            repository = session.exec(select(FactoryWorkItemRepositoryRow).where(
                FactoryWorkItemRepositoryRow.work_item_id == work_item_id,
                FactoryWorkItemRepositoryRow.resource_id == location.repository.resource_id,
            )).one_or_none()
            if repository:
                repository.branch_retired_at = now
        if location.row is not None:
            tree = session.get(FactoryBranchWorktree, location.row.id)
            if tree:
                tree.branch_retired_at = now


class _InventoryChanged(Exception):
    pass


def _keep_ignored(*, folder: PinnedDir, row: FactoryWorktree) -> None:
    # Ask Git for wholly ignored directories as single entries. A node_modules tree
    # can be moved intact on the same volume without hashing or walking its contents.
    entries = _git(folder.path, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory",
                   "--no-empty-directory", "-z").stdout.split("\0")
    paths = [_path_parts(entry) for entry in entries if entry]
    if not paths:
        return
    root = worktrees._row_root(row)
    with managed_directory(root, "retained-ignored", row.public_id, uuid4().hex, create=True) as saved:
        for parts in paths:
            with ExitStack() as stack:
                src, dest = folder, saved
                for part in parts[:-1]:
                    src = stack.enter_context(closing(open_pinned_child(src, part)))
                    if not dir_exists(dest, part):
                        dir_mkdir(dest, part)
                    dest = stack.enter_context(closing(open_pinned_child(dest, part)))
                dir_rename_exclusively(src, parts[-1], dest, parts[-1])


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
                # The receipt was written, but the stage had not yet moved to the deletion queue.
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
    """Restore interrupted staging on Reopen/Undo. Never submit a folder to the removal queue or delete a ref."""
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
                    if _ref_tip(location.source, f"refs/heads/{location.branch}") is None:
                        _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
                except (WorkspaceError, OSError):
                    # An untouched, unavailable checkout cannot supply evidence of a prior ref deletion.
                    continue


def _require_same_checkout(location: _Location, grant: CleanupTarget) -> None:
    current = _snapshot(location)
    if current is None or current.problem:
        raise WorkspaceError(current.problem if current and current.problem else "The local branch disappeared.")
    if current.fingerprint != grant.fingerprint:
        raise _InventoryChanged


def _retire_folder(*, db_uri: str, owner: str, work_item_id: str, location: _Location, grant: CleanupTarget) -> None:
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
            # Verify the actual directory there before handing any bytes to the removal queue.
            dir_rename_exclusively(parent, public.name, private, "checkout")
        if dir_exists(private, "checkout"):
            try:
                _require_same_checkout(location, grant)
                if _checked_out(source, location.branch) != {staged}:
                    _git(source, "worktree", "repair", "--", str(staged))
                if _checked_out(source, location.branch) != {staged} or dir_exists(parent, public.name):
                    raise WorkspaceError("The original path or Git's worktree registration changed.")
                with closing(open_pinned_child(private, "checkout")) as folder:
                    _keep_ignored(folder=folder, row=row)
                dir_atomic_write(private, "retired", content=b"")
                with managed_directory(root, "pending-removal", create=False) as queue:
                    # An editor can retain an open file after the public name moves.
                    # Git repair and the relocation of ignored files can take time.
                    _require_same_checkout(location, grant)
                    dir_rename_exclusively(private, "checkout", queue, uuid4().hex)
            except Exception:
                # Never overwrite a new arrival if an editor recreated the original path.
                # A collision leaves BOTH folders available for inspection.
                if dir_exists(private, "checkout") and not dir_exists(parent, public.name):
                    _restore_folder(parent=parent, private=private, location=location)
                raise
        _finish_folder(db_uri=db_uri, owner=owner, work_item_id=work_item_id, location=location, parent=parent, private=private)
    worktrees._manager(root).pending_removals.retry()


def apply_item(*, db_uri: str, owner: str, work_item_id: str, confirmed: CleanupInventory) -> CleanupResult:
    """Recheck every target before touching the first. Keep original grants for deferred work."""
    with branch_worktrees.branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
        locations = _locations(db_uri=db_uri, owner=owner, work_item_id=work_item_id)
        original = {target.key: target for target in confirmed.targets}
        remaining = dict(original)

        def result(status: Literal["complete", "held", "changed", "unavailable"]) -> CleanupResult:
            return CleanupResult(status=status, remaining=CleanupInventory(targets=list(remaining.values())))

        absent: list[_Location] = []
        checked: dict[tuple[str, str], CleanupTarget] = {}
        for location in locations:
            current = _snapshot(location)
            if current is None:
                remaining.pop(location.key, None)
                if not location.retired:
                    absent.append(location)
            elif current.problem:
                return result("unavailable")
            elif location.key not in original or not _same_or_partially_removed(original[location.key], current):
                return result("changed")
            else:
                checked[location.key] = current
        if remaining.keys() - {loc.key for loc in locations}:
            return result("unavailable")

        for location in absent:
            _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
        for location in locations:
            old = remaining.get(location.key)
            if old is None:
                continue
            first = checked[location.key]
            # A folder is rechecked after the exclusive move, including its branch tip and upstream.
            current = first if first.folder_fingerprint is not None else _snapshot(location)
            if current is None:
                _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
                del remaining[location.key]
                continue
            if current.problem:
                return result("unavailable")
            if not _same_or_partially_removed(old, current):
                return result("changed")
            if current.held_by:
                continue
            try:
                if location.row is not None and location.row.removed_at is None:
                    _retire_folder(db_uri=db_uri, owner=owner, work_item_id=work_item_id, location=location, grant=old)
                assert location.source is not None and current.tip is not None
                if _checked_out(location.source, current.branch):
                    return result("unavailable")
                # Git compares the old ID and deletes the local ref in one transaction. Never
                # dereference it into another ref and never issue any mutation to a remote.
                _git(location.source, "update-ref", "--no-deref", "-d", f"refs/heads/{current.branch}", current.tip)
            except _InventoryChanged:
                return result("changed")
            except (WorkspaceError, WorktreeFolderError, RestoreRefused, OSError, worktrees.WorktreeRefused, worktrees.WorktreeNotFound):
                return result("unavailable")
            _mark_retired(db_uri=db_uri, work_item_id=work_item_id, location=location)
            del remaining[location.key]
        return result("held" if remaining else "complete")
