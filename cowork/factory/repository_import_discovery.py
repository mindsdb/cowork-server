"""Inspect Git metadata directly below a folder selected in the desktop Repositories card."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

from cowork.coding.engines.codex_config import contains_private_storage, inside_private_storage
from cowork.coding.git_transport import is_valid_branch_name, validate_git_source
from cowork.coding.project_models import RepositoryResource, repository_identity
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_exists, dir_lstat, dir_open, dir_scandir, is_child_name, open_pinned_child,
    opened_subdir_nofollow, read_bounded, rejoined_path,
)
from cowork.factory.contract import EXTRA_FOLDER_MAX_CHARS, ExtraFolderRefusalCode
from cowork.factory.project_extra_folders import ExtraFolderRefused, claude_config_folders, folders_overlap, other_user_config_folders
from cowork.factory.repository_import_contract import RepositoryImportStatus
from cowork.factory.work_item_branch import REPOSITORY_VARIABLES
from cowork.factory.work_item_repositories import has_remote_identity


@dataclass(frozen=True)
class DiscoveredRepository:
    name: str
    status: RepositoryImportStatus
    remote: str | None = None
    default_branch: str | None = None
    resource: RepositoryResource | None = None
    identity: tuple[int, int] | None = None
    checkout_path: str | None = None
    git_identity: tuple[int, int] | None = None


class _UnsupportedLayout(ValueError):
    """A gitfile with no independently verifiable worktree backlink."""


def _directory(info: os.stat_result) -> bool:
    return stat.S_ISDIR(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def _descend(parent: PinnedDir, *names: str, exclude_submodules: bool = False) -> Iterator[PinnedDir]:
    """Keep each directory open while reading its children, refusing links and Windows junctions."""
    with ExitStack() as stack:
        folder = parent
        for name in names:
            # Git keeps the individual module stores under "modules" in the superproject's Git directory.
            # A developer's own parent directory can have the same name.
            if exclude_submodules and name.casefold() == "modules" and dir_exists(folder, "HEAD") and (
                (dir_exists(folder, "config") and dir_exists(folder, "objects"))
                or (dir_exists(folder, "commondir") and dir_exists(folder, "gitdir"))
            ):
                raise _UnsupportedLayout
            if not is_child_name(name) or not _directory(dir_lstat(folder, name)):
                raise ValueError("Git metadata is outside the checkout")
            folder = stack.enter_context(closing(open_pinned_child(folder, name)))
        yield folder


def _metadata_bytes(folder: PinnedDir, name: str, *, limit: int) -> bytes:
    info = dir_lstat(folder, name)
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Git metadata must be a regular checkout file")
    fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        if not os.path.samestat(info, opened) or opened.st_size > limit:
            raise ValueError("Git metadata changed or exceeds the read limit")
        return b"".join(read_bounded(fd, opened.st_size))
    finally:
        os.close(fd)


def _metadata(folder: PinnedDir, name: str, *, limit: int = 8192) -> str:
    return _metadata_bytes(folder, name, limit=limit).decode("utf-8")


def _config_entries(body: str, pattern: str) -> list[tuple[str, str]]:
    # Git parses its own quoting and continuations. The only config input is the pinned file's bytes.
    # Run outside the checkout so neither its config nor its hooks affect the process.
    result = GitRunner().run(
        Path(os.path.abspath(os.sep)),
        "config", "--file", "-", "--no-includes", "--null", "--get-regexp", pattern,
        input_text=body, check=False, timeout=5,
    )
    if result.returncode not in (0, 1):
        raise ValueError("Unreadable Git config")
    entries = []
    for row in result.stdout.split("\0"):
        if row:
            key, _, value = row.partition("\n")
            entries.append((key, value))
    return entries


def _reftable_branch(common: PinnedDir, remote: str, object_format: str) -> str:
    """Let Git read its binary ref format without opening the checkout's config, includes, or objects."""
    if object_format not in {"sha1", "sha256"}:
        raise ValueError("Unknown Git object format")
    with _descend(common, "reftable") as tables, TemporaryDirectory(prefix="cowork-repository-refs-") as temporary:
        scratch = Path(temporary)
        table_list = _metadata(tables, "tables.list", limit=64 * 1024)
        (scratch / "reftable").mkdir()
        # Pin each regular file and bound the whole snapshot. Git never opens a name from the checkout.
        remaining = 64 * 1024 * 1024
        for name in table_list.splitlines():
            if not re.fullmatch(r"[a-zA-Z0-9_-]+\.ref", name):
                raise ValueError("Invalid reftable filename")
            table = _metadata_bytes(tables, name, limit=remaining)
            remaining -= len(table)
            (scratch / "reftable" / name).write_bytes(table)
        (scratch / "reftable" / "tables.list").write_text(table_list, encoding="utf-8")
        (scratch / "objects").mkdir()
        (scratch / "refs").mkdir()
        (scratch / "HEAD").write_text("ref: refs/heads/.invalid\n", encoding="ascii")
        (scratch / "config").write_text(
            f"[core]\nrepositoryformatversion = 1\n[extensions]\nrefstorage = reftable\nobjectformat = {object_format}\n",
            encoding="ascii",
        )
        env = {"GIT_DIR": str(scratch), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
        # Discard the host checkout and inline config, preserving only the Git directory we supplied.
        unset = (REPOSITORY_VARIABLES - {"GIT_DIR"}) | {"GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"}
        found = GitRunner().run(
            scratch, "symbolic-ref", "--quiet", f"refs/remotes/{remote}/HEAD", check=False, timeout=5,
            environment=env, unset=unset,
        )
        if found.returncode:
            return ""
        return found.stdout.strip()


def _checkout_row(
    checkout: PinnedDir, git: PinnedDir, common: PinnedDir, *, computer_id: str, identity: tuple[int, int],
) -> DiscoveredRepository:
    name = checkout.path.name
    # A random directory named .git is not sufficient. An unborn HEAD is valid for a git-init without a remote.
    head = _metadata(git, "HEAD").strip()
    if not (head.startswith("ref: refs/") or (len(head) in (40, 64) and all(c in "0123456789abcdef" for c in head))):
        raise ValueError("Invalid HEAD")
    if not _directory(dir_lstat(common, "objects")):
        raise ValueError("Missing object store")
    entries = _config_entries(
        _metadata(common, "config", limit=1 << 20),
        r"^(remote\..+\.url|extensions\.(objectformat|refstorage|worktreeconfig)|include(if\..+)?\.path)$",
    )
    config = dict(entries)
    if any(key.startswith(("include.", "includeif.")) for key in config) or (
        "extensions.worktreeconfig" in config and dir_exists(git, "config.worktree")
    ):
        return DiscoveredRepository(name, "uninspected_config", checkout_path=str(checkout.path), identity=identity)
    remotes: dict[str, str] = {}
    for key, value in entries:
        if key.startswith("remote."):
            remotes.setdefault(key[len("remote."):-len(".url")], value)
    if not remotes:
        return DiscoveredRepository(name, "no_remote", checkout_path=str(checkout.path), identity=identity)
    remote_name = "origin" if "origin" in remotes else next(iter(remotes))
    if len(remotes) > 1 and "origin" not in remotes:
        raise ValueError("No unambiguous remote")
    remote = validate_git_source(remotes[remote_name])
    parsed = urlsplit(remote)
    if parsed.password is not None or parsed.query or parsed.fragment or any(ord(c) < 32 for c in remote):
        raise ValueError("Remote cannot be displayed")
    provider, repository = repository_identity(remote)
    try:
        resource = RepositoryResource(
            id=uuid4().hex, name=name[:120], source_url=remote, provider=provider, repository=repository,
            local_path=str(checkout.path), computer_id=computer_id, default_branch_remote=remote_name,
        )
    except ValueError:
        return DiscoveredRepository(name, "invalid_identity", checkout_path=str(checkout.path), identity=identity)
    if not has_remote_identity(resource=resource):
        return DiscoveredRepository(name, "invalid_identity", checkout_path=str(checkout.path), identity=identity)
    prefix = f"refs/remotes/{remote_name}/"
    if config.get("extensions.refstorage", "").lower() == "reftable":
        symbolic_head = _reftable_branch(common, remote_name, config.get("extensions.objectformat", "sha1"))
    else:
        # Packed refs cannot represent symbolic refs. The remote HEAD stays loose when its target is packed.
        try:
            with _descend(common, "refs", "remotes", *remote_name.split("/")) as refs:
                content = _metadata(refs, "HEAD").strip()
                symbolic_head = content.removeprefix("ref: ") if content.startswith("ref: ") else ""
        except FileNotFoundError:
            symbolic_head = ""
    branch = symbolic_head.removeprefix(prefix)
    if not symbolic_head.startswith(prefix) or len(branch) > 255 or not is_valid_branch_name(branch):
        return DiscoveredRepository(name, "no_default_branch", remote=remote, resource=resource, identity=identity,
                                    checkout_path=str(checkout.path))
    return DiscoveredRepository(
        name, "available", remote, branch,
        resource.model_copy(update={"default_branch": branch}),
        identity, str(checkout.path),
    )


@contextmanager
def _git_directories(
    checkout: PinnedDir, metadata: os.stat_result, worktree_roots: Sequence[Path],
) -> Iterator[tuple[PinnedDir, PinnedDir]]:
    if _directory(metadata):
        with _descend(checkout, ".git") as git:
            yield git, git
        return
    # Read metadata outside the picked parent only when it identifies this exact checkout in return.
    pointer = _metadata(checkout, ".git").strip()
    if not pointer.startswith("gitdir: "):
        raise _UnsupportedLayout
    target = Path(os.path.normpath(checkout.path / pointer.removeprefix("gitdir: ")))
    linked = target.parent.name == "worktrees"
    common_path = target.parent.parent if linked else target
    if _protected_folder(common_path, worktree_roots) is not None:
        raise ValueError("Protected Git directory")
    # Check each component, including Windows reparse points, before opening metadata.
    with opened_subdir_nofollow(common_path.anchor) as volume, (
        _descend(volume, *common_path.parts[1:], exclude_submodules=True)
    ) as common:
        if linked:
            with _descend(common, "worktrees", target.name) as git:
                back = Path(os.path.normpath(git.path / _metadata(git, "gitdir").strip()))
                if back != checkout.path / ".git" or _metadata(git, "commondir").strip() != "../..":
                    raise ValueError("Git worktree no longer belongs to this checkout")
                yield git, common
        else:
            # A separate Git directory has no worktrees entry. Require an explicit core.worktree backlink.
            settings = _config_entries(_metadata(common, "config", limit=1 << 20), r"^core\.worktree$")
            if len(settings) != 1 or Path(os.path.normpath(common.path / settings[0][1])) != checkout.path:
                raise _UnsupportedLayout
            yield common, common


def _scan_child(
    parent: PinnedDir, name: str, computer_id: str, worktree_roots: Sequence[Path],
) -> DiscoveredRepository:
    try:
        with _descend(parent, name) as checkout:
            try:
                metadata = dir_lstat(checkout, ".git")
            except FileNotFoundError:
                return DiscoveredRepository(name, "not_checkout")
            info = os.fstat(checkout.fd) if checkout.fd is not None else dir_lstat(parent, name)
            with _git_directories(checkout, metadata, worktree_roots) as (git, common):
                git_info = os.fstat(common.fd) if common.fd is not None else os.stat(common.path, follow_symlinks=False)
                row = _checkout_row(checkout, git, common, computer_id=computer_id, identity=(info.st_dev, info.st_ino))
                if not os.path.samestat(info, dir_lstat(parent, name)):
                    raise ValueError("Checkout moved during discovery")
                return replace(row, git_identity=(git_info.st_dev, git_info.st_ino))
    except _UnsupportedLayout:
        return DiscoveredRepository(name, "unsupported_layout")
    except (ValueError, OSError, WorkspaceError):
        # Never expose a config value, a protocol error, or the contents of an unreadable Git file in the response.
        return DiscoveredRepository(name, "unavailable")


def _protected_folder(path: Path, worktree_roots: Sequence[Path]) -> ExtraFolderRefusalCode | None:
    if inside_private_storage(path=path):
        return ExtraFolderRefusalCode.inside_private_storage
    if contains_private_storage(path=path):
        return ExtraFolderRefusalCode.contains_private_storage
    if folders_overlap(path=path, folders=claude_config_folders() + other_user_config_folders()):
        return ExtraFolderRefusalCode.user_config_folder
    if folders_overlap(path=path, folders=worktree_roots):
        return ExtraFolderRefusalCode.overlaps_project_folder
    return None


def _picked_folder(*, folder: str) -> Path:
    """The real path of the folder the user picked. The native picker answers an absolute path with no ``..``."""
    path = Path(folder)
    if not path.is_absolute() or ".." in path.parts or "\0" in folder or len(folder) > EXTRA_FOLDER_MAX_CHARS:
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_not_absolute, folder=folder)
    checked = os.path.normpath(path)
    # This check never refuses: a path always starts with its own anchor. CodeQL counts a prefix check on a normalized
    # path as the guard for a path the user sent, and ``rejoined_path`` is here for Snyk. The user may pick any folder:
    # ``require_picked_folder`` proves the desktop's picker chose it, and ``_protected_folder`` keeps it off private data.
    if not checked.startswith(path.anchor):
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_not_absolute, folder=folder)
    return rejoined_path(checked).resolve(strict=True)


def discover_repositories(
    *, folder: str, computer_id: str, worktree_roots: Sequence[Path], selected: set[str] | None = None,
) -> list[DiscoveredRepository]:
    """Inspect immediate children only. The caller supplies current and still-in-use historical worktree roots."""
    try:
        path = _picked_folder(folder=folder)
        roots = [root.resolve() for root in worktree_roots]
        if code := _protected_folder(path, roots):
            raise ExtraFolderRefused(code=code, folder=folder)
        with opened_subdir_nofollow(path.anchor, *path.parts[1:]) as parent:
            # A superproject can contain an old-form submodule with its own .git directory.
            submodules: set[str] = set()
            if dir_exists(parent, ".git") and dir_exists(parent, ".gitmodules"):
                try:
                    entries = _config_entries(_metadata(parent, ".gitmodules", limit=1 << 20), r"^submodule\..+\.path$")
                    submodules = {os.path.normpath(value) for _, value in entries}
                except (ValueError, WorkspaceError):
                    raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_missing, folder=folder) from None
            # Add opens only the names the folder lists, and does no work on unselected entries, including Git config
            # and reftable reads.
            with dir_scandir(parent) as children:
                names = [child.name for child in children
                         if (selected is None or child.name in selected) and child.is_dir(follow_symlinks=False)]
            rows = []
            for name in sorted(names, key=lambda name: (name.casefold(), name)):
                if not is_child_name(name) or name == ".git" or os.path.normpath(name) in submodules:
                    continue
                # POSIX surrogate-escapes undecodable names. The native picker and JSON selection use Unicode.
                try:
                    name.encode("utf-8")
                except UnicodeEncodeError:
                    continue
                rows.append(_scan_child(parent, name, computer_id, roots))
            return rows
    except NotADirectoryError:
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.not_a_folder, folder=folder) from None
    except (OSError, RuntimeError):
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_missing, folder=folder) from None
