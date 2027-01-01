"""Validate the user's worktree pick and open only Factory's directories beneath it."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from cowork.coding.engines.codex_config import inside_private_storage
from cowork.common.paths import PinnedDir, cowork_home, is_child_name, open_pinned_child, pinned_dir
from cowork.factory.contract import WorktreesFolderRefusal

FACTORY_FOLDER = "_cowork-factory"
_MANAGER_DIRS = ("workspaces", "snapshots", "baselines", "pending-removal", "pending-removal-errors")


class WorktreeFolderError(ValueError):
    """A picked worktrees folder's refusal, which the routes answer with 422."""

    def __init__(self, code: WorktreesFolderRefusal, message: str) -> None:
        super().__init__(message)
        self.code: WorktreesFolderRefusal = code


def _unwritable() -> WorktreeFolderError:
    return WorktreeFolderError("worktrees_folder_unwritable", "Cowork can’t write to this folder. Choose a folder you own.")


def legacy_root() -> Path:
    return cowork_home() / "factory" / "worktrees"


def _git_checkout(folder: Path) -> bool:
    # Both a primary checkout's directory and a linked worktree's file are named .git.
    # Check the proposed namespace too: it can itself be an existing checkout.
    return any(os.path.lexists(parent / ".git") for parent in (folder, *folder.parents))


def _picked_directory(selected: Path) -> tuple[Path, os.stat_result]:
    """Open the picked directory and get its canonical name from that same handle."""
    if not selected.is_absolute() or not hasattr(os, "geteuid"):
        raise _unwritable()
    # Search-only handles also work when a parent permits traversal but not listing.
    flags = os.O_DIRECTORY | getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    fd = os.open(os.sep, flags)
    try:
        for component in selected.parts[1:]:
            # A picker can traverse links. Each lookup is one child of the already open parent.
            child = os.open(os.path.basename(component), flags, dir_fd=fd)
            os.close(fd)
            fd = child
        if sys.platform == "darwin":
            import fcntl

            name = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0]
            path = Path(os.fsdecode(name))
        else:
            path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        info = os.fstat(fd)
        if not path.is_absolute() or not os.path.samestat(info, path.stat()):
            raise _unwritable()
        return path, info
    finally:
        os.close(fd)


def _check_pick(folder: str, *, saved: bool) -> Path:
    try:
        selected = Path(folder)
        path, info = _picked_directory(selected)
        if saved and path != selected:
            raise _unwritable()
        if inside_private_storage(path=path) or FACTORY_FOLDER in path.parts:
            raise WorktreeFolderError("worktrees_folder_private", "Choose a folder outside Cowork’s data folders.")
        if info.st_uid != os.geteuid() or not os.access(path, os.W_OK | os.X_OK):
            raise _unwritable()
        namespace = path / FACTORY_FOLDER
        if namespace.is_symlink():
            raise _unwritable()
        if _git_checkout(namespace):
            raise WorktreeFolderError(
                "worktrees_folder_git",
                "Choose a folder outside a Git checkout. A worktree there shows up as new files in that checkout.",
            )
        if os.path.lexists(namespace):
            ns = namespace.lstat()
            if not stat.S_ISDIR(ns.st_mode) or ns.st_uid != os.geteuid() or not os.access(namespace, os.W_OK | os.X_OK):
                raise _unwritable()
        return path
    except WorktreeFolderError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise _unwritable() from exc


def check_existing_manager_dirs(root: Path) -> None:
    """Inspect an external namespace without creating directories or changing permissions."""
    try:
        with pinned_dir(root, nofollow_base=True) as namespace:
            if namespace.fd is None or os.fstat(namespace.fd).st_uid != os.geteuid():
                raise _unwritable()
            for name in _MANAGER_DIRS:
                try:
                    info = os.stat(name, dir_fd=namespace.fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
                    raise _unwritable()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise _unwritable() from exc


def validate_pick(folder: str) -> Path:
    """Resolve links in a new pick once. Checking a pick makes no directories."""
    path = _check_pick(folder, saved=False)
    check_existing_manager_dirs(path / FACTORY_FOLDER)
    return path


def checked_pick(folder: str) -> Path:
    """Validate the saved canonical path again without accepting a redirected path."""
    return _check_pick(folder, saved=True)


@contextmanager
def _directory(parent: PinnedDir, name: str, *, create: bool) -> Iterator[PinnedDir]:
    if not is_child_name(name):
        raise _unwritable()
    if parent.fd is None:
        # Factory's desktop picker is macOS-only. The built-in root also serves native Windows tests.
        path = parent.path / name
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        if not path.is_dir() or path.is_symlink() or os.path.isjunction(path):
            raise _unwritable()
        yield PinnedDir(None, path)
        return
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent.fd)
        except FileExistsError:
            pass
    child = open_pinned_child(parent, name)
    try:
        info = os.fstat(child.fd)
        if info.st_uid != os.geteuid():
            raise _unwritable()
        if stat.S_IMODE(info.st_mode) != 0o700:
            if not create:
                raise _unwritable()
            os.fchmod(child.fd, 0o700)
        yield child
    finally:
        child.close()


@contextmanager
def managed_directory(root: Path, *parts: str, create: bool) -> Iterator[PinnedDir]:
    """Pin the owned directories from the selected parent down to the requested level."""
    try:
        if root == legacy_root():
            base = cowork_home().resolve(strict=True)
            names = ("factory", "worktrees", *parts)
        else:
            if not root.is_absolute() or root.name != FACTORY_FOLDER:
                raise _unwritable()
            base = checked_pick(str(root.parent))
            names = (FACTORY_FOLDER, *parts)
        with ExitStack() as stack:
            directory = stack.enter_context(pinned_dir(base, nofollow_base=True))
            for name in names:
                directory = stack.enter_context(_directory(directory, name, create=create))
            yield directory
    except OSError as exc:
        raise _unwritable() from exc


def private_folders(root: Path, *parts: str) -> None:
    """Create private levels without changing the permissions on the selected folder."""
    with managed_directory(root, *parts, create=True):
        pass


def _manager_directories(root: Path, *, create: bool) -> None:
    with managed_directory(root, create=create) as directory:
        for name in _MANAGER_DIRS:
            with _directory(directory, name, create=create):
                pass


def prepare_managed_root(root: Path) -> None:
    """Secure all paths the manager opens at construction, including its cleanup queue."""
    _manager_directories(root, create=True)


def verified_managed_root(root: Path) -> None:
    """Validate manager directories before reusing a cached manager."""
    _manager_directories(root, create=False)
