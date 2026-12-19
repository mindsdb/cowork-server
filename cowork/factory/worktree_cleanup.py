"""Remove only folders in the Factory manager's workspaces and pending-removal directories."""

from __future__ import annotations

import logging
import os
import stat
import threading
import uuid
from collections.abc import Callable
from contextlib import closing, suppress
from pathlib import Path

from cowork.coding.contracts import WorkspaceCleanupStatus
from cowork.common.paths import (
    PinnedDir,
    dir_atomic_write,
    dir_exists,
    dir_lstat,
    dir_rename,
    dir_rmdir,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
)
from cowork.factory.worktree_roots import WorktreeFolderError, managed_directory

logger = logging.getLogger(__name__)


def prune_workspace_parent(root: Path, key: str) -> None:
    """Release an empty session parent. Other workspace managers' folders are outside this operation."""
    try:
        with managed_directory(root, "workspaces", create=False) as workspaces:
            dir_rmdir(workspaces, key)
    except (OSError, WorktreeFolderError):
        # Another folder, including a Finder metadata file, can keep the parent alive.
        pass


def _queue_names(directory: PinnedDir) -> list[str]:
    # The queue has always used a fresh UUID hex name for every rename.
    with dir_scandir(directory) as entries:
        return [entry.name for entry in entries if len(entry.name) == 32 and
                all(char in "0123456789abcdef" for char in entry.name)]


def _remove_entry(queue: PinnedDir, name: str) -> None:
    if not stat.S_ISDIR(dir_lstat(queue, name).st_mode):
        dir_unlink(queue, name)
        return
    try:
        dir_rmtree(queue, name)
    except PermissionError:
        # Package managers create read-only directories. Repair their owner bits
        # using pinned descriptors; links and a replacement parent are never followed.
        assert queue.fd is not None
        for _, _, _, fd in os.fwalk(name, dir_fd=queue.fd, follow_symlinks=False):
            info = os.fstat(fd)
            if info.st_uid == os.geteuid():
                os.fchmod(fd, stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
        dir_rmtree(queue, name)


class WorktreeRemovals:
    """A same-volume queue for POSIX Factory managers. Each filesystem operation pins its directories."""

    def __init__(self, root: Path) -> None:
        self.manager_root = root
        self.root = root / "pending-removal"
        self.on_drained: Callable[[], None] = lambda: None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._requested = False
        with managed_directory(root, "pending-removal", create=False) as queue:
            if _queue_names(queue):
                self._start()

    def discard(self, path: Path) -> bool:
        # The caller checks the full path against the saved row. Derive only the
        # final two components and operate from the independently pinned root.
        try:
            with managed_directory(self.manager_root, "workspaces", create=False) as workspaces:
                # workspaces.path includes the resolved Cowork home for the legacy layout.
                if path.parent.parent != workspaces.path:
                    raise ValueError("Unmanaged Factory worktree path")
                try:
                    source = open_pinned_child(workspaces, path.parent.name)
                except FileNotFoundError:
                    return True
                with closing(source), managed_directory(self.manager_root, "pending-removal", create=False) as queue:
                    if source.fd is None or os.fstat(source.fd).st_uid != os.geteuid():
                        raise ValueError("Unowned Factory workspace parent")
                    try:
                        dir_rename(source, path.name, queue, uuid.uuid4().hex)
                    except FileNotFoundError:
                        if dir_exists(source, path.name):
                            raise
                        return True
        except (OSError, ValueError) as error:
            # False would ask WorkspaceManager to recursively delete by path.
            raise OSError("The Factory working folder could not be moved for removal") from error
        self._start()
        return True

    def _start(self) -> None:
        with self._lock:
            self._requested = True
            if self._thread is None:
                self._thread = threading.Thread(target=self._drain, name="factory-pending-removals", daemon=True)
                self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            thread = self._thread
        if thread:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._requested:
                    self._thread = None
                    return
                self._requested = False
            try:
                with managed_directory(self.manager_root, "pending-removal", create=False) as queue, managed_directory(
                    self.manager_root, "pending-removal-errors", create=False,
                ) as markers:
                    names = _queue_names(queue)
                    for name in names:
                        try:
                            with suppress(FileNotFoundError):
                                _remove_entry(queue, name)
                            with suppress(FileNotFoundError):
                                dir_unlink(markers, name)
                        except OSError:
                            logger.warning("Could not remove a queued Factory folder", exc_info=True)
                            try:
                                dir_atomic_write(markers, name, content=b"")
                            except OSError:
                                logger.warning("Could not record a failed Factory removal", exc_info=True)
                if names:
                    self.on_drained()
            except Exception:
                # A detached volume or changed queue stays pending until the next pass.
                logger.warning("Could not finish the Factory removal queue", exc_info=True)

    def status(self) -> WorkspaceCleanupStatus:
        with self._lock:
            running = self._thread is not None
        with managed_directory(self.manager_root, "pending-removal", create=False) as queue, managed_directory(
            self.manager_root, "pending-removal-errors", create=False,
        ) as markers:
            failed = sum(dir_exists(queue, name) for name in _queue_names(markers))
        return WorkspaceCleanupStatus(failed=failed, running=running)

    def retry(self) -> WorkspaceCleanupStatus:
        self._start()
        return self.status()
