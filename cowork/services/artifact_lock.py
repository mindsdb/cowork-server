"""Cross-platform, process-safe lock for one artifact's mutable journals."""
from __future__ import annotations

import errno
import os
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from cowork.common.paths import (
    O_NOCTTY,
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_lstat,
    dir_open,
    dir_rmtree,
    dir_unlink,
    read_bounded,
)
from cowork.services.artifact_journal import opened_journal

_LOCK_NAME = ".lock"
_LOCK_POLL_S = 0.05
#: Errors reading a lock file that mean it is not one this process holds.
_NOT_HELD_ERRNOS = frozenset({errno.ENOENT, errno.ELOOP, errno.ENOTDIR})


def _create_lock_file(d: PinnedDir, name: str, token: bytes) -> bool:
    try:
        fd = dir_open(d, name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | O_NOFOLLOW, 0o600)
    except FileExistsError:
        return False
    try:
        os.write(fd, token)
    finally:
        os.close(fd)
    return True


def _remove_if_stale(d: PinnedDir, name: str, stale_s: float) -> bool:
    """Remove ``name`` when it is older than ``stale_s``, a folder with what
    it holds. True when it is gone and a new create may follow at once."""
    try:
        found = dir_lstat(d, name)
        if time.time() - found.st_mtime <= stale_s:
            return False
        if stat.S_ISDIR(found.st_mode):
            dir_rmtree(d, name)
        else:
            dir_unlink(d, name)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def take_lock_file(
    d: PinnedDir, name: str, *, timeout: float, stale_s: float, give_up: Callable[[], bool] | None = None,
) -> bytes | None:
    """Create the lock file ``d/<name>`` exclusively, never through a link,
    and return the token written into it. A lock older than ``stale_s`` was
    left by a stopped process and is taken over. None when another holder
    keeps it past ``timeout``; 0 fails at once. ``give_up`` is asked while
    waiting, and ends the wait early when it answers true."""
    token = f"{os.getpid()}:{uuid.uuid4().hex}\n".encode("ascii")
    deadline = time.monotonic() + timeout
    while True:
        if _create_lock_file(d, name, token):
            return token
        if _remove_if_stale(d, name, stale_s) and _create_lock_file(d, name, token):
            return token
        if time.monotonic() >= deadline or (give_up is not None and give_up()):
            return None
        time.sleep(_LOCK_POLL_S)


def _holds(d: PinnedDir, name: str, token: bytes) -> bool:
    """Whether ``d/<name>`` is a regular file holding ``token``."""
    try:
        fd = dir_open(d, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY)
    except OSError as exc:
        if exc.errno in _NOT_HELD_ERRNOS:
            return False
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        return b"".join(read_bounded(fd, len(token) + 1)) == token
    finally:
        os.close(fd)


def release_lock_file(d: PinnedDir, name: str, token: bytes) -> None:
    """Remove the lock while it still holds ``token``: a long-paused process
    must not remove a successor's lock after another process legitimately
    recovered its stale file."""
    if _holds(d, name, token):
        dir_unlink(d, name)


@contextmanager
def held_lock_file(
    d: PinnedDir, name: str, *, timeout: float, stale_s: float, busy: str | None = None,
    give_up: Callable[[], bool] | None = None,
) -> Iterator[Callable[[], bool]]:
    """Hold ``d/<name>`` (take_lock_file). Raises TimeoutError, with
    ``busy`` or the name, past ``timeout``. Yields a call that says whether
    this holder still has it: one paused past ``stale_s`` may have lost it.
    Releasing ignores errors: a lock left behind goes stale."""
    token = take_lock_file(d, name, timeout=timeout, stale_s=stale_s, give_up=give_up)
    if token is None:
        raise TimeoutError(busy or name)
    try:
        yield partial(_holds, d, name, token)
    finally:
        try:
            release_lock_file(d, name, token)
        except OSError:
            pass


@contextmanager
def artifact_lock(
    folder: Path, *, timeout: float = 5.0, give_up: Callable[[], bool] | None = None,
) -> Iterator[Callable[[], bool]]:
    """Serialize source, revision, repair, and local-comment mutations.

    The lock is an exclusive-create file rather than ``fcntl``/``msvcrt`` so
    the exact same protocol works in packaged macOS, Windows, and Linux apps.
    Artifact operations are short atomic-file swaps; a 30-second-old lock is
    therefore a crashed process remnant and can be recovered safely. Yields a
    call that says whether this holder still has the lock (held_lock_file).
    ``give_up`` ends the wait for it early (take_lock_file).

    The lock lives in the journal, opened without following links, so a
    `.revisions` that is a link is replaced by a real folder here rather than
    locking another artifact's journal.
    """
    with (
        opened_journal(folder, create=True) as journal,
        held_lock_file(journal, _LOCK_NAME, timeout=timeout, stale_s=30, busy="Artifact is busy; try again",
                       give_up=give_up) as held,
    ):
        yield held
