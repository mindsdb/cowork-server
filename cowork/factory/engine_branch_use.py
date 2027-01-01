"""Keep a stopped Factory engine from writing in a successor's worktree."""

import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from cowork.coding.contracts import PermissionMode
from cowork.coding.control_errors import StateConflict
from cowork.factory.branch_names import is_factory_branch_key

if TYPE_CHECKING:
    from cowork.coding.contracts import CodingSession
    from cowork.coding.engines.base import EngineSessionConfig
    from cowork.coding.service import CodingService


_lock = threading.Lock()
_active: Counter[tuple[str, str]] = Counter()
#: Sessions whose folders a hand-off is taking. Their engines start no new operation until it commits.
_transferring: Counter[tuple[str, str]] = Counter()
_services: WeakValueDictionary[str, "CodingService"] = WeakValueDictionary()
RECLAIM = "Reclaim this branch’s worktree before continuing this agent."


def register_engine_service(service: "CodingService") -> None:
    if service.factory_db_uri:
        with _lock:
            _services[service.factory_db_uri] = service


@contextmanager
def branch_workspace_use(*, db_uri: str, session_id: str) -> Iterator[None]:
    """Count one operation, then check the session still holds its branch.

    A hand-off marks its holder before its last busy check and clears the mark
    after its transfer commits, so each side sees the other under ``_lock``
    without any lock that Code or the Factory writer also takes.
    """
    from cowork.factory.branch_worktrees import WorktreeHeld, check_branch_input

    key = (db_uri, session_id)
    with _lock:
        if _transferring[key]:
            raise StateConflict(RECLAIM)
        _active[key] += 1
    try:
        try:
            check_branch_input(db_uri=db_uri, session_id=session_id)
        except WorktreeHeld as exc:
            raise StateConflict(RECLAIM) from exc
        yield
    finally:
        with _lock:
            _active[key] -= 1
            if not _active[key]:
                del _active[key]


@contextmanager
def engine_workspace_use(*, db_uri: str | None, task: "CodingSession") -> Iterator[None]:
    """Claim one operation while its branch still belongs to this session."""
    if not task.factory_owned or not db_uri:
        yield
        return
    with branch_workspace_use(db_uri=db_uri, session_id=task.id):
        yield


@contextmanager
def engine_transfer(*, db_uri: str, session_id: str | None) -> Iterator[None]:
    """Keep the holder's engine from starting work while its folder is handed over."""
    if session_id is None:
        yield
        return
    key = (db_uri, session_id)
    with _lock:
        if _active[key]:
            raise StateConflict("This agent is still using its branch’s worktree.")
        _transferring[key] += 1
    try:
        yield
    finally:
        with _lock:
            _transferring[key] -= 1
            if not _transferring[key]:
                del _transferring[key]


def guard_engine_operation(operation):
    """Hold a service operation while the session can use its worktree."""
    @wraps(operation)
    def guarded(service, session_id, *args, **kwargs):
        if not service.factory_db_uri:
            return operation(service, session_id, *args, **kwargs)
        # The Factory database answers for any task, so this never loads the Code task.
        with branch_workspace_use(db_uri=service.factory_db_uri, session_id=session_id):
            return operation(service, session_id, *args, **kwargs)

    return guarded


def engine_branch_busy(*, db_uri: str, session_id: str) -> bool:
    with _lock:
        service = _services.get(db_uri)
        # Admission registers the turn before returning to its caller. Its
        # worker can start later, and the Factory projection later still.
        return bool(_active[db_uri, session_id] or (service and session_id in service._running))


def park_idle_engine(*, db_uri: str, session_id: str) -> None:
    """Close the idle engine and its terminals before transferring its folder.

    The caller holds ``engine_transfer`` for this session. A Code operation
    that holds the runtime lock refuses the hand-off instead of waiting, and
    the user can Start again when that operation finishes.
    """
    if engine_branch_busy(db_uri=db_uri, session_id=session_id):
        raise StateConflict("This agent is still using its branch’s worktree.")
    with _lock:
        service = _services.get(db_uri)
    if service is None:
        return
    manager = service.runtimes
    runtime_lock = manager.session_lock(session_id)
    if not runtime_lock.acquire(blocking=False):
        raise StateConflict("This agent is still using its branch’s worktree.")
    try:
        manager.close_locked(session_id)
    finally:
        runtime_lock.release()


def grant_factory_branch_writes(config: "EngineSessionConfig", granted: set[Path], managed: set[Path]) -> None:
    """Grant a writing engine write access to its verified checkouts, in every mode that writes: the branch checkouts
    it holds, and the detached folders of a sub-session that may write (``factory_writes_own_folders``).

    ``factory_workspaces`` names a branch checkout only while the session holds that branch, so the mode sets
    only what the sandbox lets the task do there, never whether the session may use the folder. A Read only
    task reads its folders through the Factory's read grant instead, and any other agent's detached folder gets no
    write grant in any mode.
    """
    if config.factory_mcp and config.permission_mode != PermissionMode.read_only:
        paths = {path for path in map(Path, config.factory_workspaces)
                 if config.factory_writes_own_folders or is_factory_branch_key(path.parent.name)}
        granted.update(paths)
        managed.update(paths)
