"""Git work on a work item's repositories, one thread per checkout: a close's check and cleanup
(``work_item_cleanup``), and the branch step's check and fetch (``work_item_branch``)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from cowork.coding.project_models import MAX_PROJECT_RESOURCES
from cowork.coding.workspace import WorkspaceError, git_timed_out
from cowork.factory.lineage import branches_folder
from cowork.factory.work_item_contracts import WorkItemRepository

logger = logging.getLogger(__name__)

#: How long ``ask_remote`` waits before it asks a remote a second time, after the first ask failed.
REMOTE_RETRY_PAUSE = 0.5
#: How long the second asks of one step (``RemoteTurns``) may fail for, all together, before the step makes no more of
#: them. They run one at a time, so many dead remotes would otherwise each add their own wait.
SECOND_ASKS_FAIL_FOR = 20.0


class InCheckout(Protocol):
    """One repository of a work item, and the checkout its Git runs in."""

    @property
    def repository(self) -> WorkItemRepository: ...

    @property
    def source(self) -> Path | None: ...


def checkout_key(*, location: InCheckout) -> str:
    """The repository checkout whose thread runs ``location``: the Git folder that holds its branches, which a clone and
    its linked worktrees share, or its resolved path when it holds no Git folder that can be read. It is the
    repository's resource id when the location has no checkout or its path doesn't resolve, as with a symlink loop. The
    repository's locations then share a thread of their own, and each one's work reports the checkout's problem."""
    if location.source is None:
        return location.repository.resource_id
    try:
        source = location.source.resolve()
    except (OSError, RuntimeError, ValueError):
        return location.repository.resource_id
    return str(branches_folder(folder=source) or source)


def by_checkout[L: InCheckout, T](locations: Sequence[L], work: Callable[[L], T],
                                  stop: Callable[[T], bool] = lambda _: False,
                                  at_once: int | None = None) -> list[T | None]:
    """Run ``work`` on each location, one thread per repository checkout. A checkout's own locations take their turns
    in order, since they share its refs and its worktree list. The answers keep the order of ``locations``. Once
    ``stop`` holds for an answer, or a ``work`` raises, no location that hasn't started starts, and its answer is None.

    Each ``work`` runs its own chain of Git processes, most of them with a call to the remote, so the caller waits on
    its slowest checkout, not on the sum of them. The pool runs up to ``at_once`` checkouts at a time, and with None
    every checkout at once, up to ``MAX_PROJECT_RESOURCES``, the most repositories a project holds. Every ``work``
    that raises is logged, and the first of them raises here, after each one that started has finished. A thread
    carries none of the request's context, so ``work`` never reads a Project, whose read needs the caller's scope.
    """
    groups: dict[str, list[int]] = {}
    for index, location in enumerate(locations):
        groups.setdefault(checkout_key(location=location), []).append(index)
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

    with ThreadPoolExecutor(max_workers=max(1, min(len(groups), at_once or MAX_PROJECT_RESOURCES))) as pool:
        futures = {pool.submit(run, indexes): indexes for indexes in groups.values()}
    errors: list[BaseException] = []
    for future, indexes in futures.items():
        if (error := future.exception()) is not None:
            logger.error("A work item's Git work in a checkout failed", exc_info=error,
                         extra={"resource_id": locations[indexes[0]].repository.resource_id})
            errors.append(error)
    if errors:
        raise errors[0]
    return answers


class RemoteTurns:
    """The turns that the checkouts of one step take at their remotes: a name check, or one round of fetches. First
    asks run together. A second ask runs alone, once no other call of the step runs, since a host that the remotes
    share may take fewer calls at once than the step makes."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._running = 0
        self._one_alone = False
        #: How long the second asks that failed took, all together. Only the call that runs alone reads or changes it.
        self.failed_for = 0.0

    @contextmanager
    def call(self, *, alone: bool) -> Iterator[None]:
        """Wait for the turn of one call, and hold it while the block runs."""
        with self._changed:
            self._changed.wait_for(lambda: not self._one_alone and not (alone and self._running))
            self._running += 1
            self._one_alone = alone
        try:
            yield
        finally:
            with self._changed:
                self._running -= 1
                self._one_alone = False
                self._changed.notify_all()


def ask_remote[T](ask: Callable[[], T], turns: RemoteTurns | None = None) -> T:
    """What ``ask`` gets from a remote with ``git ls-remote`` or ``git fetch``. An ask that fails is asked once more
    after ``REMOTE_RETRY_PAUSE``, since a remote that many checkouts ask at once may refuse one of them for a moment.
    With ``turns``, the second ask also waits until the step's other calls have ended, and goes alone. An ask that ran
    past its timeout is not asked again, which would double the wait, and neither is one whose turn comes after the
    step's second asks failed for ``SECOND_ASKS_FAIL_FOR``. When both fail, raises the ``WorkspaceError`` of the first:
    Git drops a login that the remote refused, so the second ask can only say that it has none."""
    turns = turns or RemoteTurns()
    try:
        with turns.call(alone=False):
            return ask()
    except WorkspaceError as error:
        if git_timed_out(error=error):
            raise
        refused = error
    time.sleep(REMOTE_RETRY_PAUSE)
    with turns.call(alone=True):
        if turns.failed_for >= SECOND_ASKS_FAIL_FOR:
            raise refused
        begun = time.monotonic()
        try:
            return ask()
        except WorkspaceError:
            turns.failed_for += time.monotonic() - begun
            raise refused from None
