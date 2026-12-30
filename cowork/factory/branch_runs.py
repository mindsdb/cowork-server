"""The Start that makes a work item's branch, as the window reads it while Git checks, fetches and makes it. An Allow
once that makes the branch in an added repository (``repository_asks``) is a run too.

A run lives in this process only. A sidecar that stops mid-run forgets it, and a retried Start is a run of its own.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel

from cowork.factory.work_item_contracts import WorkItemRepository

#: Where one repository stands: ``waiting`` before and between its steps, ``checking`` while Git checks the name
#: there and on its remote, ``fetching`` while Git fetches its base, ``making`` from its branch's creation until the
#: work item records it, ``done`` once the work item records it there, and ``failed`` where its step stopped the
#: Start. Mirrored in cowork's src/shared/factory-branch.ts.
BranchRunPhase = Literal["waiting", "checking", "fetching", "making", "done", "failed"]

#: Reports the phase that the repository with this resource id is in.
ReportPhase = Callable[[str, BranchRunPhase], None]


class BranchRunRepository(BaseModel):
    resource_id: str
    repo: str
    phase: BranchRunPhase


class BranchRun(BaseModel):
    """Where a Start's branch step stands in each of the work item's repositories, in the work item's order, or an Allow
    once's in the one it added. The last run stays until the work item's next one starts or the sidecar stops, so a
    window that opens after it ended still reads where it stopped."""

    #: A number this sidecar gives each run, in the order they start, so a window tells the run its click started
    #: from an earlier one.
    id: int
    #: The next-agent ask the Start answers, or the ``repository_add`` ask the person allowed.
    ask_id: str
    running: bool
    repositories: list[BranchRunRepository]


#: Each work item's newest run, by the work item's id, a random UUID that no other store holds.
_runs: dict[str, BranchRun] = {}
_runs_lock = threading.Lock()
_last_id = 0


def no_run(resource_id: str, phase: BranchRunPhase) -> None:
    """The ``ReportPhase`` of Git work that no run covers: the name check, and a retired branch that is made again
    (``branch_worktrees.prepare``)."""


@contextmanager
def branch_run(
    *, work_item_id: str, ask_id: str, repositories: Sequence[WorkItemRepository],
) -> Iterator[ReportPhase]:
    """A run over ``repositories`` for the work item, in place of its last one, whose phases the caller reports from
    any thread. The run ends with the block, however it ends, and a repository that an error left inside a step is
    ``failed``. The caller holds the work item's branch lock, so one run of a work item goes at a time. While it
    runs, a PATCH or a coordinator's pick that changes the work item's repositories is refused
    (``work_items.RepositoriesFixed``). A ``repository_add`` that the person allows once meanwhile still adds one
    (``work_items.add_repository_in_transaction``), and the running hand-off's Start then answers ``ask_changed``."""
    global _last_id
    with _runs_lock:
        _last_id += 1
        run = BranchRun(id=_last_id, ask_id=ask_id, running=True, repositories=[
            BranchRunRepository(resource_id=repository.resource_id, repo=repository.repo, phase="waiting")
            for repository in repositories
        ])
        _runs[work_item_id] = run

    def report(resource_id: str, phase: BranchRunPhase) -> None:
        with _runs_lock:
            for entry in run.repositories:
                if entry.resource_id == resource_id:
                    entry.phase = phase

    try:
        yield report
    finally:
        with _runs_lock:
            run.running = False
            for entry in run.repositories:
                if entry.phase in ("checking", "fetching", "making"):
                    entry.phase = "failed"


def last_branch_run(*, work_item_id: str) -> BranchRun | None:
    """The work item's running run, or the last one that ended. None while each Start of it here was refused for its
    ask, its branch name or having no repository. A Start refused because a repository has no checkout on this
    computer leaves a run, with that repository ``failed``."""
    with _runs_lock:
        run = _runs.get(work_item_id)
        return run.model_copy(deep=True) if run is not None else None
