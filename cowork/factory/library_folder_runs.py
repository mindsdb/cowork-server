"""The runs over a project's own Library folder that the folder's GET reports while they go: a Save's walk,
listing and wait for the watcher, "Look for new files", and the sidecar's start listing.

A run lives in this process only. A sidecar that stops mid-run leaves the folder saved with ``listed_at`` as it was,
and its start listing lists the rest as a run of its own.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from cowork.factory.contract import LibraryFolderRefusal, LibraryFolderRunKind, LibraryFolderRunPhase
from cowork.factory.library_contracts import SkippedFile

if TYPE_CHECKING:
    from cowork.factory.library_folder import FolderWalk, LibraryFolderListed, _ListingCount

#: How long a Save waits for the file watcher to watch the folder's pages before its run ends anyway.
WATCHES_WAIT_SECONDS = 300.0

#: How long the sidecar's shutdown waits for each Save's run to stop.
_STOP_WAIT_SECONDS = 10.0


class LibraryFolderRun(BaseModel):
    """Where a run over the project's Library folder stands, as the folder's GET answers it. The last run stays
    until the next one starts or the sidecar stops, so a window that opens after it ended still reads how it
    ended."""

    #: A number this sidecar gives each run, in the order they start, so a window tells the run its click started
    #: from an earlier one.
    id: int
    kind: LibraryFolderRunKind
    phase: LibraryFolderRunPhase
    #: The Markdown and image files the walk has counted so far, ignored ones left out.
    found: int
    #: The files the listing lists, once the walk ends and the listing knows which are new.
    total: int | None
    #: The files of ``total`` the listing has taken up so far, before their batch's write, the ones it skipped
    #: included. It reaches ``total`` before the run waits for its watches.
    done: int
    #: The pages the listing has written. A failed run answers only those its writes committed.
    listed: int
    #: Files the listing found but could not list, once it ends (``ProjectLibraryFolderListing``).
    unlisted_files: int = 0
    #: Folders the walk could not open or read, once it ends.
    unread_folders: int = 0
    #: The first ``LIBRARY_SKIPPED_FILES_LIMIT`` files of ``unlisted_files``, each with its reason, once it ends.
    skipped_files: list[SkippedFile] = Field(default_factory=list)
    #: The phase a failed run stopped in.
    failed_in: LibraryFolderRunPhase | None = None
    #: The refusal a failed run stopped on, or None for an error no refusal names, such as a full disk.
    reason: LibraryFolderRefusal | None = None


@dataclass
class Run:
    """One run, which its thread updates and the GET reads. The counters are plain ints that one thread writes,
    so a read sees each one whole."""

    id: int
    kind: LibraryFolderRunKind
    walk: FolderWalk
    count: _ListingCount
    #: The run this one replaced, which comes back when this one is dropped.
    previous: Run | None = None
    #: Whether a Save's copy put a pasted image in the folder after the Save's walk, so its listing walks it again.
    walk_again: bool = False
    #: Set by the sidecar's shutdown, which ends the run's walk, reads and writes at their next step.
    stop: threading.Event = field(default_factory=threading.Event)
    waiting_for_watches: bool = False
    ended: LibraryFolderListed | None = None
    failed_in: LibraryFolderRunPhase | None = None
    reason: LibraryFolderRefusal | None = None
    #: The run's own thread, for a Save, which the shutdown waits for.
    thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self.ended is None and self.failed_in is None

    def phase(self) -> LibraryFolderRunPhase:
        if self.failed_in is not None:
            return "failed"
        if self.ended is not None:
            return "listed"
        if self.waiting_for_watches:
            return "watches"
        return "finding" if self.count.total is None else "listing"

    def fail(self, *, reason: LibraryFolderRefusal | None) -> None:
        self.failed_in = self.phase()
        self.reason = reason

    def answer(self) -> LibraryFolderRun:
        phase = self.phase()
        ended = self.ended
        return LibraryFolderRun(
            id=self.id, kind=self.kind, phase=phase, found=self.walk.markdown_files + self.walk.image_files,
            total=self.count.total, done=self.count.prepared,
            listed=ended.listed if ended is not None else self.count.committed,
            unlisted_files=ended.unlisted_files if ended is not None else 0,
            unread_folders=ended.unread_folders if ended is not None else 0,
            skipped_files=list(ended.skipped_files) if ended is not None else [],
            failed_in=self.failed_in, reason=self.reason,
        )


_runs: dict[tuple[str, str], Run] = {}
_runs_lock = threading.Lock()
_last_id = 0


def begin_run(*, db_uri: str, project_id: str, kind: LibraryFolderRunKind) -> Run | None:
    """Start a run for the project, or answer None while another one goes, which the caller then reports instead
    of starting a second walk of the same folder."""
    from cowork.factory.library_folder import FolderWalk, _ListingCount

    global _last_id
    with _runs_lock:
        current = _runs.get((db_uri, project_id))
        if current is not None and current.running:
            return None
        _last_id += 1
        run = Run(id=_last_id, kind=kind, walk=FolderWalk(), count=_ListingCount(), previous=current)
        _runs[(db_uri, project_id)] = run
        return run


def drop_run(*, db_uri: str, project_id: str, run: Run) -> None:
    """Forget ``run``, such as a Save refused before its write, whose refusal the request answers itself, or a Save
    of the folder the project already has. The run it replaced comes back, so the GET still reports how that one
    ended."""
    with _runs_lock:
        if _runs.get((db_uri, project_id)) is run:
            if run.previous is None:
                del _runs[(db_uri, project_id)]
            else:
                _runs[(db_uri, project_id)] = run.previous
        run.previous = None


def library_folder_run(*, db_uri: str, project_id: str) -> LibraryFolderRun | None:
    """The project's running run, or the last one that ended, as the folder's GET answers it."""
    with _runs_lock:
        run = _runs.get((db_uri, project_id))
    return None if run is None else run.answer()


def running_project_ids(*, db_uri: str) -> frozenset[str]:
    """The projects of the store whose run goes now, whose unread pages the word index's pass leaves until the
    run's end kicks it (``cowork.factory.library_text_index``)."""
    with _runs_lock:
        return frozenset(project_id for (store, project_id), run in _runs.items() if store == db_uri and run.running)


def stop_library_folder_runs(*, timeout: float = _STOP_WAIT_SECONDS) -> None:
    """At the sidecar's shutdown, stop every run and wait for each Save's thread, so no write runs while the store
    closes. A run stopped mid-listing keeps the pages it wrote and leaves ``listed_at`` as it was."""
    with _runs_lock:
        runs = list(_runs.values())
    for run in runs:
        run.stop.set()
    for run in runs:
        if run.thread is not None:
            run.thread.join(timeout)


def wait_for_library_folder_run(*, db_uri: str, project_id: str, timeout: float) -> LibraryFolderRun | None:
    """Wait until the project's run ends, and answer how it ended; None when no run started. Raises
    ``TimeoutError`` when it still runs after ``timeout`` seconds. For callers that need a Save's listing done
    before they go on, such as tests."""
    with _runs_lock:
        run = _runs.get((db_uri, project_id))
    if run is None:
        return None
    if run.thread is not None:
        run.thread.join(timeout)
    if run.running:
        raise TimeoutError("The Library folder's run is still going")
    return run.answer()
