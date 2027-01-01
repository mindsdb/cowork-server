"""A project's own Library folder reports its runs: a Save answers once the folder is saved and lists it on a thread,
and the folder's GET reports the walk, the listing and the wait for the watcher while they go, and how each run
ended. A Look and the sidecar's start listing are runs too."""

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

import pytest
from sqlmodel import select

from cowork.factory import library, library_folder
from cowork.factory.library_folder import (
    list_library_folders_at_start,
    list_project_library_folder,
    read_library_folder,
    save_library_folder,
)
from cowork.factory.library_folder_runs import (
    LibraryFolderRun,
    library_folder_run,
    stop_library_folder_runs,
    wait_for_library_folder_run,
)
from cowork.factory.library_watcher import WatchRefresh
from cowork.factory.models import FactoryProjectLibraryFolder, LibraryPageRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_library_folder import _path, _real, _save, folder_api, notes  # noqa: F401  (fixtures)
from tests.factory.test_library_project_folder import OWNER, _put

#: How long a test waits for a held step to be reached, or a run to end.
WAIT = 30.0


def _run(*, db_uri: str, project_id: str) -> LibraryFolderRun:
    run = library_folder_run(db_uri=db_uri, project_id=project_id)
    assert run is not None
    return run


def _listed_paths(*, db_uri: str, project_id: str) -> list[str]:
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(LibraryPageRow).where(LibraryPageRow.project_id == project_id)).all()
        return sorted(row.path for row in rows)


class _Hold:
    """A step the test holds until it lets go: ``reached`` is set when the step starts waiting."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.go = threading.Event()

    def wait(self) -> None:
        self.reached.set()
        assert self.go.wait(WAIT), "the test never let the held step go"

    def until_reached(self) -> None:
        assert self.reached.wait(WAIT), "the held step was never reached"


@contextmanager
def _saving(*, db_uri: str, project_id: str, folder: Path) -> Iterator[Callable[[], object]]:
    """Run the Save on a thread of its own, as the route's worker thread does, and answer a function that joins it
    and answers what it answered or raises what it raised."""
    outcome: dict[str, object] = {}

    def save() -> None:
        try:
            outcome["answer"] = save_library_folder(
                db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(project_id), picked=str(folder),
            )
        except BaseException as error:  # noqa: BLE001  (handed to the test)
            outcome["error"] = error

    thread = threading.Thread(target=save)
    thread.start()

    def joined() -> object:
        thread.join(WAIT)
        assert not thread.is_alive()
        if "error" in outcome:
            raise outcome["error"]  # type: ignore[misc]
        return outcome["answer"]

    try:
        yield joined
    finally:
        thread.join(WAIT)


def _hold_the_walk(monkeypatch, hold: _Hold) -> None:
    walk = library_folder.walk_library_folder

    def held_walk(**options):
        found = walk(**options)
        hold.wait()
        return found

    monkeypatch.setattr(library_folder, "walk_library_folder", held_walk)


def _hold_each_batch(monkeypatch, hold: _Hold, *, after: int) -> None:
    """Hold the listing's batch write once ``after`` batches have committed, inside that batch's write."""
    batch = library_folder._list_batch
    written = []

    def held_batch(**options):
        if len(written) == after:
            hold.wait()
        written.append(1)
        batch(**options)

    monkeypatch.setattr(library_folder, "_list_batch", held_batch)


def _hold_the_watches(monkeypatch, hold: _Hold) -> None:
    """A watcher that answers each refresh and holds the wait for it."""
    refreshes = []

    def refresh(*, db_uri, path=None):
        refreshes.append(1)
        return WatchRefresh(watcher=None, ticket=len(refreshes))  # type: ignore[arg-type]

    def wait(*, refresh, timeout, stop):
        hold.wait()
        return True

    monkeypatch.setattr(library_folder, "refresh_watch_targets", refresh)
    monkeypatch.setattr(library_folder, "wait_for_watch_targets", wait)


def test_a_save_reports_its_walk_then_its_listing_then_the_watches_then_what_it_listed(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The Save starts its run before its walk, so the first GET during the walk already counts the files found.
    Once the folder is saved the Save answers, and the run lists the files a batch at a time, counting each read
    and each committed page, then waits for the watcher, then ends with what it listed."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    for name in ("a.md", "b.md", "c.md"):
        _put(folder=notes, path=name, body=f"# {name}\n".encode())
    walked, listing, watches = _Hold(), _Hold(), _Hold()
    _hold_the_walk(monkeypatch, walked)
    monkeypatch.setattr(library_folder, "LISTING_BATCH_PAGES", 1)
    _hold_each_batch(monkeypatch, listing, after=1)
    _hold_the_watches(monkeypatch, watches)

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        walked.until_reached()
        finding = _run(db_uri=db_uri, project_id=project)
        assert (finding.kind, finding.phase, finding.found, finding.total, finding.done, finding.listed) == (
            "save", "finding", 3, None, 0, 0,
        )
        assert read_library_folder(db_uri=db_uri, project_id=UUID(project)).folder is None
        walked.go.set()

        answer = saved()
        assert answer.folder == _real(notes) and answer.run is not None and answer.run.id == finding.id
        assert answer.run.phase in ("listing", "watches", "listed")
        listing.until_reached()
        mid = _run(db_uri=db_uri, project_id=project)
        assert (mid.phase, mid.total, mid.listed) == ("listing", 3, 1)
        assert mid.done >= 2
        assert read_library_folder(db_uri=db_uri, project_id=UUID(project)).listed_at is None
        listing.go.set()

        watches.until_reached()
        waiting = _run(db_uri=db_uri, project_id=project)
        assert (waiting.phase, waiting.done, waiting.listed) == ("watches", 3, 3)
        watches.go.set()

        ended = wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)
    assert ended is not None
    assert (ended.phase, ended.listed, ended.unlisted_files, ended.unread_folders, ended.failed_in) == (
        "listed", 3, 0, 0, None,
    )
    assert read_library_folder(db_uri=db_uri, project_id=UUID(project)).listed_at is not None
    assert _listed_paths(db_uri=db_uri, project_id=project) == ["a.md", "b.md", "c.md"]


def test_the_route_answers_the_saved_folder_and_its_run_before_the_listing_ends(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The PATCH answers the setting with ``run`` while the listing still goes, and the GET reports the run. Its
    ``found`` and ``total`` count images as they count notes."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    _put(folder=notes, path="shot.png", body=b"A picture.")
    listing = _Hold()
    _hold_each_batch(monkeypatch, listing, after=0)
    path = _path(project_id=factory_work_item_project)

    response = folder_api.patch(path, json={"folder": str(notes)})
    try:
        assert response.status_code == 200, response.text
        body = response.json()
        assert "listed" not in body
        assert (body["folder"], body["listed_at"], body["run"]["kind"]) == (_real(notes), None, "save")
        assert (body["run"]["found"], body["run"]["total"]) == (2, 2)
        listing.until_reached()
        got = folder_api.get(path)
        assert (got.status_code, got.json()["run"]["phase"], got.json()["run"]["total"]) == (200, "listing", 2)
    finally:
        listing.go.set()
    wait_for_library_folder_run(db_uri=factory_home.db_uri, project_id=factory_work_item_project, timeout=WAIT)
    ended = folder_api.get(path).json()["run"]
    assert (ended["phase"], ended["listed"]) == ("listed", 2)


def test_other_requests_answer_while_a_saves_listing_holds_the_writer(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The listing runs on its own thread, so a read the window makes while a batch's write holds the writer
    answers at once, rather than waiting for the listing to end."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    listing = _Hold()
    _hold_each_batch(monkeypatch, listing, after=0)
    path = _path(project_id=factory_work_item_project)

    assert folder_api.patch(path, json={"folder": str(notes)}).status_code == 200
    try:
        listing.until_reached()
        started = time.monotonic()
        read = folder_api.get(path)
        took = time.monotonic() - started
        assert read.status_code == 200 and read.json()["run"]["phase"] == "listing"
        assert took < 2.0
    finally:
        listing.go.set()
    wait_for_library_folder_run(db_uri=factory_home.db_uri, project_id=factory_work_item_project, timeout=WAIT)


def test_a_save_or_a_look_while_a_run_goes_answers_that_run_and_starts_nothing(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A second window's Save or Look while the folder's run goes answers that run, and walks nothing again."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="a.md", body=b"# A\n")
    listing = _Hold()
    _hold_each_batch(monkeypatch, listing, after=0)
    walk = library_folder.walk_library_folder
    walks = []

    def counted_walk(**options):
        walks.append(1)
        return walk(**options)

    monkeypatch.setattr(library_folder, "walk_library_folder", counted_walk)

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        first = saved()
        listing.until_reached()
        try:
            again = save_library_folder(
                db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(project), picked=str(notes),
            )
            look = list_project_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER)
        finally:
            listing.go.set()
    assert again.run is not None and first.run is not None and again.run.id == first.run.id
    assert look.listed == 0 and look.run is not None and look.run.id == first.run.id
    assert walks == [1]
    wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)
    assert _listed_paths(db_uri=db_uri, project_id=project) == ["a.md"]


def test_a_refused_save_and_a_save_of_the_same_folder_keep_the_last_run(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path,
):
    """A Save the request refuses, or one of the folder the project has, starts no run, so the GET still reports
    how the last run ended."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    path = _path(project_id=factory_work_item_project)
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    last = folder_api.get(path).json()["run"]
    other = tmp_path / "other notes"
    other.mkdir()

    refused = folder_api.patch(path, json={"folder": str(other)})
    same = folder_api.patch(path, json={"folder": str(notes)})

    assert (refused.status_code, refused.json()["detail"]["error"]) == (409, "library_folder_already_set")
    assert (same.status_code, same.json()["run"]) == (200, last)
    assert folder_api.get(path).json()["run"] == last


def test_a_look_is_a_run_that_reports_what_it_listed(folder_api, factory_home, factory_work_item_project, notes):
    """"Look for new files" lists on its request, as a run of its own, so the GET reports it and how it ended."""
    path = _path(project_id=factory_work_item_project)
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    _put(folder=notes, path="later.md", body=b"# Later\n")

    look = folder_api.post(f"{path}/listing")

    assert (look.status_code, look.json()["listed"]) == (200, 1)
    run = folder_api.get(path).json()["run"]
    assert (run["kind"], run["phase"], run["found"], run["total"], run["done"], run["listed"]) == (
        "look", "listed", 1, 1, 1, 1,
    )


def test_the_start_listing_reports_each_folder_s_run(folder_api, factory_home, factory_work_item_project, notes):
    """The sidecar's start listing is a run for each saved folder, so a sidecar restarted mid-listing shows the
    rest listing."""
    path = _path(project_id=factory_work_item_project)
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    _put(folder=notes, path="while-stopped.md", body=b"# While stopped\n")

    list_library_folders_at_start(db_uri=factory_home.db_uri)

    run = folder_api.get(path).json()["run"]
    assert (run["kind"], run["phase"], run["listed"]) == ("start", "listed", 1)


def test_a_project_whose_folder_goes_before_its_run_lists_drops_the_run(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A project deleted after its Save committed, here by its folder's row, leaves no run to report."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="a.md", body=b"# A\n")
    before_listing = _Hold()
    refresh = library_folder.refresh_watch_targets

    def held_refresh(**options):
        before_listing.wait()
        return refresh(**options)

    monkeypatch.setattr(library_folder, "refresh_watch_targets", held_refresh)

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        saved()
        before_listing.until_reached()
        with write_transaction(db_uri=db_uri) as session:
            session.delete(session.get(FactoryProjectLibraryFolder, UUID(project)))
        held = _run(db_uri=db_uri, project_id=project)
        before_listing.go.set()
    deadline = time.monotonic() + WAIT
    while library_folder_run(db_uri=db_uri, project_id=project) is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert held.phase == "listing"
    assert library_folder_run(db_uri=db_uri, project_id=project) is None


def test_a_shutdown_stops_a_saves_run_after_its_committed_batches(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The sidecar's shutdown stops the Save's run before its next batch and waits for it. The pages it committed
    stay, ``listed_at`` stays unset, so the start listing lists the rest, and the run ends failed."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    for name in ("a.md", "b.md", "c.md"):
        _put(folder=notes, path=name, body=f"# {name}\n".encode())
    monkeypatch.setattr(library_folder, "LISTING_BATCH_PAGES", 1)
    second = _Hold()
    batches = library_folder._batches

    def held_batches(**options):
        for index, batch in enumerate(batches(**options)):
            if index == 1:
                # The second batch waits, taken up but unwritten, until the shutdown has set the stop.
                second.wait()
            yield batch

    monkeypatch.setattr(library_folder, "_batches", held_batches)

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        saved()
        second.until_reached()
        stopping = threading.Thread(target=stop_library_folder_runs)
        stopping.start()
        deadline = time.monotonic() + WAIT
        while not _stop_is_set(db_uri=db_uri, project_id=project) and time.monotonic() < deadline:
            time.sleep(0.01)
        second.go.set()
        stopping.join(WAIT)
    ended = _run(db_uri=db_uri, project_id=project)
    assert (ended.phase, ended.failed_in, ended.reason, ended.listed) == ("failed", "listing", None, 1)
    assert read_library_folder(db_uri=db_uri, project_id=UUID(project)).listed_at is None
    assert _listed_paths(db_uri=db_uri, project_id=project) == ["a.md"]


def _stop_is_set(*, db_uri: str, project_id: str) -> bool:
    from cowork.factory import library_folder_runs

    with library_folder_runs._runs_lock:
        run = library_folder_runs._runs.get((db_uri, project_id))
    return run is not None and run.stop.is_set()


@pytest.mark.parametrize("refusal", [True, False], ids=["a-refusal", "an-error-no-refusal-names"])
def test_a_failed_run_says_how_far_it_got_and_why(
    factory_home, factory_work_item_project, notes, monkeypatch, refusal,
):
    """A run that fails after some batches committed reports those pages as ``listed``, the phase it stopped in
    and its refusal, or none for an error no refusal names."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    for name in ("a.md", "b.md", "c.md"):
        _put(folder=notes, path=name, body=f"# {name}\n".encode())
    monkeypatch.setattr(library_folder, "LISTING_BATCH_PAGES", 1)
    batch = library_folder._list_batch
    written = []

    def failing_third(**options):
        written.append(1)
        if len(written) == 3:
            if refusal:
                raise library_folder.LibraryFolderError(code="library_folder_unreadable")
            raise OSError(5, "Input/output error")
        batch(**options)

    monkeypatch.setattr(library_folder, "_list_batch", failing_third)

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        saved()
    ended = wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)

    assert ended is not None
    assert (ended.phase, ended.failed_in, ended.total, ended.listed) == ("failed", "listing", 3, 2)
    assert ended.reason == ("library_folder_unreadable" if refusal else None)
    assert _listed_paths(db_uri=db_uri, project_id=project) == ["a.md", "b.md"]


def test_a_saves_run_ends_with_the_files_it_skipped_and_every_file_taken_up(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The Save answers no listing, so its run carries what the listing skipped, each file with its reason, and
    ``done`` counts a skipped file too, so it reaches ``total``. A file that isn't UTF-8 text lists, since the
    listing reads no file."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 16)
    _put(folder=notes, path="a.md", body=b"# A\n")
    _put(folder=notes, path="latin-1.md", body=b"# Caf\xe9\n")
    _put(folder=notes, path="large.md", body=b"# Over the size limit\n")

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        saved()
    ended = wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)

    assert ended is not None
    assert (ended.phase, ended.total, ended.done, ended.listed, ended.unlisted_files) == ("listed", 3, 3, 2, 1)
    assert [(file.path, file.reason) for file in ended.skipped_files] == [("large.md", "too_large")]
