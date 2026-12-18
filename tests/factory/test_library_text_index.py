"""The Library's word index: search finds a page by the words of its current text, a file nobody has opened
included, through the one helper both searches call. Each new head replaces a page's words, a new stamp on an
unread page deletes them, and a background pass fills the words of each page that has none, after a Save's run
has ended and never during it."""

import errno
import importlib.util
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy.exc import OperationalError

from cowork.factory import library, library_folder, library_text_index, lineage
from cowork.factory.connection_rules import migration_engine
from cowork.factory.library_folder import list_library_folders_at_start, list_project_library_folder
from cowork.factory.library_folder_runs import library_folder_run, wait_for_library_folder_run
from cowork.factory.search import FACTORY_SEARCH_PATH
from cowork.factory.write_path import write_transaction
from tests.factory.test_library_folder import _save, folder_api, notes  # noqa: F401  (fixtures)
from tests.factory.test_library_folder_runs import WAIT, _Hold, _hold_the_watches, _saving
from tests.factory.test_library_own_folder_files import _edit, _own_folder
from tests.factory.test_library_project_folder import OWNER, _put
from tests.factory.test_library_unread_pages import _list, _page, _stamp, _versions

#: The word index's revision, and the stamp's before it, which a rollback of the index downgrades to.
TEXT_INDEX_REVISION = "2692017a9f83"
BEFORE_THE_INDEX = "552b6368a35d"
REVISION_FILE = Path(lineage.__file__).parent / "alembic" / "versions" / f"{TEXT_INDEX_REVISION}_library_page_text_index.py"


def _found(*, client, q: str) -> list[str]:
    """The ids of the pages the search box finds for ``q``."""
    response = client.get(FACTORY_SEARCH_PATH, params={"q": q})
    assert response.status_code == 200, response.text
    return [hit["id"] for hit in response.json()["results"] if hit["type"] == "page"]


def _listed(*, db_uri: str, q: str, owner: str = OWNER) -> list[str]:
    """The ids of the pages the Library list's ``q`` finds."""
    return [page.page_id for page in library.list_pages(db_uri=db_uri, owner_user_id=owner, q=q)]


def _text_rows(*, home, page_id: str) -> list[int]:
    return [row_id for (row_id,) in home.rows(sql="SELECT id FROM library_page_texts WHERE page_id = ?",
                                              parameters=(page_id,))]


def _indexed_rowids(*, home) -> set[int]:
    return {rowid for (rowid,) in home.rows(sql="SELECT rowid FROM library_page_text_index")}


def _eventually(check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT
    while not check():
        assert time.monotonic() < deadline, "the index never caught up"
        time.sleep(0.05)


class _Worker:
    """The store's index worker on a thread of its own, as the sidecar runs it, counting the passes it starts
    and ends."""

    def __init__(self, *, db_uri: str, monkeypatch) -> None:
        self.db_uri = db_uri
        self.started = 0
        self.finished = 0
        self.changed = threading.Condition()
        index = library_text_index.index_page_texts

        def counted(**options):
            with self.changed:
                self.started += 1
            try:
                return index(**options)
            finally:
                with self.changed:
                    self.finished += 1
                    self.changed.notify_all()

        monkeypatch.setattr(library_text_index, "index_page_texts", counted)
        self.indexer = library_text_index._TextIndexer(db_uri=db_uri)
        self.thread = threading.Thread(target=self.indexer.run)

    def kick_and_wait(self) -> None:
        """Kick a pass and wait until a pass that started after the kick has ended."""
        with self.changed:
            target = self.started + 1
        library_text_index.kick_text_index(db_uri=self.db_uri)
        with self.changed:
            assert self.changed.wait_for(lambda: self.finished >= target, WAIT), "the kicked pass never ended"


@pytest.fixture
def worker(factory_home, monkeypatch) -> Iterator[_Worker]:
    running = _Worker(db_uri=factory_home.db_uri, monkeypatch=monkeypatch)
    with library_text_index._active_lock:
        library_text_index._active[factory_home.db_uri] = running.indexer
    # The worker's start runs a pass, as the sidecar's does.
    running.indexer.kick.set()
    running.thread.start()
    try:
        yield running
    finally:
        running.indexer.stop()
        running.thread.join(WAIT)
        with library_text_index._active_lock:
            library_text_index._active.pop(factory_home.db_uri, None)


@pytest.fixture
def own_folder(factory_home, factory_work_item_project, tmp_path) -> Path:
    """The project's own Library folder."""
    return _own_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)


@pytest.mark.usefixtures("handoff_held")
def test_an_opened_page_matches_whole_words_and_word_starts_in_both_searches_and_its_title_anywhere(
    factory_home, write_report, folder_api,
):
    """The index folds case and diacritics and takes the query as typed, so a word the person types with an ß
    or an accent finds the page. Each word must match a whole word or a word's start, in any order; a word
    with no letter or digit holds nothing to match, and a quote in a word is text."""
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "The Kinaxis deploy runs at the Café on Hauptstraße 5", owner=OWNER).page_id
    write_report("Other notes", "Nothing to see", owner=OWNER)

    for q in ("kinaxis", " KIN ", "cafe", "CAFÉ", "Hauptstraße", "deploy kin", "kin deploy", "deploy --", 'kinaxis"', "arterly"):
        assert _listed(db_uri=db_uri, q=q) == [page], q
        assert _found(client=folder_api, q=q) == [page], q
    for q in ("naxis", "ploy", "deploy zebra", "--", '"'):
        assert _listed(db_uri=db_uri, q=q) == [], q
        assert _found(client=folder_api, q=q) == [], q


@pytest.mark.usefixtures("handoff_held")
def test_a_new_head_replaces_the_pages_words(factory_home, write_report, folder_api):
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "An aardvark in the first version", owner=OWNER)
    write_report("Quarterly notes", "The okapi appears only in the head", owner=OWNER, base_version=1)

    assert _found(client=folder_api, q="aardvark") == [] and _listed(db_uri=db_uri, q="aardvark") == []
    assert _found(client=folder_api, q="okapi") == [page.page_id] == _listed(db_uri=db_uri, q="okapi")
    # One row, whose words are the head's only.
    row_id, = _text_rows(home=factory_home, page_id=page.page_id)
    assert _indexed_rowids(home=factory_home) == {row_id}


def test_the_pass_indexes_a_page_with_a_version_from_its_stored_head_and_reads_no_file(
    factory_home, write_report, monkeypatch,
):
    """A store from before the index has its pages' versions and no words; the pass fills them a batch at a
    time from the stored heads."""
    db_uri = factory_home.db_uri
    pages = [write_report(f"Report {n}", f"The pangolin number {n}", owner=OWNER).page_id for n in range(3)]
    with write_transaction(db_uri=db_uri) as session:
        for page_id in pages:
            library_text_index.drop_page_text(session=session, page_id=page_id)
    assert _listed(db_uri=db_uri, q="pangolin") == [] and _indexed_rowids(home=factory_home) == set()

    def no_read(**_):
        raise AssertionError("the pass read a file for a page with a version")

    monkeypatch.setattr(library_text_index, "_read_unread_file", no_read)
    monkeypatch.setattr(library_text_index, "INDEX_BATCH_PAGES", 2)

    assert library_text_index.index_page_texts(db_uri=db_uri) == 3
    assert sorted(_listed(db_uri=db_uri, q="pangolin")) == sorted(pages)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 0


@pytest.mark.usefixtures("handoff_held")
def test_a_word_only_in_an_unread_file_is_found_by_both_searches_after_the_pass(
    factory_home, factory_work_item_project, own_folder, folder_api, monkeypatch,
):
    """The pass reads each unread file once and keeps no version; a file that isn't UTF-8 gets no words and still
    matches by its title, the file's name."""
    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "plans/retry.md": b"# Retry\n\nThe zanzibar hand-off.\n", "latin1.md": b"caf\xe9 zanzibar\n",
    })
    unread = pages["plans/retry.md"]
    assert _found(client=folder_api, q="zanzibar") == [] and _listed(db_uri=db_uri, q="zanzibar") == []
    assert _found(client=folder_api, q="retry") == [unread] == _listed(db_uri=db_uri, q="retry")

    assert library_text_index.index_page_texts(db_uri=db_uri) == 1

    for q in ("zanzibar", "ZANZ", "hand-off", "hand"):
        assert _found(client=folder_api, q=q) == [unread] == _listed(db_uri=db_uri, q=q), q
    assert _found(client=folder_api, q="nzibar") == []
    assert _found(client=folder_api, q="latin1") == [pages["latin1.md"]]
    for page_id in pages.values():
        assert (_page(db_uri=db_uri, page_id=page_id).head_version, _versions(home=factory_home, page_id=page_id)) == (
            0, [],
        )
    # A page with words is read no more; the file that isn't UTF-8 got none, so each pass reads it again.
    read: list[str] = []
    read_file = library_text_index._read_unread_file

    def observed(*, page_id, location):
        read.append(page_id)
        return read_file(page_id=page_id, location=location)

    monkeypatch.setattr(library_text_index, "_read_unread_file", observed)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 0
    assert read == [pages["latin1.md"]]


@pytest.mark.usefixtures("handoff_held")
def test_a_word_inside_chinese_japanese_or_korean_text_is_found_by_both_searches(
    factory_home, factory_work_item_project, own_folder, write_report, folder_api,
):
    """``unicode61`` reads a run of such text as one token, so the index sets each character apart, and a word
    matches wherever it stands in the run, in an opened page and an unread file alike. Kana keep their voicing
    marks."""
    db_uri = factory_home.db_uri
    meeting = write_report("Weekly", "今日は会議があります", owner=OWNER).page_id
    korean = write_report("Agenda", "회의가 있습니다", owner=OWNER).page_id
    unread = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "tokyo.md": "東京都に住んでいます\n".encode(),
    })["tokyo.md"]
    assert library_text_index.index_page_texts(db_uri=db_uri) == 1

    for q, page in (("会議", meeting), ("議が", meeting), ("今日", meeting), ("住んで", unread), ("京都", unread),
                    ("의가", korean), ("회의", korean)):
        assert _listed(db_uri=db_uri, q=q) == [page] == _found(client=folder_api, q=q), q
    for q in ("会談", "かい", "議会"):
        assert _listed(db_uri=db_uri, q=q) == [] == _found(client=folder_api, q=q), q


@pytest.mark.usefixtures("handoff_held")
def test_a_word_that_ends_past_its_last_letter_matches_whole_and_one_of_punctuation_alone_matches_anywhere(
    factory_home, write_report, folder_api,
):
    """``C++`` holds the one token ``c``, which the person typed to its end, so it matches the word C and no word
    that starts with c, as ``c`` does. A query of punctuation alone holds no token, so it matches a head's text
    anywhere."""
    db_uri = factory_home.db_uri
    language = write_report("Languages", "We write C++ and Rust", owner=OWNER).page_id
    animals = write_report("Animals", "A cat and a dog", owner=OWNER).page_id
    arrow = write_report("Flow", "Plan -> build -> review", owner=OWNER).page_id

    for q, pages in (("C++", {language}), ("c", {language, animals}), ("->", {arrow}), ("+=", set())):
        assert set(_listed(db_uri=db_uri, q=q)) == pages == set(_found(client=folder_api, q=q)), q


@pytest.mark.usefixtures("handoff_held")
def test_a_new_stamp_on_an_unread_page_indexes_its_file_again(
    factory_home, factory_work_item_project, own_folder, folder_api, worker,
):
    """The watcher's check keeps the edited file's stamp, which deletes the page's words and kicks the pass; the
    start check's new stamp deletes them too. The page stays unread throughout."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA walrus.\n",
    })["a.md"]
    file = own_folder / "a.md"
    worker.kick_and_wait()
    assert _found(client=folder_api, q="walrus") == [page_id]

    _edit(file=file, body=b"# A\n\nA narwhal now.\n")
    assert library.check_page_file(db_uri=db_uri, page_id=page_id, keep_unread=True) == "unchanged"

    _eventually(lambda: _found(client=folder_api, q="narwhal") == [page_id])
    assert _found(client=folder_api, q="walrus") == []

    _edit(file=file, body=b"# A\n\nA dugong at last.\n")
    library.capture_outside_edits(db_uri=db_uri)
    assert _text_rows(home=factory_home, page_id=page_id) == []
    worker.kick_and_wait()
    assert _found(client=folder_api, q="dugong") == [page_id] and _found(client=folder_api, q="narwhal") == []
    assert (_page(db_uri=db_uri, page_id=page_id).head_version, _versions(home=factory_home, page_id=page_id)) == (
        0, [],
    )


def test_an_edit_while_the_pass_reads_leaves_the_page_for_a_later_pass(
    factory_home, factory_work_item_project, own_folder, monkeypatch,
):
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA tapir.\n",
    })["a.md"]
    file = own_folder / "a.md"
    page_snapshot = library._page_snapshot

    def edited_during_the_read(*, location):
        snapshot = page_snapshot(location=location)
        _edit(file=file, body=b"# A\n\nA capybara.\n")
        return snapshot

    monkeypatch.setattr(library, "_page_snapshot", edited_during_the_read)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 0
    assert _text_rows(home=factory_home, page_id=page_id) == []

    monkeypatch.setattr(library, "_page_snapshot", page_snapshot)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    assert _listed(db_uri=db_uri, q="capybara") == [page_id] and _listed(db_uri=db_uri, q="tapir") == []
    # The page keeps the stamp of the file its words came from, so the watcher's next look reads nothing.
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)


def test_a_stamp_the_watcher_keeps_after_the_passs_read_leaves_the_page_for_the_pass_it_kicks(
    factory_home, factory_work_item_project, own_folder,
):
    """The pass reads with no lock, so the file can change after its read and before its write. The watcher's
    new stamp then stands, the stale read indexes nothing, and the next pass reads the file again."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA tapir.\n",
    })["a.md"]
    file = own_folder / "a.md"
    reads = library_text_index._read_unread_files(db_uri=db_uri, page_ids=[page_id], running=frozenset(), stop=None)
    assert [read.text for read in reads] == ["# A\n\nA tapir.\n"]

    _edit(file=file, body=b"# A\n\nA capybara.\n")
    assert library.check_page_file(db_uri=db_uri, page_id=page_id, keep_unread=True) == "unchanged"
    assert library_text_index._keep_unread_texts(db_uri=db_uri, reads=reads) == 0

    assert _text_rows(home=factory_home, page_id=page_id) == []
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    assert _listed(db_uri=db_uri, q="capybara") == [page_id] and _listed(db_uri=db_uri, q="tapir") == []


@pytest.mark.parametrize("since", ["opened", "indexed"])
def test_the_passes_write_keeps_no_read_of_a_page_opened_or_indexed_since(
    factory_home, factory_work_item_project, own_folder, since,
):
    """The pass reads with no lock, so its write checks again that the page is still unread and has no words."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA lemur.\n",
    })["a.md"]
    stamp = library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id))
    if since == "opened":
        library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        with write_transaction(db_uri=db_uri) as session:
            library_text_index.drop_page_text(session=session, page_id=page_id)
    else:
        assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    stale = library_text_index._UnreadText(page_id=page_id, text="A stale okapi.", stamp=stamp, seen=stamp)

    assert library_text_index._keep_unread_texts(db_uri=db_uri, reads=[stale]) == 0
    assert _listed(db_uri=db_uri, q="okapi") == []


@pytest.mark.skipif(sys.platform == "win32", reason="a symbolic link")
def test_the_pass_reads_no_file_whose_stamp_names_no_text(
    factory_home, factory_work_item_project, own_folder, tmp_path, monkeypatch,
):
    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "linked.md": b"# Linked\n", "kept.md": b"# Kept\n\nA gecko.\n",
    })
    linked = own_folder / "linked.md"
    linked.unlink()
    linked.symlink_to(_put(folder=tmp_path / "elsewhere", path="linked.md", body=b"# Elsewhere\n\nA gecko.\n"))
    assert library.check_page_file(db_uri=db_uri, page_id=pages["linked.md"], keep_unread=True) == "link"
    read: list[str] = []
    read_file = library_text_index._read_unread_file

    def observed(*, page_id, location):
        read.append(page_id)
        return read_file(page_id=page_id, location=location)

    monkeypatch.setattr(library_text_index, "_read_unread_file", observed)

    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    assert read == [pages["kept.md"]]
    assert _listed(db_uri=db_uri, q="gecko") == [pages["kept.md"]]


@pytest.mark.usefixtures("handoff_held")
def test_delete_for_good_takes_the_pages_words(factory_home, write_report):
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "A wombat", owner=OWNER)
    kept = write_report("Other notes", "Another wombat", owner=OWNER)
    row_id, = _text_rows(home=factory_home, page_id=page.page_id)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id)

    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id, keep_file=False)

    assert _text_rows(home=factory_home, page_id=page.page_id) == []
    assert row_id not in _indexed_rowids(home=factory_home)
    assert _listed(db_uri=db_uri, q="wombat") == [kept.page_id]


def test_a_saves_run_ends_before_the_pass_reads_one_of_its_files(
    factory_home, factory_work_item_project, notes, folder_api, worker, monkeypatch,  # noqa: F811
):
    """A pass kicked while the Save's run waits for its watches leaves the Save's pages, and the pass the run's
    end kicks reads them, so every read comes once the run has ended."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="a.md", body=b"# A\n\nA quokka.\n")
    watches = _Hold()
    _hold_the_watches(monkeypatch, watches)
    phases: list[str] = []
    read_file = library_text_index._read_unread_file

    def observed(*, page_id, location):
        run = library_folder_run(db_uri=db_uri, project_id=project)
        phases.append(run.phase if run is not None else "none")
        return read_file(page_id=page_id, location=location)

    monkeypatch.setattr(library_text_index, "_read_unread_file", observed)

    with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
        watches.until_reached()
        assert library_folder_run(db_uri=db_uri, project_id=project).phase == "watches"
        worker.kick_and_wait()
        assert phases == []
        watches.go.set()
        saved()
        wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)

    _eventually(lambda: len(_found(client=folder_api, q="quokka")) == 1)
    assert phases == ["listed"]


@pytest.mark.parametrize("by", ["look", "start"])
def test_a_look_and_the_start_listing_kick_the_pass(
    factory_home, factory_work_item_project, notes, folder_api, worker, by,  # noqa: F811
):
    db_uri, project = factory_home.db_uri, factory_work_item_project
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    _put(folder=notes, path="later.md", body=b"# Later\n\nA numbat.\n")

    if by == "look":
        list_project_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER)
    else:
        list_library_folders_at_start(db_uri=db_uri)

    _eventually(lambda: len(_found(client=folder_api, q="numbat")) == 1)


@pytest.mark.parametrize("by", ["save", "look", "start"])
def test_a_listing_that_fails_after_its_batches_commit_kicks_the_pass(
    factory_home, factory_work_item_project, notes, folder_api, worker, monkeypatch, by,  # noqa: F811
):
    """A run that fails has stopped as surely as one that ends, and its committed batches listed pages whose words
    only a pass reads, so its stop kicks one."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    if by != "save":
        assert _save(folder_api, project_id=project, folder=notes).status_code == 200
        # The passes the Save kicked have run, so only the failed run's own kick runs another.
        worker.kick_and_wait()
    _put(folder=notes, path="later.md", body=b"# Later\n\nA numbat.\n")
    list_folder = library_folder.list_library_folder

    def fails_after_its_batches(**options):
        list_folder(**options)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(library_folder, "list_library_folder", fails_after_its_batches)

    if by == "save":
        with _saving(db_uri=db_uri, project_id=project, folder=notes) as saved:
            saved()
            wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)
    elif by == "look":
        with pytest.raises(OSError):
            list_project_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER)
    else:
        list_library_folders_at_start(db_uri=db_uri)

    _eventually(lambda: len(_found(client=folder_api, q="numbat")) == 1)


def test_a_pass_another_process_held_the_writer_through_runs_again(factory_home, write_report, monkeypatch):
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "A pika", owner=OWNER)
    with write_transaction(db_uri=db_uri) as session:
        library_text_index.drop_page_text(session=session, page_id=page.page_id)
    index = library_text_index.index_page_texts
    calls: list[int] = []

    def busy_once(**options):
        calls.append(1)
        if len(calls) == 1:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise OperationalError("BEGIN IMMEDIATE", {}, error)
        return index(**options)

    monkeypatch.setattr(library_text_index, "index_page_texts", busy_once)
    monkeypatch.setattr(library_text_index, "BUSY_RETRY_SECONDS", 0.05)
    indexer = library_text_index._TextIndexer(db_uri=db_uri)
    indexer.kick.set()
    thread = threading.Thread(target=indexer.run)
    thread.start()
    try:
        _eventually(lambda: _listed(db_uri=db_uri, q="pika") == [page.page_id])
    finally:
        indexer.stop()
        thread.join(WAIT)
    assert len(calls) == 2


def test_the_index_revision_downgrades_and_upgrades_again(factory_home, write_report):
    """The rollback drops the index, its trigger and its rows; the next start makes them again, empty, for the
    pass to fill."""
    from alembic import command

    db_uri = factory_home.db_uri
    write_report("Quarterly notes", "A quoll", owner=OWNER)
    names = ("library_page_texts", "library_page_text_index", "library_page_texts_drop_words")

    def made(connection) -> set[str]:
        return {name for (name,) in connection.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE name IN (?, ?, ?)", names,
        )}

    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            assert made(connection) == set(names)
            command.downgrade(config, BEFORE_THE_INDEX)
            assert BEFORE_THE_INDEX in lineage.factory_heads(connection=connection)
            assert made(connection) == set()
            assert not connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE name LIKE 'library_page_text_index%'"
            ).all()
        lineage.run_factory_migrations(db_uri=db_uri)
        with engine.connect() as connection:
            assert made(connection) == set(names)
            assert connection.exec_driver_sql("SELECT count(*) FROM library_page_texts").scalar() == 0
    finally:
        engine.dispose()
    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    assert len(_listed(db_uri=db_uri, q="quoll")) == 1


def test_the_index_revision_names_fts5_and_contentless_delete_on_a_sqlite_without_them(monkeypatch):
    spec = importlib.util.spec_from_file_location("text_index_revision", REVISION_FILE)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)

    def execute(statement):
        raise OperationalError(statement, {}, sqlite3.OperationalError("no such module: fts5"))

    monkeypatch.setattr(revision, "op", SimpleNamespace(create_table=lambda *_, **__: None, execute=execute))

    with pytest.raises(RuntimeError, match="FTS5.*contentless_delete") as error:
        revision.upgrade()
    assert isinstance(error.value.__cause__, OperationalError)
