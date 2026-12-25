"""The Library's word index: search finds a page by the words of its current text, a file nobody has opened
included, through the one helper both searches call. Each new head replaces a page's words, a new stamp on an
unread page deletes them, and a background pass fills the words of each page that has none, after a Save's run
has ended and never during it."""

import errno
import importlib.util
import logging
import sqlite3
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from cowork.factory import library, library_folder, library_text_index, lineage
from cowork.factory.connection_rules import migration_engine
from cowork.factory.library_folder import list_library_folders_at_start, list_project_library_folder
from cowork.factory.library_folder_runs import library_folder_run, wait_for_library_folder_run
from cowork.factory.models import FactoryProjectLibraryFolder
from cowork.factory.search import FACTORY_SEARCH_PATH
from cowork.factory.watch_inventory import FileStamp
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


def _on_sqlite(*, home) -> bool:
    """Whether the test's database is SQLite, the only one with the FTS5 word index. PostgreSQL has no index
    table and matches a page's head text directly (``library_text_index.page_text_matches``)."""
    return home.database is not None


def _indexed_rowids(*, home) -> set[int]:
    return {rowid for (rowid,) in home.rows(sql="SELECT rowid FROM library_page_text_index")}


def _blocks_holding(*, home, word: bytes) -> int:
    """How many of the word index's pages hold ``word``'s bytes, a deleted row's words included."""
    return sum(word in block for (block,) in home.rows(sql="SELECT block FROM library_page_text_index_data"))


def _nfd(text: str) -> str:
    """``text`` decomposed, as macOS keeps a file's name."""
    return unicodedata.normalize("NFD", text)


def _read_by(*, monkeypatch) -> list[str]:
    """The ids of the pages whose files the pass reads from here on, in the order it reads them."""
    read: list[str] = []
    read_file = library_text_index._read_unread_file

    def observed(*, page_id, location):
        read.append(page_id)
        return read_file(page_id=page_id, location=location)

    monkeypatch.setattr(library_text_index, "_read_unread_file", observed)
    return read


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


def _quarterly_notes(*, write_report) -> str:
    """Write the page the whole-word tests search, and a page that holds none of its words, and answer the first
    page's id."""
    page = write_report("Quarterly notes", "The Kinaxis deploy runs at the Café on Hauptstraße 5", owner=OWNER).page_id
    write_report("Other notes", "Nothing to see", owner=OWNER)
    return page


@pytest.mark.usefixtures("handoff_held")
def test_an_opened_page_matches_whole_words_and_word_starts_in_both_searches_and_its_title_anywhere(
    factory_home, write_report, folder_api,
):
    """Both searches fold case and take the query as typed, so a word the person types with an ß or an accent
    finds the page. Each word must match, in any order; a word with no letter or digit holds nothing to match,
    and a quote in a word is text. The index's own rules, which PostgreSQL does not follow, are in the test
    after this one."""
    db_uri = factory_home.db_uri
    page = _quarterly_notes(write_report=write_report)

    for q in ("kinaxis", " KIN ", "CAFÉ", "Hauptstraße", "deploy kin", "kin deploy", "deploy --", 'kinaxis"', "arterly"):
        assert _listed(db_uri=db_uri, q=q) == [page], q
        assert _found(client=folder_api, q=q) == [page], q
    for q in ("deploy zebra", "--", '"'):
        assert _listed(db_uri=db_uri, q=q) == [], q
        assert _found(client=folder_api, q=q) == [], q


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_the_index_folds_diacritics_and_matches_a_word_whole_or_at_its_start_in_both_searches(
    factory_home, write_report, folder_api,
):
    """The FTS5 index folds diacritics, so ``cafe`` finds Café, and a word matches only a whole word or a word's
    start. PostgreSQL matches a folded substring anywhere and folds no diacritics, so these rules are SQLite's."""
    db_uri = factory_home.db_uri
    page = _quarterly_notes(write_report=write_report)

    assert _listed(db_uri=db_uri, q="cafe") == [page]
    assert _found(client=folder_api, q="cafe") == [page]
    for q in ("naxis", "ploy"):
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
    if _on_sqlite(home=factory_home):
        assert _indexed_rowids(home=factory_home) == {row_id}


def test_the_pass_indexes_a_page_with_a_version_from_its_stored_head_and_reads_no_file(
    factory_home, write_report, monkeypatch,
):
    """A store from before the index has its pages' versions and no words; the pass fills them from the stored
    heads, in writes that each hold no more than their limit of text, and a head that alone holds more in a write
    of its own."""
    db_uri = factory_home.db_uri
    pages = [write_report(f"Report {n}", f"The pangolin number {n}", owner=OWNER).page_id for n in range(3)]

    def drop_the_words() -> None:
        with write_transaction(db_uri=db_uri) as session:
            for page_id in pages:
                library_text_index.drop_page_text(session=session, page_id=page_id)
        assert all(_text_rows(home=factory_home, page_id=page_id) == [] for page_id in pages)
        if _on_sqlite(home=factory_home):
            assert _listed(db_uri=db_uri, q="pangolin") == [] and _indexed_rowids(home=factory_home) == set()

    def no_read(**_):
        raise AssertionError("the pass read a file for a page with a version")

    writes: list[str] = []
    write = library_text_index.write_transaction

    def counted(**options):
        writes.append(options["db_uri"])
        return write(**options)

    monkeypatch.setattr(library_text_index, "_read_unread_file", no_read)
    monkeypatch.setattr(library_text_index, "write_transaction", counted)
    drop_the_words()
    monkeypatch.setattr(library_text_index, "INDEX_WRITE_BYTES", 1)

    assert library_text_index.index_page_texts(db_uri=db_uri) == 3
    assert len(writes) == 3
    assert sorted(_listed(db_uri=db_uri, q="pangolin")) == sorted(pages)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 0

    drop_the_words()
    writes.clear()
    monkeypatch.setattr(library_text_index, "INDEX_WRITE_BYTES", 4 * 1024 * 1024)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 3
    assert len(writes) == 1


@pytest.mark.sqlite_only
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
    # A page with words is read no more; the file that isn't UTF-8 got none, so a pass with no memory of it reads it
    # again.
    read = _read_by(monkeypatch=monkeypatch)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 0
    assert read == [pages["latin1.md"]]


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_word_inside_chinese_japanese_or_korean_text_is_found_by_both_searches(
    factory_home, factory_work_item_project, own_folder, write_report, folder_api,
):
    """``unicode61`` reads a run of such text as one token, so the index sets each character apart, and a word
    matches wherever it stands in the run, in an opened page and an unread file alike. Kana keep their voicing
    marks. The index, the query and the title's fold compose text in NFC first, so a text and a file name in NFD,
    as macOS keeps a file's name, match a query typed in NFC, and the other way round."""
    db_uri = factory_home.db_uri
    meeting = write_report("Weekly", "今日は会議があります", owner=OWNER).page_id
    korean = write_report("Agenda", "회의가 있습니다", owner=OWNER).page_id
    guide = write_report("Manual", _nfd("ガイドを読む"), owner=OWNER).page_id
    dinner = write_report("Team", _nfd("팀 회식"), owner=OWNER).page_id
    unread = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "tokyo.md": "東京都に住んでいます\n".encode(), _nfd("ガイド.md"): b"# Notes\n",
    })
    tokyo, named = unread["tokyo.md"], unread[_nfd("ガイド.md")]
    assert library_text_index.index_page_texts(db_uri=db_uri) == 2

    for q, pages in (("会議", {meeting}), ("議が", {meeting}), ("今日", {meeting}), ("住んで", {tokyo}),
                     ("京都", {tokyo}), ("의가", {korean}), ("회의", {korean}),
                     # A text in NFD, and an unread page's title, its file's name in NFD.
                     ("ガイド", {guide, named}), (_nfd("ガイド"), {guide, named}), ("회식", {dinner}),
                     (_nfd("회식"), {dinner})):
        assert set(_listed(db_uri=db_uri, q=q)) == pages == set(_found(client=folder_api, q=q)), q
    # カイト is ガイド without its voicing marks, which a text in NFD holds apart.
    for q in ("会談", "かい", "議会", "カイト"):
        assert _listed(db_uri=db_uri, q=q) == [] == _found(client=folder_api, q=q), q


def _punctuated_pages(*, write_report) -> SimpleNamespace:
    """Write the pages the Chinese, Japanese and Korean punctuation tests search, and answer their ids."""
    return SimpleNamespace(
        sentence=write_report("First", "社会。議論", owner=OWNER).page_id,
        heading=write_report("Second", "社会\n\n## 議論", owner=OWNER).page_id,
        name=write_report("Third", "スミス・ジョン", owner=OWNER).page_id,
        spaced=write_report("Fourth", "東京 大阪", owner=OWNER).page_id,
    )


@pytest.mark.usefixtures("handoff_held")
def test_a_chinese_japanese_or_korean_word_never_spans_punctuation_or_a_line_break(
    factory_home, write_report, folder_api,
):
    """The index sets a break token where punctuation or a line break stands between two such characters, so a
    word's phrase can't run across it. A query word that holds the same punctuation gets the same break, and a
    query never holds the break token itself, so it can't match every break. PostgreSQL matches each run of
    token characters in the query, so the same queries find the same pages there."""
    db_uri = factory_home.db_uri
    pages = _punctuated_pages(write_report=write_report)
    sentence, heading, name = pages.sentence, pages.heading, pages.name

    for q, expected in (("会議", set()), ("社会", {sentence, heading}), ("議論", {sentence, heading}),
                        ("会。議", {sentence, heading}), ("スジ", set()), ("スミス", {name}),
                        (library_text_index._BREAK, set()), (f"社{library_text_index._BREAK}", {sentence, heading})):
        assert set(_listed(db_uri=db_uri, q=q)) == expected == set(_found(client=folder_api, q=q)), q


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_white_space_within_a_line_leaves_the_chinese_japanese_or_korean_characters_beside_it_together(
    factory_home, write_report, folder_api,
):
    """The index keeps white space within a line out of a run of such characters, so ``京大`` finds 東京 大阪.
    PostgreSQL matches the query as a substring of the head text, where the space stands, so this rule is
    SQLite's."""
    db_uri = factory_home.db_uri
    pages = _punctuated_pages(write_report=write_report)

    assert set(_listed(db_uri=db_uri, q="京大")) == {pages.spaced} == set(_found(client=folder_api, q="京大"))


@pytest.mark.usefixtures("handoff_held")
def test_a_control_character_in_q_reads_as_white_space_in_both_searches(factory_home, write_report, folder_api):
    """FTS5 ends a query's text at a NUL, which would leave a quoted word open."""
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "The foo and the bar", owner=OWNER).page_id

    for q in ("foo\x00bar", "\x00foo", "foo\x1fbar\x7f"):
        assert _listed(db_uri=db_uri, q=q) == [page] == _found(client=folder_api, q=q), q


@pytest.mark.usefixtures("handoff_held")
def test_a_nul_in_one_persons_page_breaks_no_ones_search(factory_home, write_report, folder_api):
    """PostgreSQL's text holds no NUL, and it fails a whole statement on one body it can't read as text. Once
    ANALYZE has counted the tables, its plan reads every body before it drops the other owners' pages."""
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "The foo -> the bar", owner=OWNER).page_id
    write_report("Split notes", "The foo\x00 -> the bar", owner="someone-else")
    if not _on_sqlite(home=factory_home):
        with write_transaction(db_uri=db_uri) as session:
            session.execute(text("ANALYZE"))

    for q in ("foo", "->"):
        assert _listed(db_uri=db_uri, q=q) == [page] == _found(client=folder_api, q=q), q
    assert len(_listed(db_uri=db_uri, q="split", owner="someone-else")) == 1


@pytest.mark.usefixtures("handoff_held")
def test_fts5_operators_in_q_match_as_plain_text_in_both_searches(factory_home, write_report, folder_api):
    """Each word reaches FTS5 as a quoted phrase, so an operator, a column filter or a bracket is text: none of
    them fails, and each matches as its words do, not as FTS5 reads it bare. Bare, ``body:x`` and ``{body}:x``
    would find the decoy's x, and ``^a`` would find no page, since neither starts with a."""
    db_uri = factory_home.db_uri
    plain = write_report("Plain", "Pick this or that near the body: x, then {body}: x, ^a and (a)", owner=OWNER).page_id
    decoy = write_report("Decoy", "x a", owner=OWNER).page_id

    for q, pages in (("OR", {plain}), ("NEAR(", {plain}), ("body:x", {plain}), ("{body}:x", {plain}),
                     ("^a", {plain, decoy}), ("(a)", {plain, decoy})):
        assert set(_listed(db_uri=db_uri, q=q)) == pages == set(_found(client=folder_api, q=q)), q


def _languages_animals_and_flow(*, write_report) -> SimpleNamespace:
    """Write the pages the token and punctuation tests search, and answer their ids."""
    return SimpleNamespace(
        language=write_report("Languages", "We write C++ and Rust", owner=OWNER).page_id,
        animals=write_report("Animals", "A cat and a dog", owner=OWNER).page_id,
        arrow=write_report("Flow", "Plan -> build -> review", owner=OWNER).page_id,
    )


@pytest.mark.usefixtures("handoff_held")
def test_a_word_that_ends_past_its_last_letter_matches_whole_and_one_of_punctuation_alone_matches_anywhere(
    factory_home, write_report, folder_api,
):
    """A query of punctuation alone holds no token, so it matches a head's text anywhere, on both databases.
    ``C++`` matching its token whole is the index's rule, in the test after this one."""
    db_uri = factory_home.db_uri
    pages = _languages_animals_and_flow(write_report=write_report)

    for q, expected in (("c", {pages.language, pages.animals}), ("->", {pages.arrow}), ("+=", set())):
        assert set(_listed(db_uri=db_uri, q=q)) == expected == set(_found(client=folder_api, q=q)), q


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_word_that_ends_past_its_last_letter_matches_its_token_whole(factory_home, write_report, folder_api):
    """``C++`` holds the one token ``c``, which the person typed to its end, so it matches the word C and no word
    that starts with c, as ``c`` does. PostgreSQL matches the run ``c`` as a substring, which cat holds, so this
    rule is SQLite's."""
    db_uri = factory_home.db_uri
    pages = _languages_animals_and_flow(write_report=write_report)

    assert set(_listed(db_uri=db_uri, q="C++")) == {pages.language} == set(_found(client=folder_api, q="C++"))


@pytest.mark.sqlite_only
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


@pytest.mark.sqlite_only
def test_an_edit_while_the_pass_reads_leaves_the_page_for_a_later_pass(
    factory_home, factory_work_item_project, own_folder, monkeypatch,
):
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA tapir.\n",
    })["a.md"]
    file = own_folder / "a.md"
    page_snapshot = library._page_snapshot

    def edited_during_the_read(*, location, **options):
        snapshot = page_snapshot(location=location, **options)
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


@pytest.mark.sqlite_only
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
    page = {page.page_id: page for page in library_text_index._unread_pages(db_uri=db_uri, failed={})}[page_id]
    read = library_text_index._read_unread_file(page_id=page_id, location=page.location)
    assert read.text == "# A\n\nA tapir.\n"
    reads = [library_text_index._UnreadText(page_id=page_id, text=read.text, stamp=read.stamp, seen=page.seen)]

    _edit(file=file, body=b"# A\n\nA capybara.\n")
    assert library.check_page_file(db_uri=db_uri, page_id=page_id, keep_unread=True) == "unchanged"
    assert library_text_index._keep_unread_texts(db_uri=db_uri, reads=reads) == 0

    assert _text_rows(home=factory_home, page_id=page_id) == []
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)
    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    assert _listed(db_uri=db_uri, q="capybara") == [page_id] and _listed(db_uri=db_uri, q="tapir") == []


@pytest.mark.parametrize("since", ["opened", pytest.param("indexed", marks=pytest.mark.sqlite_only)])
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


@pytest.mark.usefixtures("handoff_held")
def test_the_passes_write_keeps_no_head_read_before_a_newer_head(factory_home, write_report):
    """The pass reads the stored heads before its write, so its write checks again that each page's head is still
    the version it read: a head saved between the two keeps the words its own write indexed."""
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "An aardvark in the first version", owner=OWNER)
    with write_transaction(db_uri=db_uri) as session:
        library_text_index.drop_page_text(session=session, page_id=page.page_id)
    heads = library_text_index._read_heads(db_uri=db_uri, after="")
    assert [(head.page_id, head.version) for head in heads] == [(page.page_id, 1)]
    write_report("Quarterly notes", "The okapi appears only in the head", owner=OWNER, base_version=1)

    assert library_text_index._keep_heads(db_uri=db_uri, heads=heads) == 0
    assert _listed(db_uri=db_uri, q="okapi") == [page.page_id] and _listed(db_uri=db_uri, q="aardvark") == []


@pytest.mark.sqlite_only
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
    read = _read_by(monkeypatch=monkeypatch)

    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    assert read == [pages["kept.md"]]
    assert _listed(db_uri=db_uri, q="gecko") == [pages["kept.md"]]


@pytest.mark.sqlite_only
def test_the_worker_reads_a_file_it_could_not_index_again_only_once_its_stamp_changes(
    factory_home, factory_work_item_project, own_folder, monkeypatch,
):
    """A file that isn't UTF-8 gets no words, and the worker remembers it with the stamp its page kept, so its
    later passes leave it. The watcher's new stamp after an edit makes the next pass read it again."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "latin1.md": b"caf\xe9 zanzibar\n",
    })["latin1.md"]
    read = _read_by(monkeypatch=monkeypatch)
    failed: dict[str, FileStamp | None] = {}

    assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 0
    assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 0
    assert read == [page_id]

    _edit(file=own_folder / "latin1.md", body="café zanzibar\n".encode())
    assert library.check_page_file(db_uri=db_uri, page_id=page_id, keep_unread=True) == "unchanged"
    assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 1
    assert read == [page_id, page_id]
    assert _listed(db_uri=db_uri, q="zanzibar") == [page_id]


def _unplaced_counts(*, caplog) -> list[int]:
    """The count of each warning the pass gave for the pages no Library folder holds."""
    return [
        record.count for record in caplog.records
        if record.name == library.__name__ and record.levelno == logging.WARNING
        and getattr(record, "event", None) == "factory_library_text_index_unplaced"
    ]


@pytest.mark.sqlite_only
def test_a_pass_warns_once_of_the_pages_no_library_folder_holds_and_the_workers_later_passes_leave_them(
    factory_home, factory_work_item_project, own_folder, caplog,
):
    """A deleted project takes its folder row with it, and its unread pages' paths fit no other folder. A pass
    places all its pages at once, so it warns once whatever their number, and the worker remembers each page, so
    its next pass leaves them while they keep their stamps."""
    db_uri = factory_home.db_uri
    _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        f"plans/{n}.md": f"# {n}\n\nA tenrec.\n".encode() for n in range(60)
    })
    with write_transaction(db_uri=db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(factory_work_item_project)))
    failed: dict[str, FileStamp | None] = {}

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 0
        assert _unplaced_counts(caplog=caplog) == [60]
        caplog.clear()
        assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 0
        assert _unplaced_counts(caplog=caplog) == []


@pytest.mark.sqlite_only
def test_the_pass_reads_no_file_of_a_project_whose_own_folder_is_away(
    factory_home, factory_work_item_project, own_folder, tmp_path, monkeypatch,
):
    """A project's own Library folder that isn't there, as on a drive the person unplugged, holds files out of
    reach, not gone: the pass reads none of them and remembers none, so the pass after the folder is back reads
    them."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA tamarin.\n",
    })["a.md"]
    unplugged = own_folder.rename(tmp_path / "unplugged")
    read = _read_by(monkeypatch=monkeypatch)
    failed: dict[str, FileStamp | None] = {}

    assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 0
    assert (read, failed) == ([], {})

    unplugged.rename(own_folder)
    assert library_text_index.index_page_texts(db_uri=db_uri, failed=failed) == 1
    assert read == [page_id]
    assert _listed(db_uri=db_uri, q="tamarin") == [page_id]


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_the_pass_indexes_an_archived_unread_page_for_the_archived_lists_q_and_the_search_box_still_hides_it(
    factory_home, factory_work_item_project, own_folder, folder_api,
):
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=own_folder, files={
        "a.md": b"# A\n\nA solenodon.\n",
    })["a.md"]
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert library_text_index.index_page_texts(db_uri=db_uri) == 1
    archived = library.list_pages(db_uri=db_uri, owner_user_id=OWNER, q="solenodon", include_trashed=True)
    assert [page.page_id for page in archived] == [page_id]
    assert _listed(db_uri=db_uri, q="solenodon") == [] == _found(client=folder_api, q="solenodon")


@pytest.mark.usefixtures("handoff_held")
def test_delete_for_good_takes_the_pages_words(factory_home, write_report):
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "A wombat", owner=OWNER)
    kept = write_report("Other notes", "Another wombat", owner=OWNER)
    row_id, = _text_rows(home=factory_home, page_id=page.page_id)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id)

    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id, keep_file=False)

    assert _text_rows(home=factory_home, page_id=page.page_id) == []
    if _on_sqlite(home=factory_home):
        assert row_id not in _indexed_rowids(home=factory_home)
    assert _listed(db_uri=db_uri, q="wombat") == [kept.page_id]


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_delete_for_good_scrubs_the_pages_words_from_the_indexs_pages(factory_home, write_report, worker):
    """With ``contentless_delete``, a deleted row's words stay in the index's pages until a merge rewrites them, so
    the delete asks the worker for an optimize, which rewrites the index without them."""
    db_uri = factory_home.db_uri
    page = write_report("Quarterly notes", "A zymurgist was here", owner=OWNER)
    kept = write_report("Other notes", "An okapi stays", owner=OWNER)
    assert _blocks_holding(home=factory_home, word=b"zymurgist") > 0
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id)

    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id, keep_file=False)

    _eventually(lambda: _blocks_holding(home=factory_home, word=b"zymurgist") == 0)
    assert _listed(db_uri=db_uri, q="okapi") == [kept.page_id]


@pytest.mark.sqlite_only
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


@pytest.mark.sqlite_only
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


@pytest.mark.sqlite_only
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


@pytest.mark.sqlite_only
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


@pytest.mark.sqlite_only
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
    """Only the FTS5 create fails, as on a SQLite without FTS5, so the error the revision names is the create's,
    and nothing after it runs."""
    spec = importlib.util.spec_from_file_location("text_index_revision", REVISION_FILE)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    executed: list[str] = []

    def execute(statement):
        if statement.startswith("CREATE VIRTUAL TABLE library_page_text_index USING fts5("):
            raise OperationalError(statement, {}, sqlite3.OperationalError("no such module: fts5"))
        executed.append(statement)

    monkeypatch.setattr(revision, "op", SimpleNamespace(create_table=lambda *_, **__: None, execute=execute))

    with pytest.raises(RuntimeError, match="FTS5.*contentless_delete") as error:
        revision.upgrade()
    assert isinstance(error.value.__cause__, OperationalError)
    assert error.value.__cause__.statement.startswith("CREATE VIRTUAL TABLE library_page_text_index USING fts5(")
    assert executed == []
