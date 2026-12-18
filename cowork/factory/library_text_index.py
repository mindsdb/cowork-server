"""The Library's word index: the words of each page's current text, so search finds a page by a word in it,
a file nobody has opened included, without reading a file at search time.

Each indexed page has a ``LibraryPageTextRow``, whose ``id`` is the rowid of the page's words in the FTS5 table
``LIBRARY_TEXT_INDEX_TABLE``, tokenized by ``unicode61`` with each Chinese, Japanese and Korean character set
apart as a word of its own (``_spaced``). A page's current text is its head version's, or, for a
page whose text Cowork hasn't read yet (``head_version`` 0), its file's. Each new head replaces the page's row in
its own write (``cowork.factory.library._save_version``), and a new stamp on an unread page deletes it
(``cowork.factory.library.store_file_stamp``).

The background pass (``index_page_texts``) fills a row for each page that has none: from the stored head for a
page with a version, and from one read of its file for an unread page. It writes no version. One pass runs at a
time per store, on the worker ``index_library_text`` starts beside the file watcher. ``kick_text_index`` asks for
a pass: once a Save's run, a Look or a project's start listing stops, whether it ended or failed, and after the
watcher keeps a new stamp on an unread page; the worker's start runs one too, which fills the index of a store that
predates it. A kick while a pass runs runs one more pass after it. A pass leaves the unread pages of a project whose
Library folder run goes (``cowork.factory.library_folder_runs.running_project_ids``), and that run's stop kicks the
pass that reads them, so the pass reads none of a Save's files before the Save's run stops.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import sqlalchemy as sa
from sqlalchemy import ColumnElement, and_, func, or_
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, delete, select

from cowork.factory.library_listing import listed
from cowork.factory.models import (
    LIBRARY_TEXT_INDEX_TABLE,
    LibraryPageRow,
    LibraryPageTextRow,
    PageBlobRow,
    PageVersionRow,
)
from cowork.factory.watch_inventory import FileStamp
from cowork.factory.write_path import read_transaction, write_transaction

if TYPE_CHECKING:
    from cowork.factory.library import PageLocation

logger = logging.getLogger(__name__)

#: The pages one write of the pass indexes, so the pass holds the writer for a short while at a time.
INDEX_BATCH_PAGES = 50

#: How long the worker waits to run again after another process held the writer through a pass.
BUSY_RETRY_SECONDS = 30.0

#: The word index as SQLAlchemy names it: the rowid, the text, and the hidden column named after the table that
#: FTS5 matches a query against.
_index = sa.table(
    LIBRARY_TEXT_INDEX_TABLE, sa.column("rowid", sa.Integer), sa.column("body", sa.String),
    sa.column(LIBRARY_TEXT_INDEX_TABLE, sa.String),
)


# --- Upkeep ------------------------------------------------------------------


def drop_page_text(*, session: Session, page_id: str) -> None:
    """Delete the page's words from the index, in the caller's write, so the next pass indexes its text again."""
    session.exec(delete(LibraryPageTextRow).where(col(LibraryPageTextRow.page_id) == page_id))


def replace_page_text(*, session: Session, page_id: str, text: str) -> None:
    """Index ``text`` as the page's current text, in the caller's write, in place of the words it held."""
    drop_page_text(session=session, page_id=page_id)
    row = LibraryPageTextRow(page_id=page_id)
    session.add(row)
    session.flush()
    session.execute(sa.insert(_index).values(rowid=row.id, body=_spaced(text=text)))


#: A character of the Chinese, Japanese and Korean scripts, which set no space between words: Hangul Jamo,
#: the CJK marks 々〆〇, Hiragana and Katakana, Hangul compatibility Jamo, the Katakana extensions, the CJK
#: ideographs with their extension A and compatibility forms, Hangul syllables, halfwidth Katakana, and the
#: ideographs of the supplementary planes.
_UNSPACED_SCRIPT = re.compile(
    "([\u1100-\u11ff\u3005-\u3007\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003134f])"
)


def _spaced(*, text: str) -> str:
    """``text`` with each Chinese, Japanese and Korean character set apart as a word of its own. ``unicode61``
    splits only at spaces and punctuation, so it reads a run of such text as one token, and a word inside the
    run would match nothing. Apart, a word matches as the phrase of its characters, wherever it stands in a
    run. The index and the query both go through here."""
    return _UNSPACED_SCRIPT.sub(r" \1 ", text)


# --- Search ------------------------------------------------------------------


def _is_token_character(character: str) -> bool:
    """Whether ``unicode61`` keeps ``character`` in a token: a letter, a number, a mark or a private-use
    character. Every other character, such as ``+`` or ``-``, separates tokens."""
    category = unicodedata.category(character)
    return category[0] in "LNM" or category == "Co"


def _match_expression(*, q: str) -> str:
    """``q`` as an FTS5 query: each of its words, split at white space, as a quoted phrase, all of them
    required. A word that ends in a token character may end in a word's start; one that ends past its last
    token, such as ``C++``, matches its tokens whole, so ``C++`` finds a page that says C and not one that says
    cat. Within quotes FTS5 reads every character as text, a doubled quote as a quote. A word that holds no
    token, such as ``--``, matches nothing alone and is ignored beside others."""
    phrases = []
    for word in q.split():
        phrase = '"' + _spaced(text=word).replace('"', '""') + '"'
        phrases.append(phrase + "*" if _is_token_character(word[-1]) else phrase)
    return " ".join(phrases)


def page_text_matches(*, q: str) -> ColumnElement[bool]:
    """Whether a ``library_pages`` row matches the search ``q``, which holds a character other than white space:
    its title holds ``q``, case folded, anywhere, or its current text in the word index holds each of ``q``'s
    words, whole or as a word's start, and a Chinese, Japanese or Korean word anywhere (``_spaced``). The index
    folds case and diacritics itself, so it takes ``q`` as typed. A page with no version matches by its title,
    and by its file's words once the pass has indexed them.

    A ``q`` with no token at all, such as ``->``, holds nothing the index keeps, so it matches the text of a
    page's head version, case folded, anywhere instead; a page with no version then matches by its title alone.
    The Library list's ``q`` and the search box's pages both match through here."""
    page = LibraryPageRow.__table__.c
    needle = q.strip().casefold()
    if any(_is_token_character(character) for character in q):
        text = page.page_id.in_(select(LibraryPageTextRow.page_id).where(col(LibraryPageTextRow.id).in_(
            select(_index.c.rowid).where(_index.c[LIBRARY_TEXT_INDEX_TABLE].match(_match_expression(q=q)))
        )))
    else:
        text = sa.exists().where(
            col(PageVersionRow.page_id) == page.page_id, col(PageVersionRow.version) == page.head_version,
            col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
            func.instr(func.casefold(sa.cast(PageBlobRow.body, sa.String)), needle) > 0,
        )
    return or_(func.instr(func.casefold(page.title), needle) > 0, text)


# --- The pass ----------------------------------------------------------------


class _FileText(NamedTuple):
    """A file as one read found it: its text, and the stamp taken before the read and the same after it."""

    text: str
    stamp: FileStamp


class _UnreadText(NamedTuple):
    """An unread page's file as one read found it, and the stamp the page kept when the pass chose it (``seen``),
    or None for a page that kept none."""

    page_id: str
    text: str
    stamp: FileStamp
    seen: FileStamp | None


def index_page_texts(*, db_uri: str, stop: threading.Event | None = None) -> int:
    """One pass: index each page that has no row in the word index, and answer how many it indexed. A page with
    a version first, from its stored head, then each unread page from its file. ``stop`` ends the pass between
    two writes, or between two reads. Raises what a write raises, such as SQLite's busy error."""
    indexed = _index_versioned_pages(db_uri=db_uri, stop=stop)
    return indexed + _index_unread_files(db_uri=db_uri, stop=stop)


def _stopped(stop: threading.Event | None) -> bool:
    return stop is not None and stop.is_set()


def _no_text_row() -> ColumnElement[bool]:
    return ~sa.exists().where(col(LibraryPageTextRow.page_id) == col(LibraryPageRow.page_id))


def _index_versioned_pages(*, db_uri: str, stop: threading.Event | None) -> int:
    """Index each page with a version and no row from its stored head, a batch per write. Each page a batch
    selects gets its row, so the pass ends. No file is read."""
    from cowork.factory.library import _markdown

    indexed = 0
    while not _stopped(stop):
        with write_transaction(db_uri=db_uri) as session:
            rows = session.exec(
                select(LibraryPageRow.page_id, PageBlobRow.body)
                .join(PageVersionRow, and_(
                    col(PageVersionRow.page_id) == col(LibraryPageRow.page_id),
                    col(PageVersionRow.version) == col(LibraryPageRow.head_version),
                ))
                .join(PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256))
                .where(_no_text_row())
                .limit(INDEX_BATCH_PAGES)
            ).all()
            for page_id, body in rows:
                replace_page_text(session=session, page_id=page_id, text=_markdown(body=body))
        indexed += len(rows)
        if len(rows) < INDEX_BATCH_PAGES:
            break
    return indexed


def _index_unread_files(*, db_uri: str, stop: threading.Event | None) -> int:
    """Index each listed page with no version and no row from one read of its file, newest first. The reads of a
    batch run with no lock, and their rows go in one write after them. A page is left for a later pass when its
    project's Library folder run goes, when the stamp it keeps names something that holds no text to read (no
    file, a link, a file over the size limit), and when its read finds no text: a file that changed while it was
    read, is gone, or isn't UTF-8."""
    from cowork.factory.library_folder_runs import running_project_ids

    with read_transaction(db_uri=db_uri) as session:
        page_ids = session.exec(
            select(LibraryPageRow.page_id)
            .where(col(LibraryPageRow.head_version) == 0, listed(), _no_text_row())
            .order_by(col(LibraryPageRow.updated_at).desc(), LibraryPageRow.page_id)
        ).all()
    indexed = 0
    for start in range(0, len(page_ids), INDEX_BATCH_PAGES):
        if _stopped(stop):
            break
        reads = _read_unread_files(
            db_uri=db_uri, page_ids=page_ids[start:start + INDEX_BATCH_PAGES],
            running=running_project_ids(db_uri=db_uri), stop=stop,
        )
        if reads:
            indexed += _keep_unread_texts(db_uri=db_uri, reads=reads)
    return indexed


def _read_unread_files(
    *, db_uri: str, page_ids: Sequence[str], running: frozenset[str], stop: threading.Event | None,
) -> list[_UnreadText]:
    from cowork.factory.library import _placed_pages, _unread_file_state, library_roots, stored_file_stamp

    with read_transaction(db_uri=db_uri) as session:
        roots = library_roots(session=session, db_uri=db_uri)
        pages = [
            page for page in session.exec(select(LibraryPageRow).where(
                col(LibraryPageRow.page_id).in_(page_ids), col(LibraryPageRow.head_version) == 0, listed(),
            )).all()
            if page.project_id not in running
        ]
        seen = {page.page_id: stored_file_stamp(page=page) for page in pages}
        placed = _placed_pages(roots=roots, pages=[
            page for page in pages
            if (stamp := seen[page.page_id]) is None or _unread_file_state(stamp=stamp) == "unchanged"
        ], event="factory_library_text_index_unplaced")
    reads = []
    for page, location in placed:
        if _stopped(stop):
            break
        read = _read_unread_file(page_id=page.page_id, location=location)
        if read is not None:
            reads.append(_UnreadText(
                page_id=page.page_id, text=read.text, stamp=read.stamp, seen=seen[page.page_id],
            ))
    return reads


def _read_unread_file(*, page_id: str, location: PageLocation) -> _FileText | None:
    """The unread page's file as text, read once between two stamps of it (``_stamped_snapshot``), or None when
    the two differ, the file is gone or can't be read, or it holds anything but UTF-8 text within the size
    limit."""
    from cowork.factory.library import _is_text, _stamped_snapshot

    try:
        snapshot, stamp = _stamped_snapshot(location=location)
    except OSError as error:
        logger.info(
            "Could not read an unread Library page's file for the word index",
            extra={"event": "factory_library_text_index_unread", "page_id": page_id,
                   "error_class": type(error).__name__},
        )
        return None
    body = snapshot.body
    if stamp is None or not isinstance(body, bytes) or not _is_text(body=body):
        return None
    return _FileText(text=body.decode("utf-8"), stamp=stamp)


def _keep_unread_texts(*, db_uri: str, reads: Sequence[_UnreadText]) -> int:
    """Index each read in one write, for a page still listed, unread and with no row, whose stamp is still the
    one the pass chose it with or the one its read took. The page keeps the stamp its read took, so a later stamp
    of another file state deletes the row again (``store_file_stamp``).

    Any other stamp is one the watcher or the start check kept after the pass chose the page, of a file the read
    may predate, so the page is left without words: the watcher kicks a pass that reads the file again
    (``cowork.factory.library._follow_unread_file``), and the start check runs before the worker's first pass."""
    from cowork.factory.library import store_file_stamp, stored_file_stamp

    indexed = 0
    with write_transaction(db_uri=db_uri) as session:
        for read in reads:
            page = session.get(LibraryPageRow, read.page_id)
            if page is None or page.trashed_at is not None or page.head_version != 0:
                continue
            if session.exec(select(LibraryPageTextRow.id).where(
                col(LibraryPageTextRow.page_id) == read.page_id,
            )).first() is not None:
                continue
            stored = stored_file_stamp(page=page)
            if stored != read.seen and stored != read.stamp:
                continue
            if stored != read.stamp:
                store_file_stamp(session=session, page=page, stamp=read.stamp)
            replace_page_text(session=session, page_id=read.page_id, text=read.text)
            indexed += 1
    return indexed


# --- The worker --------------------------------------------------------------


class _TextIndexer:
    """The store's index worker: it runs a pass each time it is kicked, one at a time."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.kick = threading.Event()
        self.done = threading.Event()

    def run(self) -> None:
        from cowork.factory.library import _sqlite_busy

        while not self.done.is_set():
            self.kick.wait()
            if self.done.is_set():
                return
            # Cleared before the pass, so a kick during it runs one more pass after it.
            self.kick.clear()
            try:
                indexed = index_page_texts(db_uri=self.db_uri, stop=self.done)
            except Exception as error:
                busy = isinstance(error, OperationalError) and _sqlite_busy(error=error)
                logger.warning(
                    "Could not index the Library's page text",
                    extra={"event": "factory_library_text_index_failed", "error_class": type(error).__name__,
                           "busy": busy},
                )
                if busy and not self.done.wait(BUSY_RETRY_SECONDS):
                    self.kick.set()
                continue
            if indexed:
                logger.info(
                    "Indexed the Library's page text",
                    extra={"event": "factory_library_text_indexed", "pages": indexed},
                )

    def stop(self) -> None:
        self.done.set()
        self.kick.set()


_active: dict[str, _TextIndexer] = {}
_active_lock = threading.Lock()


def kick_text_index(*, db_uri: str) -> None:
    """Ask the store's index worker for a pass. Nothing happens while no worker runs, as in a process that
    serves no Factory store; the worker's start runs a pass of its own."""
    with _active_lock:
        indexer = _active.get(db_uri)
    if indexer is not None:
        indexer.kick.set()


async def index_library_text(*, db_uri: str) -> None:
    """Run the store's index worker on a thread until the task is cancelled, starting with a pass. A cancel
    stops the pass between two writes or two reads, and waits for it."""
    indexer = _TextIndexer(db_uri=db_uri)
    indexer.kick.set()
    with _active_lock:
        _active[db_uri] = indexer
    worker = asyncio.create_task(asyncio.to_thread(indexer.run))
    try:
        await asyncio.shield(worker)
    finally:
        indexer.stop()
        try:
            await worker
        finally:
            with _active_lock:
                if _active.get(db_uri) is indexer:
                    del _active[db_uri]
