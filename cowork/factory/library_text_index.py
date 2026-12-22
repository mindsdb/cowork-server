"""The Library's word index: the words of each page's current text, so search finds a page by a word in it,
a file nobody has opened included, without reading a file at search time.

Each indexed page has a ``LibraryPageTextRow``, whose ``id`` is the rowid of the page's words in the FTS5 table
``LIBRARY_TEXT_INDEX_TABLE``, tokenized by ``unicode61`` from the text in NFC, with each Chinese, Japanese and Korean
character set apart as a word of its own (``_spaced``). A page's current text is its head version's, or, for a
page whose text Cowork hasn't read yet (``head_version`` 0), its file's. Each new head replaces the page's row in
its own write (``cowork.factory.library._save_version``), and a new stamp on an unread page deletes it
(``cowork.factory.library.store_file_stamp``). A deleted row's words stay in the index's pages until a merge
rewrites them, so a delete for good asks the worker for an FTS5 ``optimize`` (``kick_text_index``), and the worker's
start runs one too.

The background pass (``index_page_texts``) fills a row for each page that has none, an archived page included: from
the stored head for a page with a version, and from one read of its file for an unread page. It writes no version.
It reads before each write, and each write holds at most ``INDEX_WRITE_BYTES`` of text, with a short wait between two
writes, so other writers get the writer between them. One pass runs at a time per store, on the worker
``index_library_text`` starts beside the file watcher.
``kick_text_index`` asks for a pass: once a Save's run, a Look or a project's start listing stops, whether it ended or
failed, and after the watcher keeps a new stamp on an unread page; the worker's start runs one too, which fills the
index of a store that predates it. A kick while a pass runs runs one more pass after it. A pass leaves the unread
pages of a project whose Library folder run goes (``cowork.factory.library_folder_runs.running_project_ids``), and
that run's stop kicks the pass that reads them, so the pass reads none of a Save's files before the Save's run stops.
The worker remembers each unread page whose file a pass couldn't index, with the stamp the page kept, and its later
passes leave the page until that stamp changes.

PostgreSQL has no FTS5 table. There each page still gets its ``LibraryPageTextRow``, with no words, the pass reads
no file, an ``optimize`` does nothing, and search reads the text of each page's head version
(``page_text_matches``).
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import unicodedata
from collections.abc import Sequence
from itertools import groupby
from typing import TYPE_CHECKING, NamedTuple

import sqlalchemy as sa
from sqlalchemy import ColumnElement, and_, func, or_
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, delete, select

from cowork.factory.dialect import contains_text, is_postgresql_uri, on_postgresql
from cowork.factory.models import (
    LIBRARY_TEXT_INDEX_TABLE,
    LibraryPageRow,
    LibraryPageTextRow,
    PageBlobRow,
    PageVersionRow,
)
from cowork.factory.watch_inventory import FileStamp
from cowork.factory.write_path import casefold, read_transaction, write_transaction

if TYPE_CHECKING:
    from cowork.factory.library import PageLocation

logger = logging.getLogger(__name__)

#: The text one write of the pass indexes at most, in bytes, so the pass holds the writer for a short while at a
#: time. A page whose text alone holds more goes in a write of its own.
INDEX_WRITE_BYTES = 4 * 1024 * 1024

#: How long the pass waits between two of its writes, so another writer can take the writer between them.
INDEX_WRITE_PAUSE_SECONDS = 0.01

#: How long the worker waits to run again after another process held the writer through a pass.
BUSY_RETRY_SECONDS = 30.0

#: The word index as SQLAlchemy names it: the rowid, the text, and the hidden column named after the table, which
#: FTS5 matches a query against and reads a command such as ``optimize`` from.
_index = sa.table(
    LIBRARY_TEXT_INDEX_TABLE, sa.column("rowid", sa.Integer), sa.column("body", sa.String),
    sa.column(LIBRARY_TEXT_INDEX_TABLE, sa.String),
)


# --- Upkeep ------------------------------------------------------------------


def drop_page_text(*, session: Session, page_id: str) -> None:
    """Delete the page's words from the index, in the caller's write, so the next pass indexes its text again."""
    session.exec(delete(LibraryPageTextRow).where(col(LibraryPageTextRow.page_id) == page_id))


def replace_page_text(*, session: Session, page_id: str, text: str) -> None:
    """Index ``text`` as the page's current text, in the caller's write, in place of the words it held. PostgreSQL
    has no word index, so there the page gets its row and no words: its search reads the head version instead
    (``page_text_matches``)."""
    drop_page_text(session=session, page_id=page_id)
    row = LibraryPageTextRow(page_id=page_id)
    session.add(row)
    session.flush()
    if on_postgresql(session):
        return
    session.execute(sa.insert(_index).values(rowid=row.id, body=_spaced(text=text)))


def optimize_page_texts(*, db_uri: str) -> None:
    """Merge the word index into one segment, in a write of its own. With ``contentless_delete``, a deleted row's
    words stay in the index's pages until a merge rewrites them, and FTS5's ``optimize`` merges every segment, so
    the words of each page deleted for good leave the index's pages. PostgreSQL has no word index, so nothing
    happens there."""
    if is_postgresql_uri(db_uri):
        return
    with write_transaction(db_uri=db_uri) as session:
        session.execute(sa.insert(_index).values({LIBRARY_TEXT_INDEX_TABLE: "optimize"}))


#: The characters of the Chinese, Japanese and Korean scripts, which set no space between words: Hangul Jamo,
#: the CJK marks 々〆〇, Hiragana and Katakana, Hangul compatibility Jamo, the Katakana extensions, the CJK
#: ideographs with their extension A and compatibility forms, Hangul syllables, halfwidth Katakana, and the
#: ideographs of the supplementary planes.
_UNSPACED = (
    "\u1100-\u11ff\u3005-\u3007\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003134f"
)
_UNSPACED_SCRIPT = re.compile(f"([{_UNSPACED}])")

#: A run of characters that are neither letters nor digits between two characters of those scripts.
_BETWEEN_UNSPACED = re.compile(f"(?<=[{_UNSPACED}])[\\W_]+(?=[{_UNSPACED}])")

#: A private-use character, which ``unicode61`` keeps as a token, that ``_spaced`` sets where punctuation or a line
#: break stands between two characters of those scripts, so no phrase of them spans it. ``_spaced`` and
#: ``_query_text`` read the character as white space wherever a text or a query holds it, so it stands only where
#: ``_spaced`` sets it.
_BREAK = "\U0010fffd"


def _kept_between(match: re.Match[str]) -> str:
    """The characters between two Chinese, Japanese or Korean characters as ``_spaced`` keeps them: as they stand
    when they hold a token or only white space within a line, and as a ``_BREAK`` when they hold punctuation, a
    symbol or a line break."""
    between = match.group()
    if any(_is_token_character(character) for character in between) or (
        between.isspace() and "\n" not in between and "\r" not in between
    ):
        return between
    return f" {_BREAK} "


def _spaced(*, text: str) -> str:
    """``text`` in NFC, with each Chinese, Japanese and Korean character set apart as a word of its own, and a
    ``_BREAK`` where punctuation or a line break stands between two of them (``_kept_between``). ``unicode61``
    splits only at spaces and punctuation, so it reads a run of such text as one token, and a word inside the
    run would match nothing. Apart, a word matches as the phrase of its characters, wherever it stands in a
    run, and never across a ``_BREAK``, so 会議 doesn't match 社会。議論. NFC joins a kana and its voicing mark, and
    Hangul jamo into their syllable, as a query typed in NFC holds them, so a text in NFD, such as a file name
    macOS keeps, matches it. The index and the query both go through here, so a query word that holds the same
    punctuation, such as 会。議, matches it."""
    text = unicodedata.normalize("NFC", text).replace(_BREAK, " ")
    return _UNSPACED_SCRIPT.sub(r" \1 ", _BETWEEN_UNSPACED.sub(_kept_between, text))


# --- Search ------------------------------------------------------------------


def _is_token_character(character: str) -> bool:
    """Whether ``unicode61`` keeps ``character`` in a token: a letter, a number, a mark or a private-use
    character. Every other character, such as ``+`` or ``-``, separates tokens."""
    category = unicodedata.category(character)
    return category[0] in "LNM" or category == "Co"


def _query_text(*, q: str) -> str:
    """``q`` with each control character and each ``_BREAK`` read as white space. FTS5 ends a query's text at a
    NUL, so a NUL inside a quoted word would leave the quote open, and a ``_BREAK`` stands only where ``_spaced``
    sets it."""
    return "".join(
        " " if character == _BREAK or unicodedata.category(character) == "Cc" else character for character in q
    )


def _match_expression(*, q: str) -> str:
    """``q`` as an FTS5 query: each of its words, split at white space and at control characters
    (``_query_text``), as a quoted phrase, all of them required. A word that ends in a token character may end in
    a word's start; one that ends past its last token, such as ``C++``, matches its tokens whole, so ``C++`` finds
    a page that says C and not one that says cat. Within quotes FTS5 reads every character as text, a doubled
    quote as a quote, so an operator such as ``OR``, ``NEAR(`` or ``body:x`` is text too. A word that holds no
    token, such as ``--``, matches nothing alone and is ignored beside others."""
    phrases = []
    for word in _query_text(q=q).split():
        phrase = '"' + _spaced(text=word).replace('"', '""') + '"'
        phrases.append(phrase + "*" if _is_token_character(word[-1]) else phrase)
    return " ".join(phrases)


def folded_needle(*, session: Session, text: str) -> str:
    """``text`` folded as ``contains`` folds a column on the session's database: in NFC and case folded on SQLite
    (``cowork.factory.write_path.casefold``), and in NFC and lowered on PostgreSQL, whose ``lower()`` folds the
    column. ``casefold`` would turn ß into ss, which ``lower()`` leaves in the column, so a needle folded that way
    would miss it."""
    if on_postgresql(session):
        return unicodedata.normalize("NFC", text).lower()
    return casefold(text)


def contains(*, session: Session, field: ColumnElement, needle: str) -> ColumnElement[bool]:
    """Whether ``field``, folded as the session's database folds a column (``dialect.folded``), holds ``needle``
    anywhere; a NULL holds nothing. The caller folds ``needle`` the same way first (``folded_needle``). ``instr``
    and ``strpos`` read LIKE's wildcard characters as text. PostgreSQL's text holds no NUL, so a needle that holds
    one matches nothing there, and is never sent."""
    if on_postgresql(session) and "\x00" in needle:
        return sa.false()
    return contains_text(session, field, needle)


def _head_text_holds(*, session: Session, needles: Sequence[str]) -> ColumnElement[bool]:
    """Whether the ``library_pages`` row's head version holds each of ``needles``, folded the same way, anywhere
    (``contains``); a page with no version holds nothing. SQLite reads the stored bytes as text by a cast.
    PostgreSQL decodes them from UTF-8, since its cast of a ``bytea`` gives the bytes in hex."""
    page = LibraryPageRow.__table__.c
    if on_postgresql(session):
        body = func.convert_from(PageBlobRow.body, sa.literal_column("'UTF8'"), type_=sa.String)
    else:
        body = sa.cast(PageBlobRow.body, sa.String)
    return sa.exists().where(
        col(PageVersionRow.page_id) == page.page_id, col(PageVersionRow.version) == page.head_version,
        col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
        *(contains(session=session, field=body, needle=needle) for needle in needles),
    )


def page_text_matches(*, session: Session, q: str) -> ColumnElement[bool]:
    """Whether a ``library_pages`` row matches the search ``q``, which holds a character other than white space:
    its title holds ``q``, in NFC and case folded, anywhere (``contains``), or its current text in the word index
    holds each of ``q``'s words, whole or as a word's start, and a Chinese, Japanese or Korean word anywhere
    (``_spaced``). The index composes the query as it composes the text, and folds case and diacritics itself, so
    it takes ``q`` as typed. A page with no version matches by its title, and by its file's words once the pass has
    indexed them.

    A ``q`` with no token at all, such as ``->``, holds nothing the index keeps, so it matches the text of a
    page's head version, in NFC and case folded, anywhere instead; a page with no version then matches by its
    title alone. The Library list's ``q`` and the search box's pages both match through here.

    PostgreSQL has no word index. There a ``q`` with a token matches the text of a page's head version when it
    holds each of ``q``'s runs of token characters, the words the index would keep, folded (``folded_needle``),
    anywhere. It folds no diacritics and matches inside a word, as the index does not. A ``q`` with none
    matches as on SQLite. A page with no version matches by its title alone, since PostgreSQL keeps no words of a
    file."""
    page = LibraryPageRow.__table__.c
    needle = folded_needle(session=session, text=q.strip())
    has_token = any(_is_token_character(character) for character in _query_text(q=q))
    if has_token and on_postgresql(session):
        words = ["".join(run) for is_token, run in groupby(_query_text(q=q), key=_is_token_character) if is_token]
        text = _head_text_holds(session=session, needles=[folded_needle(session=session, text=word) for word in words])
    elif has_token:
        text = page.page_id.in_(select(LibraryPageTextRow.page_id).where(col(LibraryPageTextRow.id).in_(
            select(_index.c.rowid).where(_index.c[LIBRARY_TEXT_INDEX_TABLE].match(_match_expression(q=q)))
        )))
    else:
        text = _head_text_holds(session=session, needles=[needle])
    return or_(contains(session=session, field=page.title, needle=needle), text)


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


def index_page_texts(
    *, db_uri: str, stop: threading.Event | None = None, failed: dict[str, FileStamp | None] | None = None,
) -> int:
    """One pass: index each page that has no row in the word index, and answer how many it indexed. A page with
    a version first, from its stored head, then each unread page from its file. ``stop`` ends the pass between
    two writes, or between two reads. ``failed`` holds, by page id, the stamp each unread page kept when an earlier
    pass couldn't index its file: the pass leaves such a page while it keeps that stamp, and adds each page it can't
    index. Raises what a write raises, such as SQLite's busy error. On PostgreSQL the pass reads no file, since
    PostgreSQL keeps no words of one (``page_text_matches``)."""
    stop = threading.Event() if stop is None else stop
    failed = {} if failed is None else failed
    indexed = _index_versioned_pages(db_uri=db_uri, stop=stop)
    if is_postgresql_uri(db_uri):
        return indexed
    return indexed + _index_unread_files(db_uri=db_uri, stop=stop, failed=failed)


def _no_text_row() -> ColumnElement[bool]:
    return ~sa.exists().where(col(LibraryPageTextRow.page_id) == col(LibraryPageRow.page_id))


def _has_text_row(*, session: Session, page_id: str) -> bool:
    return session.exec(select(LibraryPageTextRow.id).where(
        col(LibraryPageTextRow.page_id) == page_id,
    )).first() is not None


class _HeadText(NamedTuple):
    """A page's stored head as the pass read it: its version and its text."""

    page_id: str
    version: int
    text: str


def _index_versioned_pages(*, db_uri: str, stop: threading.Event) -> int:
    """Index each page with a version and no row from its stored head, in page id order: each batch of heads in a
    read (``_read_heads``), then their rows in a write of their own (``_keep_heads``). Each batch starts past the
    last page of the one before, so the pass ends. No file is read."""
    indexed = 0
    after = ""
    while not stop.is_set():
        heads = _read_heads(db_uri=db_uri, after=after)
        if not heads:
            break
        indexed += _keep_heads(db_uri=db_uri, heads=heads)
        after = heads[-1].page_id
        stop.wait(INDEX_WRITE_PAUSE_SECONDS)
    return indexed


def _read_heads(*, db_uri: str, after: str) -> list[_HeadText]:
    """In one read, the stored heads of the pages past ``after`` in page id order that have a version and no row,
    up to ``INDEX_WRITE_BYTES`` of text, or the first head alone when it holds more."""
    from cowork.factory.library import _markdown

    heads: list[_HeadText] = []
    size = 0
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            select(LibraryPageRow.page_id, LibraryPageRow.head_version, PageBlobRow.body)
            .join(PageVersionRow, and_(
                col(PageVersionRow.page_id) == col(LibraryPageRow.page_id),
                col(PageVersionRow.version) == col(LibraryPageRow.head_version),
            ))
            .join(PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256))
            .where(col(LibraryPageRow.page_id) > after, _no_text_row())
            .order_by(LibraryPageRow.page_id)
        )
        # The rows come one at a time, so the read loads one head past the limit at most.
        for page_id, version, body in rows:
            if heads and size + len(body) > INDEX_WRITE_BYTES:
                break
            heads.append(_HeadText(page_id=page_id, version=version, text=_markdown(body=body)))
            size += len(body)
        rows.close()
    return heads


def _keep_heads(*, db_uri: str, heads: Sequence[_HeadText]) -> int:
    """Index each head in one write, for a page whose head is still the version read and that still has no row.
    A page whose head moved got the new head's words in that head's own write
    (``cowork.factory.library._save_version``), and a page deleted since has none to keep."""
    indexed = 0
    with write_transaction(db_uri=db_uri) as session:
        for head in heads:
            page = session.get(LibraryPageRow, head.page_id)
            if page is None or page.head_version != head.version:
                continue
            if _has_text_row(session=session, page_id=head.page_id):
                continue
            replace_page_text(session=session, page_id=head.page_id, text=head.text)
            indexed += 1
    return indexed


class _UnreadPage(NamedTuple):
    """An unread page whose file the pass reads, where the file lives, and the stamp the page kept when the pass
    chose it (``seen``), or None for a page that kept none."""

    page_id: str
    project_id: str
    location: PageLocation
    seen: FileStamp | None


def _index_unread_files(*, db_uri: str, stop: threading.Event, failed: dict[str, FileStamp | None]) -> int:
    """Index each unread page with no row from one read of its file, newest first (``_unread_pages``). The reads
    run with no lock, and their rows go in writes after them, each of at most ``INDEX_WRITE_BYTES`` of text, or of
    one page's text alone when it holds more. A page is left for a later pass while its project's Library folder
    run goes, checked before each read. A page whose read finds no text, a file that changed while it was read, is
    gone, can't be read or isn't UTF-8, goes into ``failed`` with the stamp the page kept."""
    from cowork.factory.library_folder_runs import running_project_ids

    indexed = 0
    reads: list[_UnreadText] = []
    size = 0
    for page in _unread_pages(db_uri=db_uri, failed=failed):
        if stop.is_set():
            break
        if page.project_id in running_project_ids(db_uri=db_uri):
            continue
        read = _read_unread_file(page_id=page.page_id, location=page.location)
        if read is None:
            failed[page.page_id] = page.seen
            continue
        if reads and size + read.stamp.size > INDEX_WRITE_BYTES:
            indexed += _keep_unread_texts(db_uri=db_uri, reads=reads)
            reads, size = [], 0
            stop.wait(INDEX_WRITE_PAUSE_SECONDS)
        reads.append(_UnreadText(page_id=page.page_id, text=read.text, stamp=read.stamp, seen=page.seen))
        # The stamp is the file's as the read found it, so its size is the bytes read.
        size += read.stamp.size
    if reads:
        indexed += _keep_unread_texts(db_uri=db_uri, reads=reads)
    return indexed


def _unread_pages(*, db_uri: str, failed: dict[str, FileStamp | None]) -> list[_UnreadPage]:
    """Each page with no version and no row whose file the pass reads, newest first, placed once by the Library
    folders read in the same transaction, with one warning for the pages no Library folder holds
    (``_placed_pages``), each of which goes into ``failed`` with the stamp it keeps. It leaves a page whose stamp
    names something that holds no text to read (no file, a link, a file over the size limit), a page that keeps
    the stamp ``failed`` holds for it, and each page of a project whose own Library folder isn't there, as on a
    drive the person unplugged (``_own_folder_is_away``): its file is out of reach, so the pass after the folder is
    back reads it."""
    from cowork.factory.library import (
        _own_folder_is_away,
        _placed_pages,
        _unread_file_state,
        library_roots,
        stored_file_stamp,
    )

    with read_transaction(db_uri=db_uri) as session:
        roots = library_roots(session=session, db_uri=db_uri)
        rows = session.exec(
            select(LibraryPageRow)
            .where(col(LibraryPageRow.head_version) == 0, _no_text_row())
            .order_by(col(LibraryPageRow.updated_at).desc(), LibraryPageRow.page_id)
        ).all()
        seen = {page.page_id: stored_file_stamp(page=page) for page in rows}
        pages = [
            page for page in rows
            if not (page.page_id in failed and failed[page.page_id] == seen[page.page_id])
            and (seen[page.page_id] is None or _unread_file_state(stamp=seen[page.page_id]) == "unchanged")
        ]
        placed = _placed_pages(roots=roots, pages=pages, event="factory_library_text_index_unplaced")
    placed_ids = {page.page_id for page, _ in placed}
    for page in pages:
        if page.page_id not in placed_ids:
            failed[page.page_id] = seen[page.page_id]
    away = {project_id for project_id in {page.project_id for page, _ in placed} if _own_folder_is_away(
        roots=roots, project_id=project_id,
    )}
    return [
        _UnreadPage(page_id=page.page_id, project_id=page.project_id, location=location, seen=seen[page.page_id])
        for page, location in placed if page.project_id not in away
    ]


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
    """Index each read in one write, for a page still unread and with no row, whose stamp is still the one the pass
    chose it with or the one its read took. The page keeps the stamp its read took, so a later stamp of another
    file state deletes the row again (``store_file_stamp``).

    Any other stamp is one the watcher or the start check kept after the pass chose the page, of a file the read
    may predate, so the page is left without words: the watcher kicks a pass that reads the file again
    (``cowork.factory.library._follow_unread_file``), and the start check runs before the worker's first pass."""
    from cowork.factory.library import store_file_stamp, stored_file_stamp

    indexed = 0
    with write_transaction(db_uri=db_uri) as session:
        for read in reads:
            page = session.get(LibraryPageRow, read.page_id)
            if page is None or page.head_version != 0:
                continue
            if _has_text_row(session=session, page_id=read.page_id):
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
    """The store's index worker: it runs a pass each time it is kicked, one at a time, and an ``optimize`` after
    the pass when a kick asks for one (``optimize_page_texts``). ``failed`` holds, by page id, the stamp each unread
    page kept when a pass couldn't index its file, so the later passes leave the page until that stamp changes."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.kick = threading.Event()
        self.optimize = threading.Event()
        self.done = threading.Event()
        self.failed: dict[str, FileStamp | None] = {}

    def run(self) -> None:
        from cowork.factory.library import _sqlite_busy

        while not self.done.is_set():
            self.kick.wait()
            if self.done.is_set():
                return
            # Cleared before the pass, so a kick during it runs one more pass after it.
            self.kick.clear()
            # Cleared only once seen, so an ask that comes after the check stays set for the next pass.
            optimize = self.optimize.is_set()
            if optimize:
                self.optimize.clear()
            try:
                indexed = index_page_texts(db_uri=self.db_uri, stop=self.done, failed=self.failed)
                if optimize:
                    optimize_page_texts(db_uri=self.db_uri)
            except Exception as error:
                if optimize:
                    self.optimize.set()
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


def kick_text_index(*, db_uri: str, optimize: bool = False) -> None:
    """Ask the store's index worker for a pass, and with ``optimize`` for an FTS5 ``optimize`` after it
    (``optimize_page_texts``), as a delete for good does. Nothing happens while no worker runs, as in a process
    that serves no Factory store; the worker's start runs a pass of its own."""
    with _active_lock:
        indexer = _active.get(db_uri)
    if indexer is not None:
        if optimize:
            indexer.optimize.set()
        indexer.kick.set()


async def index_library_text(*, db_uri: str) -> None:
    """Run the store's index worker on a thread until the task is cancelled, starting with a pass. A cancel stops
    the pass between two writes or two reads, and waits for it."""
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
