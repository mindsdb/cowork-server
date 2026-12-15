"""Keep Library history in the store and publish its current Markdown files."""

import errno
import hashlib
import logging
import os
import shutil
import sqlite3
import stat
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, String, and_, case, cast, func, or_
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import Select

from cowork.common.paths import (
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    is_child_name,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.migration_backup import failure_reason
from cowork.db.session import sqlite_database_file
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import Harness, ReportWritten, ReportWrittenData, ResumeCardWritten, ResumeCardWrittenData
from cowork.factory.library_contracts import (
    ANALYSIS_KINDS,
    AUTO_LOG_INTRO,
    AUTO_LOG_VALUE_MAX_CHARS,
    DELETABLE_KINDS,
    LOG_ENTRY_MAX_CHARS,
    LOG_HEADING,
    PAGE_KINDS,
    PROJECT_NOTE_KINDS,
    PROJECT_PAGE_TEMPLATES,
    LibraryPage,
    PageActor,
    PageDetail,
    PageFileState,
    PageListItem,
    PageVersion,
    PageVersionDetail,
    PageWriteResult,
    description_markdown,
    initial_path,
    one_line_summary,
    summary_line,
)
from cowork.factory.findings_asks import sync_page_asks_in_transaction, withdraw_page_asks_in_transaction
from cowork.factory.findings_section import read_needs_your_word, with_answer
from cowork.factory.library_listing import listed
from cowork.factory.library_update import granted_page, granted_read
from cowork.factory.mail import write_notice_in_transaction
from cowork.factory.measurement_contracts import EventSource
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactorySessionRow,
    FactoryWorkItemMember,
    FactoryWorkItemRow,
    LibraryPageRow,
    LibrarySourceRequestRow,
    PageBlobRow,
    PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.records import record_page_answer_in_transaction
from cowork.factory.session_launches import active_agent_launch_in_transaction
from cowork.factory.session_rows import agents_row_name
from cowork.factory.source_page_body import inline_text
from cowork.factory.tray_joins import answer_sends_with_outside_edit, answer_sends_with_version
from cowork.factory.watched_files import NamedFileSnapshot, is_link, named_folder, read_named_file_snapshot
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction
from cowork.models.project import Project
from cowork.services.projects import display_label

logger = logging.getLogger(__name__)

#: The Versions panel's summary of a version that writes an Inbox answer back under its item.
ANSWER_WRITTEN_BACK_SUMMARY = "Answer written back"


class SavedVersion(NamedTuple):
    #: The version this save stored. A writer's save that crossed an Inbox answer is followed by the answer's version.
    version: int
    #: Whether the save changed the read model with no event: an ask kept at its item's new line, or an answer
    #: written back.
    moved: bool


class LibraryError(ValueError):
    def __init__(self, code: str, **details: object) -> None:
        super().__init__(code)
        self.code = code
        self.details = details


def _encoded(*, markdown: str) -> bytes:
    """A body's UTF-8 bytes, a byte order mark and CRLF line endings kept as
    given. Text UTF-8 can't encode, such as a lone surrogate, refuses with
    ``invalid_argument``."""
    try:
        return markdown.encode("utf-8")
    except UnicodeEncodeError as error:
        raise LibraryError("invalid_argument") from error


def _body_bytes(*, markdown: str) -> bytes:
    body = _encoded(markdown=markdown)
    if len(body) > LIBRARY_MAX_BODY_BYTES:
        raise LibraryError("invalid_argument")
    return body


def _original_request(*, asked: str | None) -> str | None:
    """Keep the user's exact wording when the request contains text."""
    return asked if asked and not asked.isspace() else None


def _new_page(
    *, owner_user_id: str, project_id: str, work_item_id: str | None, title: str, kind: str, at: datetime,
    writer_session_id: str | None = None, writer_flow_agent: FlowAgent | None = None,
) -> LibraryPageRow:
    if not is_child_name(project_id):
        raise LibraryError("invalid_argument")
    page_id = f"pg_{uuid4().hex}"
    return LibraryPageRow(
        page_id=page_id, owner_user_id=owner_user_id, project_id=project_id, kind=kind, title=title,
        path=initial_path(title=title, kind=kind, day=at.date(), page_id=page_id), writer_session_id=writer_session_id,
        writer_flow_agent=writer_flow_agent, work_item_id=work_item_id, head_version=0, pending_version=None,
        created_at=at, updated_at=at,
    )


def save_body_blob(*, session: Session, body: bytes) -> str:
    digest = hashlib.sha256(body).hexdigest()
    if session.exec(select(PageBlobRow.sha256).where(PageBlobRow.sha256 == digest)).first() is None:
        session.add(PageBlobRow(sha256=digest, body=body))
    return digest


def _save_version(
    *, session: Session, page: LibraryPageRow, body: bytes, actor: PageActor,
    base_version: int | None, at: datetime, restored_from: int | None = None, summary: str | None = None,
    save_id: str | None = None, writer_save: bool = False, keep_read: bool = False,
) -> SavedVersion:
    """Store ``body`` as the page's new head.

    A findings page's asks follow the new head in the same write
    (``cowork.factory.findings_asks``). ``writer_save`` marks a save whose
    base can be older than an Inbox answer it then drops: a writer's
    ``library_write``, or the user's save from the editor. When such a save
    dropped an answer that came after its base version, the answer is
    written back under its item as one more version, by the user, so the
    page's head is then that version, and the answer's ask records it.

    A session's save marks the page unread, unless ``keep_read`` keeps its
    read mark as it was, as the coordinator's saves of the project's pages do.
    """
    digest = save_body_blob(session=session, body=body)
    page.head_version += 1
    page.updated_at = at
    page.pending_version = page.head_version
    if actor.kind == "session" and restored_from is None and not keep_read:
        page.read_at = None
    session.add(page)
    # Make the parent keys visible before inserting the version's two foreign keys.
    session.flush()
    session.add(PageVersionRow(
        page_id=page.page_id, version=page.head_version, sha256=digest, actor=actor.model_dump(),
        base_version=base_version, created_at=at, restored_from=restored_from, summary=summary, save_id=save_id,
    ))
    version = page.head_version
    markdown = _markdown(body=body)
    synced = sync_page_asks_in_transaction(
        session=session, page=page, markdown=markdown, crossing_base=base_version if writer_save else None,
    )
    if not synced.crossed:
        return SavedVersion(version=version, moved=synced.moved)
    # From the bottom up, so each insert leaves the lines above it in place.
    for answer in sorted(synced.crossed, key=lambda answer: answer.item.line, reverse=True):
        assert answer.ask.answer_text is not None
        markdown = with_answer(markdown, item_line=answer.item.line, text=answer.ask.answer_text)
    written_back = _save_version(
        session=session, page=page, body=_body_bytes(markdown=markdown),
        actor=PageActor(kind="user", id=page.owner_user_id), base_version=version, at=at,
        summary=ANSWER_WRITTEN_BACK_SUMMARY,
    )
    for answer in synced.crossed:
        # The newest version that wrote the answer, so a later save based before it crosses the answer too.
        answer.ask.answer_version = written_back.version
        session.add(answer.ask)
    return SavedVersion(version=version, moved=True)


def create_work_item_note(*, session: Session, row: FactoryWorkItemRow, text: str | None) -> str:
    """Add the description inside the item's own create transaction."""
    markdown = text if text is not None else description_markdown(title=row.title, urls=(source["url"] for source in row.sources))
    body = _body_bytes(markdown=markdown)
    page = _new_page(
        owner_user_id=row.owner_user_id, project_id=row.project_id, work_item_id=row.id,
        title=row.title, kind="note", at=row.created_at,
    )
    _save_version(
        session=session, page=page, body=body, actor=PageActor(kind="user", id=row.owner_user_id),
        base_version=None, at=row.created_at,
    )
    row.notes_page_id = page.page_id
    return page.page_id


def save_note_text_in_transaction(
    *, session: Session, owner_user_id: str, page_id: str, markdown: str, base_version: int | None,
) -> int | None:
    """Save ``markdown`` as the owner's work item note's new head, by the user, in the caller's write, as a save
    from the window's editor writes it (``_save_as_user``). ``base_version`` is the note version the text was read
    at, and None bases it on the head. A base older than the head lands on top of the newer version and keeps its
    base, as a window save with that base does, so the newer edit stays in the note's versions.

    Returns the new version, or None when the text is the head's or, with an older base, that base's own, since
    the person then changed nothing. The caller publishes the pending version after its commit. Raises
    ``LibraryError`` with a code in ``work_item_contracts.TODO_NOTE_REFUSALS``: ``invalid_argument`` for a base the
    note doesn't have, and the file refusals of ``_keep_outside_edit_before_save``."""
    page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
    base = page.head_version if base_version is None else base_version
    body = _body_bytes(markdown=markdown)
    if body == _head_body(session=session, page=page):
        return None
    if 1 <= base < page.head_version and body == _version_body(session=session, page_id=page.page_id, version=base):
        return None
    return _save_as_user(
        session=session, owner_user_id=owner_user_id, page=page, body=body, base_version=base,
    ).version


def delete_work_item_note_in_transaction(*, session: Session, page: LibraryPageRow) -> None:
    """Delete a work item's note for good with its work item, in the caller's write: its file, its versions, its row
    and each of its blobs that no other version names. A file the delete can't remove refuses with
    ``page_file_unwritable``, and the caller's write keeps every row."""
    from cowork.factory.library_purge import delete_page

    try:
        delete_page(session=session, directory=_transaction_library_directory(session), page=page)
    except OSError as error:
        raise LibraryError("page_file_unwritable") from error


def create_project_pages_in_transaction(
    *, session: Session, owner_user_id: str, project_id: str, project_label: str, at: datetime,
) -> list[str]:
    """Add each of the project's README, Context, State and Log pages it
    lacks, from ``PROJECT_PAGE_TEMPLATES``, at version 1 by the user and with
    no writer, in the caller's write. A kind the project already has a page
    of, listed or archived, gets none, so a second call adds nothing.

    Returns the new pages' ids in ``PROJECT_NOTE_KINDS`` order. Each waits
    behind its pending marker until the caller publishes it once the write
    commits (``publish_new_pages``).
    """
    held = set(session.exec(select(LibraryPageRow.kind).where(
        LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id,
        col(LibraryPageRow.kind).in_(PROJECT_NOTE_KINDS),
    )).all())
    created: list[str] = []
    for kind in PROJECT_NOTE_KINDS:
        if kind in held:
            continue
        template = PROJECT_PAGE_TEMPLATES[kind]
        page = _new_page(
            owner_user_id=owner_user_id, project_id=project_id, work_item_id=None, title=template.title, kind=kind,
            at=at, writer_session_id=None, writer_flow_agent=None,
        )
        _save_version(
            session=session, page=page, body=_body_bytes(markdown=template.first_body(label=project_label)),
            actor=PageActor(kind="user", id=owner_user_id), base_version=None, at=at,
        )
        created.append(page.page_id)
    return created


def _project_page(*, session: Session, owner_user_id: str, project_id: str, kind: str) -> LibraryPageRow | None:
    """The project's page of ``kind``: its one listed page of that kind for the owner and project."""
    return session.exec(select(LibraryPageRow).where(
        LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id,
        LibraryPageRow.kind == kind, listed(),
    ).order_by(col(LibraryPageRow.created_at), LibraryPageRow.page_id)).first()


def _is_current_coordinator(*, session: Session, owner_user_id: str, project_id: str, session_id: str) -> bool:
    """Whether ``session_id`` is the project's current coordinator: the session of its newest open coordinator
    launch. Only that session reads and writes the project's Context, State and Log."""
    current = active_agent_launch_in_transaction(
        session=session, user_id=owner_user_id, project_id=project_id, flow_agent="coordinator",
    )
    return current is not None and current.session_id == session_id


def _with_log_entry(*, body: str, entry: str, stamp: str, under: str) -> str:
    """``body`` with ``entry`` added as a log's newest entry, ``**stamp** · entry``
    and a blank line. It goes right under the first line that is exactly
    ``under``, a line the sidecar writes, with one blank line between them, so
    the entries read newest first; with no such line, at the very top. A byte
    order mark an editor put first stays first. ``entry`` is one line, so
    nothing in it is a line of the page on its own."""
    block = f"**{stamp}** · {entry}\n\n"
    bom = "\ufeff" if body.startswith("\ufeff") else ""
    body = body.removeprefix(bom)
    lines = body.split("\n")
    for index, line in enumerate(lines):
        if line.removesuffix("\r") != under:
            continue
        rest = lines[index + 1:]
        # The blank line under the heading stays one blank line.
        if len(rest) > 1 and rest[0].removesuffix("\r") == "":
            rest = rest[1:]
        return bom + "\n".join(lines[:index + 1]) + "\n\n" + block + "\n".join(rest)
    return bom + block + body


#: The largest integer SQLite stores, so no stored version number is larger.
_MAX_STORED_VERSION = 2**63 - 1


def page_summary_lines(*, session: Session, page_ids: Collection[str]) -> dict[str, str]:
    """Each page's summary line from its head version (``summary_line``), by page ID, in one read; a page that is
    gone has no entry."""
    rows = session.exec(
        select(LibraryPageRow.page_id, LibraryPageRow.title, PageBlobRow.body)
        .outerjoin(PageVersionRow, and_(
            col(PageVersionRow.page_id) == col(LibraryPageRow.page_id),
            col(PageVersionRow.version) == col(LibraryPageRow.head_version),
        ))
        .outerjoin(PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256))
        .where(col(LibraryPageRow.page_id).in_(page_ids))
    ).all()
    return {
        page_id: summary_line(markdown=_markdown(body=body) if body is not None else "", title=title)
        for page_id, title, body in rows
    }


def page_summary_line(*, session: Session, page_id: str) -> str | None:
    """The page's summary line from its head version (``summary_line``), or None when the page is gone."""
    return page_summary_lines(session=session, page_ids=[page_id]).get(page_id)


def _is_version_number(*, version: int) -> bool:
    return 1 <= version <= _MAX_STORED_VERSION


def _version_body(*, session: Session, page_id: str, version: int) -> bytes | None:
    """A stored version's body, or None when the page has no such version."""
    return session.exec(
        select(PageBlobRow.body).join(PageVersionRow, col(PageVersionRow.sha256) == col(PageBlobRow.sha256))
        .where(PageVersionRow.page_id == page_id, PageVersionRow.version == version)
    ).one_or_none()


def _head_body(*, session: Session, page: LibraryPageRow) -> bytes:
    body = _version_body(session=session, page_id=page.page_id, version=page.head_version)
    if body is None:
        raise LookupError(f"Library page {page.page_id} has no stored body for its head, version {page.head_version}")
    return body


def _markdown(*, body: bytes) -> str:
    """A stored body as text. A version kept before the outside-change check
    refused bytes that aren't UTF-8 may hold some, which read as replacement
    characters."""
    return body.decode("utf-8", errors="replace")


def _is_text(*, body: bytes) -> bool:
    """Whether a page file's bytes are valid UTF-8, the only text a version keeps."""
    try:
        body.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _database_file(*, db_uri: str) -> Path:
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        raise ValueError("a Library requires a database file")
    return database


def _library_directory(*, db_uri: str) -> Path:
    database = _database_file(db_uri=db_uri)
    return get_app_settings().library_dir or database.parent / "library"


def _transaction_library_directory(session: Session) -> Path:
    """The Library configured for the store that supplied this transaction's page rows."""
    return _library_directory(db_uri=str(session.get_bind().url))


class _PageFile(NamedTuple):
    """Where a page's file lives, read from its row while a session holds it."""

    project_id: str
    kind: str
    name: str

    def path(self, *, directory: Path) -> Path:
        return directory.joinpath(*self)


def _page_file(*, page: LibraryPageRow) -> _PageFile:
    if page.kind == "resume":
        # The registered filename preserves the original title's slug even after a display rename.
        # Rebuild the canonical file for this page's own kind, creation day and ID.
        try:
            page_id = f"pg_{UUID(hex=page.page_id.removeprefix('pg_')).hex}"
        except (ValueError, AttributeError) as error:
            raise LibraryError("page_file_unreadable") from error
        day = page.created_at.date()
        slug = page.path.removeprefix(f"resume/{day}-").removesuffix(f"-{page_id}.md")
        path = initial_path(kind="resume", title=slug, day=day, page_id=page_id)
        if page_id != page.page_id or path != page.path:
            raise LibraryError("page_file_unreadable")
        parts = path.split("/")
    else:
        parts = PurePosixPath(page.path).parts
    if (len(parts) != 2 or parts[0] != page.kind or page.kind not in PAGE_KINDS
            or not all(is_child_name(name) for name in (page.project_id, *parts))):
        raise ValueError("invalid stored Library file path")
    # The check above already holds every part to one bare name, so ``basename``
    # changes nothing. It is here because Snyk counts a returned path leaf as a
    # sanitizer and does not count a check that refuses.
    return _PageFile(
        project_id=os.path.basename(page.project_id), kind=os.path.basename(page.kind), name=os.path.basename(parts[1]),
    )


def page_watch_targets(*, db_uri: str) -> dict[Path, str]:
    """The registered page files, including pending writes, without reading the filesystem."""
    directory = _library_directory(db_uri=db_uri).expanduser().absolute()
    with read_transaction(db_uri=db_uri) as session:
        return {
            _page_file(page=page).path(directory=directory): page.page_id
            for page in session.exec(select(LibraryPageRow).where(listed()))
        }


@contextmanager
def _project_folder(
    *, directory: Path, project_id: str, create: bool, names: tuple[str, ...] = ()
) -> Iterator[PinnedDir]:
    """A project's Library folder, or the folder *names* lead to below it."""
    directory = directory.expanduser().absolute()
    if create:
        directory.parent.mkdir(parents=True, exist_ok=True)
    parents = (directory.name,) if directory.name else ()
    with named_folder(
        base=directory.parent, parts=(*parents, project_id, *names), create=create, host_root=bool(parents),
    ) as folder:
        yield folder


@contextmanager
def _page_folder(*, directory: Path, file: _PageFile, create: bool) -> Iterator[PinnedDir]:
    with _project_folder(
        directory=directory, project_id=file.project_id, create=create, names=(file.kind,)
    ) as folder:
        yield folder


def _publish_file(*, directory: Path, page: LibraryPageRow, body: bytes) -> None:
    file = _page_file(page=page)
    with _page_folder(directory=directory, file=file, create=True) as folder:
        dir_atomic_write(folder, file.name, content=body)


_ABSENT_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR})
_NoFileBody = Literal["missing", "link", "too_large"]

#: The page file's bytes, or why there are none.
_FileRead = bytes | _NoFileBody


def _page_snapshot(*, directory: Path, file: _PageFile) -> NamedFileSnapshot:
    directory = directory.expanduser().absolute()
    parents = (directory.name,) if directory.name else ()
    return read_named_file_snapshot(
        base=directory.parent, parts=(*parents, *file), limit=LIBRARY_MAX_BODY_BYTES, host_root=bool(parents),
    )


def _read_page_file(*, directory: Path, file: _PageFile) -> _FileRead:
    read = _page_snapshot(directory=directory, file=file).body
    return "missing" if read == "not_regular" else read


class _ListedFile(NamedTuple):
    """A listed page and where its file lives."""

    page_id: str
    file: _PageFile


def _file_states(*, directory: Path, pages: Sequence[LibraryPageRow]) -> dict[str, Literal["missing", "link"]]:
    """List missing or linked page paths with one safe lookup per registered name.

    Each ``(project, kind)`` folder is opened once, following no link, and
    each name in it gets one ``lstat``. An error outside ``_ABSENT_ERRNOS``,
    on the folder or on a name, leaves its pages unchecked rather than
    missing, since their open reads the file and names what stopped it. One
    warning counts the pages left unchecked.
    """
    folders: dict[tuple[str, str], list[_ListedFile]] = {}
    for page in pages:
        file = _page_file(page=page)
        folders.setdefault((file.project_id, file.kind), []).append(_ListedFile(page_id=page.page_id, file=file))
    states: dict[str, Literal["missing", "link"]] = {}
    unchecked = 0
    first_error: OSError | None = None
    for files in folders.values():
        try:
            # Every file in the group sits in this one folder.
            with _page_folder(directory=directory, file=files[0].file, create=False) as folder:
                for listed_file in files:
                    try:
                        info = dir_lstat(folder, listed_file.file.name)
                        if is_link(info=info):
                            states[listed_file.page_id] = "link"
                        elif not stat.S_ISREG(info.st_mode):
                            states[listed_file.page_id] = "missing"
                    except OSError as error:
                        if error.errno in _ABSENT_ERRNOS:
                            states[listed_file.page_id] = "missing"
                        else:
                            unchecked += 1
                            first_error = first_error or error
        except OSError as error:
            # The folder couldn't be opened. When it isn't there, no page in it has a file.
            if error.errno == errno.ELOOP or error.errno in _ABSENT_ERRNOS:
                for listed_file in files:
                    states[listed_file.page_id] = "link" if error.errno == errno.ELOOP else "missing"
            else:
                unchecked += len(files)
                first_error = first_error or error
    if first_error is not None:
        logger.warning(
            "Could not check whether some Library page files exist",
            extra={
                "event": "factory_library_list_stat", "unchecked_pages": unchecked,
                "error_class": type(first_error).__name__,
            },
        )
    return states


def _head_sha256(*, session: Session, page: LibraryPageRow) -> str:
    return session.exec(
        select(PageVersionRow.sha256)
        .where(PageVersionRow.page_id == page.page_id, PageVersionRow.version == page.head_version)
    ).one()


def _head_actor(*, session: Session, page: LibraryPageRow) -> PageActor:
    actor = session.exec(
        select(PageVersionRow.actor)
        .where(PageVersionRow.page_id == page.page_id, PageVersionRow.version == page.head_version)
    ).one()
    return PageActor.model_validate(actor)


def _written_by_cowork(*, session: Session, page: LibraryPageRow, body: bytes) -> bool:
    """Whether the page's file holds a body Cowork wrote there.

    With no pending write, that is the head's body. While a pending write
    waits, a crash between its commit and its rename leaves the file holding
    an earlier version's body, so any stored version of the page counts.
    """
    digest = hashlib.sha256(body).hexdigest()
    if page.pending_version is None:
        return digest == _head_sha256(session=session, page=page)
    stored = select(PageVersionRow.version).where(PageVersionRow.page_id == page.page_id, PageVersionRow.sha256 == digest)
    return session.exec(stored.limit(1)).first() is not None


OutsideCheck = Literal["unchanged", "kept", "missing", "link", "too_large", "not_text", "pending"]


def _outside_actor(*, session: Session, owner_user_id: str, project_id: str) -> PageActor:
    working = session.exec(select(
        FactorySessionRow.session_id, col(FactorySessionRow.projection)["name"].as_string(),
    ).where(
        FactorySessionRow.user_id == owner_user_id, FactorySessionRow.project_id == project_id,
        col(FactorySessionRow.projection)["state"].as_string() == "working",
    ).limit(2)).all()
    if len(working) == 1:
        session_id, name = working[0]
        return PageActor(kind="external", id=session_id, name=name)
    return PageActor(kind="external", id=None)


def suspected_writer(*, session: Session, owner_user_id: str, project_id: str) -> str | None:
    return _outside_actor(session=session, owner_user_id=owner_user_id, project_id=project_id).id


def _log_not_text(*, page_id: str) -> None:
    logger.warning(
        "A Library page file isn't valid UTF-8, so it was not kept as a version",
        extra={"event": "factory_library_file_not_text", "page_id": page_id},
    )


def _capture_outside_edit(*, session: Session, directory: Path, page: LibraryPageRow, at: datetime,
                          snapshot: NamedFileSnapshot | None = None) -> OutsideCheck:
    """Keep the page's file as an ``external`` version when it holds a body
    Cowork didn't write there. The project's one working session, when one
    works, is the suspected writer the version names. The edit kept at
    ``at`` answers a read send on the page only when the send's reading turn
    ran then and holds its recipient's own Edit, Write or MultiEdit step on
    the file that made it (``tray_joins.answer_sends_with_outside_edit``).

    The caller holds the writer lock. The kept version goes on top of the
    head, pending or not, and clears the pending marker, since the file
    already holds its body. So a pending write never renames over someone's
    edit. A file that isn't valid UTF-8 is never kept, and answers
    ``not_text``. A file that can't be read raises ``OSError``.
    """
    file = _page_file(page=page)
    read = snapshot.body if snapshot is not None else _read_page_file(directory=directory, file=file)
    if not isinstance(read, bytes):
        return "missing" if read == "not_regular" else read
    if _written_by_cowork(session=session, page=page, body=read):
        return "unchanged"
    if not _is_text(body=read):
        _log_not_text(page_id=page.page_id)
        return "not_text"
    actor = _outside_actor(session=session, owner_user_id=page.owner_user_id, project_id=page.project_id)
    _save_version(session=session, page=page, body=read, actor=actor, base_version=page.head_version, at=at)
    # The file already holds this body, so nothing waits to be published.
    page.pending_version = None
    # A writer that answers its notes with its Edit tool saves no version of
    # its own, so its edit inside its reading turn answers them as a save
    # would.
    answer_sends_with_outside_edit(
        session=session, page=page, file=file.path(directory=directory.expanduser().absolute()),
        version=page.head_version, edited_at=at,
    )
    logger.info(
        "Kept an outside edit of a Library page as a version",
        extra={"event": "factory_library_outside_edit", "page_id": page.page_id, "version": page.head_version},
    )
    return "kept"


def page_file_path(*, session: Session, page: LibraryPageRow) -> Path:
    """Where the Library publishes ``page``'s file, for the store ``session`` writes."""
    directory = _transaction_library_directory(session)
    return _page_file(page=page).path(directory=directory.expanduser().absolute())


def page_file_sha256(*, session: Session, page: LibraryPageRow) -> str | None:
    """The SHA-256 of what ``page``'s file holds now, read as the outside
    change check reads it; None when there is no file it would keep, or the
    file can't be read."""
    directory = _transaction_library_directory(session)
    try:
        read = _read_page_file(directory=directory, file=_page_file(page=page))
    except OSError:
        return None
    return hashlib.sha256(read).hexdigest() if isinstance(read, bytes) else None


def page_file_holds_what_cowork_wrote(*, session: Session, page: LibraryPageRow) -> bool:
    """Whether ``page``'s file holds no edit made outside Cowork, read as the check before a save reads it
    (``_keep_outside_edit_before_save``): no file, or a body Cowork wrote there. A file someone edited, replaced by a
    link, filled past the size limit or made unreadable answers False, since it may hold words no version keeps."""
    try:
        read = _read_page_file(directory=_transaction_library_directory(session), file=_page_file(page=page))
    except OSError:
        return False
    if read == "missing":
        return True
    return isinstance(read, bytes) and _written_by_cowork(session=session, page=page, body=read)


def _publish_pending_page(*, session: Session, db_uri: str, page_id: str, at: datetime) -> OutsideCheck | None:
    """Publish the latest head under SQLite's writer lock, even from concurrent
    sidecars. Returns what the file held, or None when nothing was pending or
    the page is archived.

    The row and blob are already durable. Never publish a snapshot captured before acquiring
    this lock: an older rename could overwrite a newer file after its marker was cleared.

    The file is read under the same lock first, and the rename replaces only a
    missing file or one that holds a stored version's body. An edit there is
    kept as an ``external`` version on top of the pending head, and the file
    keeps it. A file over the size limit, one that isn't valid UTF-8, or one
    that can't be read (which raises ``OSError``), holds what Cowork can't
    keep, so it stays with the marker, and the page's next save refuses.
    Restore file replaces it on the user's word. An archived page keeps its
    marker and its file untouched until ``restore_trashed_page`` publishes it.
    """
    page = session.get(LibraryPageRow, page_id)
    if page is None or page.pending_version is None or page.trashed_at is not None:
        return None
    from cowork.factory.library_watcher import refresh_watch_targets

    directory = _transaction_library_directory(session)
    path = _page_file(page=page).path(directory=directory.expanduser().absolute())
    outside = _capture_outside_edit(session=session, directory=directory, page=page, at=at)
    if outside in ("missing", "unchanged"):
        _publish_file(directory=directory, page=page, body=_head_body(session=session, page=page))
        page.pending_version = None
    elif outside == "too_large":
        logger.warning(
            "A Library page file is over the size limit, so its pending write waits",
            extra={"event": "factory_library_publish_too_large", "page_id": page_id, "max_bytes": LIBRARY_MAX_BODY_BYTES},
        )
    refresh_watch_targets(db_uri=db_uri, path=path)
    return outside


def _sqlite_code(*, error: OperationalError) -> int:
    # Extended SQLite result codes carry the primary code in their low byte.
    return getattr(error.orig, "sqlite_errorcode", 0) & 0xff


#: The SQLite result codes that say another process holds the writer.
_SQLITE_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


def _sqlite_busy(*, error: OperationalError) -> bool:
    return _sqlite_code(error=error) in _SQLITE_BUSY_CODES


@contextmanager
def _warn_and_go_on(
    *, message: str, event: str, page_id: str, sqlite_codes: frozenset[int] = _SQLITE_BUSY_CODES,
) -> Iterator[None]:
    """Log a file error, or a SQLite error whose result code is in
    ``sqlite_codes`` (by default, a writer another process holds), as a
    warning and go on. Every other error raises. The warning's ``reason`` is
    the errno name or SQLite's name for its result code, from
    ``failure_reason``, so a full disk (``ENOSPC``, ``SQLITE_FULL``) reads
    apart from a busy writer (``SQLITE_BUSY``)."""
    try:
        yield
    except (OSError, OperationalError) as error:
        if isinstance(error, OperationalError) and _sqlite_code(error=error) not in sqlite_codes:
            raise
        cause = (error.orig or error) if isinstance(error, OperationalError) else error
        logger.warning(message, extra={
            "event": event, "page_id": page_id, "error_class": type(error).__name__,
            "reason": failure_reason(error=cause),
        })


def _defer_unavailable_publication(*, page_id: str) -> AbstractContextManager[None]:
    """Leave the committed marker for recovery when the file can't be read or
    written, another process holds SQLite's writer, or the store's disk is
    full (``SQLITE_FULL``). The version is already kept, so the call that
    saved it answers with that version, and the window's Retry never saves it
    a second time."""
    return _warn_and_go_on(
        message="Could not publish a pending Library page", event="factory_library_publish_pending", page_id=page_id,
        sqlite_codes=_SQLITE_BUSY_CODES | {sqlite3.SQLITE_FULL},
    )


def publish_pending_page(*, db_uri: str, page_id: str, notify: bool = True) -> OutsideCheck | None:
    outcome = None
    with _defer_unavailable_publication(page_id=page_id), write_transaction(db_uri=db_uri) as session:
        outcome = _publish_pending_page(session=session, db_uri=db_uri, page_id=page_id, at=datetime.now(UTC))
    if notify and outcome == "kept":
        # No session wrote the kept version, so no event names it. A state
        # change tells an open Library list and reader to read the page again.
        notifier_for(db_uri=db_uri).publish_state_change()
    return outcome


def publish_new_pages(*, db_uri: str, page_ids: Sequence[str]) -> None:
    """Publish the pages a write created, once it commits, and tell an open
    Library list to read them, since no event names a page Cowork made
    (``create_project_pages_in_transaction``)."""
    if not page_ids:
        return
    for page_id in page_ids:
        publish_pending_page(db_uri=db_uri, page_id=page_id)
    notifier_for(db_uri=db_uri).publish_state_change()


#: Runs a function once the route's answer is sent, as FastAPI's ``BackgroundTasks.add_task`` does.
AfterResponse = Callable[[Callable[[], None]], object]


def publish_new_pages_after(*, db_uri: str, page_ids: Sequence[str], after_response: AfterResponse | None) -> None:
    """Publish the pages a launch's write created. Each publish waits on the
    writer, and desktop main gives the go check and a relaunch a fixed time,
    so a route passes ``after_response`` and answers first. The pages keep
    their pending marker until then, so a publish that never runs happens at
    the page's next read or the sidecar's next start. With no
    ``after_response`` the pages publish now."""
    if not page_ids:
        return
    publish = partial(publish_new_pages, db_uri=db_uri, page_ids=list(page_ids))
    if after_response is None:
        publish()
    else:
        after_response(publish)


def recover_pending_pages(*, db_uri: str) -> None:
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            ids = reader.exec(select(LibraryPageRow.page_id).where(
                col(LibraryPageRow.pending_version).is_not(None), listed(),
            )).all()
        for page_id in ids:
            with _defer_unavailable_publication(page_id=page_id), writer.begin():
                _publish_pending_page(session=writer, db_uri=db_uri, page_id=page_id, at=datetime.now(UTC))


class _PageHead(NamedTuple):
    """A page's file and the hash of its head, read without a lock."""

    page_id: str
    file: _PageFile
    sha256: str


def capture_outside_edits(*, db_uri: str) -> None:
    """At start, after ``recover_pending_pages``: keep each page file that
    changed while the sidecar was down as an ``external`` version.

    Each file is hashed against its head with no lock first, as
    ``check_page_file`` does, and the writer is taken only for a file that
    differs. A file that can't be read is logged and skipped. When another
    process holds the writer, the check logs once with the count of pages it
    left unchecked and stops, so a busy store never holds up the start. Each
    page skipped or left is checked again at its next open, read or save.
    """
    directory = _library_directory(db_uri=db_uri)
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            rows = reader.exec(
                select(LibraryPageRow, PageVersionRow.sha256)
                .join(PageVersionRow, and_(
                    col(PageVersionRow.page_id) == col(LibraryPageRow.page_id),
                    col(PageVersionRow.version) == col(LibraryPageRow.head_version),
                ))
                .where(listed())
                .order_by(LibraryPageRow.page_id)
            ).all()
            heads = [_PageHead(page_id=page.page_id, file=_page_file(page=page), sha256=sha256) for page, sha256 in rows]
        for index, head in enumerate(heads):
            try:
                read = _read_page_file(directory=directory, file=head.file)
                if isinstance(read, bytes) and hashlib.sha256(read).hexdigest() != head.sha256:
                    with writer.begin():
                        page = writer.get(LibraryPageRow, head.page_id)
                        if page is not None and page.trashed_at is None:
                            _capture_outside_edit(session=writer, directory=directory, page=page, at=datetime.now(UTC))
            except OSError as error:
                logger.warning(
                    "Could not check a Library page file at start",
                    extra={"event": "factory_library_start_check", "page_id": head.page_id, "error_class": type(error).__name__},
                )
            except OperationalError as error:
                if not _sqlite_busy(error=error):
                    raise
                logger.warning(
                    "Stopped the Library start check because another process holds the writer",
                    extra={"event": "factory_library_start_check_busy", "unchecked_pages": len(heads) - index},
                )
                return


def check_page_file(*, db_uri: str, page_id: str, notify: bool = True) -> OutsideCheck:
    """Finish the page's pending write, then keep its file as an ``external``
    version when it changed outside Cowork. Runs on every open and read.

    An unchanged file costs one hash and no lock. The writer lock is taken to
    publish a pending write, or when the file differs from the head, and the
    check is then made again under it.
    """
    directory = _library_directory(db_uri=db_uri)
    with read_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        pending = page is not None and page.pending_version is not None
    published = None
    if pending:
        # While the writer is busy the marker stays, and the page reads as its head.
        published = publish_pending_page(db_uri=db_uri, page_id=page_id, notify=notify)
    with read_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        if page is None or page.trashed_at is not None:
            return "missing"
        still_pending = page.pending_version is not None
        file = _page_file(page=page)
        head_sha256 = _head_sha256(session=session, page=page)
    read = _read_page_file(directory=directory, file=file)
    if read == "too_large":
        logger.warning(
            "A Library page file is over the size limit, so it was not kept as a version",
            extra={"event": "factory_library_file_too_large", "page_id": page_id, "max_bytes": LIBRARY_MAX_BODY_BYTES},
        )
    if still_pending:
        # The publish left its marker: another process holds the writer, or
        # the file holds what Cowork can't keep.
        if read == "link" or read == "too_large":
            return read
        if isinstance(read, bytes) and not _is_text(body=read):
            return "not_text"
        return "pending"
    if not isinstance(read, bytes):
        return read
    if hashlib.sha256(read).hexdigest() == head_sha256:
        return "kept" if published == "kept" else "unchanged"
    if not _is_text(body=read):
        _log_not_text(page_id=page_id)
        return "not_text"
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        outcome = (
            "missing" if page is None or page.trashed_at is not None
            else _capture_outside_edit(session=session, directory=directory, page=page, at=datetime.now(UTC))
        )
    if notify and outcome == "kept":
        # No session wrote this version, so no event names it. A state change
        # tells an open Library list and reader to read the page again.
        notifier_for(db_uri=db_uri).publish_state_change()
    return outcome


def _keep_outside_edit_before_save(*, session: Session, page: LibraryPageRow, at: datetime) -> NamedFileSnapshot:
    """Before a save replaces the page's file, keep whatever an editor or a
    command wrote there as its own version, under the same lock and stamped no
    later than the save. A pending write needs no publish first: the publish
    after the save writes the save's body."""
    try:
        directory = _transaction_library_directory(session)
        snapshot = _page_snapshot(directory=directory, file=_page_file(page=page))
        outside = _capture_outside_edit(session=session, directory=directory, page=page, at=at, snapshot=snapshot)
    except OSError as error:
        # A file this save can't read may hold someone's words, so it isn't replaced.
        raise LibraryError("page_file_unreadable") from error
    if outside == "link":
        raise LibraryError("page_file_link")
    if outside == "too_large":
        raise LibraryError("page_file_too_large", max_bytes=LIBRARY_MAX_BODY_BYTES)
    if outside == "not_text":
        # Bytes that aren't text can't be kept as a version, so a save doesn't replace them.
        raise LibraryError("page_file_not_text")
    return snapshot


class NoteAppended(NamedTuple):
    #: The work item's note, which the caller publishes once its write commits.
    page_id: str
    #: The version the append made.
    version: int


def append_to_work_item_note(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str, page_id: str | None, markdown: str,
    session_id: str, harness: Harness, source: EventSource,
) -> NoteAppended:
    """Append ``markdown`` to the work item's note, its description, as one version in the caller's write, and
    answer the note's page and that version.

    ``page_id`` is the work item's ``notes_page_id``. Any other page, a page of another owner, project or work
    item, or no page, refuses with ``not_found``. An edit made to the note's file outside Cowork is kept first as
    its own version, as before any save. The new body is the head's text, a line end when the head lacks one, one
    blank line and ``markdown``, with no heading and no attribution; an empty head takes ``markdown`` alone. A
    body past ``LIBRARY_MAX_BODY_BYTES`` refuses with ``invalid_argument``. Every refusal is a ``LibraryError``
    raised before the save, so a caller that lets it end its write changes nothing.

    The version's actor is the session ``session_id``, and the same write appends that session's
    ``report.written`` with ``report_kind`` ``note`` and ``source``. The note waits behind its pending marker until
    the caller publishes it once the write commits (``publish_pending_page``)."""
    page = session.get(LibraryPageRow, page_id) if page_id is not None else None
    if page is None or (page.owner_user_id, page.project_id, page.work_item_id, page.kind) != (
        owner_user_id, project_id, work_item_id, "note",
    ):
        raise LibraryError("not_found")
    at = datetime.now(UTC)
    _keep_outside_edit_before_save(session=session, page=page, at=at)
    head = _markdown(body=_head_body(session=session, page=page))
    if head:
        markdown = head + ("" if head.endswith("\n") else "\n") + "\n" + markdown
    saved = _save_version(
        session=session, page=page, body=_body_bytes(markdown=markdown),
        actor=PageActor(kind="session", id=session_id), base_version=page.head_version, at=at,
    )
    append_in_transaction(session=session, event=ReportWritten(
        user_id=owner_user_id, project_id=project_id, session_id=session_id, harness=harness,
        work_item_id=work_item_id, source=source,
        data=ReportWrittenData(page_id=page.page_id, report_kind=page.kind, version=saved.version),
    ))
    return NoteAppended(page_id=page.page_id, version=saved.version)


def _auto_log_page(*, session: Session, owner_user_id: str, work_item_id: str) -> LibraryPageRow | None:
    """The work item's Auto decision log: its one Findings page whose first version Auto wrote."""
    return session.exec(select(LibraryPageRow).join(PageVersionRow, and_(
        col(PageVersionRow.page_id) == LibraryPageRow.page_id, col(PageVersionRow.version) == 1,
        col(PageVersionRow.actor)["kind"].as_string() == "auto",
    )).where(
        LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.work_item_id == work_item_id,
        LibraryPageRow.kind == "findings",
    ).order_by(col(LibraryPageRow.created_at), LibraryPageRow.page_id)).first()


def auto_log_value(*, text: str, markdown: bool) -> str:
    """What an agent or the user wrote, such as a question, as it goes into a line of an Auto decision log: on
    one line with hidden characters dropped (``one_line_summary``), within ``AUTO_LOG_VALUE_MAX_CHARS`` code
    points. With ``markdown`` it goes on the page, so the punctuation Markdown reads is kept literal
    (``inline_text``) and the page shows the words as text. Without, it goes into the version's summary, which
    the window shows as text already."""
    value = one_line_summary(text=text) or ""
    if len(value) > AUTO_LOG_VALUE_MAX_CHARS:
        value = value[:AUTO_LOG_VALUE_MAX_CHARS - 1] + "…"
    return inline_text(value) if markdown else value


def append_auto_decision(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str, title: str, line: str, summary: str,
    at: datetime,
) -> str:
    """Add one dated line to the work item's Auto decision log, newest first, in the caller's write, and answer
    the page's id. The first decision makes the page: a Findings page with no writer, named ``title``, which
    never holds a "Needs your word" section. Each line is one version by Auto, whose summary is ``summary``,
    the line as text. The page waits behind its pending marker until the caller publishes it once the write
    commits (``publish_pending_page``).

    ``line`` is Markdown: the caller passes each thing an agent or the user wrote through ``auto_log_value``.
    The line and the title each go onto the page as one line, and the entries go under ``AUTO_LOG_INTRO``, a
    line only this function writes (``_with_log_entry``). So no text in a line or in the title can start a
    section of the page or move where the next entry goes.

    A log in the Trash stays the work item's log and takes the line, so taking it out shows every decision."""
    page = _auto_log_page(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
    if page is None:
        page = _new_page(owner_user_id=owner_user_id, project_id=project_id, work_item_id=work_item_id,
                         title=title, kind="findings", at=at)
        base, head = None, f"# {inline_text(one_line_summary(text=title) or '')}\n\n{AUTO_LOG_INTRO}\n"
    else:
        _keep_outside_edit_before_save(session=session, page=page, at=at)
        base, head = page.head_version, _markdown(body=_head_body(session=session, page=page))
    markdown = _with_log_entry(
        body=head, entry=" ".join(line.split()), stamp=f"{at.strftime('%Y-%m-%d %H:%M')} UTC", under=AUTO_LOG_INTRO,
    )
    _save_version(session=session, page=page, body=_body_bytes(markdown=markdown), actor=PageActor(kind="auto", id=None),
                  base_version=base, at=at, summary=" ".join(summary.split()))
    return page.page_id


def publish_auto_log(*, db_uri: str, owner_user_id: str, work_item_id: str) -> None:
    """Publish the work item's Auto decision log, once the write that added its newest line has committed."""
    with read_transaction(db_uri=db_uri) as session:
        page = _auto_log_page(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
        page_id = page.page_id if page is not None and page.pending_version is not None else None
    if page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=page_id)


def answer_page_question_in_transaction(*, session: Session, ask: AskRow, settle: Callable[[], None]) -> None:
    """Write the user's Inbox answer under its item, in the answer's own write.

    The broker kept any edit in the page's file in its own write first
    (``AskBroker._keep_page_file``), so a close that edit's read made stays.
    The check here runs again, as before any save, for an edit made since.
    Then ``settle`` closes the ask Answered, and the answer goes under the
    item on the head as a new version whose actor is the user. The writer
    gets a notice that names the page and the item, never the answer's
    words, and its ``answer`` intervention. An archived page, or a head
    whose item is no longer open, refuses with ``ask_closed``, and a page the
    answer would push past the size limit with ``page_file_too_large``; a
    refusal writes nothing.
    """
    assert ask.page_id is not None and ask.item_key is not None and ask.answer_text is not None
    page = session.get(LibraryPageRow, ask.page_id)
    if page is None or page.trashed_at is not None or (page.owner_user_id, page.project_id) != (ask.user_id, ask.project_id):
        raise LibraryError("ask_closed")
    _keep_outside_edit_before_save(session=session, page=page, at=datetime.now(UTC))
    markdown = _markdown(body=_head_body(session=session, page=page))
    item = next((item for item in read_needs_your_word(markdown) if item.key == ask.item_key), None)
    if ask.state != "open" or item is None or item.answered:
        raise LibraryError("ask_closed")
    body = with_answer(markdown, item_line=item.line, text=ask.answer_text).encode("utf-8")
    if len(body) > LIBRARY_MAX_BODY_BYTES:
        raise LibraryError("page_file_too_large", max_bytes=LIBRARY_MAX_BODY_BYTES)
    settle()
    ask.answer_version = _save_version(
        session=session, page=page, body=body,
        actor=PageActor(kind="user", id=page.owner_user_id), base_version=page.head_version, at=datetime.now(UTC),
        summary=f"Answer to {ask.item_key}",
    ).version
    session.add(ask)
    if page.writer_session_id is not None:
        # Cowork's own words, filled only with Cowork's own fields: the page ID and the item's key.
        write_notice_in_transaction(
            session=session, user_id=page.owner_user_id, project_id=page.project_id, to_session=page.writer_session_id,
            subject=f"The user answered {ask.item_key} on your page {page.page_id}",
            body=(f"The user answered {ask.item_key} in the Needs your word section of your Library page "
                  f"[{page.page_id}](library:{page.page_id}). Read the page with library_read to see the answer "
                  "under the item."),
        )
    record_page_answer_in_transaction(session=session, ask=ask)


def _launch_name(
    *, user_id: str | ColumnElement[str], project_id: str | ColumnElement[str], session_id: str | ColumnElement[str],
    before: datetime | ColumnElement[datetime], field: Literal["name", "flow_agent"] = "name",
) -> Select:
    """The name, or with ``field`` the flow agent, of the launch that held
    ``session_id`` at ``before``. A later launch may reuse a session ID, so the
    newest launch up to then is the one. Each argument is a value, or a column
    of the row a subquery reads it for."""
    return select(col(FactoryEventRow.data)[field].as_string()).where(
        FactoryEventRow.user_id == user_id, FactoryEventRow.project_id == project_id,
        FactoryEventRow.session_id == session_id,
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
        FactoryEventRow.received_at <= before,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)


#: The project pages its current coordinator saves. The README is the user's alone.
_COORDINATOR_KINDS = frozenset(PROJECT_NOTE_KINDS) - {"readme"}


def _write_project_page(
    *, db_uri: str, owner_user_id: str, project_id: str, session_id: str, harness: Harness,
    work_item_id: str | None, kind: str, markdown: str, page_id: str | None, base_version: int | None,
    summary: str | None,
) -> PageWriteResult:
    """Save the project's page of ``kind``, one of ``_COORDINATOR_KINDS``, for
    the project's current coordinator: the coordinator's newest open launch,
    read in this write. Any other session refuses with ``not_your_page``.

    The page is the project's page of that kind, never one picked by writer,
    title or work item, and a ``page_id`` that names another page refuses
    with ``not_your_page``. A project with no page of that kind, as for a
    coordinator that started before Cowork made them, gets its missing pages
    in this write first, and the save lands on the new page's version 1, so
    it needs no ``base_version``. The page keeps its title and its empty
    writer, and its read mark.

    ``context`` and ``state`` take ``markdown`` as the whole body, with the
    ``base_version`` it was read at. The user edits these pages too, so a save
    on an older version refuses with ``base_version_stale`` and the head, and
    the coordinator reads the head again instead of saving over the user's
    edit. ``log`` takes ``markdown``
    as one new entry, which goes on top of the head's entries with the day it
    was saved in the sidecar's time zone (``_with_log_entry``); its
    ``base_version`` is never needed, and one it gets changes nothing. An
    entry runs to ``LOG_ENTRY_MAX_CHARS``, and one that would push the Log past
    ``LIBRARY_MAX_BODY_BYTES`` refuses with ``page_file_too_large``, since the
    Log only grows and the user moves older entries out of it.
    """
    # A Log entry is one line: each run of whitespace, line breaks included, folds to one space.
    entry = " ".join(markdown.split()) if kind == "log" else None
    with write_transaction(db_uri=db_uri) as session:
        # Who writes comes first, so any other session gets not_your_page whatever it sent.
        if not _is_current_coordinator(
            session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id,
        ):
            raise LibraryError("not_your_page")
        if entry is not None:
            if not entry:
                raise LibraryError("invalid_argument")
            if len(entry) > LOG_ENTRY_MAX_CHARS:
                raise LibraryError("invalid_argument", max_chars=LOG_ENTRY_MAX_CHARS)
            _encoded(markdown=entry)
        at = datetime.now(UTC)
        created: list[str] = []
        page = _project_page(session=session, owner_user_id=owner_user_id, project_id=project_id, kind=kind)
        if page is None:
            label = project_labels(session=session, project_ids={project_id}).get(project_id)
            if label is None:
                # The project is gone, so it gets no pages.
                raise LibraryError("not_found")
            created = create_project_pages_in_transaction(
                session=session, owner_user_id=owner_user_id, project_id=project_id, project_label=label, at=at,
            )
            page = _project_page(session=session, owner_user_id=owner_user_id, project_id=project_id, kind=kind)
            if page is None:
                raise LibraryError("not_found")
        if page_id is not None and page_id != page.page_id:
            raise LibraryError("not_your_page")
        if entry is not None:
            _keep_outside_edit_before_save(session=session, page=page, at=at)
            base = page.head_version
            body = _encoded(markdown=_with_log_entry(
                body=_markdown(body=_head_body(session=session, page=page)), entry=entry,
                stamp=at.astimezone().date().isoformat(), under=LOG_HEADING,
            ))
            if len(body) > LIBRARY_MAX_BODY_BYTES:
                # The Log only grows, so a full one names the limit, and the user moves older entries out of it.
                raise LibraryError("page_file_too_large", max_bytes=LIBRARY_MAX_BODY_BYTES)
        else:
            body = _body_bytes(markdown=markdown)
            if base_version is None and not created:
                raise LibraryError("base_version_required", head_version=page.head_version, page_id=page.page_id)
            # A page made in this write is at its version 1, which nobody could have read before.
            base = page.head_version if base_version is None else base_version
            if not 1 <= base <= page.head_version:
                raise LibraryError("invalid_argument")
            _keep_outside_edit_before_save(session=session, page=page, at=at)
            if base < page.head_version:
                raise LibraryError("base_version_stale", head_version=page.head_version, page_id=page.page_id)
        saved = _save_version(
            session=session, page=page, body=body, actor=PageActor(kind="session", id=session_id),
            base_version=base, at=at, summary=summary, keep_read=True,
        )
        # The page has no writer, so each save names the coordinator that made it.
        actor_name = session.exec(_launch_name(
            user_id=owner_user_id, project_id=project_id, session_id=session_id, before=at,
        )).first()
        append_in_transaction(session=session, event=ReportWritten(
            user_id=owner_user_id, project_id=project_id, session_id=session_id, harness=harness,
            work_item_id=work_item_id, source="mcp", data=ReportWrittenData(
                page_id=page.page_id, report_kind=page.kind, version=saved.version, actor_name=actor_name,
            ),
        ))
        answer_sends_with_version(
            session=session, page=page, session_id=session_id, version=saved.version, markdown=body,
        )
        result = PageWriteResult(page_id=page.page_id, version=saved.version, concurrent_with=None)
    notifier_for(db_uri=db_uri).publish()
    if saved.moved:
        # An ask kept at its item's new line, or an answer written back, changes the read model without an event.
        notifier_for(db_uri=db_uri).publish_state_change()
    # The saved page may be one this write made, which then publishes once, with the save's body.
    publish_new_pages(db_uri=db_uri, page_ids=created)
    publish_pending_page(db_uri=db_uri, page_id=result.page_id)
    return result


def write_page(
    *, db_uri: str, owner_user_id: str, project_id: str, session_id: str, flow_agent: FlowAgent, harness: Harness,
    work_item_id: str | None, kind: str, title: str, markdown: str, page_id: str | None = None,
    base_version: int | None = None, asked: str | None = None, summary: str | None = None,
) -> PageWriteResult:
    """Save an agent's ``library_write``: a new page of an analysis kind, or
    a new version of the agent's own page or of the page it was started to
    update. The project's coordinator also saves the project's Context, State
    and Log (``_write_project_page``). Every other page, and every other
    session's save of those, refuses with ``not_your_page``."""
    if kind not in PAGE_KINDS and kind != "prompt":
        raise LibraryError("invalid_argument", kinds=list(PAGE_KINDS))
    if flow_agent == "coordinator" and kind in _COORDINATOR_KINDS:
        # The page keeps its own title, and it answers no request, so the save reads neither.
        return _write_project_page(
            db_uri=db_uri, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id, harness=harness,
            work_item_id=work_item_id, kind=kind, markdown=markdown, page_id=page_id, base_version=base_version,
            summary=summary,
        )
    if kind in (*PROJECT_NOTE_KINDS, "resume", "prompt", "source"):
        raise LibraryError("not_your_page")
    asked = _original_request(asked=asked)
    try:
        title.encode("utf-8")
        if asked is not None:
            asked.encode("utf-8")
    except UnicodeEncodeError as error:
        raise LibraryError("invalid_argument") from error
    if page_id is not None and not page_id.isascii():
        raise LibraryError("not_your_page")
    body = _body_bytes(markdown=markdown)
    with write_transaction(db_uri=db_uri) as session:
        own_pages = select(LibraryPageRow).where(
            LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id,
            LibraryPageRow.writer_session_id == session_id,
        )
        query = own_pages.where(listed())
        if page_id is None:
            # While the user keeps the agent's page archived, a write by
            # title starts a new page. A Restore can then list two pages with
            # one title, and the newer one takes the write.
            query = query.where(LibraryPageRow.work_item_id == work_item_id, LibraryPageRow.title == title)
            page = session.exec(query.order_by(col(LibraryPageRow.created_at).desc(), LibraryPageRow.page_id)).first()
        else:
            page = session.exec(query.where(LibraryPageRow.page_id == page_id)).one_or_none()
        updater = page is None and page_id is not None
        if updater:
            # An agent started to update this page saves it as its writer would,
            # and the page keeps the request its writer answered.
            page = granted_page(
                session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id, page_id=page_id,
            )
            if page is not None and page.trashed_at is not None:
                # The user keeps the page archived. It reads as gone, as the
                # writer's own archived page does, and the save is no
                # attempt on another writer's page.
                raise LibraryError("not_found")
            asked = None
        at = datetime.now(UTC)
        concurrent_with = None
        concurrent_actor = None
        if page is None:
            if page_id is not None and session.exec(own_pages.where(LibraryPageRow.page_id == page_id)).first() is not None:
                # The writer's own page, which the user archived. It
                # reads as gone, as library_read answers, and the save is no
                # attempt on another writer's page.
                raise LibraryError("not_found")
            if page_id is not None or kind not in ANALYSIS_KINDS:
                raise LibraryError("not_your_page")
            if base_version is not None:
                raise LibraryError("invalid_argument")
            page = _new_page(
                owner_user_id=owner_user_id, project_id=project_id, work_item_id=work_item_id, title=title,
                kind=kind, at=at, writer_session_id=session_id, writer_flow_agent=flow_agent,
            )
        else:
            if page.kind in (*PROJECT_NOTE_KINDS, "resume"):
                raise LibraryError("not_your_page")
            if base_version is None:
                raise LibraryError("base_version_required", head_version=page.head_version, page_id=page.page_id)
            if not 1 <= base_version <= page.head_version:
                raise LibraryError("invalid_argument")
            _keep_outside_edit_before_save(session=session, page=page, at=at)
            if base_version < page.head_version:
                concurrent_with = page.head_version
                concurrent_actor = _head_actor(session=session, page=page).kind
        if asked is not None:
            page.asked = asked
        saved = _save_version(
            session=session, page=page, body=body, actor=PageActor(kind="session", id=session_id),
            base_version=base_version, at=at, summary=summary, writer_save=True,
        )
        version = saved.version
        # The writer's own save carries no name, since the page names its
        # writer. An update agent's save names that agent, and moves the agent's
        # own work item in the Inbox, where the work happens, not the page's.
        actor_name = None
        report_work_item_id = page.work_item_id
        if updater:
            actor_name = session.exec(_launch_name(
                user_id=owner_user_id, project_id=project_id, session_id=session_id, before=at,
            )).first()
            report_work_item_id = work_item_id
        append_in_transaction(session=session, event=ReportWritten(
            user_id=owner_user_id, project_id=project_id, session_id=session_id, harness=harness,
            work_item_id=report_work_item_id, source="mcp", data=ReportWrittenData(
                page_id=page.page_id, report_kind=page.kind, version=version, concurrent_with=concurrent_with,
                concurrent_actor=concurrent_actor, actor_name=actor_name,
            ),
        ))
        answer_sends_with_version(
            session=session, page=page, session_id=session_id, version=version, markdown=markdown,
        )
        result = PageWriteResult(page_id=page.page_id, version=version, concurrent_with=concurrent_with)
    notifier_for(db_uri=db_uri).publish()
    if saved.moved:
        # An ask kept at its item's new line, or an answer written back, changes the read model without an event.
        notifier_for(db_uri=db_uri).publish_state_change()
    publish_pending_page(db_uri=db_uri, page_id=result.page_id)
    return result


#: Every resume card's title. A session has one card, so the title names nothing more.
RESUME_CARD_TITLE = "Resume card"


def write_resume_card(
    *, db_uri: str, owner_user_id: str, project_id: str, session_id: str, flow_agent: FlowAgent, harness: Harness,
    work_item_id: str | None, markdown: str,
) -> ResumeCardWrittenData:
    """Save ``markdown`` as the next version of the session's own resume card.

    A session has one ``resume`` page in its project, which its first call
    creates at version 1. A later call first keeps an edit made to the card's
    file outside Cowork as its own version, as a ``library_write`` save does,
    and then saves on that head. The save appends ``resume_card.written`` and
    no ``report.written``, since the card is no report the user reads in the
    Library.
    """
    body = _body_bytes(markdown=markdown)
    with write_transaction(db_uri=db_uri) as session:
        page = session.exec(select(LibraryPageRow).where(
            LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id,
            LibraryPageRow.writer_session_id == session_id, LibraryPageRow.kind == "resume", listed(),
        )).first()
        at = datetime.now(UTC)
        base_version = None
        if page is None:
            page = _new_page(
                owner_user_id=owner_user_id, project_id=project_id, work_item_id=work_item_id, title=RESUME_CARD_TITLE,
                kind="resume", at=at, writer_session_id=session_id, writer_flow_agent=flow_agent,
            )
        else:
            _keep_outside_edit_before_save(session=session, page=page, at=at)
            base_version = page.head_version
        saved = _save_version(
            session=session, page=page, body=body, actor=PageActor(kind="session", id=session_id),
            base_version=base_version, at=at,
        )
        written = ResumeCardWrittenData(page_id=page.page_id, version=saved.version)
        append_in_transaction(session=session, event=ResumeCardWritten(
            user_id=owner_user_id, project_id=project_id, session_id=session_id, harness=harness,
            work_item_id=work_item_id, data=written,
        ))
    notifier_for(db_uri=db_uri).publish()
    publish_pending_page(db_uri=db_uri, page_id=written.page_id)
    return written


def page_writer_name() -> ColumnElement[str]:
    # A later launch may reuse the session ID. Keep the name of the launcher
    # record that owned it when the page was created, including after exit.
    launch_name = _launch_name(
        user_id=LibraryPageRow.owner_user_id, project_id=LibraryPageRow.project_id,
        session_id=LibraryPageRow.writer_session_id, before=LibraryPageRow.created_at,
    ).where(
        col(FactoryEventRow.work_item_id).is_not_distinct_from(col(LibraryPageRow.work_item_id)),
    ).scalar_subquery()
    # A records delete removes an ended writer's launches and keeps its Agents row, which still names it.
    return func.coalesce(launch_name, agents_row_name(
        session_id=LibraryPageRow.writer_session_id, user_id=LibraryPageRow.owner_user_id,
        project_id=LibraryPageRow.project_id,
    ))


def _page_query(*, owner_user_id: str, project_id: str | None, include_trashed: bool = False) -> Select:
    # A later personal edit, or an agent started to update the page, can change
    # updated_at without answering the request the writer answered.
    answered_at = select(PageVersionRow.created_at).where(
        col(LibraryPageRow.asked).is_not(None), PageVersionRow.page_id == LibraryPageRow.page_id,
        col(PageVersionRow.actor)["kind"].as_string() == "session",
        col(PageVersionRow.actor)["id"].as_string() == col(LibraryPageRow.writer_session_id),
        col(PageVersionRow.restored_from).is_(None),
    ).order_by(col(PageVersionRow.version).desc()).limit(1).correlate(LibraryPageRow).scalar_subquery()
    query = select(LibraryPageRow, page_writer_name().label("writer_name"), answered_at.label("answered_at")).where(
        LibraryPageRow.owner_user_id == owner_user_id,
    )
    if not include_trashed:
        query = query.where(listed())
    if project_id is not None:
        query = query.where(LibraryPageRow.project_id == project_id)
    return query


def project_labels(*, session: Session, project_ids: set[str]) -> dict[str, str]:
    """The display names of the projects which still exist in the desktop store."""
    ids = set()
    for project_id in project_ids:
        try:
            ids.add(UUID(project_id))
        except ValueError:
            continue
    if not ids:
        return {}
    labels = select(Project.id, Project.name, Project.display_name).where(col(Project.id).in_(ids))
    return {str(project.id): display_label(project) for project in session.exec(labels)}


def _list_items(
    *, session: Session, rows: Sequence[tuple[LibraryPageRow, str | None, datetime | None]],
    owner_user_id: str, include_note_body: bool, file_states: dict[str, Literal["missing", "link"]],
) -> list[PageListItem]:
    # Fetch display names in batches for the whole project list. Keep the stable ids if
    # a project or work item has since been removed.
    pages = [page for page, _, _ in rows]
    projects = project_labels(session=session, project_ids={page.project_id for page in pages})
    item_ids = {page.work_item_id for page in pages if page.work_item_id is not None}
    items = {}
    if item_ids:
        query = select(FactoryWorkItemRow.id, FactoryWorkItemRow.title, FactoryWorkItemRow.project_id)
        work_items = session.exec(query.where(FactoryWorkItemRow.owner_user_id == owner_user_id, col(FactoryWorkItemRow.id).in_(item_ids)))
        items = {(project_id, work_item_id): title for work_item_id, title, project_id in work_items}
    results = []
    for page, writer_name, answered_at in rows:
        title = items.get((page.project_id, page.work_item_id))
        extra = {}
        if include_note_body and page.kind == "note":
            extra["body_markdown"] = _markdown(body=_head_body(session=session, page=page))
        summary = LibraryPage.model_validate(page)
        summary.asked = _original_request(asked=summary.asked)
        results.append(PageListItem(
            **summary.model_dump(), work_item_title=title,
            project_name=projects.get(page.project_id), writer_name=writer_name,
            answered_at=answered_at if summary.asked is not None else None,
            file_missing=file_states.get(page.page_id) == "missing" and page.pending_version is None,
            file_link=file_states.get(page.page_id) == "link", **extra,
        ))
    return results


def list_pages(
    *, db_uri: str, owner_user_id: str, project_id: str | None = None, work_item_id: str | None = None,
    writer_session_id: str | None = None, q: str = "", kinds: Sequence[str] = (), unread_only: bool = False,
    include_trashed: bool = False, include_reminded: bool = False,
) -> list[PageListItem]:
    """The owner's pages, newest first. Archived pages come back only with
    ``include_trashed``. Each listed page with no pending write says whether
    its file is missing, so the Library can name it above the list."""
    directory = _library_directory(db_uri=db_uri)
    with read_transaction(db_uri=db_uri) as session:
        query = _page_query(
            owner_user_id=owner_user_id, project_id=project_id, include_trashed=include_trashed,
        ).where(LibraryPageRow.kind != "resume")
        # A reminder hides a page only in the Library. Its agent, work item,
        # file recovery and direct page links can still reach it.
        if not include_reminded:
            query = query.where(or_(col(LibraryPageRow.remind_later).is_(None), col(LibraryPageRow.trashed_at).is_not(None)))
        if writer_session_id is not None:
            query = query.where(LibraryPageRow.writer_session_id == writer_session_id)
        if work_item_id is None:
            query = query.where(LibraryPageRow.kind != "note")
        else:
            query = query.where(LibraryPageRow.work_item_id == work_item_id)
        if kinds:
            query = query.where(col(LibraryPageRow.kind).in_(kinds))
        if unread_only:
            query = query.where(col(LibraryPageRow.read_at).is_(None))
        needle = q.strip().casefold()
        if needle:
            query = query.join(PageVersionRow, and_(
                PageVersionRow.page_id == LibraryPageRow.page_id, PageVersionRow.version == LibraryPageRow.head_version,
            )).join(PageBlobRow, PageBlobRow.sha256 == PageVersionRow.sha256).where(or_(
                func.instr(func.casefold(LibraryPageRow.title), needle) > 0,
                func.instr(func.casefold(cast(PageBlobRow.body, String)), needle) > 0,
            ))
        rows = session.exec(query.order_by(col(LibraryPageRow.updated_at).desc(), LibraryPageRow.page_id)).all()
        # An archived page keeps its pending write until a Restore.
        pending = [page.page_id for page, _, _ in rows if page.pending_version is not None and page.trashed_at is None]
        # A pending write puts a missing file back right after this list.
        file_states = _file_states(directory=directory, pages=[page for page, _, _ in rows if page.trashed_at is None])
        results = _list_items(
            session=session, rows=rows, owner_user_id=owner_user_id, include_note_body=work_item_id is not None,
            file_states=file_states,
        )
    for page_id in pending:
        publish_pending_page(db_uri=db_uri, page_id=page_id)
    return results


def change_read_state(*, page: LibraryPageRow, opened_version: int | None, at: datetime) -> bool:
    if opened_version is None:
        if page.read_at is None:
            return False
        page.read_at = None
    else:
        if opened_version != page.head_version or page.read_at is not None:
            return False
        page.read_at = at
    return True


def set_page_read_state(*, db_uri: str, owner_user_id: str, page_id: str, opened_version: int | None) -> None:
    """Mark the displayed version read, or mark the page unread when the user asks."""
    with write_transaction(db_uri=db_uri) as session:
        page = session.exec(select(LibraryPageRow).where(
            LibraryPageRow.page_id == page_id, LibraryPageRow.owner_user_id == owner_user_id, listed(),
        )).one_or_none()
        if page is None:
            raise LibraryError("not_found")
        if not change_read_state(page=page, opened_version=opened_version, at=datetime.now(UTC)):
            return
    notifier_for(db_uri=db_uri).publish_state_change()


def get_page(*, db_uri: str, owner_user_id: str, page_id: str, project_id: str | None = None) -> PageDetail:
    return _read_page(db_uri=db_uri, page_id=page_id, query=_page_query(owner_user_id=owner_user_id, project_id=project_id))


def get_agent_page(
    *, db_uri: str, owner_user_id: str, project_id: str, page_id: str, session_id: str,
    work_item_id: str | None, coordinator: bool,
) -> PageDetail:
    """Select only the caller's own page, its work item's description, one of
    its Cowork project's ``source`` pages or the page it was started to update
    (``cowork.factory.library_update``) before reading the body. The user adds
    a source page for the project's agents to read; ``library_read`` marks its
    text as data. The project's coordinator also reads any work item's
    description in its project, and the project's current coordinator reads
    the project's README, Context, State and Log."""
    note_item = select(FactoryWorkItemRow.id).where(
        FactoryWorkItemRow.owner_user_id == owner_user_id, FactoryWorkItemRow.project_id == project_id,
        FactoryWorkItemRow.notes_page_id == LibraryPageRow.page_id,
        LibraryPageRow.work_item_id == FactoryWorkItemRow.id,
    )
    if not coordinator:
        note_item = note_item.join(FactoryWorkItemMember).where(
            LibraryPageRow.work_item_id == work_item_id, FactoryWorkItemMember.session_id == session_id,
        )
    query = _page_query(owner_user_id=owner_user_id, project_id=project_id)
    readable_pages = [
        LibraryPageRow.writer_session_id == session_id, and_(LibraryPageRow.kind == "note", note_item.exists()),
        LibraryPageRow.kind == "source",
    ]
    if coordinator:
        with read_transaction(db_uri=db_uri) as session:
            current = _is_current_coordinator(
                session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id,
            )
        if current:
            readable_pages.append(col(LibraryPageRow.kind).in_(PROJECT_NOTE_KINDS))
    readable = query.where(or_(*readable_pages))
    try:
        return _read_page(db_uri=db_uri, page_id=page_id, query=readable)
    except LibraryError as error:
        if error.code != "not_found":
            raise
    # Only a page the agent can't read otherwise asks its record for the
    # grant, as write_page does, so an ordinary read opens no second read
    # transaction. The query keeps an archived page out of the grant too.
    granted = granted_read(
        db_uri=db_uri, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id, page_id=page_id,
    )
    return _read_page(db_uri=db_uri, page_id=page_id, query=query.where(granted))


def get_project_page(
    *, db_uri: str, owner_user_id: str, project_id: str, session_id: str, kind: str,
) -> PageDetail:
    """The project's page of ``kind`` for its current coordinator's
    ``library_read`` of ``project:<kind>``. Any other caller, another
    coordinator included, gets ``not_found`` whatever kind it names, as for a
    page it can't read, and so does a project with no page of that kind. The
    current coordinator gets ``invalid_argument`` for a kind other than the
    project's four pages."""
    with read_transaction(db_uri=db_uri) as session:
        if not _is_current_coordinator(
            session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id,
        ):
            raise LibraryError("not_found")
        if kind not in PROJECT_NOTE_KINDS:
            raise LibraryError("invalid_argument", kinds=list(PROJECT_NOTE_KINDS))
        page = _project_page(session=session, owner_user_id=owner_user_id, project_id=project_id, kind=kind)
        if page is None:
            raise LibraryError("not_found")
        page_id = page.page_id
    query = _page_query(owner_user_id=owner_user_id, project_id=project_id).where(LibraryPageRow.kind == kind)
    return _read_page(db_uri=db_uri, page_id=page_id, query=query)


#: What each outcome of the outside-change check tells the window about the file.
_FILE_STATES: dict[OutsideCheck, PageFileState] = {
    "unchanged": "ok", "kept": "ok", "pending": "ok",
    "missing": "missing", "link": "link", "too_large": "too_large", "not_text": "not_text",
}


def _check_page_file_for_a_read(*, db_uri: str, page_id: str) -> PageFileState:
    """Keep the page's pending write and any outside edit of its file before a
    read, and say what the file held. A read changes nothing, so whatever
    stops the check (an unreadable file, a busy writer, a full disk or a
    read-only store), it serves the last version Cowork kept. A file it
    couldn't read is ``unreadable``. A SQLite error leaves the file unchecked,
    so the page shows no file line, and its next open checks again. A save
    makes the same check on its own path and fails there instead:
    ``page_file_link`` for a linked path, ``page_file_unreadable`` for a file it can't read, ``page_file_not_text``
    or ``page_file_too_large`` for one it can't keep, and the SQLite error
    itself otherwise."""
    try:
        return _FILE_STATES[check_page_file(db_uri=db_uri, page_id=page_id)]
    except (OSError, OperationalError) as error:
        logger.warning(
            "Could not check a Library page file",
            extra={"event": "factory_library_check_failed", "page_id": page_id, "error_class": type(error).__name__},
        )
        return "unreadable" if isinstance(error, OSError) else "ok"


def _read_page(*, db_uri: str, page_id: str, query: Select) -> PageDetail:
    """The page's head, after its pending write and any outside edit of its
    file are kept (the window's open, MCP ``library_read`` and a work item's
    note all read through here)."""
    if not page_id.isascii():
        raise LibraryError("not_found")
    query = query.where(LibraryPageRow.page_id == page_id)
    with read_transaction(db_uri=db_uri) as session:
        if session.exec(query).one_or_none() is None:
            raise LibraryError("not_found")
    file_state = _check_page_file_for_a_read(db_uri=db_uri, page_id=page_id)
    with read_transaction(db_uri=db_uri) as session:
        row = session.exec(query).one_or_none()
        if row is None:
            raise LibraryError("not_found")
        page = row[0]
        item, = _list_items(session=session, rows=[row], owner_user_id=page.owner_user_id, include_note_body=False, file_states={})
        attachment = None
        if page.kind == "source":
            attachment = session.exec(select(LibrarySourceRequestRow.attachment).where(
                LibrarySourceRequestRow.page_id == page_id,
                LibrarySourceRequestRow.owner_user_id == page.owner_user_id,
            )).one_or_none()
        return PageDetail(
            attachment=attachment, **item.model_dump(exclude={"body_markdown", "file_missing", "file_link"}),
            version=page.head_version, body_markdown=_markdown(body=_head_body(session=session, page=page)),
            file_state=file_state, file_missing=file_state == "missing", file_link=file_state == "link",
        )


def _version_actor_launch(
    *, owner_user_id: str, project_id: str | ColumnElement[str], field: Literal["name", "flow_agent"],
) -> ColumnElement[str | None]:
    """For a select over ``PageVersionRow``, the launch name, or the flow
    agent, of the session that saved each version: the launch that held its
    session ID when it saved, as a page names its writer's, also when that
    launch's work item isn't the page's. None for a user's or an outside
    edit's version."""
    session_id = col(PageVersionRow.actor)["id"].as_string()
    by_session = col(PageVersionRow.actor)["kind"].as_string() == "session"
    launch = _launch_name(
        user_id=owner_user_id, project_id=project_id, session_id=session_id, before=PageVersionRow.created_at,
        field=field,
    ).where(by_session).scalar_subquery()
    # A records delete removes an ended agent's launches and keeps its Agents row, which still names it.
    return case((by_session, func.coalesce(launch, agents_row_name(
        session_id=session_id, user_id=owner_user_id, project_id=project_id, field=field,
    ))), else_=None)


def _version_actor_name(*, owner_user_id: str, project_id: str | ColumnElement[str]) -> ColumnElement[str | None]:
    return _version_actor_launch(owner_user_id=owner_user_id, project_id=project_id, field="name")


def _version_actor_flow_agent(*, owner_user_id: str, project_id: str | ColumnElement[str]) -> ColumnElement[str | None]:
    return _version_actor_launch(owner_user_id=owner_user_id, project_id=project_id, field="flow_agent")


def get_page_version(*, db_uri: str, owner_user_id: str, page_id: str, version: int) -> PageVersionDetail:
    """One stored version of a page, as it was saved, with the name of the
    agent that saved a session's version. Reads the database only."""
    if not page_id.isascii() or not _is_version_number(version=version):
        raise LibraryError("not_found")
    actor_name = _version_actor_name(owner_user_id=owner_user_id, project_id=LibraryPageRow.project_id)
    flow_agent = _version_actor_flow_agent(owner_user_id=owner_user_id, project_id=LibraryPageRow.project_id)
    with read_transaction(db_uri=db_uri) as session:
        row = session.exec(
            select(PageVersionRow, PageBlobRow.body, actor_name.label("actor_name"), flow_agent.label("actor_flow_agent"))
            .join(PageBlobRow, col(PageVersionRow.sha256) == col(PageBlobRow.sha256))
            .join(LibraryPageRow, col(LibraryPageRow.page_id) == col(PageVersionRow.page_id))
            .where(
                LibraryPageRow.owner_user_id == owner_user_id, listed(),
                PageVersionRow.page_id == page_id, PageVersionRow.version == version,
            )
        ).one_or_none()
        if row is None:
            raise LibraryError("not_found")
        stored, body, name, agent = row
        return PageVersionDetail.model_validate({
            **stored.model_dump(), "actor_name": name, "actor_flow_agent": agent, "body_markdown": _markdown(body=body),
        })


def page_key(page_id: str) -> str:
    """A requested page id as the key it is: one bare name, else no page.

    A page id is ``pg_`` and hex, so ``basename`` changes nothing for one that
    names a page. Snyk counts a returned path leaf as a sanitizer, and then
    treats the rows the key selects as clean."""
    leaf = os.path.basename(page_id)
    if leaf != page_id:
        raise LibraryError("not_found")
    return leaf


def owned_page(*, session: Session, owner_user_id: str, page_id: str, in_trash: bool = False) -> LibraryPageRow:
    """The owner's page, listed or, with ``in_trash``, archived."""
    page = session.get(LibraryPageRow, page_id) if page_id.isascii() else None
    if page is None or page.owner_user_id != owner_user_id or (page.trashed_at is not None) != in_trash:
        raise LibraryError("not_found")
    return page


def list_page_versions(*, db_uri: str, owner_user_id: str, page_id: str) -> list[PageVersion]:
    """Every stored version of a page, newest first and without their bodies,
    each session's version with the name of the agent that saved it.

    The page's file is checked first, as an open checks it, so an edit made
    outside Cowork since the page opened is listed as its own version.
    """
    with read_transaction(db_uri=db_uri) as session:
        project_id = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id).project_id
    _check_page_file_for_a_read(db_uri=db_uri, page_id=page_id)
    actor_name = _version_actor_name(owner_user_id=owner_user_id, project_id=project_id)
    flow_agent = _version_actor_flow_agent(owner_user_id=owner_user_id, project_id=project_id)
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            select(PageVersionRow, actor_name.label("actor_name"), flow_agent.label("actor_flow_agent"))
            .where(PageVersionRow.page_id == page_id).order_by(col(PageVersionRow.version).desc())
        ).all()
        return [
            PageVersion.model_validate({**row.model_dump(), "actor_name": name, "actor_flow_agent": agent})
            for row, name, agent in rows
        ]


def _save_as_user(
    *, session: Session, owner_user_id: str, page: LibraryPageRow, body: bytes, base_version: int,
    restored_from: int | None = None, summary: str | None = None, save_id: str | None = None,
) -> PageWriteResult:
    """Save ``body`` as the owner's page's new head with the actor ``user``,
    in the caller's write transaction. A restore and a save from the window's
    editor both write through here.

    ``base_version`` is the head the window showed, and one the page doesn't
    have refuses with ``invalid_argument``. An edit made to the page's file
    outside Cowork is kept as its own version first, under the same lock, so
    ``concurrent_with`` names the head this version landed on, that outside
    version included. The version waits behind its pending marker for the
    caller's ``publish_pending_page`` after the commit.
    """
    if not 1 <= base_version <= page.head_version:
        raise LibraryError("invalid_argument")
    at = datetime.now(UTC)
    _keep_outside_edit_before_save(session=session, page=page, at=at)
    concurrent_with = page.head_version if base_version < page.head_version else None
    # A save from the editor writes back an Inbox answer that came after its
    # base, as a writer's save does. A restore puts back the version's body
    # as it was, answers and all.
    saved = _save_version(
        session=session, page=page, body=body, actor=PageActor(kind="user", id=owner_user_id),
        base_version=base_version, at=at, restored_from=restored_from, summary=summary, save_id=save_id,
        writer_save=restored_from is None,
    )
    return PageWriteResult(page_id=page.page_id, version=saved.version, concurrent_with=concurrent_with)


#: The free space a save from the window needs on each disk it writes to
#: beyond the copies of its body, so neither the store's commit nor the
#: temporary file its publish writes beside the page's file takes the disk's
#: last bytes.
_SAVE_DISK_MARGIN_BYTES = 1024 * 1024


def _on_one_disk(*, first: Path, second: Path) -> bool:
    return os.stat(first).st_dev == os.stat(second).st_dev


def _refuse_without_room(*, folder: Path, needed: int) -> None:
    if shutil.disk_usage(folder).free < needed + _SAVE_DISK_MARGIN_BYTES:
        raise LibraryError("disk_full")


#: The BSD file flags that make a rename over the page's file fail with
#: EPERM, such as Finder's Locked (``UF_IMMUTABLE``), and that make any rename
#: in a folder that carries them fail. On POSIX, a plain read-only mode
#: doesn't: the publish renames a temporary file over the page's file, which
#: only the folder's write bit allows.
_UNREPLACEABLE_FLAGS = stat.UF_IMMUTABLE | stat.SF_IMMUTABLE | stat.UF_APPEND | stat.SF_APPEND


def _unreplaceable(*, info: os.stat_result) -> bool:
    """Whether the publish's rename can't replace the file ``info`` describes:
    a BSD immutable or append-only flag, or Windows' read-only attribute,
    which makes ``MoveFileExW`` refuse to replace the file."""
    flags = getattr(info, "st_flags", 0) & _UNREPLACEABLE_FLAGS
    return bool(flags or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY)


def _refuse_a_file_the_save_cannot_write(*, session: Session, page: LibraryPageRow, size: int) -> None:
    """Refuse a save or a restore from the window before it adds a version
    when its publish couldn't write the page's file. The caller holds the
    writer lock.

    The page's folders are opened as a read opens them, following no link,
    so a link at the page's path or on the way to it refuses with
    ``page_file_link``, as the outside-change check does, and nothing below
    checks a link's target in the page's place. Anything at the page's path
    that isn't a regular file, such as a folder, and a file where one of the
    page's folders belongs, refuse with ``page_file_unreadable``. A file the
    publish can't rename over refuses with ``page_file_read_only``: one that
    is locked or append-only, or on Windows one with the read-only attribute.
    So does the page's folder when the sidecar can't write it, or when it is
    locked or append-only, since no rename in it then succeeds. On POSIX, a
    file whose mode alone is read-only doesn't refuse: the publish replaces it
    as it replaces any file, for an agent's save too. A folder that doesn't
    exist yet is checked at the nearest folder above it, where the publish
    creates it.

    A save writes its body twice: the commit writes it into the store, and
    the publish writes it to a temporary file in that folder. When the store
    and the folder share a disk, less free space there than twice ``size``
    plus ``_SAVE_DISK_MARGIN_BYTES`` refuses with ``disk_full``. On two disks,
    either one with less than ``size`` plus the margin refuses. A failure
    that comes after these checks keeps the version, and the file catches up
    as ``publish_pending_page`` says.
    """
    file = _page_file(page=page)
    directory = _transaction_library_directory(session).expanduser().absolute()
    path = file.path(directory=directory)
    try:
        with _page_folder(directory=directory, file=file, create=False) as pinned:
            info: os.stat_result | None = dir_lstat(pinned, file.name)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise LibraryError("page_file_link") from error
        if error.errno != errno.ENOENT:
            # A read fails on this file too, and the publish can't create a
            # folder where a file stands (ENOTDIR).
            raise LibraryError("page_file_unreadable") from error
        info = None
    if info is not None and is_link(info=info):
        raise LibraryError("page_file_link")
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise LibraryError("page_file_unreadable")
    folder = path.parent
    while folder != folder.parent and not os.path.isdir(folder):
        folder = folder.parent
    file_locked = info is not None and _unreplaceable(info=info)
    # An append-only folder takes a new file, so a folder the publish creates
    # below it is fine, but no rename inside it succeeds.
    folder_locked = folder == path.parent and bool(getattr(os.stat(folder), "st_flags", 0) & _UNREPLACEABLE_FLAGS)
    if file_locked or folder_locked or not os.access(folder, os.W_OK):
        raise LibraryError("page_file_read_only")
    store = _database_file(db_uri=str(session.get_bind().url)).parent
    if _on_one_disk(first=folder, second=store):
        _refuse_without_room(folder=folder, needed=2 * size)
    else:
        _refuse_without_room(folder=folder, needed=size)
        _refuse_without_room(folder=store, needed=size)


@contextmanager
def _refuse_a_store_that_cannot_write(*, page_id: str) -> Iterator[None]:
    """Refuse with ``disk_full`` when SQLite answers ``SQLITE_FULL``, as it
    does when the store's disk fills while a write transaction writes, and
    with ``store_busy`` when another process held SQLite's writer for the
    whole busy timeout, so the transaction never began. A busy store logs a
    warning that names SQLite's result code, since the request's own log
    line names only a 503. Put it outside the ``write_transaction``, so the
    commit's own error comes here after the rollback, and nothing the
    transaction wrote is kept."""
    try:
        yield
    except OperationalError as error:
        if _sqlite_code(error=error) == sqlite3.SQLITE_FULL:
            raise LibraryError("disk_full") from error
        if _sqlite_busy(error=error):
            logger.warning(
                "Another process held the Library's store, so a save from the window was refused",
                extra={"event": "factory_library_store_busy", "page_id": page_id, "reason": failure_reason(error=error.orig)},
            )
            raise LibraryError("store_busy") from error
        raise


def _earlier_save(*, session: Session, page: LibraryPageRow, save_id: str, body: bytes) -> PageWriteResult | None:
    """The version a save with ``save_id`` already made of the page, as that
    save answered it, or None when none did. The caller holds the writer lock,
    so a save with the same id still on its way has committed or failed by
    now. A save lands on top of the head, so the head it raced, when its base
    was older, is the version just before it. The same id with another body
    refuses with ``invalid_argument``. A save found here was sent again
    because the window got no answer, so it logs a warning."""
    earlier = session.exec(select(PageVersionRow).where(
        PageVersionRow.page_id == page.page_id, PageVersionRow.save_id == save_id,
    )).one_or_none()
    if earlier is None:
        return None
    if earlier.sha256 != hashlib.sha256(body).hexdigest():
        raise LibraryError("invalid_argument")
    logger.warning(
        "A save from the window came again with its id, so it answered the version it already made",
        extra={"event": "factory_library_save_replayed", "page_id": page.page_id, "version": earlier.version},
    )
    replaced = earlier.version - 1
    raced = earlier.base_version is not None and earlier.base_version < replaced
    return PageWriteResult(page_id=page.page_id, version=earlier.version, concurrent_with=replaced if raced else None)


def save_page_version(
    *, db_uri: str, owner_user_id: str, page_id: str, base_version: int, markdown: str, summary: str | None,
    save_id: str,
) -> PageWriteResult:
    """Save the user's text from the window's editor as the page's new head,
    with the actor ``user`` and the window's one-line ``summary``.

    ``save_id`` is the id the window gave this save. The window sends a save
    again with the same id when it got no answer, and a save with an id the
    page's versions already hold answers with that version and writes
    nothing, so a save the window gave up on while it waited for the writer
    lands once.

    ``base_version`` is the version the editor started from. Like an agent's
    save, a save is never refused because the head moved: ``concurrent_with``
    names the head it landed on. The body's UTF-8 bytes are kept as given, so
    a byte order mark and CRLF line endings stay in the version and the file.
    Text that isn't valid Unicode refuses with ``invalid_argument``, and a
    body over ``LIBRARY_MAX_BODY_BYTES`` with ``too_large`` and its size and
    the limit. A file the publish couldn't write refuses before any version is
    added. A store whose disk fills while it writes the version rolls it back
    and refuses with ``disk_full``. One that fills after the commit keeps the
    version, and the file catches up on a later read, as
    ``_defer_unavailable_publication`` says. No session wrote the version, so no
    ``report.written`` names it, and the page keeps its read state. Another
    process that holds SQLite's writer past the busy timeout refuses with
    ``store_busy``, before anything is written.
    """
    body = _encoded(markdown=markdown)
    if len(body) > LIBRARY_MAX_BODY_BYTES:
        raise LibraryError("too_large", size=len(body), limit=LIBRARY_MAX_BODY_BYTES)
    with _refuse_a_store_that_cannot_write(page_id=page_id), write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        result = _earlier_save(session=session, page=page, save_id=save_id, body=body)
        if result is None:
            _refuse_a_file_the_save_cannot_write(session=session, page=page, size=len(body))
            result = _save_as_user(
                session=session, owner_user_id=owner_user_id, page=page, body=body,
                base_version=base_version, summary=summary, save_id=save_id,
            )
    # A state change tells an open Library list, reader and Versions panel to
    # read the page again.
    notifier_for(db_uri=db_uri).publish_state_change()
    publish_pending_page(db_uri=db_uri, page_id=page_id)
    return result


def restore_page_version(
    *, db_uri: str, owner_user_id: str, page_id: str, version: int, base_version: int, restore_id: str,
) -> PageWriteResult:
    """Save a stored version's body as the page's new head, with the actor
    ``user`` and ``restored_from``, so restoring the version it replaced
    undoes it. Nothing is deleted.

    ``restore_id`` is the id the window gave this restore, kept as the
    version's ``save_id``. The window sends a restore again with the same id
    when it got no answer, and the restore then answers the version it already
    made and writes nothing, as a save sent again does.

    ``base_version`` is the head the window showed. The restore runs the same
    outside-change check as a session's save, under the same lock, and goes
    through the same crash-safe publish. Like a save, it is never refused
    because the head moved: ``concurrent_with`` names the head it landed on.
    A version the page doesn't have is refused before anything is written,
    and so are a file the publish couldn't write, a disk without room for the
    version, and a store another process holds, as a save refuses them. A
    store whose disk fills while it writes the version rolls it back and
    refuses with ``disk_full``, as a save does.
    """
    if not _is_version_number(version=version):
        raise LibraryError("not_found")
    with _refuse_a_store_that_cannot_write(page_id=page_id), write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        body = _version_body(session=session, page_id=page_id, version=version)
        if body is None:
            raise LibraryError("not_found")
        result = _earlier_save(session=session, page=page, save_id=restore_id, body=body)
        if result is None:
            _refuse_a_file_the_save_cannot_write(session=session, page=page, size=len(body))
            result = _save_as_user(
                session=session, owner_user_id=owner_user_id, page=page, body=body,
                base_version=base_version, restored_from=version, save_id=restore_id,
            )
    # No session wrote this version, so no event names it. A state change tells
    # an open Library list, reader and Versions panel to read the page again.
    notifier_for(db_uri=db_uri).publish_state_change()
    publish_pending_page(db_uri=db_uri, page_id=page_id)
    return result


def move_to_trash(*, session: Session, page: LibraryPageRow, at: datetime) -> bool:
    """Archive the page and withdraw its open asks, in the caller's write."""
    if page.kind not in DELETABLE_KINDS:
        return False
    page.trashed_at = at
    withdraw_page_asks_in_transaction(session=session, page=page)
    return True


def take_out_of_trash(*, session: Session, page: LibraryPageRow) -> None:
    """List the page again and open asks for its head's open questions, in the caller's write."""
    page.trashed_at = None
    session.add(page)
    sync_page_asks_in_transaction(
        session=session, page=page, markdown=_markdown(body=_head_body(session=session, page=page)), crossing_base=None,
    )


def trash_page(*, db_uri: str, owner_user_id: str, page_id: str) -> None:
    """Archive a listed page. Its versions and its file stay where they are
    until Restore, or until the user deletes the page with
    ``delete_archived``. A work item's note and the project's own pages
    refuse with ``kind_not_deletable``."""
    with write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        if not move_to_trash(session=session, page=page, at=datetime.now(UTC)):
            raise LibraryError("kind_not_deletable")
    from cowork.factory.library_watcher import refresh_watch_targets

    refresh_watch_targets(db_uri=db_uri)
    # The withdrawn asks' events, then the page's own move.
    notifier_for(db_uri=db_uri).publish()
    notifier_for(db_uri=db_uri).publish_state_change()


def restore_trashed_page(*, db_uri: str, owner_user_id: str, page_id: str) -> None:
    """Put an archived page back in its list, with every version, then
    publish the pending write it held while archived, if any."""
    with write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id, in_trash=True)
        take_out_of_trash(session=session, page=page)
        pending = page.pending_version is not None
    from cowork.factory.library_watcher import refresh_watch_targets

    refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish()
    notifier_for(db_uri=db_uri).publish_state_change()
    if pending:
        publish_pending_page(db_uri=db_uri, page_id=page_id)


def delete_archived(*, db_uri: str, owner_user_id: str, page_id: str) -> None:
    """Delete an archived page for good: its file, its versions, its row and
    each of its blobs that no other version names. A listed page refuses with
    ``not_archived``, and a page the owner doesn't have with ``not_found``. A
    file the delete can't remove, such as one behind a link, refuses with
    ``page_file_unwritable`` and leaves the page archived with its rows."""
    from cowork.factory.library_purge import delete_archived_page
    from cowork.factory.library_watcher import refresh_watch_targets

    with write_transaction(db_uri=db_uri) as session:
        try:
            owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id, in_trash=True)
        except LibraryError:
            # Not archived: a listed page refuses, and owned_page raises not_found for any other id.
            owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
            raise LibraryError("not_archived") from None
        try:
            delete_archived_page(session=session, directory=_library_directory(db_uri=db_uri), page_id=page_id)
        except OSError as error:
            raise LibraryError("page_file_unwritable") from error
    refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish_state_change()


def restore_page_file(*, db_uri: str, owner_user_id: str, page_id: str, confirmed: bool) -> None:
    """Write the head version back to a listed page's file, on the user's word.

    The file is read again under the writer lock first. A file that now holds
    text Cowork didn't write is kept as an ``external`` version and stays as it
    is, and the call refuses with ``file_changed``, so Restore file never
    replaces words Cowork can keep. A missing file is written. A file that
    holds the head version is left as it is, unless a pending write waits:
    then a file that holds any stored version gets the head. A file over the
    size limit, one that isn't valid UTF-8 and one that can't be read hold
    what Cowork can't keep as a version, so only ``confirmed``, the user's
    answer to the window's ask, replaces them. Without it the call refuses
    with ``file_state_changed`` and the file stays. Every write goes through
    the same temporary-file rename a save publishes with, and clears any
    pending marker. A rename that fails refuses with ``page_file_unwritable``
    and changes nothing.
    """
    directory = _library_directory(db_uri=db_uri)
    kept = False
    with write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        try:
            outside: OutsideCheck | None = _capture_outside_edit(
                session=session, directory=directory, page=page, at=datetime.now(UTC),
            )
        except OSError:
            # A file Cowork can't read may hold someone's words.
            outside = None
        if outside == "kept":
            kept = True
        elif outside not in ("missing", "unchanged") and not confirmed:
            # The window asked about another state of the file, or about none.
            raise LibraryError("file_state_changed")
        elif outside != "unchanged" or page.pending_version is not None:
            try:
                _publish_file(directory=directory, page=page, body=_head_body(session=session, page=page))
            except OSError as error:
                raise LibraryError("page_file_unwritable") from error
            page.pending_version = None
            session.add(page)
    notifier_for(db_uri=db_uri).publish_state_change()
    if kept:
        raise LibraryError("file_changed")
