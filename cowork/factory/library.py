"""Keep Library history in the store and publish its current Markdown files."""

import errno
import hashlib
import logging
import os
import posixpath
import re
import shutil
import sqlite3
import stat
import time
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import accumulate
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal, NamedTuple
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, and_, case, func, or_
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import Select

from cowork.common.paths import (
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_rmdir,
    dir_unlink,
    dir_unlink_staged_links,
    dir_utime,
    file_identity,
    is_child_name,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.migration_backup import failure_reason
from cowork.db.session import sqlite_database_file
from cowork.factory.caller import in_org_mode
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, LIBRARY_MAX_FILE_BYTES
from cowork.factory.dialect import bound_db_uri, sqlite_code
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import Harness, ReportWritten, ReportWrittenData, ResumeCardWritten, ResumeCardWrittenData
from cowork.factory.library_contracts import (
    ANALYSIS_KINDS,
    AUTO_LOG_VALUE_MAX_CHARS,
    DELETABLE_KINDS,
    IMAGE_KIND,
    LOG_ENTRY_MAX_CHARS,
    LOG_HEADING,
    PAGE_KINDS,
    PROJECT_NOTE_KINDS,
    PROJECT_PAGE_TEMPLATES,
    LibraryPage,
    NameFolding,
    PageActor,
    PageDetail,
    PageFileState,
    PageListItem,
    PageVersion,
    PageVersionDetail,
    PageVersionList,
    PageVersionRun,
    PageWriteResult,
    created_page_id,
    description_markdown,
    initial_path,
    names_image_file,
    one_line_summary,
    page_folder,
    summary_line,
)
from cowork.factory.findings_asks import same_question, sync_page_asks_in_transaction, withdraw_page_asks_in_transaction
from cowork.factory.findings_document import contributed_lines, findings_page_id, item_findings_id, latest_contributors, shared_findings
from cowork.factory.findings_section import (
    _LEADING_BLANK_LINES, SECTION_HEADING, _appended_text, _line_ends_before_an_append, _visible_lines, merged_questions,
    page_lines, question_keys, read_needs_your_word, section_body, section_headings, sections, unclosed_block_end,
    with_answer,
)
from cowork.factory.findings_stages import (
    EARLIER_DESCRIPTION, SESSION_HEADING, dated_decisions, demoted, holds_only_dated_decisions, lines_around_report,
    section_text, with_decisions, with_report_in_the_old_layout, with_section,
)
from cowork.factory.library_linear_state import Ticket, page_syncs
from cowork.factory.library_listing import folder_tree_page, listed
from cowork.factory.library_text_index import drop_page_text, kick_text_index, page_text_matches, replace_page_text
from cowork.factory.library_update import granted_page, granted_read
from cowork.factory.mail import write_notice_in_transaction
from cowork.factory.measurement_contracts import EventSource
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryFindingsHandoff,
    FactoryProjectLibraryFolder,
    FactorySessionRecordRow,
    FactorySessionRow,
    FactoryWorkItemMember,
    FactoryWorkItemRow,
    LibraryPageRow,
    LibrarySourceRequestRow,
    LibraryThreadRow,
    LibraryTrayNoteRow,
    LibraryTraySendRow,
    LibraryUnlistedFile,
    PageBlobRow,
    PageFileOrigin,
    PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.records import record_page_answer_in_transaction
from cowork.factory.session_launches import active_agent_launch_in_transaction, stored_projection
from cowork.factory.session_rows import agents_row_name
from cowork.factory.shared_context import SHARED_PAGE_KINDS, shared_context_enabled
from cowork.factory.source_page_body import inline_text
from cowork.factory.tray_joins import answer_sends_with_outside_edit, answer_sends_with_version
from cowork.factory.user_story import StoryUpdate, signed_story_version
from cowork.factory.watch_inventory import FileStamp, child_stamp
from cowork.factory.watched_files import (
    FileRead,
    NamedFileSnapshot,
    _check_parts,
    is_link,
    named_folder,
    read_child_file_snapshot,
    read_named_file,
    read_named_file_snapshot,
)
from cowork.factory.work_item_contracts import FlowAgent, SubSessionLink, WorkItem
from cowork.factory.write_path import publish_library_page_after_commit, read_transaction, startup_sessions, write_transaction
from cowork.models.project import Project
from cowork.services.artifact_files import MAX_PATH_PARTS
from cowork.services.comment_images import IMAGE_ID
from cowork.services.projects import display_label


if TYPE_CHECKING:
    from cowork.factory.library_purge import SetAsideMarker

logger = logging.getLogger(__name__)

#: The Versions panel's summary of a version that writes an Inbox answer back under its item.
ANSWER_WRITTEN_BACK_SUMMARY = "Answer written back"
#: The Versions panel's summaries of a version that records the person's word on the text the window showed them
#: (``confirm_shown_text_in_transaction``): a User story they started a to-do from, and a resume card they resumed
#: an agent from.
STARTED_FROM_SHOWN_SUMMARY = "Started from this text"
RESUMED_FROM_SHOWN_SUMMARY = "Resumed from this card"
#: The longest wait between two of the user's saves that still puts them in one run (``_version_runs``).
VERSION_RUN_GAP = timedelta(minutes=10)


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
    writer_session_id: str | None = None, writer_flow_agent: FlowAgent | None = None, path: str | None = None,
    file_origin: PageFileOrigin = "cowork", names: NameFolding = NameFolding(), page_id: str | None = None,
) -> LibraryPageRow:
    """A new page row, not yet added. Its path is ``path``, else the one
    ``initial_path`` makes from the title, the day and the new page id, and
    its key is the path under ``names``, its Library folder's rule. A path
    ``initial_path`` makes is lowercase ASCII, which every rule keys as
    itself, so a page Cowork names needs no folder's rule."""
    if not is_child_name(project_id):
        raise LibraryError("invalid_argument")
    page_id = page_id or f"pg_{uuid4().hex}"
    if path is None:
        path = initial_path(title=title, kind=kind, day=at.date(), page_id=page_id)
    return LibraryPageRow(
        page_id=page_id, owner_user_id=owner_user_id, project_id=project_id, kind=kind, title=title,
        path=path, path_key=names.key(path=path), file_origin=file_origin, writer_session_id=writer_session_id,
        writer_flow_agent=writer_flow_agent, work_item_id=work_item_id, head_version=0, pending_version=None,
        created_at=at, updated_at=at,
    )


def save_body_blob(*, session: Session, body: bytes) -> str:
    digest = hashlib.sha256(body).hexdigest()
    if session.exec(select(PageBlobRow.sha256).where(PageBlobRow.sha256 == digest)).first() is None:
        session.add(PageBlobRow(sha256=digest, body=body))
    return digest


#: The integers a SQLite column holds.
_SQLITE_INTEGERS = range(-(2**63), 2**63)


def store_file_stamp(*, session: Session, page: LibraryPageRow, stamp: FileStamp | None) -> None:
    """Keep ``stamp`` as the page file's stamp, in the caller's write, or
    keep none with None. Every write and clear of a page's stamp goes
    through here: the listing's from its walk, a read's that proved the file
    holds the head (``_proven_stamp``), the watcher's and the start check's
    for a page whose text Cowork hasn't read yet, and each new head's clear
    (``_save_version``). A stamp with a number no SQLite column holds, such
    as a time past the year 2262 in nanoseconds, is kept as none, so the
    file's next check reads it.

    On a page whose text Cowork hasn't read yet (``head_version`` 0), a
    stamp other than the one the page keeps deletes the page's words from
    the word index, since they are the file's as that stamp named it, so
    the index's next pass reads the file again
    (``cowork.factory.library_text_index``). A page not yet written has
    no words to delete.

    An image has no version to date it, so its ``updated_at`` follows its
    file: a kept stamp of a regular file dates the page by the file's
    modification time."""
    if stamp is not None and not all(
        number in _SQLITE_INTEGERS for number in (stamp.links, stamp.mode, stamp.size, stamp.modified, stamp.changed)
    ):
        stamp = None
    if page.head_version == 0 and sa_inspect(page).has_identity and stamp != stored_file_stamp(page=page):
        drop_page_text(session=session, page_id=page.page_id)
    if page.kind == IMAGE_KIND and stamp is not None and stat.S_ISREG(stamp.mode):
        from cowork.factory.library_folder import _file_time

        page.updated_at = _file_time(ns=stamp.modified)
    page.file_device = None if stamp is None else str(stamp.device)
    page.file_inode = None if stamp is None else str(stamp.inode)
    page.file_links = None if stamp is None else stamp.links
    page.file_mode = None if stamp is None else stamp.mode
    page.file_size = None if stamp is None else stamp.size
    page.file_mtime_ns = None if stamp is None else stamp.modified
    page.file_ctime_ns = None if stamp is None else stamp.changed
    session.add(page)


def stored_file_stamp(*, page: LibraryPageRow) -> FileStamp | None:
    """The page file's stamp the page keeps (``store_file_stamp``), or None while it keeps none."""
    if (page.file_device is None or page.file_inode is None or page.file_links is None or page.file_mode is None
            or page.file_size is None or page.file_mtime_ns is None or page.file_ctime_ns is None):
        return None
    return FileStamp(
        device=int(page.file_device), inode=int(page.file_inode), links=page.file_links, mode=page.file_mode,
        size=page.file_size, modified=page.file_mtime_ns, changed=page.file_ctime_ns,
    )


def _append_version_to_history(
    *, session: Session, page: LibraryPageRow, body: bytes, actor: PageActor, base_version: int | None,
    at: datetime, restored_from: int | None = None, summary: str | None = None, save_id: str | None = None,
    agent_state_lines: int | None = None,
) -> int:
    """Allocate the next immutable version. The caller installs the visible head in the same transaction."""
    digest = save_body_blob(session=session, body=body)
    page.head_version += 1
    # Make the parent keys visible before inserting the version's two foreign keys.
    session.flush()
    session.add(PageVersionRow(
        page_id=page.page_id, version=page.head_version, sha256=digest, actor=actor.model_dump(),
        base_version=base_version, created_at=at, restored_from=restored_from, summary=summary, save_id=save_id,
        agent_state_lines=agent_state_lines,
    ))
    return page.head_version


def _save_version(
    *, session: Session, page: LibraryPageRow, body: bytes, actor: PageActor,
    base_version: int | None, at: datetime, restored_from: int | None = None, summary: str | None = None,
    save_id: str | None = None, writer_save: bool = False, keep_read: bool = False, agent_state_lines: int | None = None,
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

    The page waits for its publish (``pending_version``), unless pages have no
    files (``pages_have_files``). Its file stamp goes, since the file doesn't
    hold the new head yet. A caller that knows the file holds it keeps the
    stamp again after.
    The new head's text replaces the page's words in the word index
    (``replace_page_text``). A User story's new head goes on its work item's
    open Linear ticket card too (``refresh_ticket_story_in_transaction``).
    """
    page.updated_at = at
    if actor.kind == "session" and restored_from is None and not keep_read:
        page.read_at = None
    store_file_stamp(session=session, page=page, stamp=None)
    version = _append_version_to_history(session=session, page=page, body=body, actor=actor,
                                         base_version=base_version, at=at, restored_from=restored_from,
                                         summary=summary, save_id=save_id, agent_state_lines=agent_state_lines)
    page.pending_version = version if pages_have_files() else None
    markdown = _markdown(body=body)
    replace_page_text(session=session, page_id=page.page_id, text=markdown)
    if page.kind == "user_story":
        from cowork.factory.linear_writes import refresh_ticket_story_in_transaction

        refresh_ticket_story_in_transaction(db=session, page=page)
    synced = sync_page_asks_in_transaction(
        session=session, page=page, markdown=markdown, crossing_base=base_version if writer_save else None,
        contributor=actor.id if actor.kind == "session" else None,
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


class UserStoryHead(NamedTuple):
    page_id: str
    version: int
    markdown: str


def read_user_story_in_transaction(*, session: Session, item: WorkItem) -> UserStoryHead | None:
    """The work item's User story at its head, in the caller's transaction, or None for a work item with no such
    page."""
    page = session.get(LibraryPageRow, item.notes_page_id) if item.notes_page_id is not None else None
    if page is None:
        return None
    return UserStoryHead(page.page_id, page.head_version, _markdown(body=_head_body(session=session, page=page)))


def page_version_markdown_in_transaction(*, session: Session, page_id: str, version: int) -> str | None:
    """The text of one version of a page, in the caller's transaction, or None for a version the page doesn't have."""
    body = _version_body(session=session, page_id=page_id, version=version)
    return None if body is None else _markdown(body=body)


def create_work_item_note(*, session: Session, row: FactoryWorkItemRow, text: str | None) -> str:
    """Add the User story inside the item's own create transaction."""
    markdown = text if text is not None else description_markdown(title=row.title, urls=(source["url"] for source in row.sources))
    body = _body_bytes(markdown=markdown)
    page = _new_page(
        owner_user_id=row.owner_user_id, project_id=row.project_id, work_item_id=row.id,
        title=row.title, kind="user_story", at=row.created_at,
    )
    _save_version(
        session=session, page=page, body=body, actor=PageActor(kind="user", id=row.owner_user_id),
        base_version=None, at=row.created_at,
    )
    row.notes_page_id = page.page_id
    return page.page_id


def save_note_text_in_transaction(
    *, session: Session, owner_user_id: str, page_id: str, markdown: str, base_version: int | None, save_id: str,
) -> int | None:
    """Save ``markdown`` as the new head of the owner's page ``page_id``, a to-do's note at its Start or a work item's
    User story from its ticket's card, by the user, in the caller's write, as a save from the window's editor writes it
    (``_save_as_user``), with ``save_id``, the id of that Start or card. ``base_version`` is the page's version the text
    was read at, and None bases it on the head. A base older than the head lands on top of the newer version and keeps
    its base, as a window save with that base does, so the newer edit stays in the page's versions.

    The head's own text on the base the window showed is the person's word on that text: when it holds an outside
    edit, the Start records it as theirs (``confirm_shown_text_in_transaction``), so the agent follows the
    User story the person started it from, an edit they made in their own editor included.

    Returns the new version, or None when the person changed nothing and nothing was recorded: the text is the
    head's, or, with an older base, that base's own. The caller publishes the pending version after its commit.
    Raises ``LibraryError`` with a code in ``work_item_contracts.TODO_NOTE_REFUSALS``: ``invalid_argument`` for a
    base the page doesn't have, and the file refusals of ``_keep_outside_edit_before_save``."""
    page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
    base = page.head_version if base_version is None else base_version
    body = _body_bytes(markdown=markdown)
    if body == _head_body(session=session, page=page):
        return None if base_version is None else confirm_shown_text_in_transaction(
            session=session, page=page, shown_version=base_version, save_id=save_id,
            summary=STARTED_FROM_SHOWN_SUMMARY,
        )
    if 1 <= base < page.head_version and body == _version_body(session=session, page_id=page.page_id, version=base):
        return None
    return _save_as_user(
        session=session, owner_user_id=owner_user_id, page=page, body=body, base_version=base, save_id=save_id,
    ).version


def confirm_shown_text_in_transaction(
    *, session: Session, page: LibraryPageRow, shown_version: int, save_id: str, summary: str,
) -> int | None:
    """Record the person's word on the text the window showed them, version
    ``shown_version`` of the page, in the caller's write, when they start a
    to-do from the Start box or confirm a resume over that text unchanged.
    The record is a version by the user that holds the head's own bytes,
    with ``save_id``, the id of that Start or confirm, and ``summary``, so
    the page's outside edit reads as the person's from it on
    (``_outside_edit_in_own_folder_in_transaction``).

    Only a head the window showed whose text holds an outside edit that no
    word of the person's covers gets one. A head that moved since stays as it
    is, so an edit nobody looked at, such as a teammate's commit that landed
    after the window read the page, stays reference data, and every other
    page keeps its versions. The record never writes the person's file: with
    no pending write before it, none waits after it, and a pending write
    still publishes the same bytes.

    Returns the new version, or None when it records nothing.
    """
    if shown_version != page.head_version or not _outside_edit_in_own_folder_in_transaction(
        session=session, page=page, version=shown_version,
    ):
        return None
    pending = page.pending_version
    saved = _save_version(
        session=session, page=page, body=_head_body(session=session, page=page),
        actor=PageActor(kind="user", id=page.owner_user_id), base_version=shown_version, at=datetime.now(UTC),
        summary=summary, save_id=save_id,
    )
    if pending is None:
        page.pending_version = None
        session.add(page)
    return saved.version


def delete_work_item_note_in_transaction(
    *, session: Session, page: LibraryPageRow, marked: "SetAsideMarker | None",
) -> None:
    """Delete a to-do's note for good with the to-do, in the caller's write: its file, its versions, its row
    and each of its blobs that no other version names (``delete_page``). In a project's own Library folder, the file
    of a note Cowork made there (``file_origin`` ``cowork``) goes only while it holds a version Cowork wrote, checked on
    the very file under ``marked``, the hidden name ``settle_and_mark_in_transaction`` recorded in a write before; a file it
    keeps, or can't reach as the folder is away, raises ``PageFileKept``. A note whose file is the person's
    (``file_origin`` ``folder``), one whose file the folder's Save found at its path, keeps its file byte for byte,
    also while the folder is away, and the same write records its path in ``library_unlisted_files``, so no listing
    lists it. A file the delete can't remove refuses with ``page_file_unwritable``, and the caller's write keeps
    every row."""
    from cowork.factory.library_purge import delete_page

    try:
        delete_page(session=session, page=page, marked=marked)
    except (OSError, PageLocationError) as error:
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


#: The Versions panel's summary of the version that records the person's hand-over, at a Library folder Save, of a
#: top-level file as one of the project's own pages (``hand_over_project_page_in_transaction``). It records the
#: hand-over, not the person's word on the file's text, which the Save's dialog never showed.
HANDED_OVER_SUMMARY = "Made the project's page at Save"


def untouched_project_page(*, session: Session, page: LibraryPageRow, store: Path) -> bool:
    """Whether ``page``, one of the project's README, Context, State or Log
    pages, is still the template ``create_project_pages_in_transaction``
    made, which nobody has written, read into a thread or named since: its
    one version, by the user, the path Cowork gave it, and no ask, session update, thread,
    tray note, tray send or source request that names it. Its file in
    ``store``, the store's Library folder, holds that version or is gone, so
    an edit the person made there in their own editor, which Cowork hasn't
    kept as a version yet, counts as written. A Library action's
    receipt names only pages it archived, and none of these four kinds can be
    archived (``DELETABLE_KINDS``). Such a page holds nothing a hand-over at
    a Library folder Save would lose, so the Save may delete it and take the
    person's file in its place (``drop_untouched_project_page_in_transaction``).
    The coordinator's go publishes its templates after its answer
    (``publish_new_pages_after``), and a publish that waits leaves version 1
    pending until the page's next read or the sidecar's next start. A pending
    version 1 is still the template, so the Save may take its place whether
    or not that publish ran; the publish then finds no page to publish."""
    if (page.kind not in PROJECT_NOTE_KINDS or page.head_version != 1 or page.file_origin != "cowork"
            or created_page_id(path=page.path) != page.page_id):
        return False
    first = session.get(PageVersionRow, (page.page_id, 1))
    if first is None or first.actor.get("kind") != "user":
        return False
    page_id = page.page_id
    named_by = (
        select(AskRow.ask_id).where(or_(AskRow.page_id == page_id, AskRow.update_page_id == page_id)),
        select(FactorySessionRecordRow.session_id).where(FactorySessionRecordRow.update_page_id == page_id),
        select(LibraryThreadRow.page_id).where(LibraryThreadRow.page_id == page_id),
        select(LibraryTrayNoteRow.page_id).where(LibraryTrayNoteRow.page_id == page_id),
        select(LibraryTraySendRow.page_id).where(LibraryTraySendRow.page_id == page_id),
        select(LibrarySourceRequestRow.page_id).where(LibrarySourceRequestRow.page_id == page_id),
    )
    if any(session.exec(query.limit(1)).first() is not None for query in named_by):
        return False
    try:
        location = _store_page_location(store=store, page=page)
    except PageLocationError:
        return False
    return store_file_holds_only(location=location, digests=frozenset({first.sha256}))


def _project_page(*, session: Session, owner_user_id: str, project_id: str, kind: str) -> LibraryPageRow | None:
    """The project's page of ``kind``: its one listed page of that kind for the owner and project."""
    return session.exec(select(LibraryPageRow).where(
        LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id,
        LibraryPageRow.kind == kind, listed(),
    ).order_by(col(LibraryPageRow.created_at), LibraryPageRow.page_id)).first()


def project_page_ids(*, session: Session, owner_user_id: str, project_id: str, kinds: Sequence[str]) -> dict[str, str]:
    """The id of the project's page of each of ``kinds`` it has (``_project_page``), by kind."""
    pages = {kind: _project_page(session=session, owner_user_id=owner_user_id, project_id=project_id, kind=kind)
             for kind in kinds}
    return {kind: page.page_id for kind, page in pages.items() if page is not None}


def is_current_coordinator(*, session: Session, owner_user_id: str, project_id: str, session_id: str) -> bool:
    """Whether ``session_id`` is the project's current coordinator: the session of its newest open coordinator
    launch. Only that session reads and writes the project's Context, State and Log."""
    current = active_agent_launch_in_transaction(
        session=session, user_id=owner_user_id, project_id=project_id, flow_agent="coordinator",
    )
    return current is not None and current.session_id == session_id


def _with_log_entry(*, body: str, entry: str, stamp: str, under: str) -> str:
    """``body`` with ``entry`` added as a log's newest entry, ``**stamp** · entry``
    and a blank line, so the entries read newest first. It goes right under
    the first line that is exactly ``under``, a line the sidecar writes, with
    one blank line between them, outside a leading YAML front matter block and
    fenced code blocks (``heading_line``), as ``title_line`` reads a title, so
    a ``# Log`` comment in a person's shell snippet never takes it. A page
    saved with CRLF line ends gets the entry and its blank lines with CRLF
    too. A person's own log.md may have no such line,
    and a person may take it out of a page, so with none it goes under the
    page's title line (``title_line``) when that line opens the page, with
    nothing but blank lines and a leading YAML front matter block above it.
    Otherwise it goes right after that front matter block, so the block stays
    front matter for every reader, and with none, at the very top. So a later
    ``# `` heading, such as an ``# Archive`` section of older entries, never
    takes the newest one. A byte order mark an editor put first stays first.
    ``entry`` is one line, so nothing in it is a line of the page on its own."""
    from cowork.factory.library_folder import front_matter_end, heading_line, title_line

    # A page saved with CRLF line ends gets CRLF lines too.
    newline = "\r\n" if "\r\n" in body else "\n"
    block = f"**{stamp}** · {entry}{newline}{newline}"
    bom = "\ufeff" if body.startswith("\ufeff") else ""
    body = body.removeprefix(bom)
    lines = body.split("\n")
    plain = [line.removesuffix("\r") for line in lines]
    end = front_matter_end(lines=plain)
    title = title_line(lines=plain)
    heading = heading_line(lines=plain, heading=under)
    if heading is not None:
        anchor = heading
    elif title is not None and not any(line.strip() for line in plain[end:title]):
        anchor = title
    else:
        anchor = end - 1 if end else None
    if anchor is None:
        return bom + block + body
    rest = lines[anchor + 1:]
    # The blank line under the heading stays one blank line.
    if len(rest) > 1 and rest[0].removesuffix("\r") == "":
        rest = rest[1:]
    above = "\n".join(lines[:anchor + 1])
    if newline == "\r\n":
        # The split at "\n" leaves the anchor line's "\r", which the first newline below gives back.
        above = above.removesuffix("\r")
    return bom + above + newline + newline + block + "\n".join(rest)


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
    """``COWORK_LIBRARY_DIR``, or ``library/`` beside the SQLite file. A store
    with no file, such as PostgreSQL, needs the setting."""
    configured = get_app_settings().library_dir
    if configured is not None:
        return configured
    return _database_file(db_uri=db_uri).parent / "library"


def store_library_folder(*, db_uri: str) -> Path:
    """The store's Library folder, expanded and absolute."""
    return _library_directory(db_uri=db_uri).expanduser().absolute()


class PageLocationError(ValueError):
    """A page's stored path that its Library folder can't hold, or a
    project's own Library folder that isn't an absolute path with a name."""


class LibraryFolder(NamedTuple):
    """A folder of a Library. ``base`` is opened following links, then each of
    ``names`` below it, one at a time and following none. When ``host_root``,
    ``names`` starts with the Library folder's own name, which a person or a
    setting picked. The first ``fixed`` names must already exist, and Cowork
    never makes them: a project's own Library folder is the user's."""

    base: Path
    names: tuple[str, ...]
    fixed: int
    host_root: bool

    @property
    def picked(self) -> bool:
        """Whether this folder is in a project's own Library folder, which the user picked."""
        return self.fixed > 0

    def picked_folder(self) -> Path | None:
        """The project's own Library folder this folder is in, the deepest of
        the folders Cowork never makes, or None in the store's Library folder."""
        return self.base.joinpath(*self.names[:self.fixed]) if self.picked else None

    def below(self, *names: str) -> "LibraryFolder":
        return self._replace(names=(*self.names, *names))

    def path(self) -> Path:
        return self.base.joinpath(*self.names)


class PageLocation(NamedTuple):
    """Where a page's file lives: the folder that holds it and its name there."""

    folder: LibraryFolder
    name: str

    def path(self) -> Path:
        return self.folder.path() / self.name


def _store_folder(*, store: Path, project_id: str) -> LibraryFolder:
    """A project's folder in the store's Library folder, ``<store>/<project id>``,
    which Cowork makes, with the store's Library folder, on first use."""
    if not is_child_name(project_id):
        raise PageLocationError("invalid Library project id")
    root = (store.name,) if store.name else ()
    return LibraryFolder(base=store.parent, names=(*root, project_id), fixed=0, host_root=bool(root))


def _own_folder(*, folder: Path) -> LibraryFolder:
    """A project's own Library folder, which must already exist."""
    if not folder.is_absolute() or not folder.name:
        raise PageLocationError("a project's Library folder is an absolute path with a name")
    return LibraryFolder(base=folder.parent, names=(folder.name,), fixed=1, host_root=True)


def _stored_path(*, page: LibraryPageRow) -> str:
    """The page's stored path, relative to its project's Library folder.

    A resume card's file name is fixed when the card is made, from its kind,
    its creation day, its original title's slug and its own page id, so a
    display rename never moves it. That name is made again from the page's
    identity before any file of the card is opened or watched, in the store's
    Library folder and in a project's own alike, and a stored path it doesn't
    make raises ``PageLocationError``."""
    if page.kind != "resume":
        return page.path
    try:
        page_id = f"pg_{UUID(hex=page.page_id.removeprefix('pg_')).hex}"
    except (ValueError, AttributeError) as error:
        raise PageLocationError("a resume card's page id that names no page") from error
    day = page.created_at.date()
    slug = page.path.removeprefix(f"resume/{day}-").removesuffix(f"-{page_id}.md")
    path = initial_path(kind="resume", title=slug, day=day, page_id=page_id)
    if page_id != page.page_id or path != page.path:
        raise PageLocationError("a resume card's stored path that its identity doesn't make")
    return path


def _store_page_location(*, store: Path, page: LibraryPageRow) -> PageLocation:
    """A page's file in the store's Library folder: exactly ``<kind's folder>/<name>``
    (``page_folder``) in its project's folder there."""
    parts = PurePosixPath(_stored_path(page=page)).parts
    folder = page_folder(kind=page.kind)
    if (len(parts) != 2 or parts[0] != folder or page.kind not in PAGE_KINDS
            or not all(is_child_name(name) for name in (page.project_id, *parts))):
        raise PageLocationError("invalid stored Library file path")
    # The check above already holds every part to one bare name, so ``basename``
    # changes nothing. It is here because Snyk counts a returned path leaf as a
    # sanitizer and does not count a check that refuses.
    return PageLocation(
        folder=_store_folder(store=store, project_id=os.path.basename(page.project_id)).below(os.path.basename(folder)),
        name=os.path.basename(parts[1]),
    )


def folder_page_location(*, folder: Path, path: str) -> PageLocation:
    """A page's file at ``path`` in a project's own Library folder ``folder``.

    ``path`` is relative and ``/``-separated, with at most ``MAX_PATH_PARTS``
    parts, each a plain name that a Library walk would list: no empty, ``.``
    or ``..`` part, no part that starts with ``.``, no backslash or NUL, no
    name Windows refuses, and a last part that ends with ``.md`` or as an
    image's name does (``names_image_file``), in any case.
    Anything else raises ``PageLocationError``. Every folder on the way is
    opened following no link (``named_folder``).
    """
    parts = tuple(path.split("/"))
    if (len(parts) > MAX_PATH_PARTS or "\\" in path or any(part.startswith(".") for part in parts)
            or not (parts[-1].lower().endswith(".md") or names_image_file(path=parts[-1]))):
        raise PageLocationError("invalid Library file path in a project's folder")
    try:
        # Each part as its ``basename``, which Snyk counts as a sanitizer.
        parts = _check_parts(parts=parts, host_root=False)
    except ValueError as error:
        raise PageLocationError("invalid Library file path in a project's folder") from error
    return PageLocation(folder=_own_folder(folder=folder).below(*parts[:-1]), name=parts[-1])


class LibraryRoots(NamedTuple):
    """The store's Library folder and every project's own Library folder,
    read in one query (``library_roots``), so a caller that places many pages
    reads the folder rows once."""

    #: The store's Library folder, expanded and absolute.
    store: Path
    #: Each project's own Library folder, by project id.
    folders: Mapping[UUID, Path]

    def _own(self, *, project_id: str) -> Path | None:
        return _own_library_folder(roots=self, project_id=project_id)

    def project_folder(self, *, project_id: str) -> LibraryFolder:
        """The folder a project's page paths and image paths are relative to:
        its own Library folder, else its folder in the store's."""
        own = self._own(project_id=project_id)
        return _store_folder(store=self.store, project_id=project_id) if own is None else _own_folder(folder=own)


def library_roots(*, session: Session, db_uri: str) -> LibraryRoots:
    """Every Library folder of the store, read in the caller's transaction."""
    rows = session.exec(select(FactoryProjectLibraryFolder.project_id, FactoryProjectLibraryFolder.folder)).all()
    return LibraryRoots(
        store=store_library_folder(db_uri=db_uri), folders={project_id: Path(folder) for project_id, folder in rows},
    )


def _own_library_folder(*, roots: LibraryRoots, project_id: str) -> Path | None:
    """The project's own Library folder, or None for a project with none and
    for an id that names no project."""
    # A project's id is a UUID, which ``basename`` never changes, and an id it
    # would change is no UUID, so it names no folder row either way. It is here
    # because Snyk counts a returned path leaf as a sanitizer, and then treats
    # the folder the key selects as clean. Snyk counts it so in a function but
    # not in a ``LibraryRoots`` method, so this lookup and the two that place
    # pages and kind folders by it (``page_location``, ``kind_folders``) are
    # functions.
    key = os.path.basename(project_id)
    if key != project_id:
        return None
    try:
        return roots.folders.get(UUID(key))
    except ValueError:
        # Only a Project's id, a UUID, names a folder row.
        return None


def page_location(*, roots: LibraryRoots, page: LibraryPageRow) -> PageLocation:
    """Where the page's file lives. In a project with its own Library
    folder, the page's path there, at any depth (``folder_page_location``);
    in any other project, ``<kind>/<name>`` in its folder in the store's
    Library folder. A stored path the folder can't hold, and a resume
    card's path that its identity doesn't make (``_stored_path``), raise
    ``PageLocationError``."""
    own = _own_library_folder(roots=roots, project_id=page.project_id)
    if own is None:
        return _store_page_location(store=roots.store, page=page)
    return folder_page_location(folder=own, path=_stored_path(page=page))


def kind_folders(*, roots: LibraryRoots, project_id: str) -> list["WatchedFolder"]:
    """Each kind folder of a project that keeps its pages in the store's
    Library folder, which the watcher watches whenever it exists. No folder
    for a project with its own Library folder, whose watch covers only the
    folders that hold its pages, or for an id that names no folder."""
    if _own_library_folder(roots=roots, project_id=project_id) is not None or not is_child_name(project_id):
        return []
    # The check above already holds the id to one bare name, so ``basename``
    # changes nothing. It is here because Snyk counts a returned path leaf as a
    # sanitizer and does not count a check that refuses.
    project_id = os.path.basename(project_id)
    project = _store_folder(store=roots.store, project_id=project_id)
    folders = [page_folder(kind=kind) for kind in PAGE_KINDS]
    return [WatchedFolder(project_id=project_id, folder=project.below(folder), relative=folder) for folder in folders]


def _location(*, session: Session, page: LibraryPageRow) -> PageLocation:
    """Where one page's file lives, read in the caller's transaction, for the
    store that supplied its rows: the store ``session`` is bound to."""
    return page_location(roots=library_roots(session=session, db_uri=bound_db_uri(session)), page=page)


def warn_unplaced(*, event: str, count: int, join: str | None = None) -> None:
    """One warning for the ``count`` pages whose stored path no Library
    folder holds, such as the pages of a deleted project that had its own
    Library folder. ``event`` names the walk or join that left them out, and a
    tray send join also names itself in ``join``. The JSON log keeps
    ``event``, ``count`` and ``join`` (``EVENT_FIELDS`` in
    ``cowork.common.structured_logging``)."""
    extra: dict[str, str | int] = {"event": event, "count": count}
    if join is not None:
        extra["join"] = join
    logger.warning("Left out Library pages whose stored path no Library folder holds", extra=extra)


class PlacedPages(NamedTuple):
    """Each page with where its file lives, and the number of pages left out
    because no Library folder holds their stored path."""

    placed: list[tuple[LibraryPageRow, PageLocation]]
    unplaced: int


def _place_pages(*, roots: LibraryRoots, pages: Iterable[LibraryPageRow]) -> PlacedPages:
    """Each page with where its file lives. A page whose stored path its
    folder can't hold, such as one of a deleted project that had its own
    Library folder, is left out and counted, so it never stops a walk over
    the other pages."""
    placed = []
    unplaced = 0
    for page in pages:
        try:
            placed.append((page, page_location(roots=roots, page=page)))
        except PageLocationError:
            unplaced += 1
    return PlacedPages(placed=placed, unplaced=unplaced)


def _placed_pages(
    *, roots: LibraryRoots, pages: Iterable[LibraryPageRow], event: str,
) -> list[tuple[LibraryPageRow, PageLocation]]:
    """Each page with where its file lives (``_place_pages``), with one
    warning for all the pages left out (``warn_unplaced``)."""
    placement = _place_pages(roots=roots, pages=pages)
    if placement.unplaced:
        warn_unplaced(event=event, count=placement.unplaced)
    return placement.placed


class WatchedFolder(NamedTuple):
    """A folder of a project's Library that the watcher watches, without recursion."""

    project_id: str
    #: How to open it, following no link below its base.
    folder: LibraryFolder
    #: Its path in the project's Library folder, ``/``-separated, or ``.``
    #: for that folder itself: what a stop of its watch names.
    relative: str


class WatchedPage(NamedTuple):
    """The page a registered file belongs to, that page's project, read from
    the page record, the folder that holds the file, and the file's stamp
    the page keeps (``store_file_stamp``), which the watcher's first look at
    the file compares instead of reading it."""

    page_id: str
    project_id: str
    folder: WatchedFolder
    stamp: FileStamp | None


class WatchTargets(NamedTuple):
    """What the watcher watches, read in one transaction."""

    #: Each registered page file, by its path in its stored spelling.
    pages: dict[Path, WatchedPage]
    #: The Library folders the pages were placed by.
    roots: LibraryRoots
    #: The listed pages left out because no Library folder holds their
    #: stored path, which the watcher warns of (``warn_unplaced``).
    unplaced: int


def page_watch_targets(*, db_uri: str) -> WatchTargets:
    """The registered page files, including pending writes, without reading the filesystem."""
    with read_transaction(db_uri=db_uri) as session:
        roots = library_roots(session=session, db_uri=db_uri)
        pages = session.exec(select(LibraryPageRow).where(listed())).all()
        placement = _place_pages(roots=roots, pages=pages)
        return WatchTargets(roots=roots, unplaced=placement.unplaced, pages={
            location.path(): WatchedPage(
                page_id=page.page_id, project_id=page.project_id,
                # A stored path is relative to its project's Library folder.
                folder=WatchedFolder(
                    project_id=page.project_id, folder=location.folder,
                    relative=PurePosixPath(page.path).parent.as_posix(),
                ),
                stamp=stored_file_stamp(page=page),
            )
            for page, location in placement.placed
        })


@contextmanager
def _page_folder(*, folder: LibraryFolder, create: bool) -> Iterator[PinnedDir]:
    """Open a Library folder, following no link below its base. With
    ``create``, make each folder on the way that is missing and Cowork may
    make: the store's Library folder, its parents and everything below it,
    or the folders below a project's own Library folder, never that folder."""
    if create and not folder.picked:
        folder.base.mkdir(parents=True, exist_ok=True)
    with named_folder(
        base=folder.base, parts=folder.names, create=create, host_root=folder.host_root, fixed=folder.fixed,
    ) as pinned:
        yield pinned


def _process_umask() -> int:
    """The process's umask. ``os.umask`` reads it only by setting it, so a
    mask that grants nothing stands in for that moment: a file another thread
    makes meanwhile is never more open than the real mask would make it."""
    mask = os.umask(0o777)
    os.umask(mask)
    return mask


#: The permission bits of a new file in a project's own Library folder, as
#: the user's own editor would make it there.
_NEW_FOLDER_FILE_MODE = 0o666 & ~_process_umask()


def _published_mode(*, folder: PinnedDir, location: PageLocation) -> int | None:
    """The permission bits a published file takes. In the store's Library
    folder, None: the file is private, as ``dir_atomic_write`` makes it. In
    a project's own folder, the bits of the regular file it replaces, else
    those of a new file there."""
    if not location.folder.picked:
        return None
    try:
        info = dir_lstat(folder, location.name)
    except FileNotFoundError:
        return _NEW_FOLDER_FILE_MODE
    return info.st_mode & 0o777 if stat.S_ISREG(info.st_mode) else _NEW_FOLDER_FILE_MODE


def _publish_file(
    *, location: PageLocation, body: bytes, create_only: bool = False,
    may_replace: Callable[[PinnedDir, str], bool] | None = None, modified_ns: int | None = None,
) -> tuple[int, int, int, int, int] | None:
    """Write ``body`` to the page's file through a temporary copy's rename.
    With ``create_only``, a name that is there by the rename raises
    ``FileExistsError`` and stays as it is. ``may_replace`` checks the file
    right before the rename, and again after it where the volume swaps the
    two names in one step (``dir_atomic_write``). In a project's own Library
    folder, the file keeps the permission bits (``_published_mode``), the
    extended attributes and, on macOS, the access control list of the file
    it replaces, such as a Finder tag, while a second hard link to that file
    keeps its old bytes. With ``modified_ns``, the file then takes that
    access and modification time through the same pinned folder, following
    no link. A volume that refuses the time keeps the file with the time of
    its write, and logs a warning. Returns the ``file_identity`` of the file
    the name then holds, or None when the name can't be looked at then, as
    once the person removes the file right after the write: the write
    landed, so the publish still counts."""
    with _page_folder(folder=location.folder, create=True) as folder:
        dir_atomic_write(
            folder, location.name, content=body, mode=_published_mode(folder=folder, location=location),
            create_only=create_only, may_replace=may_replace, keep_attributes=location.folder.picked,
        )
        if modified_ns is not None:
            try:
                dir_utime(folder, location.name, ns=(modified_ns, modified_ns))
            except OSError as error:
                logger.warning(
                    "Could not give a Library page's file its modification time",
                    extra={"event": "factory_library_file_time_unkept", "error_class": type(error).__name__},
                )
        try:
            return file_identity(dir_lstat(folder, location.name))
        except OSError:
            return None


_ABSENT_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR})
_NoFileBody = Literal["missing", "link", "too_large"]

#: The page file's bytes, or why there are none.
_FileRead = bytes | _NoFileBody


def _page_snapshot(*, location: PageLocation, folder: PinnedDir | None = None) -> NamedFileSnapshot:
    """The page file as one read found it: through ``folder``, the page's folder already open, when given, else by
    a walk of its folders from the base."""
    if folder is not None:
        return read_child_file_snapshot(
            folder=folder, name=location.name, base=location.folder.base, limit=LIBRARY_MAX_BODY_BYTES,
        )
    return read_named_file_snapshot(
        base=location.folder.base, parts=(*location.folder.names, location.name), limit=LIBRARY_MAX_BODY_BYTES,
        host_root=location.folder.host_root,
    )


def store_file_holds_only(*, location: PageLocation, digests: frozenset[str]) -> bool:
    """Whether the file at ``location`` is gone, or holds text whose sha256
    is one of ``digests``. False for a link, a file over the size limit and
    one the sidecar can't read, since it can't tell what they hold."""
    try:
        body = _page_snapshot(location=location).body
    except OSError:
        return False
    return body == "missing" or (isinstance(body, bytes) and hashlib.sha256(body).hexdigest() in digests)


def _read_page_file(*, location: PageLocation) -> _FileRead:
    read = _page_snapshot(location=location).body
    return "missing" if read == "not_regular" else read


def _page_file_stamp(*, location: PageLocation) -> FileStamp | None:
    """The page file's stamp as the watcher takes it (``child_stamp``),
    through its folder opened following no link, or None when no file is
    there: no entry by its name, or a folder on the way that is missing, not
    a folder or a link. Any other error raises."""
    try:
        with _page_folder(folder=location.folder, create=False) as folder:
            return child_stamp(folder=folder, name=location.name)
    except OSError as error:
        if error.errno in (*_ABSENT_ERRNOS, errno.ELOOP):
            return None
        raise


class _StampedSnapshot(NamedTuple):
    """A page file as one read found it, and the file's stamp, taken right
    before the read and the same right after it, or None when it changed
    meanwhile or no file was there."""

    snapshot: NamedFileSnapshot
    stamp: FileStamp | None


def _stamped_snapshot(*, location: PageLocation) -> _StampedSnapshot:
    """Read the page file between two stamps of it, all three through one
    open of its folder, so the stamps describe the file read even when a
    folder on the way is swapped meanwhile. Only a stamp that the one after
    the read matches is kept, so an edit made while the file was read is
    never stamped as the bytes read. A folder on the way that can't be
    opened leaves the read to a walk from the base (``_page_snapshot``)
    with no stamp, and so does a stamp that can't be taken; the read answers
    what is there. A file that can't be read raises ``OSError``."""
    with ExitStack() as stack:
        try:
            folder = stack.enter_context(_page_folder(folder=location.folder, create=False))
            before = child_stamp(folder=folder, name=location.name)
        except OSError:
            return _StampedSnapshot(snapshot=_page_snapshot(location=location), stamp=None)
        snapshot = _page_snapshot(location=location, folder=folder)
        if before is None:
            return _StampedSnapshot(snapshot=snapshot, stamp=None)
        try:
            after = child_stamp(folder=folder, name=location.name)
        except OSError:
            return _StampedSnapshot(snapshot=snapshot, stamp=None)
        return _StampedSnapshot(snapshot=snapshot, stamp=before if before == after else None)


class _ListedFile(NamedTuple):
    """A listed page and where its file lives."""

    page_id: str
    location: PageLocation


#: What one lookup of a page's file says is wrong with it (``_file_states``).
_ListedFileState = Literal["missing", "link", "unreadable"]


def _file_states(
    *, roots: LibraryRoots, pages: Sequence[LibraryPageRow], stamps: dict[str, FileStamp] | None = None,
) -> dict[str, _ListedFileState]:
    """List missing, linked or unreadable page paths with one safe lookup per registered name.

    Each folder that holds a page is opened once, following no link, and
    each name in it gets one ``lstat``. An error outside ``_ABSENT_ERRNOS``,
    on the folder or on a name, answers ``unreadable`` for its pages rather
    than missing. A list shows nothing for it, since their open reads the
    file and names what stopped it. One warning counts these pages. A page
    whose stored path no Library folder holds is ``unreadable`` too, as at
    its open (``_check_page_file_for_a_read``). When asked, keep each regular
    file's stamp from the same lookup in ``stamps``.
    """
    folders: dict[LibraryFolder, list[_ListedFile]] = {}
    states: dict[str, _ListedFileState] = {page.page_id: "unreadable" for page in pages}
    for page, location in _placed_pages(roots=roots, pages=pages, event="factory_library_list_unplaced"):
        del states[page.page_id]
        folders.setdefault(location.folder, []).append(_ListedFile(page_id=page.page_id, location=location))
    unchecked = 0
    first_error: OSError | None = None
    for page_folder, files in folders.items():
        try:
            with _page_folder(folder=page_folder, create=False) as folder:
                for listed_file in files:
                    try:
                        info = dir_lstat(folder, listed_file.location.name)
                        if is_link(info=info):
                            states[listed_file.page_id] = "link"
                        elif not stat.S_ISREG(info.st_mode):
                            states[listed_file.page_id] = "missing"
                        elif stamps is not None:
                            stamps[listed_file.page_id] = FileStamp.from_stat(info=info)
                    except OSError as error:
                        if error.errno in _ABSENT_ERRNOS:
                            states[listed_file.page_id] = "missing"
                        else:
                            states[listed_file.page_id] = "unreadable"
                            unchecked += 1
                            first_error = first_error or error
        except OSError as error:
            # The folder couldn't be opened. When it isn't there, no page in it has a file.
            if error.errno == errno.ELOOP or error.errno in _ABSENT_ERRNOS:
                for listed_file in files:
                    states[listed_file.page_id] = "link" if error.errno == errno.ELOOP else "missing"
            else:
                states.update((listed_file.page_id, "unreadable") for listed_file in files)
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


def _head_sha256(*, session: Session, page: LibraryPageRow) -> str | None:
    """The SHA-256 of the page's head, or None for a page whose text Cowork
    hasn't read yet (``head_version`` 0), which has no version."""
    if page.head_version == 0:
        return None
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


def _written_by_cowork(*, session: Session, page: LibraryPageRow, body: bytes, any_version: bool = False) -> bool:
    """Whether the page's file holds a body Cowork wrote there.

    With no pending write, that is the head's body. While a pending write
    waits, a crash between its commit and its rename leaves the file holding
    an earlier version's body, so any stored version of the page counts. So
    does it with ``any_version``, for the file at the page's path in a new
    Library folder, where an earlier copy of the page, cut short or from
    before a rollback, left the head of its day.
    """
    digest = hashlib.sha256(body).hexdigest()
    if page.pending_version is None and not any_version:
        return digest == _head_sha256(session=session, page=page)
    stored = select(PageVersionRow.version).where(PageVersionRow.page_id == page.page_id, PageVersionRow.sha256 == digest)
    return session.exec(stored.limit(1)).first() is not None


def _holds_the_head(*, session: Session, location: PageLocation, page: LibraryPageRow) -> bool:
    """Whether the page's file holds its head, byte for byte. A file that
    can't be read raises ``OSError``."""
    read = _read_page_file(location=location)
    return isinstance(read, bytes) and hashlib.sha256(read).hexdigest() == _head_sha256(session=session, page=page)


def _holds_bytes_that(*, folder: PinnedDir, name: str, check: Callable[[bytes], bool]) -> bool:
    """Whether ``name`` in the pinned folder is a regular file, read whole
    and unchanged through the folder following no link (``_whole_file``),
    whose bytes pass ``check``. A name no entry has, a link, a folder and a
    file over the size limit pass nothing. Any other error raises."""
    from cowork.factory.library_purge import _whole_file

    try:
        body = _whole_file(folder=folder, name=name)
    except FileNotFoundError:
        return False
    return body is not None and check(body)


def _still_written_by_cowork(
    *, session: Session, page: LibraryPageRow, any_version: bool = False,
) -> Callable[[PinnedDir, str], bool]:
    """A ``may_replace`` for a publish over a file the check found holding a
    body Cowork wrote: whether the file still holds one
    (``_written_by_cowork``), read through the folder the publish writes
    in. ``dir_atomic_write`` runs it right before the rename and, where the
    volume swaps two names in one step, again on the swapped-out file, which
    it swaps back unless it still holds one. So an editor's save that lands
    after the check under the writer lock stays at the page's path, and the
    publish raises ``FileExistsError``. A save that takes the path between
    the swap and the swap back stays beside it under a kept name. Two saves
    are still replaced: on any volume, an in-place write through a
    descriptor the editor opened before Cowork's last read of the file and
    wrote after it, and on a volume that can't swap, such as exFAT, a
    network volume or any Windows volume, one that lands between this read
    and the rename. A crash between the swap and the read after it leaves
    the file the swap took out under the copy's hidden name, so a save that
    landed after the first read gets a kept name on startup or Delete
    (``_settle_staged_copy``)."""
    def still(folder: PinnedDir, name: str) -> bool:
        return _holds_bytes_that(folder=folder, name=name, check=lambda body: _written_by_cowork(
            session=session, page=page, body=body, any_version=any_version,
        ))

    return still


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


def _log_outside_edit(*, page_id: str, version: int) -> None:
    logger.info(
        "Kept an outside edit of a Library page as a version",
        extra={"event": "factory_library_outside_edit", "page_id": page_id, "version": version},
    )


def _capture_outside_edit(*, session: Session, location: PageLocation, page: LibraryPageRow, at: datetime,
                          read: _StampedSnapshot | None = None) -> OutsideCheck:
    """Keep the page's file as an ``external`` version when it holds a body
    Cowork didn't write there (``_keep_outside_edit``), and log the kept
    version."""
    outside = _keep_outside_edit(session=session, location=location, page=page, at=at, read=read)
    if outside == "kept":
        _log_outside_edit(page_id=page.page_id, version=page.head_version)
    return outside


def _keep_outside_edit(*, session: Session, location: PageLocation, page: LibraryPageRow, at: datetime,
                       read: _StampedSnapshot | None = None) -> OutsideCheck:
    """Keep the page's file as an ``external`` version when it holds a body
    Cowork didn't write there, and log nothing, for a caller whose write may
    still roll the version back. The project's one working session, when one
    works, is the suspected writer the version names. The edit kept at
    ``at`` answers a read send on the page only when the send's reading turn
    ran then and holds its recipient's own Edit, Write or MultiEdit step on
    the file that made it (``tray_joins.answer_sends_with_outside_edit``).

    The caller holds the writer lock. The kept version goes on top of the
    head, pending or not, and clears the pending marker, since the file
    already holds its body. So a pending write never renames over someone's
    edit. A file that isn't valid UTF-8 is never kept, and answers
    ``not_text``. A file that can't be read raises ``OSError``. ``read`` is
    the caller's own read of the file, else the file is read here
    (``_stamped_snapshot``).

    A page whose text Cowork hasn't read yet (``head_version`` 0) takes the
    file as its version 1 instead (``_keep_first_read``). Every reader's
    first read reaches it through here, under the same lock, so two first
    reads keep one version 1.

    A file that holds the head, as the kept version or with nothing
    pending, keeps the stamp the read took (``_proven_stamp``).

    An image never has a version, so it answers ``not_text`` before any
    read here, whatever its file holds.
    """
    if page.kind == IMAGE_KIND:
        return "not_text"
    if read is None:
        read = _stamped_snapshot(location=location)
    if page.head_version == 0:
        return _keep_first_read(session=session, location=location, page=page, at=at, read=read)
    body = read.snapshot.body
    if not isinstance(body, bytes):
        return "missing" if body == "not_regular" else body
    if _written_by_cowork(session=session, page=page, body=body):
        if page.pending_version is None:
            _proven_stamp(session=session, page=page, stamp=read.stamp)
        return "unchanged"
    if not _is_text(body=body):
        _log_not_text(page_id=page.page_id)
        return "not_text"
    actor = _outside_actor(session=session, owner_user_id=page.owner_user_id, project_id=page.project_id)
    _save_version(session=session, page=page, body=body, actor=actor, base_version=page.head_version, at=at)
    # The file already holds this body, so nothing waits to be published.
    page.pending_version = None
    _proven_stamp(session=session, page=page, stamp=read.stamp)
    # A writer that answers its notes with its Edit tool saves no version of
    # its own, so its edit inside its reading turn answers them as a save
    # would.
    answer_sends_with_outside_edit(
        session=session, page=page, file=location.path(), version=page.head_version, edited_at=at,
    )
    return "kept"


def _keep_first_read(*, session: Session, location: PageLocation, page: LibraryPageRow, at: datetime,
                     read: _StampedSnapshot) -> OutsideCheck:
    """Keep the file of a page whose text Cowork hasn't read yet
    (``head_version`` 0) as its version 1, in the caller's write, which
    holds the writer lock. The version is an outside writer's no session is
    named for (``external`` with no id), since nobody can tell who wrote the
    file. It is dated by the file's
    modification time, as the read found it unchanged, else ``at``. The
    page's title becomes the file's first heading (``markdown_title``), the
    page keeps its read mark, and the file keeps the stamp the read took.
    A file that is missing, a link, over the size limit or not valid UTF-8
    keeps nothing, and the page stays at ``head_version`` 0."""
    from cowork.factory.library_folder import _file_time, markdown_title

    body = read.snapshot.body
    if not isinstance(body, bytes):
        return "missing" if body == "not_regular" else body
    if not _is_text(body=body):
        _log_not_text(page_id=page.page_id)
        return "not_text"
    modified_ns = read.snapshot.modified_ns
    _save_version(
        session=session, page=page, body=body, actor=PageActor(kind="external", id=None), base_version=None,
        at=at if modified_ns is None else _file_time(ns=modified_ns),
    )
    # The file already holds this body, so nothing waits to be published.
    page.pending_version = None
    page.title = markdown_title(markdown=_markdown(body=body), name=location.name)
    _proven_stamp(session=session, page=page, stamp=read.stamp)
    return "kept"


#: A volume that keeps modification times in coarse steps (FAT's 2 s,
#: HFS+'s 1 s, exFAT's 10 ms) gives an edit of the same size made within one
#: step the stamp of the file a read just found, as git's "racily clean"
#: files. Such a volume's times are whole multiples of this step, which a
#: time on a volume with finer ones almost never is.
_COARSE_TIME_STEP_NS = 10_000_000

#: How recent a coarse modification time may be for its stamp to prove
#: nothing yet: FAT's step, the coarsest.
_RACY_STAMP_NS = 2_000_000_000


def _racily_proven(*, stamp: FileStamp) -> bool:
    """Whether ``stamp`` came from a coarse-time volume within one step of
    now, so the same stamp may hide an edit made after the read."""
    return stamp.modified % _COARSE_TIME_STEP_NS == 0 and stamp.modified > time.time_ns() - _RACY_STAMP_NS


def _proven_stamp(*, session: Session, page: LibraryPageRow, stamp: FileStamp | None) -> None:
    """Keep the stamp a read took of a file it found holding the page's
    head, in the caller's write, unless the page keeps it already. A read
    that found the file changing took none, and a stamp that proves nothing
    yet (``_racily_proven``) isn't kept: the page keeps the stamp it had,
    which no longer matches the file, so the next check reads it."""
    if stamp is None or stored_file_stamp(page=page) == stamp or _racily_proven(stamp=stamp):
        return
    store_file_stamp(session=session, page=page, stamp=stamp)


def page_file_path(*, session: Session, page: LibraryPageRow) -> Path:
    """Where the Library publishes ``page``'s file, for the store ``session``
    writes: its project's own Library folder at the page's path when it has
    one (``page_location``). A stored path no Library folder holds
    raises ``PageLocationError``."""
    return _location(session=session, page=page).path()


def page_file_sha256(*, session: Session, page: LibraryPageRow) -> str | None:
    """The SHA-256 of what ``page``'s file holds now, read as the outside
    change check reads it; None when there is no file it would keep, or the
    file can't be read."""
    location = _location(session=session, page=page)
    try:
        read = _read_page_file(location=location)
    except OSError:
        return None
    return hashlib.sha256(read).hexdigest() if isinstance(read, bytes) else None


def pages_have_files() -> bool:
    """Whether a Library page has a file beside its rows. In org mode its rows are the whole page, since every
    organization shares the server's disk."""
    return not in_org_mode()


def page_file_holds_what_cowork_wrote(*, session: Session, page: LibraryPageRow) -> bool:
    """Whether ``page``'s file holds no edit made outside Cowork, read as the check before a save reads it
    (``_keep_outside_edit_before_save``): no file, or a body Cowork wrote there. A file someone edited, replaced by a
    link, filled past the size limit or made unreadable answers False, since it may hold words no version keeps."""
    if not pages_have_files():
        return True
    try:
        read = _read_page_file(location=_location(session=session, page=page))
    except (OSError, PageLocationError):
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
    missing file or one that holds a stored version's body. A missing file is
    written only where no name is by the rename (``create_only``), so a file
    that lands meanwhile stays. A file that held a stored version is read
    again right before the rename, and, where the volume swaps two names in
    one step, once more after the swap, on the very file the swap took out
    (``_still_written_by_cowork``). A save an editor makes before that second
    read stays: the publish raises ``FileExistsError``, the marker stays, and
    the next check keeps the file as an ``external`` version. A save that
    takes the path between the swap and the swap back stays beside the file
    under a kept name (``dir_atomic_write``). Two saves are still replaced,
    and no version holds them: on any volume, an in-place write through a
    descriptor the editor opened before Cowork's last read of the file and
    wrote after it, and on a volume that can't swap, such as exFAT, a network
    volume or any Windows volume, one that lands between the read and the
    rename. A crash between the swap and the read after it leaves the file
    the swap took out under the copy's hidden name, where a save that landed
    after the first read gets a kept name at the next startup. An edit made before the check is kept as an ``external`` version
    on top of the pending head, and the file keeps it. A file over the size
    limit, one that isn't valid UTF-8, or one that can't be read (which raises
    ``OSError``), holds what Cowork can't keep, so it stays with the marker,
    and the page's next save refuses. Restore file replaces it on the user's
    word. An archived page keeps its marker and its file untouched until
    ``restore_trashed_page`` publishes it. The page's Library folder is read
    under the same lock. A file published into a project's own Library
    folder gets the pasted images its head links copied there too
    (``_copy_linked_images``). The person's file (``file_origin``
    ``folder``) that already holds the head, byte for byte, is never
    replaced: the marker clears and the file keeps its inode, its bits and
    its time.
    """
    page = session.get(LibraryPageRow, page_id)
    if page is None or page.pending_version is None or page.trashed_at is not None:
        return None
    from cowork.factory.library_watcher import refresh_watch_targets

    location = _location(session=session, page=page)
    # A stale marker needs the linked images, but no rename over the person's file.
    current = page.file_origin == "folder" and _holds_the_head(location=location, page=page, session=session)
    outside = "unchanged" if current else _capture_outside_edit(session=session, location=location, page=page, at=at)
    if outside in ("missing", "unchanged"):
        head = _head_body(session=session, page=page)
        if not current:
            _publish_file(
                location=location, body=head, create_only=outside == "missing",
                may_replace=None if outside == "missing" else _still_written_by_cowork(session=session, page=page),
            )
        page.pending_version = None
        own = location.folder.picked_folder()
        if own is not None:
            _copy_linked_images(page=page, body=head, store=store_library_folder(db_uri=db_uri), own=own)
    elif outside == "too_large":
        logger.warning(
            "A Library page file is over the size limit, so its pending write waits",
            extra={"event": "factory_library_publish_too_large", "page_id": page_id, "max_bytes": LIBRARY_MAX_BODY_BYTES},
        )
    refresh_watch_targets(db_uri=db_uri, path=location.path())
    return outside


#: The SQLite result codes that say another process holds the writer.
_SQLITE_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


def _sqlite_busy(*, error: OperationalError) -> bool:
    return sqlite_code(error) in _SQLITE_BUSY_CODES


@contextmanager
def _warn_and_go_on(
    *, message: str, event: str, page_id: str, sqlite_codes: frozenset[int] = _SQLITE_BUSY_CODES,
) -> Iterator[None]:
    """Log a file error, a stored path no Library folder holds, or a SQLite
    error whose result code is in ``sqlite_codes`` (by default, a writer
    another process holds), as a warning and go on. Every other error raises.
    The warning's ``reason`` is the errno name or SQLite's name for its result
    code, from ``failure_reason``, so a full disk (``ENOSPC``,
    ``SQLITE_FULL``) reads apart from a busy writer (``SQLITE_BUSY``)."""
    try:
        yield
    except (OSError, OperationalError, PageLocationError) as error:
        if isinstance(error, OperationalError) and sqlite_code(error) not in sqlite_codes:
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
    if not pages_have_files():
        return None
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
    """At start: give back first each file a delete left under the hidden
    name a page's marker records (``return_set_aside_files_at_start``), then
    publish each listed page's pending write."""
    from cowork.factory.library_purge import return_set_aside_files_at_start

    return_set_aside_files_at_start(db_uri=db_uri)
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            ids = reader.exec(select(LibraryPageRow.page_id).where(
                col(LibraryPageRow.pending_version).is_not(None), listed(),
            )).all()
        for page_id in ids:
            with _defer_unavailable_publication(page_id=page_id), writer.begin():
                _publish_pending_page(session=writer, db_uri=db_uri, page_id=page_id, at=datetime.now(UTC))


class _PageHead(NamedTuple):
    """A page's file, its head and the stamp the page keeps, read without a lock."""

    page_id: str
    location: PageLocation
    #: The page's head version, 0 for a page whose text Cowork hasn't read yet.
    version: int
    #: The SHA-256 of the head, None at version 0.
    sha256: str | None
    stamp: FileStamp | None


class _StartCheck(NamedTuple):
    """What the start check found for one page whose file's stamp differs from the page's."""

    head: _PageHead
    #: Whether the file holds other bytes than the head, which the check under the writer reads again.
    changed: bool
    #: The stamp the page keeps from now on: one a read proved for a file that holds the head, or, for a page whose
    #: text Cowork hasn't read yet, the file's own, None once the file is gone.
    stamp: FileStamp | None


def _start_checks(*, folder: LibraryFolder, heads: Sequence[_PageHead]) -> list[_StartCheck]:
    """Of ``heads``, each a page whose file is in ``folder``, a check of
    each one whose file's stamp differs from the stamp the page keeps
    (``_start_check``), through the folder opened once, following no link,
    so a start opens each folder on the way to many files once rather than
    once per file. A file or a folder that can't be read is logged for each
    of its pages and left out."""
    checks = []
    try:
        with _page_folder(folder=folder, create=False) as pinned:
            for head in heads:
                try:
                    check = _start_check(folder=pinned, head=head)
                except FileNotFoundError:
                    continue
                except OSError as error:
                    _log_start_check_failure(page_id=head.page_id, error=error)
                    continue
                if check is not None:
                    checks.append(check)
    except OSError as error:
        if error.errno not in (*_ABSENT_ERRNOS, errno.ELOOP):
            for head in heads:
                _log_start_check_failure(page_id=head.page_id, error=error)
    return checks


def _start_check(*, folder: PinnedDir, head: _PageHead) -> _StartCheck | None:
    """Check the page's file in the pinned folder, following no link. None
    when its stamp is the one the page keeps, which reads nothing, and when
    there is nothing to keep. A page whose text Cowork hasn't read yet
    reads nothing either: it takes the file's stamp, and no version.

    Otherwise the file is read whole and unchanged (``_whole_file``)
    between two stamps of it. A file that holds other bytes than the head,
    or a regular file within the size limit that changed while it was read,
    counts as changed, so the check under the writer reads it again, as it
    reads any changed file. A file that holds the head keeps the stamp taken
    before the read, when the stamp after it is the same, so an edit made
    while the file was read is never stamped as the head. A link, a folder
    and a file over the limit hold no edit to keep. A name no entry has
    raises FileNotFoundError, and any other error raises too."""
    from cowork.factory.library_purge import _whole_file

    name = head.location.name
    before = child_stamp(folder=folder, name=name)
    if before == head.stamp:
        return None
    if head.version == 0:
        return _StartCheck(head=head, changed=False, stamp=before)
    if before is None:
        return None
    body = _whole_file(folder=folder, name=name)
    if body is None:
        # A link, a folder, a file over the size limit, or a regular file that changed while it was read: only that
        # last one is a regular file within the limit now.
        info = dir_lstat(folder, name)
        changed = stat.S_ISREG(info.st_mode) and info.st_size <= LIBRARY_MAX_BODY_BYTES
        return _StartCheck(head=head, changed=True, stamp=None) if changed else None
    if hashlib.sha256(body).hexdigest() != head.sha256:
        return _StartCheck(head=head, changed=True, stamp=None)
    return _StartCheck(head=head, changed=False, stamp=before) if child_stamp(folder=folder, name=name) == before else None


def _log_start_check_failure(*, page_id: str, error: OSError) -> None:
    logger.warning(
        "Could not check a Library page file at start",
        extra={"event": "factory_library_start_check", "page_id": page_id, "error_class": type(error).__name__},
    )


def _keep_start_stamps(*, session: Session, checks: Sequence[_StartCheck]) -> None:
    """Keep each stamp the start check took, in the caller's write, on a page
    whose head is still the version the check read: a stamp a read proved
    while nothing waits to be published, and, for a page whose text Cowork
    hasn't read yet, the file's own."""
    for check in checks:
        page = session.get(LibraryPageRow, check.head.page_id)
        if page is None or page.trashed_at is not None or page.head_version != check.head.version:
            continue
        if page.head_version == 0:
            store_file_stamp(session=session, page=page, stamp=check.stamp)
        elif page.pending_version is None:
            _proven_stamp(session=session, page=page, stamp=check.stamp)


def _keep_start_stamps_or_go_on(*, session: Session, checks: Sequence[_StartCheck]) -> None:
    """Keep the start check's stamps in one write (``_keep_start_stamps``).
    The stamps only spare a later check its read, so a full disk
    (``SQLITE_FULL``) leaves them unkept, logs once and lets the start go on.
    A busy writer and every other error raise."""
    try:
        with session.begin():
            _keep_start_stamps(session=session, checks=checks)
    except OperationalError as error:
        if sqlite_code(error) != sqlite3.SQLITE_FULL:
            raise
        logger.warning("Could not keep the Library start check's stamps", extra={
            "event": "factory_library_start_stamps_unkept", "pages": len(checks),
            "reason": failure_reason(error=error.orig or error),
        })


def capture_outside_edits(*, db_uri: str) -> None:
    """At start, after ``recover_pending_pages``: keep each page file that
    changed while the sidecar was down as an ``external`` version.

    A file whose stamp is the one its page keeps is not read. Every other
    file is hashed against its head with no lock first, as
    ``check_page_file`` does, through its folder, which is opened once for
    all the files in it (``_start_checks``), and the writer is taken only
    for a file that differs or changed while it was read. A file that holds
    the head keeps the stamp its read proved, in one write per folder, so
    the next start reads it no more. A page whose text Cowork hasn't read
    yet reads nothing: it takes its file's stamp in that write, and no
    version. A file that can't be read is logged and skipped. When another
    process holds the writer, the check logs once with the count of pages
    it left unchecked and stops, so a busy store never holds up the start.
    Each page skipped or left is checked again at its next open, read or
    save.
    """
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            roots = library_roots(session=reader, db_uri=db_uri)
            rows = reader.exec(
                select(LibraryPageRow, PageVersionRow.sha256)
                .outerjoin(PageVersionRow, and_(
                    col(PageVersionRow.page_id) == col(LibraryPageRow.page_id),
                    col(PageVersionRow.version) == col(LibraryPageRow.head_version),
                ))
                .where(listed())
                .order_by(LibraryPageRow.page_id)
            ).all()
            head_sha256 = {page.page_id: sha256 for page, sha256 in rows}
            folders: dict[LibraryFolder, list[_PageHead]] = {}
            for page, location in _placed_pages(
                roots=roots, pages=(page for page, _ in rows), event="factory_library_start_check_unplaced",
            ):
                folders.setdefault(location.folder, []).append(_PageHead(
                    page_id=page.page_id, location=location, version=page.head_version,
                    sha256=head_sha256[page.page_id], stamp=stored_file_stamp(page=page),
                ))
        unchecked = sum(len(heads) for heads in folders.values())
        for folder, heads in folders.items():
            checks = _start_checks(folder=folder, heads=heads)
            changed = [check.head for check in checks if check.changed]
            stamps = [check for check in checks if not check.changed]
            unchecked -= len(heads) - len(changed)
            try:
                if stamps:
                    _keep_start_stamps_or_go_on(session=writer, checks=stamps)
                for head in changed:
                    try:
                        with writer.begin():
                            page = writer.get(LibraryPageRow, head.page_id)
                            if page is not None and page.trashed_at is None:
                                _capture_outside_edit(
                                    session=writer, location=head.location, page=page, at=datetime.now(UTC),
                                )
                    except OSError as error:
                        _log_start_check_failure(page_id=head.page_id, error=error)
                    unchecked -= 1
            except OperationalError as error:
                if not _sqlite_busy(error=error):
                    raise
                logger.warning(
                    "Stopped the Library start check because another process holds the writer",
                    extra={"event": "factory_library_start_check_busy", "unchecked_pages": unchecked},
                )
                return


def keep_file_edit_before_answer(*, db_uri: str, page_id: str) -> None:
    """Keep an edit someone made in the page's file as its own version, in its own write, before the write of an
    answer that depends on the page's text (``check_page_file``). That version stays even though it can refuse the
    answer. A file Cowork can't read or place is left to the answer's own check, which refuses it with its reason."""
    try:
        check_page_file(db_uri=db_uri, page_id=page_id)
    except (OSError, PageLocationError):
        logger.warning("Could not check a page's file before an answer", extra={
            "event": "operation_failed", "operation": "check_page_file",
        })


def check_page_file(*, db_uri: str, page_id: str, notify: bool = True, keep_unread: bool = False) -> OutsideCheck:
    """Finish the page's pending write, then keep its file as an ``external``
    version when it changed outside Cowork. Runs on every open and read.

    An unchanged file costs one hash and no lock. The writer lock is taken to
    publish a pending write, or when the file differs from the head, and the
    check is then made again under it. A file found holding the head keeps
    the stamp the read took, so the watcher's first look and the start check
    read it no more while it stays as it is (``_keep_proven_stamp``).

    A page whose text Cowork hasn't read yet (``head_version`` 0) goes to
    the writer at once, where its file becomes version 1
    (``_keep_first_read``). With ``keep_unread``, as the watcher checks, it
    stays unread instead: nothing reads the file, and the page's stamp
    follows the file (``_follow_unread_file``).

    Where pages have no files (``pages_have_files``) it reads no disk, and a
    listed page is ``unchanged``.

    Where pages have files, an image's file is never read. ``keep_unread``
    follows it as an unread page's, and any other check answers ``not_text``.
    """
    with read_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        if not pages_have_files():
            return "missing" if page is None or page.trashed_at is not None else "unchanged"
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
        location = _location(session=session, page=page)
        kind = page.kind
        head_version = page.head_version
        head_sha256 = _head_sha256(session=session, page=page)
        stored = stored_file_stamp(page=page)
    if head_version == 0 and keep_unread:
        return _follow_unread_file(db_uri=db_uri, page_id=page_id, kind=kind, location=location, stored=stored)
    if kind == IMAGE_KIND:
        # Nothing to keep, so no write that would wait for a busy writer (``_keep_outside_edit``).
        return "not_text"
    if head_version != 0:
        snapshot, stamp = _stamped_snapshot(location=location)
        read = "missing" if snapshot.body == "not_regular" else snapshot.body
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
            if stamp is not None and stamp != stored:
                _keep_proven_stamp(db_uri=db_uri, page_id=page_id, version=head_version, stamp=stamp)
            return "kept" if published == "kept" else "unchanged"
        if not _is_text(body=read):
            _log_not_text(page_id=page_id)
            return "not_text"
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        outcome = (
            "missing" if page is None or page.trashed_at is not None
            else _capture_outside_edit(
                session=session, location=_location(session=session, page=page), page=page,
                at=datetime.now(UTC),
            )
        )
    if notify and outcome == "kept":
        # No session wrote this version, so no event names it. A state change
        # tells an open Library list and reader to read the page again.
        notifier_for(db_uri=db_uri).publish_state_change()
    return outcome


def _keep_proven_stamp(*, db_uri: str, page_id: str, version: int, stamp: FileStamp) -> None:
    """Keep ``stamp``, which a read with no lock took of a file it found
    holding the page's head ``version``, in a write of its own, while the
    page's head is still that version with nothing pending. The stamp only
    spares the next check a read, so any SQLite error (a busy writer, a full
    disk, a read-only or damaged store) leaves the page with the stamp it
    had, logs and lets the read go on."""
    try:
        with write_transaction(db_uri=db_uri) as session:
            page = session.get(LibraryPageRow, page_id)
            if (page is not None and page.trashed_at is None and page.head_version == version
                    and page.pending_version is None):
                _proven_stamp(session=session, page=page, stamp=stamp)
    except OperationalError as error:
        logger.warning("Could not keep a Library page file's stamp", extra={
            "event": "factory_library_stamp_unkept", "page_id": page_id, "error_class": type(error).__name__,
            "reason": failure_reason(error=error.orig or error),
        })


def _unread_file_state(*, stamp: FileStamp | None) -> OutsideCheck:
    """What the file of a page whose text Cowork hasn't read yet is, by its
    stamp alone: ``missing`` with no file there (``_page_file_stamp``) or
    with something other than a file, ``link``, ``too_large`` past
    ``LIBRARY_MAX_BODY_BYTES``, else ``unchanged``. Only a read tells whether
    it is text."""
    if stamp is None:
        return "missing"
    if stat.S_ISLNK(stamp.mode):
        return "link"
    if not stat.S_ISREG(stamp.mode):
        return "missing"
    return "too_large" if stamp.size > LIBRARY_MAX_BODY_BYTES else "unchanged"


def _follow_unread_file(
    *, db_uri: str, page_id: str, kind: str, location: PageLocation, stored: FileStamp | None,
) -> OutsideCheck:
    """For a page whose text Cowork hasn't read yet (``head_version`` 0),
    keep the file's stamp as the page's when it differs from ``stored``, in
    a write of its own, while the page is still unread, and read nothing.
    The page stays at ``head_version`` 0, so an edit nobody has opened the
    page since takes no version: its version 1 is the file as its first
    read finds it. A new stamp deletes the page's words from the word
    index (``store_file_stamp``), and the index's next pass, which this
    asks for, reads the file again.

    An image has no words, so it asks for no pass. It has no size limit
    here, and one whose stamp changed answers ``kept``, so the watcher tells
    an open Library to show the new picture and its date."""
    stamp = _page_file_stamp(location=location)
    if stamp != stored:
        with write_transaction(db_uri=db_uri) as session:
            page = session.get(LibraryPageRow, page_id)
            if page is not None and page.trashed_at is None and page.head_version == 0:
                store_file_stamp(session=session, page=page, stamp=stamp)
        if kind != IMAGE_KIND:
            kick_text_index(db_uri=db_uri)
    state = _unread_file_state(stamp=stamp)
    if kind != IMAGE_KIND or state in ("missing", "link"):
        return state
    return "unchanged" if stamp == stored else "kept"


def _keep_outside_edit_before_save(*, session: Session, page: LibraryPageRow, at: datetime) -> NamedFileSnapshot:
    """Before a save replaces the page's file, keep whatever an editor or a
    command wrote there as its own version, under the same lock and stamped no
    later than the save. A pending write needs no publish first: the publish
    after the save writes the save's body. A page whose stored path no Library
    folder holds has no file this save can read, so it refuses as an
    unreadable file does."""
    try:
        location = _location(session=session, page=page)
    except PageLocationError as error:
        raise LibraryError("page_file_unreadable") from error
    try:
        read = _stamped_snapshot(location=location)
        outside = _capture_outside_edit(session=session, location=location, page=page, at=at, read=read)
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
    return read.snapshot


class UserStorySaved(NamedTuple):
    #: The work item's User story, which the caller publishes once its write commits.
    page_id: str
    #: The version the save made.
    version: int


def _draft_span(*, head: str, draft: str) -> tuple[int, int] | None:
    """Where ``head`` holds a signed draft that an earlier sign-off appended to it (``_appended_text``): once, between
    blank lines or at the page's edges. None for a draft it holds twice or not at all, and for one inside an edited
    paragraph, which belongs to the person."""
    if draft not in head:
        # An editor or git can give every line of the page's file another line end, which changes no word of the draft.
        draft = ("\r\n" if "\r\n" in head else "\n").join(page_lines(draft))
    if draft not in head and head.rstrip().endswith(draft.rstrip()):
        # An editor can also take line ends off the end of the file.
        draft = draft.rstrip()
    start = head.find(draft)
    if start < 0 or start != head.rfind(draft):
        return None
    before, after = head[:start], head[start + len(draft):]
    if before:
        # The sign-off that added the draft took a line above it with no visible text for a blank one.
        *_, above, own = ("", *page_lines(before))
        if own or above.strip():
            return None
    if after.strip():
        blanks = _LEADING_BLANK_LINES.match(after)
        if _line_ends_before_an_append(head=draft + after[:blanks.end() if blanks else 0]):
            return None
    return start, start + len(draft)


def _own_user_story(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str, page_id: str | None,
) -> LibraryPageRow:
    """The work item's User story, from its ``notes_page_id``. Any other page, a page of another owner, project or
    work item, or no page, refuses with ``not_found``."""
    page = session.get(LibraryPageRow, page_id) if page_id is not None else None
    if page is None or (page.owner_user_id, page.project_id, page.work_item_id, page.kind) != (
        owner_user_id, project_id, work_item_id, "user_story",
    ):
        raise LibraryError("not_found")
    return page


def _save_user_story_by_session(
    *, session: Session, page: LibraryPageRow, body: bytes, session_id: str, harness: Harness, source: EventSource,
    at: datetime, agent_state_lines: int | None, summary: str | None = None, save_id: str | None = None,
) -> UserStorySaved:
    """Save ``body`` as the User story's new head by the session ``session_id``, and append that session's
    ``report.written`` in the same write, with ``report_kind`` ``user_story``, ``source`` and the name of the
    session's launch. The page waits behind its pending marker until the caller publishes it once the write commits
    (``publish_pending_page``)."""
    saved = _save_version(
        session=session, page=page, body=body, actor=PageActor(kind="session", id=session_id),
        base_version=page.head_version, at=at, summary=summary, save_id=save_id, agent_state_lines=agent_state_lines,
    )
    actor_name = session.exec(_launch_name(
        user_id=page.owner_user_id, project_id=page.project_id, session_id=session_id, before=at,
    )).first()
    append_in_transaction(session=session, event=ReportWritten(
        user_id=page.owner_user_id, project_id=page.project_id, session_id=session_id, harness=harness,
        work_item_id=page.work_item_id, source=source, data=ReportWrittenData(
            page_id=page.page_id, report_kind=page.kind, version=saved.version, actor_name=actor_name,
        ),
    ))
    return UserStorySaved(page_id=page.page_id, version=saved.version)


def change_user_story(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str, page_id: str | None,
    change: Callable[[str], StoryUpdate], session_id: str, harness: Harness,
) -> UserStorySaved:
    """Save what ``change`` makes of the work item's User story as one version in the caller's write, for an agent
    over MCP, and answer the page and that version. Text that ``change`` returns as it was makes no version, and the
    answer names the head.

    ``page_id`` is the work item's ``notes_page_id`` (``_own_user_story``). An edit made to the page's file outside
    Cowork is kept first as its own version, as before any save, so ``change`` reads the text as it stands now. A
    body past ``LIBRARY_MAX_BODY_BYTES`` refuses with ``invalid_argument``. Every refusal, ``change``'s own included,
    is raised before the save, so a caller that lets it end its write changes nothing.

    The save answers each send on the page whose reading turn is open, as a ``library_write`` save does
    (``answer_sends_with_version``)."""
    page = _own_user_story(
        session=session, owner_user_id=owner_user_id, project_id=project_id, work_item_id=work_item_id, page_id=page_id,
    )
    at = datetime.now(UTC)
    _keep_outside_edit_before_save(session=session, page=page, at=at)
    head = _markdown(body=_head_body(session=session, page=page))
    update = change(head)
    if update.markdown == head:
        return UserStorySaved(page_id=page.page_id, version=page.head_version)
    saved = _save_user_story_by_session(
        session=session, page=page, body=_body_bytes(markdown=update.markdown), session_id=session_id, harness=harness,
        source="mcp", at=at, agent_state_lines=update.agent_state_lines,
    )
    answer_sends_with_version(
        session=session, page=page, session_id=session_id, version=saved.version, markdown=update.markdown,
    )
    return saved


def save_signed_user_story(
    *, session: Session, item: WorkItem, draft: str, ask_id: str, session_id: str, harness: Harness,
) -> UserStorySaved:
    """Save the draft the user just signed off as the whole body of the work item's User story, as one version in the
    answer's write, and answer the page and that version.

    The version's actor is Plan's session, which wrote the draft, and its ``save_id`` is ``ask_id``, the sign-off's
    id, which marks the text as the user's word and the version as the signed one (``signed_story_versions``). Its
    State counts whole as Plan's text (``PageVersionRow.agent_state_lines``). What the page held before stays in its
    versions, with an edit made to its file outside Cowork kept first as its own.
    Its ``report.written`` carries the source ``window``, as the answer that causes it does, and it answers no send,
    since a Sign off is the user's click and not a save in the agent's turn.

    Every refusal is a ``LibraryError`` raised before the save, so a caller that lets it end its write changes
    nothing."""
    from cowork.factory.user_story_text import state_lines

    page = _own_user_story(
        session=session, owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
        page_id=item.notes_page_id,
    )
    at = datetime.now(UTC)
    _keep_outside_edit_before_save(session=session, page=page, at=at)
    return _save_user_story_by_session(
        session=session, page=page, body=_body_bytes(markdown=draft), session_id=session_id, harness=harness,
        source="window", at=at, summary="Plan signed off", save_id=ask_id, agent_state_lines=len(state_lines(draft)),
    )


#: The receipt of a work item whose pages have their present form (``cowork.factory.user_story_conversion``): the
#: User story holds the signed plan alone, and the Findings hold no copy of it.
USER_STORY_CONVERTED = "user-story:converted"


def converted_receipt_page(*, work_item_id: str, notes_page_id: str | None) -> str:
    """The page that keeps a work item's receipt ``USER_STORY_CONVERTED``: its User story, which the user can't delete,
    as they can its Findings. A work item with no User story keeps it on its Findings."""
    return notes_page_id or findings_page_id(work_item_id)


def record_converted(*, session: Session, item: WorkItem | FactoryWorkItemRow) -> None:
    """Give the work item the receipt ``USER_STORY_CONVERTED`` in the caller's write, so no start moves text of its
    pages: a work item made now, and one whose conversion ends in this write."""
    session.add(FactoryFindingsHandoff(
        page_id=converted_receipt_page(work_item_id=item.id, notes_page_id=item.notes_page_id),
        handoff_id=USER_STORY_CONVERTED,
    ))


def _findings_heading(title: str) -> str:
    return f"# {inline_text(one_line_summary(text=title) or 'Findings')}"


def _findings_template(title: str) -> str:
    """The Findings page before any stage writes to it, which is its title alone."""
    return f"{_findings_heading(title)}\n"


def ensure_findings_page(*, session: Session, item: WorkItem | FactoryWorkItemRow, at: datetime) -> LibraryPageRow:
    """Create the work item's stable Library copy inside the caller's write.

    Older reports stay at their original paths and page IDs with their versions,
    questions and threads. The shared document links to each listed earlier report.
    """
    if isinstance(item, FactoryWorkItemRow):
        page_id = findings_page_id(item.id, line_key=item.line_key, notes_page_id=item.notes_page_id)
    else:
        page_id = item_findings_id(session=session, work_item_id=item.id)
    page = session.get(LibraryPageRow, page_id)
    if page is not None:
        if (page.owner_user_id, page.project_id, page.work_item_id, page.kind) != (
            item.owner_user_id, item.project_id, item.id, "findings",
        ):
            raise LibraryError("not_your_page")
        if page.trashed_at is not None:
            # An older or reopened work item may still have its page in Archive.
            # A hand-off must wait for the same Restore as a member's report.
            raise LibraryError("not_found", page_id=page.page_id, action="Restore the work item's findings from Archived.")
        return page
    title = f"Findings · {item.title}"
    page = _new_page(
        owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
        page_id=page_id, title=title, kind="findings", at=at,
        path=initial_path(title=title, kind="findings", day=item.created_at.date(), page_id=page_id),
    )
    markdown = _findings_template(title)
    earlier = session.exec(select(LibraryPageRow).where(
        LibraryPageRow.owner_user_id == item.owner_user_id, LibraryPageRow.project_id == item.project_id,
        LibraryPageRow.work_item_id == item.id, col(LibraryPageRow.kind).in_(("findings", "security", "architecture")),
        listed(),
    ).order_by(LibraryPageRow.created_at, LibraryPageRow.page_id)).all()
    if earlier:
        markdown += "\n## Earlier findings\n\n" + "".join(
            f"- [{inline_text(one_line_summary(text=old.title) or 'Findings')}](library:{old.page_id})\n"
            for old in earlier
        )
    _save_version(
        session=session, page=page, body=_body_bytes(markdown=markdown),
        actor=PageActor(kind="user", id=item.owner_user_id), base_version=None, at=at,
        summary="Created the work item's findings document",
    )
    return page


def _with_findings_section(*, body: str, heading: str) -> str:
    """Supply a section removed in an edit, without interpreting a fenced example as that section."""
    from cowork.factory.library_folder import heading_line

    if heading_line(lines=body.splitlines(), heading=heading) is not None:
        return body
    end = unclosed_block_end(body)
    if end is not None:
        body += "\n" + end
    return body + _line_ends_before_an_append(head=body) + heading + "\n"


_HANDOFF_LINE = re.compile(r"^ {0,3}\*\*\d{4}-\d\d-\d\d [^*\r\n]+\*\* · [^:\r\n]+:")
#: The sections that stages share on a page in the old layout, each stage under its own ``### <Stage>`` heading.
_SHARED_BY_STAGES = ("## Findings", "## Decisions", "## How I checked", "## TLDR and the combined answer")
_OLD_LAYOUT = ("## Signed plan", *_SHARED_BY_STAGES)


def _after_log(extra: str) -> str:
    """Legacy writers append reports after the final log. A timestamp in an example is evidence."""
    lines = extra.splitlines(keepends=True)
    for index, line in _visible_lines(lines=[part.rstrip("\r\n") for part in lines]):
        if _HANDOFF_LINE.match(line):
            lines[index] = ""
    return "".join(lines)


def _keep_other_stages(*, original: str, proposed: str, stage: str) -> str:
    """A partial section can replace this stage, never another stage's work.

    An omitted stage is unambiguous. A rewrite of another contributor's text
    needs a fresh full-page edit so the writer can see what would be lost.
    """
    if not section_body(original):
        return proposed
    if not section_body(proposed):
        return original
    current = list(sections(markdown=original, stages=True))
    incoming = list(sections(markdown=proposed, stages=True))
    existing: dict[str, deque[str]] = {}
    for name, text in current:
        if name.startswith("### "):
            existing.setdefault(name, deque()).append(text)
    for name, text in incoming:
        if existing.get(name):
            earlier = existing[name].popleft()
            if name != f"### {stage}" and section_body(earlier) != section_body(text):
                raise LibraryError("invalid_argument", action=f"Keep {name} intact and edit only your stage's findings.")
    missing = [text for group in existing.values() for text in group]
    prefix = "".join(text for name, text in incoming if not name.startswith("### "))
    earlier = "".join(text for name, text in current if not name.startswith("### "))
    # Preserve unlabelled findings that predate the first stage heading.
    old_intro, new_intro = section_body(earlier), section_body(prefix)
    keep_intro = bool(old_intro and not new_intro)
    if old_intro and new_intro and old_intro not in new_intro and any(name == "## Findings" for name, _ in current):
        raise LibraryError("invalid_argument", action="Keep the earlier findings intact and add your stage below them.")
    if missing or keep_intro:
        # Place the preserved stages before the new ones, outside any unfinished example.
        intro = earlier if keep_intro else prefix
        if unclosed_block_end(intro) is not None:
            raise LibraryError("invalid_argument", action="Close the unfinished example before the next stage.")
        restored = "".join(text + _line_ends_before_an_append(head=text) for text in missing)
        proposed = intro + _line_ends_before_an_append(head=intro) + restored + proposed[len(prefix):]
    return proposed


def _intro(parts: list[tuple[str, str]]) -> tuple[str, str]:
    """The title heading that opens a page and the text between it and the page's first section, from the page's
    sections above that one."""
    text = _LEADING_BLANK_LINES.sub("", "".join(text for _, text in parts))
    if len(parts) > 1 and not parts[0][1].strip():
        return parts[1][0], section_body(text)
    return "", "\n".join(page_lines(text)).rstrip()


def _added_below(*, kept: str, sent: str) -> str | None:
    """What ``sent`` adds below ``kept``, or None when it changes ``kept``. Leaving ``kept`` out adds nothing."""
    if not sent or sent == kept:
        return ""
    if not kept:
        return sent
    return sent[len(kept):] if sent.startswith(kept + "\n") else None


def _require_questions_read(*, page: str, head: str, sent: Sequence[str]) -> None:
    """Refuse a save that turns the Findings page ``head`` into ``page`` unless Cowork reads there every question and
    every answer that it read in ``head`` and that it reads in ``sent``, the save's ``## Needs your word`` sections. A
    question that ``head`` holds and Cowork didn't read there, such as one in a second section, may stay unread. It
    reads one question for each key, so no save adds a second one under a key either."""
    def unreadable(key: str, text: str) -> LibraryError:
        return LibraryError("invalid_argument", action=(
            f'With this save, Cowork couldn\'t read "- [{key}] {text}" or its answer under {SECTION_HEADING}.'
            " Give each question a key of its own, and close every code block above it."
        ))

    def read(markdown: str) -> dict[tuple[str, str], bool]:
        return {(item.key, item.text): item.answered for item in read_needs_your_word(markdown, shared=True)}

    kept = read(page)
    before = read(head)
    unread = {
        question for name, text in sections(markdown=head) if name == SECTION_HEADING
        for question in read(f"{SECTION_HEADING}\n\n{section_body(text)}") if question not in before
    }
    for asked in (before, *(read(f"{SECTION_HEADING}\n\n{text}") for text in sent)):
        for question, answered in asked.items():
            still_read = question in kept and (kept[question] or not answered)
            if not still_read and question not in unread:
                raise unreadable(*question)
    questions_left = question_keys(page)
    uses, uses_before = (Counter(key for key, _ in questions) for questions in (questions_left, question_keys(head)))
    for key, text in reversed(questions_left):
        if uses[key] > max(1, uses_before[key]):
            raise unreadable(key, text)


def _session_places(*, session: Session, item: WorkItem | FactoryWorkItemRow) -> dict[str, tuple[str, ...]]:
    """The heading of each of ``item``'s sub-sessions on the shared findings, with the headings of the agents it started
    under, its stage's first. A failed start frees its number, so the newest session with a number has its heading."""
    from cowork.factory.handoffs import stage_names

    names = stage_names(item)
    projections = session.exec(select(FactorySessionRow.projection).join(
        FactoryWorkItemMember, col(FactoryWorkItemMember.session_id) == col(FactorySessionRow.session_id),
    ).where(FactoryWorkItemMember.work_item_id == item.id).order_by(col(FactoryWorkItemMember.id)))
    links = [SubSessionLink.model_validate(row["sub_session"]) for row in projections if row.get("sub_session")]
    return {link.title: (names[link.root_agent], *link.session_titles[:-1]) for link in links}


def _findings_place(
    *, session: Session, item: WorkItem | FactoryWorkItemRow, session_id: str, flow_agent: FlowAgent,
) -> tuple[str, dict[str, tuple[str, ...]]]:
    """The heading of an agent's part of ``item``'s shared findings, and where its sessions' parts belong
    (``_session_places``). A sub-session has its own name, such as "Session 1", so its report never replaces its
    parent's."""
    from cowork.factory.handoffs import stage_names

    link = None
    if flow_agent == "sub_session" and (row := stored_projection(session=session, session_id=session_id)) is not None:
        link = row.sub_session
    return link.title if link is not None else stage_names(item)[flow_agent], _session_places(session=session, item=item)


def _wrote_report(*, session: Session, page: LibraryPageRow, session_id: str, stage: str, old_layout: bool) -> bool:
    """Whether the agent ``session_id`` wrote each line of the stage's report as it stands on the page
    (``lines_around_report``), so its next whole report can replace that one.

    A line belongs to the newest version that brought it into the report. It isn't the agent's when the agent's save
    took it in from another part of the page, as a code block left open does with the sections below it."""
    own = PageActor(kind="session", id=session_id)
    left: frozenset[str] = frozenset()
    writer, newer = None, None
    for version, actor in session.exec(
        select(PageVersionRow.version, PageVersionRow.actor).where(PageVersionRow.page_id == page.page_id)
        .order_by(col(PageVersionRow.version).desc())
    ).all():
        body = _version_body(session=session, page_id=page.page_id, version=version)
        lines = lines_around_report(_markdown(body=body or b""), stage=stage, old_layout=old_layout)
        if newer is None:
            left = lines.report
        else:
            brought = left - lines.report
            if brought and (writer != own or brought & (lines.rest - newer.rest)):
                return False
            left &= lines.report
        if not left:
            return True
        writer, newer = PageActor.model_validate(actor), lines
    return writer == own


def _agent_findings_markdown(
    *, head: str, markdown: str, stage: str, stages: Sequence[str], sessions: Mapping[str, Sequence[str]],
    wrote_report: Callable[[bool], bool],
) -> str:
    """The Findings page ``head`` with the changes an agent's save of ``markdown`` may make: to the section of its own
    ``stage``, one of the work item's ``stages`` or a sub-session's own name, and to the user's questions, which stay
    in one section (``merged_questions``). A save that would leave one of them unread is refused
    (``_require_questions_read``). ``sessions`` says where a new section goes among the sessions' (``_session_places``).

    The page is built from ``head``, so its title, its order and every section the save leaves out stay. A save that
    changes the section of another stage or of a session, the earlier description or the text above the first section
    is refused, and Cowork's own sections stay as they are whatever the save says of them. Text that belongs to none
    of the page's sections, such as a whole report or lines after the change log, goes in the writer's section
    (``demoted``). A decision Cowork recorded there stays when the writer rewrites the section. A page in the old
    layout, with its stages under shared sections, takes changes there too (``_keep_other_stages``).

    A whole report takes the place of the writer's last one, also in the old layout
    (``with_report_in_the_old_layout``). ``wrote_report`` says whether the writer wrote each line of the stage's report as
    it stands, in the old layout or not (``_wrote_report``). A report with a line that someone else wrote stays: a whole
    report that would replace it is refused, and in the old layout the new one goes in the writer's own section."""
    own = f"## {stage}"
    others = {f"## {name}" for name in (*stages, EARLIER_DESCRIPTION) if name != stage}

    def refused(name: str) -> LibraryError:
        return LibraryError("invalid_argument", action=f"Keep {name} as it is and write only under {own}.")

    page = list(sections(markdown=head))
    incoming = list(sections(markdown=markdown))
    first = next((index for index, (name, _) in enumerate(page) if name.startswith("## ")), len(page))
    sent_first = next((index for index, (name, _) in enumerate(incoming) if name.startswith("## ")), len(incoming))
    places: dict[str, deque[int]] = {}
    for index, (name, _) in enumerate(page[first:], start=first):
        places.setdefault(name, deque()).append(index)
    old_layout = any(name in places for name in _OLD_LAYOUT)
    # Without a section of the page, the text is a report of its own.
    edits_page = any(name == own or name in places for name, _ in incoming)

    title, intro = _intro(page[:first])
    sent_title, sent_intro = _intro(incoming[:sent_first])
    if not edits_page and sent_title != title:
        sent_intro = "".join(text for _, text in incoming[:sent_first])
    added = _added_below(kept=intro, sent=sent_intro)
    if added is None and edits_page:
        raise refused("the text above the first section")
    loose = [sent_intro if added is None else added]

    texts = [text for _, text in page]
    new_sections: dict[int, list[str]] = {}
    own_text = ""
    questions: list[str] = []
    previous = first - 1
    for name, text in incoming[sent_first:]:
        group = places.get(name)
        index = group.popleft() if group else None
        sent = section_body(text)
        kept = section_body(texts[index]) if index is not None else ""
        if name == own and not own_text:
            own_text = sent
        elif name == own and index is None:
            loose.append(sent)
        elif name == "## Signed plan" or name == "## Change log" and index is None and name in places:
            pass
        elif name == "## Change log":
            added = _added_below(kept=kept, sent=sent)
            if added is not None:
                loose.append(_after_log(added))
            elif any(part == f"### {stage}" for part, _ in sections(markdown=text, stages=True)):
                raise refused(name)
        elif name in others or SESSION_HEADING.fullmatch(name):
            added = _added_below(kept=kept, sent=sent)
            if added is None or added and index is None:
                raise refused(name)
            loose.append(added)
        elif name == SECTION_HEADING:
            questions.append(sent)
        elif index is not None:
            if sent != kept:
                # A block the save leaves open would take in the sections below it.
                texts[index] = _appended_text(
                    markdown=_changed_section(name=name, original=texts[index], proposed=text, stage=stage))
        elif old_layout:
            new_sections.setdefault(previous, []).append(_appended_text(markdown=text))
        else:
            loose.append(text)
        previous = previous if index is None else index

    asked = [index for index, (name, _) in enumerate(page) if name == SECTION_HEADING]
    question_text = ""
    if questions:
        # The page keeps one such section, with the entries of each one in the save and of any the save leaves out.
        question_text = _changed_section(
            name=SECTION_HEADING, original="".join(texts[index] for index in asked), stage=stage,
            proposed=merged_questions([*questions, *(section_body(texts[index]) for index in asked[len(questions):])]),
        )
        for index in asked[1:]:
            texts[index] = ""

    result: list[str] = []
    for index, text in enumerate(texts):
        for part in (text, *new_sections.get(index, ())):
            if result and result[-1] and not result[-1].endswith(("\r", "\n")):
                result.append("\n\n")
            result.append(part)
    body = with_section("".join(result), title=SECTION_HEADING.removeprefix("## "), text=question_text, stages=stages)

    current = section_text(head, title=stage)
    sent_loose = "\n\n".join(_LEADING_BLANK_LINES.sub("", part).rstrip() for part in loose if part.strip())
    report = demoted(sent_loose)
    if report and not own_text:
        if edits_page:
            own_text = current
        elif not holds_only_dated_decisions(current):
            if not wrote_report(False):
                raise LibraryError("invalid_argument", action="Read the full findings page and edit only your contribution.")
        elif old_layout and wrote_report(True):
            replaced = with_report_in_the_old_layout(body, stage=stage, report=demoted(sent_loose, highest=4))
            if replaced is not None:
                body, report = replaced, ""
    if report:
        own_text = f"{_appended_text(markdown=own_text)}\n\n{report}" if own_text else report
    if own_text and own_text != current:
        written = dated_decisions(own_text)
        recorded = [entry for entry in dated_decisions(current) if entry not in written]
        body = with_section(
            body, title=stage, text=with_decisions(own_text, entries=recorded), stages=stages, sessions=sessions,
        )
    _require_questions_read(page=body, head=head, sent=questions)
    return body


def _changed_section(*, name: str, original: str, proposed: str, stage: str) -> str:
    """A section of the page that no single stage owns, as an agent's save changes it."""
    text = proposed
    if name in _SHARED_BY_STAGES:
        text = _keep_other_stages(original=original, proposed=proposed, stage=stage)
    if name in ("## Earlier findings", SECTION_HEADING, "## Decisions"):
        # Do not silently erase existing links, keyed questions, answers or decision lists.
        entries = {line.strip() for line in text.splitlines()}
        for line in section_body(original).splitlines():
            if line.lstrip().startswith(("- ", "* ", "+ ", "**Answer (user):**")) and line.strip() not in entries:
                raise LibraryError("invalid_argument", action=f"Keep the existing entries under {name}.")
    return text


def _signed_blocks(body: str) -> list[tuple[int, int]]:
    """Where each blockquote under Signed plan stands in ``body``, in page order, without its last line's end. A quote
    inside a code fence or a comment is left out."""
    ended = body.splitlines(keepends=True)
    lines = [line.rstrip("\r\n") for line in ended]
    headings = section_headings(lines=lines)
    start = next((index + 1 for index, name in headings if name == "## Signed plan"), len(lines))
    end = next((index for index, _ in headings), len(lines))
    offsets = [0, *accumulate(map(len, ended))]
    blocks: list[tuple[int, int]] = []
    below = None
    for index, line in _visible_lines(lines=lines[:end], start=start):
        if line.startswith("> "):
            first = blocks.pop()[0] if index == below else offsets[index]
            blocks.append((first, offsets[index] + len(line)))
            below = index + 1
    return blocks


def _untouched_signed_block(*, session: Session, page: LibraryPageRow, body: str) -> tuple[int, int] | None:
    """Where ``body``, the findings page's text, holds the quote of the plan under Signed plan as the sign-off that
    wrote it left it (``FactoryFindingsHandoff.signed_plan_version``), also below a line someone wrote there. None
    when it holds none or more than one, and when someone edited it."""
    prior = session.exec(select(FactoryFindingsHandoff.signed_plan_version).where(
        FactoryFindingsHandoff.page_id == page.page_id,
        col(FactoryFindingsHandoff.signed_plan_version).is_not(None),
    ).order_by(col(FactoryFindingsHandoff.signed_plan_version).desc()).limit(1)).first()
    previous = None if prior is None else _version_body(session=session, page_id=page.page_id, version=prior)
    if previous is None:
        return None
    earlier = _markdown(body=previous)
    # The sign-off wrote its quote above everything else in the section.
    quote = next((earlier[slice(*block)].splitlines() for block in _signed_blocks(earlier)), None)
    found = [block for block in _signed_blocks(body) if body[slice(*block)].splitlines() == quote]
    return found[0] if len(found) == 1 else None


def _findings_receipt(*, session: Session, page: LibraryPageRow, key: str) -> bool:
    return session.get(FactoryFindingsHandoff, (page.page_id, key)) is not None


def append_findings_handoff(
    *, session: Session, item: WorkItem | FactoryWorkItemRow, stage: FlowAgent, handoff_id: str,
    summary: str, session_id: str, at: datetime,
) -> str:
    """Save the accepted hand-off once, even after edits or a retry following a restart."""
    from cowork.factory.handoffs import stage_names

    page = ensure_findings_page(session=session, item=item, at=at)
    if _findings_receipt(session=session, page=page, key=handoff_id):
        return page.page_id
    _keep_outside_edit_before_save(session=session, page=page, at=at)
    body = _markdown(body=_head_body(session=session, page=page))
    label = stage_names(item)[stage]
    entry = f"{label}: {summary_line(markdown=summary, title='Hand-off completed')}"
    body = _with_log_entry(
        body=_with_findings_section(body=body, heading="## Change log"), entry=inline_text(entry),
        stamp=at.astimezone().strftime("%Y-%m-%d %H:%M"), under="## Change log",
    )
    _save_version(
        session=session, page=page, body=_body_bytes(markdown=body), actor=PageActor(kind="session", id=session_id),
        base_version=page.head_version, at=at, summary=f"{label} hand-off",
    )
    session.add(FactoryFindingsHandoff(page_id=page.page_id, handoff_id=handoff_id))
    publish_library_page_after_commit(session=session, page_id=page.page_id)
    return page.page_id


def _code_span(*, value: str) -> str:
    """``value``, one line, as a CommonMark code span, whose text the page shows as written: no emphasis, link,
    autolink or HTML inside it reads as Markdown. Its fence is one backtick longer than the longest run of
    backticks in ``value``, so no run inside closes it, and a value that starts or ends with a backtick is padded
    with a space on each side, which the span drops. An empty value is no span."""
    if not value:
        return ""
    fence = "`" * (max((len(run) for run in re.findall(r"`+", value)), default=0) + 1)
    pad = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{fence}{pad}{value}{pad}{fence}"


def auto_log_value(*, text: str, markdown: bool) -> str:
    """What an agent or the user wrote, such as a question, as it goes into a line of an Auto decision log: on
    one line with hidden characters dropped (``one_line_summary``), within ``AUTO_LOG_VALUE_MAX_CHARS`` code
    points. With ``markdown`` it goes on the page as a code span (``_code_span``), so the page shows the words as
    written, and a link, a URL or an email address in them is no link. Without, it goes into the version's
    summary, which the window shows as text already."""
    value = one_line_summary(text=text) or ""
    if len(value) > AUTO_LOG_VALUE_MAX_CHARS:
        value = value[:AUTO_LOG_VALUE_MAX_CHARS - 1] + "…"
    return _code_span(value=value) if markdown else value


def append_auto_decision(
    *, session: Session, item: WorkItem, stage: FlowAgent, line: str, summary: str, at: datetime,
) -> str:
    """Add Auto's dated decision to the work item's Findings, newest first under ``### Decisions`` in the section of
    ``stage``, the agent whose ask Auto answered."""
    from cowork.factory.handoffs import stage_names

    page = ensure_findings_page(session=session, item=item, at=at)
    _keep_outside_edit_before_save(session=session, page=page, at=at)
    body = _markdown(body=_head_body(session=session, page=page))
    current_title = f"Findings · {item.title}"
    if page.title != current_title:
        first, newline, rest = body.partition("\n")
        if first.rstrip("\r") == _findings_heading(page.title):
            body = _findings_heading(current_title) + ("\r" if first.endswith("\r") else "") + newline + rest
        page.title = current_title
    names = stage_names(item)
    entry = f"**{at.astimezone().strftime('%Y-%m-%d %H:%M')}** · {' '.join(line.split())}"
    markdown = with_section(
        body, title=names[stage], stages=tuple(names.values()), sessions=_session_places(session=session, item=item),
        text=with_decisions(section_text(body, title=names[stage]), entries=[entry]),
    )
    _save_version(session=session, page=page, body=_body_bytes(markdown=markdown), actor=PageActor(kind="auto", id=None),
                  base_version=page.head_version, at=at, summary=" ".join(summary.split()))
    return page.page_id


def publish_auto_log(*, db_uri: str, owner_user_id: str, work_item_id: str) -> None:
    """Publish the shared document after Auto's transaction commits."""
    with read_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, item_findings_id(session=session, work_item_id=work_item_id))
        if page is None or page.owner_user_id != owner_user_id or page.pending_version is None:
            return
        page_id = page.page_id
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
    items = read_needs_your_word(markdown, shared=shared_findings(page, session=session))
    item = next((item for item in items if item.key == ask.item_key), None)
    if ask.state != "open" or item is None or item.answered or not same_question(ask, item):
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
    if ask.session_id is not None:
        # Cowork's own words, filled only with Cowork's own fields: the page ID and the item's key.
        write_notice_in_transaction(
            session=session, user_id=page.owner_user_id, project_id=page.project_id, to_session=ask.session_id,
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


def _keep_persons_file_before_coordinator_save(*, session: Session, page: LibraryPageRow, at: datetime) -> None:
    """Before the coordinator's save of the project's page, keep an edit of
    its file as ``_keep_outside_edit_before_save`` does. While the person's
    own file (``file_origin`` ``folder``) isn't in the folder, as after
    their ``git rm log.md`` or while the folder's drive is away, the save
    refuses with ``page_file_unreadable`` and writes nothing, as a save
    refuses a page whose file no Library folder places: the coordinator
    never writes the file back, and keeps no pending write for it either.
    After the person removes the file, the page lists it as missing, and
    only the person's Restore file, or their save in the window, writes it
    again. Once a drive that was away is back, the file is there again, and
    the coordinator's next save writes it."""
    snapshot = _keep_outside_edit_before_save(session=session, page=page, at=at)
    # A link and a file Cowork can't keep refused above, so a body that isn't bytes is no file at the path.
    if page.file_origin == "folder" and not isinstance(snapshot.body, bytes):
        raise LibraryError("page_file_unreadable")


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
    with ``not_your_page``. That page may be a file a listing found in the
    project's own Library folder, such as a top-level context.md
    (``list_folder_file_in_transaction``): the save writes the file as any
    save of a page does, keeping an edit made there since as its own version
    first (``_keep_outside_edit_before_save``) and publishing over the file
    only while a read right before the rename, and after it on a volume that
    swaps two names in one step, finds the bytes Cowork kept
    (``publish_pending_page``). An edit that lands after the first check
    stays in the file, and the next check keeps it as a version; one that
    takes the path between the swap and the swap back stays beside the file
    under a kept name. Two edits are still replaced: on any volume, an
    in-place write through a descriptor the editor opened before Cowork's
    last read of the file and wrote after it, and on a volume that can't
    swap, such as exFAT, a network volume or any Windows volume, one that
    lands between the last read and the rename. A crash between the swap and
    the read after it leaves the file the swap took out under the copy's
    hidden name, where an edit that landed after the first check gets a kept
    name at the next startup. A tracked file can show as modified in git. While their file
    isn't in the folder, as after their ``git rm log.md`` or while the
    folder's drive is away, the save refuses with ``page_file_unreadable``
    and writes nothing (``_keep_persons_file_before_coordinator_save``). A
    project with no page of that kind, as for a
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
        if not is_current_coordinator(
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
            _keep_persons_file_before_coordinator_save(session=session, page=page, at=at)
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
            _keep_persons_file_before_coordinator_save(session=session, page=page, at=at)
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


def _has_contributed(*, session: Session, page: LibraryPageRow, session_id: str) -> bool:
    """Only a stage's own library_write counts here. A sidecar-recorded sign-off is not its first report."""
    return session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "report.written",
        FactoryEventRow.user_id == page.owner_user_id, FactoryEventRow.project_id == page.project_id,
        col(FactoryEventRow.data)["page_id"].as_string() == page.page_id,
    ).limit(1)).first() is not None


def _member_findings(
    *, session: Session, owner: str, project: str, work_item_id: str | None, session_id: str,
    kind: str, page_id: str | None, at: datetime,
) -> LibraryPageRow | None:
    """A member's work-item report always resolves to the same page, regardless of its proposed title."""
    if work_item_id is None or kind != "findings":
        return None
    item = session.get(FactoryWorkItemRow, work_item_id)
    if item is None or page_id not in (None, findings_page_id(
        item.id, line_key=item.line_key, notes_page_id=item.notes_page_id,
    )):
        return None
    if (item.owner_user_id, item.project_id) != (owner, project) or session.exec(select(FactoryWorkItemMember.id).where(
        FactoryWorkItemMember.work_item_id == work_item_id, FactoryWorkItemMember.session_id == session_id,
    )).first() is None:
        raise LibraryError("not_your_page")
    return ensure_findings_page(session=session, item=item, at=at)


def _story_is_not_yours(*, flow_agent: FlowAgent) -> LibraryError:
    """The refusal of a ``library_write`` save of a User story, with the tools that change one."""
    action = (
        "The user writes the User story. Add only text the user asks you to add, with work_item_note_append."
        if flow_agent == "coordinator" else
        "The user writes the User story. Build, Debug, Review and Answer change only its State and its acceptance"
        " checkboxes, with user_story_update. Record anything else in your section of the Findings."
    )
    return LibraryError("not_your_page", action=action)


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
    from cowork.factory.handoffs import stage_names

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
        at = datetime.now(UTC)
        shared = _member_findings(session=session, owner=owner_user_id, project=project_id, work_item_id=work_item_id,
                                  session_id=session_id, kind=kind, page_id=page_id, at=at)
        own_pages = select(LibraryPageRow).where(
            LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id,
            LibraryPageRow.writer_session_id == session_id,
        )
        query = own_pages.where(listed())
        if shared is not None:
            page = shared
        elif page_id is None:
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
        concurrent_with = None
        concurrent_actor = None
        contribution_summary = None
        if page is None:
            if page_id is not None and session.exec(own_pages.where(LibraryPageRow.page_id == page_id)).first() is not None:
                # The writer's own page, which the user archived. It
                # reads as gone, as library_read answers, and the save is no
                # attempt on another writer's page.
                raise LibraryError("not_found")
            named = session.get(LibraryPageRow, page_id) if page_id is not None else None
            if kind == "user_story" or named is not None and (
                named.owner_user_id, named.project_id, named.kind,
            ) == (owner_user_id, project_id, "user_story"):
                raise _story_is_not_yours(flow_agent=flow_agent)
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
            _keep_outside_edit_before_save(session=session, page=page, at=at)
            if (shared is not None and base_version is None and page_id is None
                    and not _has_contributed(session=session, page=shared, session_id=session_id)):
                # A legacy writer's first report has no page ID or base.
                base_version = page.head_version
            if base_version is None:
                raise LibraryError("base_version_required", head_version=page.head_version, page_id=page.page_id)
            if not 1 <= base_version <= page.head_version:
                raise LibraryError("invalid_argument")
            if shared is not None or shared_findings(page, session=session):
                if base_version < page.head_version:
                    raise LibraryError("base_version_stale", head_version=page.head_version, page_id=page.page_id)
                previous = _head_body(session=session, page=page)
                head = _markdown(body=previous)
                item = session.exec(select(FactoryWorkItemRow).where(FactoryWorkItemRow.id == page.work_item_id)).one()
                stage, sessions = _findings_place(
                    session=session, item=item, session_id=session_id, flow_agent=flow_agent,
                )
                markdown = _agent_findings_markdown(
                    head=head, markdown=markdown, stage=stage, stages=tuple(stage_names(item).values()), sessions=sessions,
                    wrote_report=lambda old_layout: _wrote_report(
                        session=session, page=page, session_id=session_id, stage=stage, old_layout=old_layout),
                )
                body = _body_bytes(markdown=markdown)
                if body == previous:
                    # An edit only to the managed sections isn't a stage's report.
                    return PageWriteResult(page_id=page.page_id, version=page.head_version, concurrent_with=None)
                if shared is not None:
                    contribution_summary = summary_line(markdown=contributed_lines(previous=previous, body=body), title=title)
            elif base_version < page.head_version:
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
        if updater or shared is not None:
            actor_name = session.exec(_launch_name(
                user_id=owner_user_id, project_id=project_id, session_id=session_id, before=at,
            )).first()
            report_work_item_id = work_item_id
        append_in_transaction(session=session, event=ReportWritten(
            user_id=owner_user_id, project_id=project_id, session_id=session_id, harness=harness,
            work_item_id=report_work_item_id, source="mcp", data=ReportWrittenData(
                page_id=page.page_id, report_kind=page.kind, version=version, concurrent_with=concurrent_with,
                concurrent_actor=concurrent_actor, actor_name=actor_name, contribution_summary=contribution_summary,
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
    owner_user_id: str, include_note_body: bool, file_states: dict[str, _ListedFileState],
    keeps_file: set[str],
) -> list[PageListItem]:
    # Fetch display names in batches for the whole project list. Keep the stable ids if
    # a project or work item has since been removed.
    pages = [page for page, _, _ in rows]
    projects = project_labels(session=session, project_ids={page.project_id for page in pages})
    item_ids = {page.work_item_id for page in pages if page.work_item_id is not None}
    items = {}
    findings: dict[str, Ticket | None] = {}
    if item_ids:
        query = select(FactoryWorkItemRow.id, FactoryWorkItemRow.title, FactoryWorkItemRow.project_id,
                       FactoryWorkItemRow.line_key, FactoryWorkItemRow.notes_page_id, FactoryWorkItemRow.sources)
        work_items = session.exec(query.where(FactoryWorkItemRow.owner_user_id == owner_user_id, col(FactoryWorkItemRow.id).in_(item_ids)))
        for work_item_id, title, project_id, line_key, note_id, sources in work_items:
            items[project_id, work_item_id] = title
            url = next((link["url"] for link in sources if link["provider"] == "linear"), None)
            findings[findings_page_id(work_item_id, line_key=line_key, notes_page_id=note_id)] = (
                Ticket(project_id=project_id, url=url) if url is not None else None)
    contributors = latest_contributors(session=session, page_ids=[p.page_id for p in pages if p.page_id in findings])
    linear_syncs = page_syncs(session=session, pages=pages, findings=findings)
    results = []
    for page, writer_name, answered_at in rows:
        title = items.get((page.project_id, page.work_item_id))
        extra = {"is_findings_document": True} if page.page_id in findings else {}
        if include_note_body and page.kind == "user_story":
            extra["body_markdown"] = _markdown(body=_head_body(session=session, page=page))
        summary = LibraryPage.model_validate(page)
        if contributor := contributors.get(page.page_id):
            summary.writer_session_id, projection, answered_at = contributor
            summary.writer_flow_agent = projection.get("flow_agent")
            writer_name = projection.get("name")
        summary.asked = _original_request(asked=summary.asked)
        results.append(PageListItem(
            **summary.model_dump(), work_item_title=title,
            project_name=projects.get(page.project_id), writer_name=writer_name,
            answered_at=answered_at if summary.asked is not None else None,
            file_missing=file_states.get(page.page_id) == "missing" and page.pending_version is None,
            file_link=file_states.get(page.page_id) == "link", delete_keeps_file=page.page_id in keeps_file,
            # The list route leaves out a field nobody set, and the window reads null as not linked.
            linear_sync=linear_syncs.get(page.page_id), **extra,
        ))
    return results


def _own_folder_is_away(*, roots: LibraryRoots, project_id: str) -> bool:
    """Whether the project's own Library folder isn't there, as on a drive
    the person unplugged (``_own_folder_away``). A project with no folder of
    its own, and one whose folder row names no folder Cowork can place,
    answer False, so its publish logs what is wrong."""
    from cowork.factory.library_purge import _own_folder_away

    # A project's id is one bare name, so ``basename`` changes none, and an id it would change names no folder Cowork
    # can place, which answers False as below. It is here because Snyk counts a returned path leaf as a sanitizer,
    # and then treats the folder that id names as clean.
    key = os.path.basename(project_id)
    if key != project_id:
        return False
    try:
        return _own_folder_away(folder=roots.project_folder(project_id=key))
    except PageLocationError:
        return False


def own_folder_row(*, session: Session, project_id: str) -> FactoryProjectLibraryFolder | None:
    """The project's own Library folder row, read in the caller's
    transaction, or None for a project that keeps its pages in the store's
    Library folder and for an id that names no Project."""
    try:
        return session.get(FactoryProjectLibraryFolder, UUID(project_id))
    except ValueError:
        # Only a Project's id, a UUID, names a folder row.
        return None


def page_names(*, folder: FactoryProjectLibraryFolder | None) -> NameFolding:
    """How a project's Library folder compares names: the rule its Save
    learned, or the store's Library folder's rule for a project with no
    folder of its own (``folder`` None)."""
    return NameFolding.of(folder) if folder is not None else NameFolding()


def list_pages(
    *, db_uri: str, owner_user_id: str, project_id: str | None = None, work_item_id: str | None = None,
    writer_session_id: str | None = None, q: str = "", kinds: Sequence[str] = (), unread_only: bool = False,
    include_trashed: bool = False, include_reminded: bool = False, folder_tree: bool = False, path: str | None = None,
) -> list[PageListItem]:
    """The owner's pages, newest first. Archived pages come back only with
    ``include_trashed``. Each listed page with no pending write says whether
    its file is missing, so the Library can name it above the list. Once the
    list is read, each listed page's pending write is published, except in a
    project whose own Library folder isn't there, as on a drive the person
    unplugged (``_own_folder_away``): each of those publishes would take the
    writer only to fail, at every list, so they wait for the folder, and the
    first list, open or start after it is back publishes them.

    ``folder_tree`` leaves out the pages the Library list's folder group
    reads a folder at a time (``folder_tree_page``), and still publishes
    their pending writes under the same rule. ``path`` answers only the
    project's page at that path in its Library folder, as the folder's
    volume compares names (``page_names``), whatever ``folder_tree`` says,
    so the window finds the page a relative link names. It needs
    ``project_id``, and raises ``LibraryError`` ``project_required``
    without one.

    An image shows here only in Archived and in Reminders, so one that is
    neither archived nor reminded is left out, unless ``kinds`` or ``path``
    asks for it."""
    if path is not None and project_id is None:
        raise LibraryError("project_required")
    with read_transaction(db_uri=db_uri) as session:
        query = _page_query(
            owner_user_id=owner_user_id, project_id=project_id, include_trashed=include_trashed,
        ).where(LibraryPageRow.kind != "resume")
        if path is not None:
            assert project_id is not None
            names = page_names(folder=own_folder_row(session=session, project_id=project_id))
            query = query.where(LibraryPageRow.path_key == names.key(path=path))
        elif folder_tree:
            query = query.where(~folder_tree_page())
        if path is None and IMAGE_KIND not in kinds:
            query = query.where(or_(
                LibraryPageRow.kind != IMAGE_KIND, col(LibraryPageRow.trashed_at).is_not(None),
                col(LibraryPageRow.remind_later).is_not(None),
            ))
        # A reminder hides a page only in the Library. Its agent, work item,
        # file recovery and direct page links can still reach it.
        if not include_reminded:
            query = query.where(or_(col(LibraryPageRow.remind_later).is_(None), col(LibraryPageRow.trashed_at).is_not(None)))
        if writer_session_id is not None:
            wrote = LibraryPageRow.writer_session_id == writer_session_id
            member_item = session.exec(select(FactoryWorkItemMember.work_item_id).where(
                FactoryWorkItemMember.session_id == writer_session_id,
            )).first()
            if member_item is not None:
                version = select(PageVersionRow.version).where(
                    PageVersionRow.page_id == LibraryPageRow.page_id,
                    col(PageVersionRow.actor)["kind"].as_string() == "session",
                    col(PageVersionRow.actor)["id"].as_string() == writer_session_id,
                ).exists()
                wrote = or_(wrote, and_(LibraryPageRow.page_id == item_findings_id(session=session, work_item_id=member_item), version))
            query = query.where(wrote)
        if work_item_id is None:
            query = query.where(LibraryPageRow.kind != "user_story")
        else:
            query = query.where(LibraryPageRow.work_item_id == work_item_id)
        if kinds:
            query = query.where(col(LibraryPageRow.kind).in_(kinds))
        if unread_only:
            query = query.where(col(LibraryPageRow.read_at).is_(None))
        if q.strip():
            query = query.where(page_text_matches(session=session, q=q))
        rows = session.exec(query.order_by(col(LibraryPageRow.updated_at).desc(), LibraryPageRow.page_id)).all()
        roots = library_roots(session=session, db_uri=db_uri)
        # An archived page keeps its pending write until a Restore. Each waiting page's project, by its id.
        waiting = {
            page.page_id: page.project_id for page, _, _ in rows
            if page.pending_version is not None and page.trashed_at is None
        }
        if folder_tree and path is None:
            # The folder group's pages are out of this list, and their reads publish only the part they answer.
            tree_waiting = select(LibraryPageRow.page_id, LibraryPageRow.project_id).where(
                LibraryPageRow.owner_user_id == owner_user_id, folder_tree_page(),
                col(LibraryPageRow.pending_version).is_not(None),
            )
            if project_id is not None:
                tree_waiting = tree_waiting.where(LibraryPageRow.project_id == project_id)
            waiting.update(session.exec(tree_waiting).all())
        away = {project for project in set(waiting.values()) if _own_folder_is_away(roots=roots, project_id=project)}
        pending = [page_id for page_id, project in waiting.items() if project not in away]
        # A pending write puts a missing file back right after this list.
        file_states = _file_states(roots=roots, pages=[page for page, _, _ in rows if page.trashed_at is None])
        from cowork.factory.library_purge import delete_keeps_files

        # What each archived page's Delete dialog says about its file.
        keeps_file = delete_keeps_files(session=session, roots=roots, pages=[page for page, _, _ in rows])
        results = _list_items(
            session=session, rows=rows, owner_user_id=owner_user_id, include_note_body=work_item_id is not None,
            file_states=file_states, keeps_file=keeps_file,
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


def get_window_page(*, db_uri: str, owner_user_id: str, page_id: str) -> PageDetail:
    """The owner's listed page as the window opens it. An image answers version
    0 with no text, and the state of its file from one ``lstat``
    (``_file_states``), which reads nothing: ``unreadable`` where the
    sidecar can't look the file up. That lookup doesn't tell whether the
    file's own bits let the sidecar read it, so one it may not open answers
    ``ok`` here and ``not_found`` at the image's own read
    (``cowork.factory.library_files.read_page_image``). Every other page is
    read with ``get_page``, which refuses an image, so nothing that needs a
    page's text takes an image for an empty page."""
    page_id = page_key(page_id)
    if not page_id.isascii():
        raise LibraryError("not_found")
    with read_transaction(db_uri=db_uri) as session:
        row = session.exec(_page_query(owner_user_id=owner_user_id, project_id=None).where(
            LibraryPageRow.page_id == page_id, LibraryPageRow.kind == IMAGE_KIND,
        )).one_or_none()
        if row is not None:
            stamps: dict[str, FileStamp] = {}
            states = _file_states(roots=library_roots(session=session, db_uri=db_uri), pages=[row[0]], stamps=stamps)
            item, = _list_items(
                session=session, rows=[row], owner_user_id=owner_user_id, include_note_body=False,
                # A listed page, which Delete for good refuses, so no dialog reads ``delete_keeps_file``.
                file_states=states, keeps_file=set(),
            )
            # A sync can keep the modification time when it replaces the file.
            # Use the live stamp even when the folder's watch stopped. Keep
            # filesystem identifiers out of the response.
            revision = None
            if page_id not in states and (stamp := stamps.get(page_id)) is not None:
                from cowork.factory.library_folder import _file_time

                item.updated_at = _file_time(ns=stamp.modified)
                revision = hashlib.sha256(str(tuple(stamp)).encode("ascii")).hexdigest()
            return PageDetail(
                **item.model_dump(exclude={"body_markdown"}), version=0, body_markdown="",
                file_state=states.get(page_id, "ok"), image_revision=revision,
            )
    return get_page(db_uri=db_uri, owner_user_id=owner_user_id, page_id=page_id)


def get_agent_page(
    *, db_uri: str, owner_user_id: str, project_id: str, page_id: str, session_id: str,
    work_item_id: str | None, coordinator: bool,
) -> PageDetail:
    """Select only the caller's own page, its work item's User story, one of
    its Cowork project's ``source`` pages or the page it was started to update
    (``cowork.factory.library_update``) before reading the body. The user adds
    a source page for the project's agents to read; ``library_read`` marks its
    text as data. The project's coordinator also reads any work item's
    description in its project, and the project's current coordinator reads
    the project's README, Context, State, Log and listed findings pages.
    While the project's Shared context is on, every agent reads the README,
    Context and State. The query that selects the page reads the setting, so
    a page it opened is gone once the setting is off."""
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
        LibraryPageRow.writer_session_id == session_id, and_(LibraryPageRow.kind == "user_story", note_item.exists()),
        LibraryPageRow.kind == "source",
        and_(col(LibraryPageRow.kind).in_(SHARED_PAGE_KINDS), shared_context_enabled(project_id=project_id)),
    ]
    if work_item_id is not None:
        with read_transaction(db_uri=db_uri) as session:
            canonical_id = item_findings_id(session=session, work_item_id=work_item_id)
        member = select(FactoryWorkItemMember.id).where(
            FactoryWorkItemMember.work_item_id == work_item_id, FactoryWorkItemMember.session_id == session_id,
        ).exists()
        readable_pages.append(and_(LibraryPageRow.page_id == canonical_id, LibraryPageRow.work_item_id == work_item_id,
                                   LibraryPageRow.kind == "findings", member))
    if coordinator:
        with read_transaction(db_uri=db_uri) as session:
            current = is_current_coordinator(
                session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id,
            )
        if current:
            readable_pages.append(col(LibraryPageRow.kind).in_((*PROJECT_NOTE_KINDS, "findings")))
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
        if not is_current_coordinator(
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


def outside_edit_in_own_folder(*, db_uri: str, page_id: str, version: int) -> bool:
    """Whether the text of ``version`` of the page may hold the words of an
    outside writer of its project's own Library folder that the person never
    took as theirs in the window (``_outside_edit_in_own_folder_in_transaction``)."""
    with read_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        return page is not None and _outside_edit_in_own_folder_in_transaction(
            session=session, page=page, version=version,
        )


def _outside_edit_in_own_folder_in_transaction(*, session: Session, page: LibraryPageRow, version: int) -> bool:
    """Whether the text of ``version`` of the page may hold the words of an
    outside writer of its project's own Library folder: an edit of its file
    that Cowork kept (``external``), from the person's editor, a teammate's
    commit, a sync or a command an agent ran, that the person hasn't given
    their own word on in the window since. That is whether the page's project
    has its own Library folder and, of the versions up to ``version`` that
    are an outside edit or the person's word, the newest is an outside edit.

    The person's word is a version with a ``save_id``: their save or restore
    in the window, their Start's or resume confirm's edit of the text the
    window showed (``_save_as_user``), and their Start or resume confirm over
    that text unchanged (``confirm_shown_text_in_transaction``). Every other
    version Cowork writes carries the text below it forward, so it neither
    starts nor ends the marking: an agent's or the coordinator's save, since
    a Log entry goes on top of the version it lands on
    (``_write_project_page``) and the coordinator keeps the person's sections
    of Context and State; an Inbox answer written under its item
    (``answer_page_question_in_transaction``), since the person saw only the
    item's question there and never the rest of the page, though a
    teammate's commit can add that item itself; and an answer that a save
    dropped, written back (``_save_version``).

    The store's Library folder sits in Cowork's own data folder, which no
    teammate's commit or sync writes, so an outside edit of a page there,
    such as the person's own clarification of a work item's User story in
    their editor, reads as it did, and still does after the project's
    Library folder Save. So an outside edit counts only when Cowork kept it
    after the Save (``FactoryProjectLibraryFolder.saved_at``), as the Save
    keeps a last edit of a file in the store at that very time
    (``_keep_store_file_edit``). On a page a listing made from the folder's
    own file (``made_by_a_listing``), its version 1 is that file, which
    counts as an outside edit whatever date the file gave it and whichever
    writer it names (``list_folder_file_in_transaction``)."""
    try:
        folder = session.get(FactoryProjectLibraryFolder, UUID(page.project_id))
    except ValueError:
        # Only a Project's id, a UUID, names a folder row.
        return False
    # A Linear edit comes from outside the user even when its copy lives inside the private store.
    outside_edit = and_(
        col(PageVersionRow.actor)["kind"].as_string() == "external",
        col(PageVersionRow.actor)["provider"].as_string() == "linear",
    )
    if folder is not None:
        outside_edit = or_(outside_edit, and_(
            col(PageVersionRow.actor)["kind"].as_string() == "external", col(PageVersionRow.created_at) > folder.saved_at,
        ))
        if made_by_a_listing(page=page):
            outside_edit = or_(outside_edit, PageVersionRow.version == 1)
    newest = session.exec(select(PageVersionRow.version, PageVersionRow.save_id).where(
        PageVersionRow.page_id == page.page_id, PageVersionRow.version <= version,
        or_(col(PageVersionRow.save_id).is_not(None), outside_edit),
    ).order_by(col(PageVersionRow.version).desc()).limit(1)).first()
    # An outside edit Cowork kept never has a save_id.
    return newest is not None and newest.save_id is None


#: What each outcome of the outside-change check tells the window about the file.
_FILE_STATES: dict[OutsideCheck, PageFileState] = {
    "unchanged": "ok", "kept": "ok", "pending": "ok",
    "missing": "missing", "link": "link", "too_large": "too_large", "not_text": "not_text",
}


class _ReadCheck(NamedTuple):
    """What the check before a read found: the file's state, and the SQLite
    error that stopped the check, or None when none did."""

    state: PageFileState
    store_error: OperationalError | None = None


def _check_page_file_for_a_read(*, db_uri: str, page_id: str) -> _ReadCheck:
    """Keep the page's pending write and any outside edit of its file before a
    read, and say what the file held. A read changes nothing, so whatever
    stops the check (an unreadable file, a busy writer, a full disk or a
    read-only store), it serves the last version Cowork kept. A file it
    couldn't read is ``unreadable``. A SQLite error leaves the file unchecked
    and ``ok``, so the page shows no file line, and its next open checks
    again; the error comes back beside the state, since a page with no
    version has nothing to serve in its place (``_read_page``). A save
    makes the same check on its own path and fails there instead:
    ``page_file_link`` for a linked path, ``page_file_unreadable`` for a file it can't read, ``page_file_not_text``
    or ``page_file_too_large`` for one it can't keep, and the SQLite error
    itself otherwise. A page whose stored path no Library folder holds has
    no file to read, so it reads as ``unreadable`` too."""
    try:
        return _ReadCheck(state=_FILE_STATES[check_page_file(db_uri=db_uri, page_id=page_id)])
    except (OSError, OperationalError, PageLocationError) as error:
        logger.warning(
            "Could not check a Library page file",
            extra={"event": "factory_library_check_failed", "page_id": page_id, "error_class": type(error).__name__},
        )
        if isinstance(error, OperationalError):
            return _ReadCheck(state="ok", store_error=error)
        return _ReadCheck(state="unreadable")


def _unread_refusal(*, state: str | None) -> LibraryError:
    """The refusal of a read, or of Restore file, of a page whose text Cowork
    hasn't read yet (``head_version`` 0) once the check kept none of its
    file: ``page_file_missing`` when no file is there, or something other
    than a file, ``page_file_link``, ``page_file_too_large`` or
    ``page_file_not_text`` by what the file is, else
    ``page_file_unreadable``, for a file that can't be read."""
    if state == "missing":
        return LibraryError("page_file_missing")
    if state == "link":
        return LibraryError("page_file_link")
    if state == "too_large":
        return LibraryError("page_file_too_large", max_bytes=LIBRARY_MAX_BODY_BYTES)
    if state == "not_text":
        return LibraryError("page_file_not_text")
    return LibraryError("page_file_unreadable")


def _read_page(*, db_uri: str, page_id: str, query: Select) -> PageDetail:
    """The page's head, after its pending write and any outside edit of its
    file are kept (the window's open, MCP ``library_read`` and a work item's
    User story all read through here). A page whose text Cowork hasn't read yet
    takes its file as version 1 here (``check_page_file``), and one whose
    file the check can't keep has no text to answer, so the read refuses
    (``_unread_refusal``). When SQLite stopped that check, the read refuses
    as a save does (``_store_refusal``), or raises the error, since the
    file may be fine and a later read may keep it."""
    if not page_id.isascii():
        raise LibraryError("not_found")
    query = query.where(LibraryPageRow.page_id == page_id)
    with read_transaction(db_uri=db_uri) as session:
        if session.exec(query).one_or_none() is None:
            raise LibraryError("not_found")
    check = _check_page_file_for_a_read(db_uri=db_uri, page_id=page_id)
    file_state = check.state
    with read_transaction(db_uri=db_uri) as session:
        row = session.exec(query).one_or_none()
        if row is None:
            raise LibraryError("not_found")
        page = row[0]
        if page.head_version == 0:
            if check.store_error is not None:
                refusal = _store_refusal(error=check.store_error, page_id=page_id)
                if refusal is None:
                    raise check.store_error
                raise refusal from check.store_error
            raise _unread_refusal(state=file_state)
        # A read selects a listed page, which Delete for good refuses, so no dialog reads ``delete_keeps_file``.
        item, = _list_items(
            session=session, rows=[row], owner_user_id=page.owner_user_id, include_note_body=False, file_states={},
            keeps_file=set(),
        )
        attachment = None
        if page.kind == "source":
            attachment = session.exec(select(LibrarySourceRequestRow.attachment).where(
                LibrarySourceRequestRow.page_id == page_id,
                LibrarySourceRequestRow.owner_user_id == page.owner_user_id,
            )).one_or_none()
        return PageDetail(
            **item.model_dump(exclude={"body_markdown", "file_missing", "file_link"}),
            attachment=attachment,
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
    page_id = page_key(page_id)
    page = session.get(LibraryPageRow, page_id) if page_id.isascii() else None
    if page is None or page.owner_user_id != owner_user_id or (page.trashed_at is not None) != in_trash:
        raise LibraryError("not_found")
    return page


def _version_runs(*, rows: Sequence[PageVersionRow]) -> list[PageVersionRun]:
    """The runs of the user's saves among a page's versions, ``rows`` and the
    answer both newest first. A page that saves itself makes a version at
    each pause, so the window shows a run as one entry.

    A version joins a run when it holds only text the user saved: it is by
    the user, with a ``save_id``, and it is neither a restore nor a version
    whose summary says what else it did, such as "Started from this text". An
    Inbox answer written back has no ``save_id``. Every other version ends
    the run before it. So does a wait over ``VERSION_RUN_GAP`` since the save
    before, however long the run is. A single save is a run of one.
    """
    runs: list[PageVersionRun] = []
    latest: PageVersionRow | None = None
    for row in reversed(rows):
        if (row.actor["kind"] != "user" or row.save_id is None or row.base_version is None
                or row.restored_from is not None or row.summary is not None):
            latest = None
            continue
        if latest is not None and row.created_at - latest.created_at <= VERSION_RUN_GAP:
            runs[-1].last_version = row.version
        else:
            runs.append(PageVersionRun(
                first_version=row.version, last_version=row.version, base_version=row.base_version,
            ))
        latest = row
    runs.reverse()
    return runs


def list_page_versions(*, db_uri: str, owner_user_id: str, page_id: str) -> PageVersionList:
    """Every stored version of a page, newest first and without their bodies,
    each session's version with the name of the agent that saved it, and the
    runs of the user's saves among them (``_version_runs``).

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
        return PageVersionList(
            versions=[
                PageVersion.model_validate({**row.model_dump(), "actor_name": name, "actor_flow_agent": agent})
                for row, name, agent in rows
            ],
            runs=_version_runs(rows=[row for row, _, _ in rows]),
        )


def _save_as_user(
    *, session: Session, owner_user_id: str, page: LibraryPageRow, body: bytes, base_version: int, save_id: str,
    restored_from: int | None = None, summary: str | None = None,
) -> PageWriteResult:
    """Save ``body`` as the owner's page's new head with the actor ``user``,
    in the caller's write transaction. Each of the person's own writes of a
    page's text in the window goes through here: a save from its editor, a
    restore, and the text they edited in the Start box or a resume confirm.

    ``save_id`` is the id of that action, which the version keeps, so the
    version holds the person's own word on its text: a page whose text holds
    an outside edit reads as the person's from it on
    (``_outside_edit_in_own_folder_in_transaction``).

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
    when its publish couldn't write the page's file, which it places as the
    publish does (``page_location``), in the project's own Library
    folder at any depth when it has one. The caller holds the writer lock.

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
    creates it, up to the project's own Library folder, which Cowork never
    makes. When that folder is away, as on a drive the user unplugged, the
    publish can't write yet, so nothing above it is checked: the save keeps
    its version as a pending write, as an agent's save does, and the file
    catches up once the folder is back.

    A save writes its body twice: the commit writes it into the store, and
    the publish writes it to a temporary file in that folder. When the store
    and the folder share a disk, less free space there than twice ``size``
    plus ``_SAVE_DISK_MARGIN_BYTES`` refuses with ``disk_full``. On two disks,
    either one with less than ``size`` plus the margin refuses. While the
    project's own Library folder is away, only the store's disk is checked,
    for ``size`` plus the margin. A failure that comes after these checks
    keeps the version, and the file catches up as ``publish_pending_page``
    says.
    """
    try:
        location = _location(session=session, page=page)
    except PageLocationError as error:
        # No Library folder holds the page's stored path, so no file there is
        # one the publish could write, as ``_keep_outside_edit_before_save`` refuses.
        raise LibraryError("page_file_unreadable") from error
    path = location.path()
    try:
        with _page_folder(folder=location.folder, create=False) as pinned:
            info: os.stat_result | None = dir_lstat(pinned, location.name)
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
    # The database's own folder needs room for the new version too, when the
    # store is a SQLite file; a PostgreSQL store keeps it on another machine.
    database = sqlite_database_file(db_uri=bound_db_uri(session))
    picked = location.folder.picked_folder()
    folder = path.parent
    while folder != picked and folder != folder.parent and not os.path.isdir(folder):
        folder = folder.parent
    if folder == picked and not os.path.isdir(folder):
        # The project's own Library folder is away, and the publish waits for it.
        if database is not None:
            _refuse_without_room(folder=database.parent, needed=size)
        return
    file_locked = info is not None and _unreplaceable(info=info)
    # An append-only folder takes a new file, so a folder the publish creates
    # below it is fine, but no rename inside it succeeds.
    folder_locked = folder == path.parent and bool(getattr(os.stat(folder), "st_flags", 0) & _UNREPLACEABLE_FLAGS)
    if file_locked or folder_locked or not os.access(folder, os.W_OK):
        raise LibraryError("page_file_read_only")
    if database is None:
        _refuse_without_room(folder=folder, needed=size)
    elif _on_one_disk(first=folder, second=database.parent):
        _refuse_without_room(folder=folder, needed=2 * size)
    else:
        _refuse_without_room(folder=folder, needed=size)
        _refuse_without_room(folder=database.parent, needed=size)


def _store_refusal(*, error: OperationalError, page_id: str) -> LibraryError | None:
    """The refusal of a write to the page that SQLite failed with ``error``:
    ``disk_full`` for ``SQLITE_FULL``, as SQLite answers when the store's
    disk fills while a write transaction writes, and ``store_busy`` when
    another process held SQLite's writer for the whole busy timeout, so the
    transaction never began. None for any other error. A busy store logs a
    warning that names SQLite's result code, since the request's own log
    line names only a 503."""
    if sqlite_code(error) == sqlite3.SQLITE_FULL:
        return LibraryError("disk_full")
    if _sqlite_busy(error=error):
        logger.warning(
            "Another process held the Library's store, so a write to a page was refused",
            extra={"event": "factory_library_store_busy", "page_id": page_id, "reason": failure_reason(error=error.orig)},
        )
        return LibraryError("store_busy")
    return None


@contextmanager
def _refuse_a_store_that_cannot_write(*, page_id: str) -> Iterator[None]:
    """Refuse a write that SQLite fails as ``_store_refusal`` names it, and
    raise any other error. Put it outside the ``write_transaction``, so the
    commit's own error comes here after the rollback, and nothing the
    transaction wrote is kept."""
    try:
        yield
    except OperationalError as error:
        refusal = _store_refusal(error=error, page_id=page_id)
        if refusal is None:
            raise
        raise refusal from error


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


def _refuse_a_story_older_than_its_signed_plan(*, session: Session, page: LibraryPageRow, base_version: int) -> None:
    """Refuse with ``user_story_signed``, naming the signed version, a save of a User story that started from a
    version before the plan the user signed off last (``signed_story_version``). Its text never held that plan, so the
    save would take the plan off the page's head. A restore is the user's own choice of an earlier version, so it goes
    through."""
    if page.kind != "user_story" or page.work_item_id is None:
        return
    signed = signed_story_version(session=session, work_item_id=page.work_item_id)
    if signed is not None and base_version < signed:
        raise LibraryError("user_story_signed", signed_version=signed)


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
    names the head it landed on. Only a User story whose plan the user signed
    off after that version refuses it (``user_story_signed``). The body's UTF-8
    bytes are kept as given, so a byte order mark and CRLF line endings stay in
    the version and the file.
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
            _refuse_a_story_older_than_its_signed_plan(session=session, page=page, base_version=base_version)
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
    if shared_findings(page, session=session):
        item = session.get(FactoryWorkItemRow, page.work_item_id)
        if item is not None and item.state == "in_progress":
            # The next stage and hand-off both need this exact page. Older
            # reports and the pages of completed items can still be archived.
            return False
    page.trashed_at = at
    withdraw_page_asks_in_transaction(session=session, page=page)
    return True


def take_out_of_trash(*, session: Session, db_uri: str, roots: LibraryRoots, page: LibraryPageRow) -> None:
    """List the page again and open asks for its head's open questions, in
    the caller's write, for a Restore and for an Archive's Undo alike.
    ``roots`` are the Library folders the caller read once in the same write
    (``library_roots``), so an Undo of many pages reads the folder rows once,
    and the page's head is read once, for its asks and its images. First,
    the file an earlier delete of the page left under the hidden name the
    page's marker records gets a visible name back, looked for only at the
    path the marker records, never by a walk of the Library folder
    (``return_set_aside_files_in_transaction``), so the page reads its file
    again while the file sits where the page's file lives. One that can't,
    as when the marker's Library folder isn't there or the file isn't at
    that path, is logged, the marker stays, the page still leaves Archived,
    and the sidecar's next start, which walks for it, tries again. Last, in
    a project with its own Library folder, the pasted
    images the page's head links that the folder lacks are copied there
    (``_copy_linked_images``), unless a pending write waits, whose publish
    copies them once the caller publishes it. A page whose text Cowork
    hasn't read yet (``head_version`` 0) has no head, so it only leaves
    Archived."""
    from cowork.factory.library_purge import return_set_aside_files_in_transaction

    with _warn_and_go_on(
        message="Could not give back a file a delete left aside", event="factory_library_restore_set_aside",
        page_id=page.page_id,
    ):
        return_set_aside_files_in_transaction(session=session, page=page, walk=False)
    page.trashed_at = None
    session.add(page)
    if page.head_version == 0:
        return
    head = _head_body(session=session, page=page)
    sync_page_asks_in_transaction(session=session, page=page, markdown=_markdown(body=head), crossing_base=None)
    own = _own_library_folder(roots=roots, project_id=page.project_id)
    if own is not None and page.pending_version is None:
        _copy_linked_images(page=page, body=head, store=roots.store, own=own)


def trash_page(*, db_uri: str, owner_user_id: str, page_id: str) -> None:
    """Archive a listed page. Its versions and its file stay where they are
    until Restore, or until the user deletes the page with
    ``delete_archived``. A work item's User story and the project's own pages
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
    publish the pending write it held while archived, if any. In a project
    with its own Library folder, the pasted images its head links that the
    folder lacks are copied there, with the publish or, with none pending,
    in the same write (``take_out_of_trash``)."""
    with write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id, in_trash=True)
        roots = library_roots(session=session, db_uri=db_uri)
        take_out_of_trash(session=session, db_uri=db_uri, roots=roots, page=page)
        pending = page.pending_version is not None
    from cowork.factory.library_watcher import refresh_watch_targets

    refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish()
    notifier_for(db_uri=db_uri).publish_state_change()
    if pending:
        publish_pending_page(db_uri=db_uri, page_id=page_id)


def _owned_archived_page(*, session: Session, owner_user_id: str, page_id: str) -> LibraryPageRow:
    """The owner's archived page ``page_id``. Refuses a page that isn't
    archived with ``not_archived``, and any other id with ``not_found``."""
    try:
        return owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id, in_trash=True)
    except LibraryError:
        # Not archived: such a page refuses, and owned_page raises not_found for any other id.
        owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        raise LibraryError("not_archived") from None


def delete_archived(*, db_uri: str, owner_user_id: str, page_id: str, keep_file: bool) -> None:
    """Delete an archived page for good, in two writes. The first gives back
    a file an earlier delete of the page left under the hidden name its
    marker records, looked for only at the path the marker records, as a
    Restore does, and then records where this delete moves the page's file
    to check it, for a page Cowork made in a project's own Library folder
    (``settle_and_mark_in_transaction``), so a file the delete sets aside
    always has a committed row that records it. The second removes the
    page's file where Cowork may, its versions, its row and each of its
    blobs that no other version names (``delete_archived_page``): a file the
    listing found, or one Cowork made that the person changed since, stays
    byte for byte. A page that isn't archived refuses with ``not_archived``
    in either write, as after a Restore between them, and a page the owner
    doesn't have with ``not_found``. A file the delete can't remove or give
    back, such as one behind a link, or one an earlier delete left aside
    that isn't where its marker records it, refuses with
    ``page_file_unwritable`` and leaves the page archived with its rows,
    and with that marker, which the sidecar's next start settles, walking
    the Library folder for the file.

    ``keep_file`` is what the window's Delete dialog said about the page's
    file (``PageListItem.delete_keeps_file``), so the delete does what it
    said or refuses. With it, the file stays wherever the page lives, and
    the delete moves nothing. Without it, a file the delete keeps anyway,
    as one the person changed after the list was read, refuses with
    ``page_file_kept``: the second write rolls back, so the page stays
    archived with every version and its file stays as it is. After the
    second write fails for any reason, a third write clears the marker the
    first one wrote while no file sits under its hidden name, since its move
    never happened or was undone (``clear_own_marker``)."""
    from cowork.factory.library_purge import (
        PageFileKept,
        clear_own_marker,
        delete_archived_page,
        settle_and_mark_in_transaction,
    )
    from cowork.factory.library_watcher import refresh_watch_targets

    # The key, a path leaf, selects the rows each write reads (``page_key``).
    page_id = page_key(page_id)
    marked = None
    try:
        with write_transaction(db_uri=db_uri) as session:
            page = _owned_archived_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
            marked = settle_and_mark_in_transaction(session=session, page=page, keep_file=keep_file)
        with write_transaction(db_uri=db_uri) as session:
            _owned_archived_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
            delete_archived_page(session=session, page_id=page_id, keep_file=keep_file, marked=marked)
    except Exception as error:
        if marked is not None:
            clear_own_marker(db_uri=db_uri, page_id=page_id, marked=marked)
        if isinstance(error, PageFileKept):
            raise LibraryError("page_file_kept") from None
        if isinstance(error, (OSError, PageLocationError)):
            raise LibraryError("page_file_unwritable") from error
        raise
    refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish_state_change()


def restore_page_file(*, db_uri: str, owner_user_id: str, page_id: str, confirmed: bool) -> None:
    """Write the head version back to a listed page's file, on the user's word.

    The file is read again under the writer lock first. A file that now holds
    text Cowork didn't write is kept as an ``external`` version and stays as it
    is, and the call refuses with ``file_changed``, so Restore file never
    replaces words Cowork can keep. A missing file is written only where no
    name is by the rename (``create_only``), so a file that lands meanwhile
    stays, and the call refuses with ``page_file_unwritable``. A file that
    holds the head version is left as it is, unless a pending write waits:
    then a file that holds any stored version gets the head, once a read
    right before the rename, and after it on a volume that swaps two names
    in one step, finds it still holding one (``_still_written_by_cowork``);
    otherwise it stays, and the call refuses with ``page_file_unwritable``.
    A file over the
    size limit, one that isn't valid UTF-8 and one that can't be read hold
    what Cowork can't keep as a version, so only ``confirmed``, the user's
    answer to the window's ask, replaces them. Without it the call refuses
    with ``file_state_changed`` and the file stays. Every write goes through
    the same temporary-file rename a save publishes with, and clears any
    pending marker. A file written back into a project's own Library folder
    gets the pasted images its head links that the folder lacks copied there
    too (``_copy_linked_images``), as a save's publish does. A rename that
    fails refuses with ``page_file_unwritable``
    and changes nothing, and so does a page whose stored path no Library
    folder holds, which has nowhere to write its file. A page whose text
    Cowork hasn't read yet (``head_version`` 0) has no head to write back:
    the check keeps its file as version 1 and refuses with ``file_changed``,
    or, for a file it can't keep, refuses as a read does
    (``_unread_refusal``).
    """
    kept = False
    with write_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        try:
            location = _location(session=session, page=page)
        except PageLocationError as error:
            raise LibraryError("page_file_unwritable") from error
        try:
            outside: OutsideCheck | None = _capture_outside_edit(
                session=session, location=location, page=page, at=datetime.now(UTC),
            )
        except OSError:
            # A file Cowork can't read may hold someone's words.
            outside = None
        if outside == "kept":
            kept = True
        elif page.head_version == 0:
            # The page's text was never read, so it has no head to write back.
            raise _unread_refusal(state=outside)
        elif outside not in ("missing", "unchanged") and not confirmed:
            # The window asked about another state of the file, or about none.
            raise LibraryError("file_state_changed")
        elif outside != "unchanged" or page.pending_version is not None:
            head = _head_body(session=session, page=page)
            try:
                _publish_file(
                    location=location, body=head, create_only=outside == "missing",
                    may_replace=_still_written_by_cowork(session=session, page=page) if outside == "unchanged" else None,
                )
            except OSError as error:
                raise LibraryError("page_file_unwritable") from error
            page.pending_version = None
            session.add(page)
            own = location.folder.picked_folder()
            if own is not None:
                _copy_linked_images(page=page, body=head, store=store_library_folder(db_uri=db_uri), own=own)
    notifier_for(db_uri=db_uri).publish_state_change()
    if kept:
        raise LibraryError("file_changed")


def list_folder_file_in_transaction(
    *, session: Session, owner_user_id: str, project_id: str, path: str, kind: str, title: str, body: bytes | None,
    changed_at: datetime, at: datetime, stamp: FileStamp | None = None,
) -> LibraryPageRow:
    """Add a page, in the caller's write, for a Markdown or an image file a
    listing found at ``path`` in the project's own Library folder.

    The page has no writer, ``file_origin`` ``folder``, and ``path`` as its
    path. A listing reads no file: with no ``body``, the page has no version
    (``head_version`` 0) and keeps ``stamp``, the file's stamp from the
    listing's walk, until Cowork first reads the file, which then becomes
    its version 1 (``_keep_first_read``). With ``body``, as the hand-over at
    a Save passes the file's bytes, its version 1 holds them now. Either
    way, version 1 is an outside writer's no session is named for
    (``external`` with no id): a listing can't know who wrote a file it
    finds on disk, the person, their editor, a sync or an agent, only that
    Cowork didn't. Only what the person does through Cowork's window, such
    as a save or a restore, is ``user``. The page's dates are
    ``changed_at``, the file's last change, which a version 1 written here
    takes too, and the page starts read at ``at``. Nothing waits to be
    published, since the file already holds the body. Only a save through
    Cowork later publishes over the file: the person's save or restore in
    the window, and the current coordinator's save of a top-level
    context.md, state.md or log.md that is the project's Context, State or
    Log (``_write_project_page``).

    An image (``IMAGE_KIND``) never has a version, so it stays at
    ``head_version`` 0 and takes no ``body``.

    Refuses with ``LibraryError``: ``invalid_argument`` for a kind outside
    ``PAGE_KINDS`` and ``IMAGE_KIND``, an image with a ``body``, a project
    with no Library folder of its own, a path that folder can't hold
    (``folder_page_location``), an image's kind for a path that names no
    image or any other kind for one that does (``names_image_file``), and a
    path or title that isn't valid Unicode; ``page_file_too_large`` and
    ``page_file_not_text`` for a ``body`` no version keeps; and
    ``page_path_taken``, naming the path,
    when a page of the project, an archived one too, has the path's key,
    or a deleted listed page left the file unlisted
    (``record_unlisted_file_in_transaction``). The key is the path under the
    rule the folder's Save learned from its volume (``NameFolding.of``), so
    two names the volume opens as two files are two pages, as ``Both.md``
    and ``both.md`` are on a case-sensitive volume, and two spellings it
    opens as one file are one page where they differ only in the case or
    the normalization the key folds (``NameFolding.key``).
    """
    if kind not in (*PAGE_KINDS, IMAGE_KIND):
        raise LibraryError("invalid_argument", kinds=[*PAGE_KINDS, IMAGE_KIND])
    if names_image_file(path=path) != (kind == IMAGE_KIND) or (kind == IMAGE_KIND and body is not None):
        raise LibraryError("invalid_argument")
    try:
        # A name that isn't valid UTF-8 on disk reads back with lone surrogates, which the store can't hold.
        path.encode("utf-8")
        title.encode("utf-8")
        folder = session.get(FactoryProjectLibraryFolder, UUID(project_id))
    except ValueError as error:
        raise LibraryError("invalid_argument") from error
    if folder is None:
        raise LibraryError("invalid_argument")
    try:
        folder_page_location(folder=Path(folder.folder), path=path)
    except PageLocationError as error:
        raise LibraryError("invalid_argument") from error
    if body is not None and len(body) > LIBRARY_MAX_BODY_BYTES:
        raise LibraryError("page_file_too_large", max_bytes=LIBRARY_MAX_BODY_BYTES)
    if body is not None and not _is_text(body=body):
        raise LibraryError("page_file_not_text")
    names = NameFolding.of(folder)
    key = names.key(path=path)
    taken = session.exec(select(LibraryPageRow.page_id).where(
        LibraryPageRow.project_id == project_id, LibraryPageRow.path_key == key,
    ).limit(1)).first()
    unlisted = session.exec(select(LibraryUnlistedFile.path_key).where(
        LibraryUnlistedFile.project_id == project_id, LibraryUnlistedFile.path_key == key,
    )).first()
    if taken is not None or unlisted is not None:
        raise LibraryError("page_path_taken", path=path)
    page = _new_page(
        owner_user_id=owner_user_id, project_id=project_id, work_item_id=None, title=title, kind=kind, at=changed_at,
        path=path, file_origin="folder", names=names,
    )
    if body is not None:
        _save_version(
            session=session, page=page, body=body, actor=PageActor(kind="external", id=None), base_version=None,
            at=changed_at,
        )
    page.read_at = at
    # The file already holds this body, so nothing waits to be published.
    page.pending_version = None
    store_file_stamp(session=session, page=page, stamp=stamp)
    return page


def hand_over_project_page_in_transaction(
    *, session: Session, owner_user_id: str, project_id: str, path: str, kind: str, title: str, body: bytes,
    changed_at: datetime, at: datetime,
) -> LibraryPageRow:
    """Make the person's top-level file at ``path`` the project's page of
    ``kind`` at their Library folder Save, in the Save's write: list it as a
    listing lists any file (``list_folder_file_in_transaction``), then record
    the hand-over as version 2, by the user, holding the same bytes. A
    coordinator save based on a version 1 it read before, such as the
    template this file replaces, then refuses ``base_version_stale`` rather
    than write over the file. The version carries no ``save_id``: the Save's
    dialog named the file but never showed its text, so the text stays an
    outside writer's, which agents read as reference data until the person
    saves, restores or confirms it in the window
    (``_outside_edit_in_own_folder_in_transaction``). The file already holds
    the bytes, so nothing waits to be published. Refuses as
    ``list_folder_file_in_transaction`` does."""
    page = list_folder_file_in_transaction(
        session=session, owner_user_id=owner_user_id, project_id=project_id, path=path, kind=kind, title=title,
        body=body, changed_at=changed_at, at=at,
    )
    _save_version(
        session=session, page=page, body=body, actor=PageActor(kind="user", id=owner_user_id), base_version=1, at=at,
        summary=HANDED_OVER_SUMMARY,
    )
    page.pending_version = None
    session.add(page)
    return page


def record_unlisted_file_in_transaction(*, session: Session, page: LibraryPageRow, at: datetime) -> None:
    """Remember the file of a listed page that is being deleted, in the
    caller's write, so the listing never lists that file again."""
    session.merge(LibraryUnlistedFile(project_id=page.project_id, path_key=page.path_key, path=page.path, unlisted_at=at))


def made_by_a_listing(*, page: LibraryPageRow) -> bool:
    """Whether a listing made ``page`` from a file it found in the project's
    own Library folder (``list_folder_file_in_transaction``), which gives
    the page that file's own path. Every page Cowork makes has the path
    ``initial_path`` gives it, which names its own page id
    (``created_page_id``), and no page's path ever changes, so a page Cowork
    made whose file a Save found at its path, which then has
    ``file_origin`` ``folder`` (``copy_pages_into_folder_in_transaction``),
    never counts, whichever writer its version 1 names."""
    return page.file_origin == "folder" and created_page_id(path=page.path) != page.page_id


_CopyTarget = Literal["absent", "copied", "earlier", "taken"]


class _PageCopy(NamedTuple):
    """One page a copy puts in a new Library folder, and what its path there holds."""

    page: LibraryPageRow
    location: PageLocation
    target: _CopyTarget
    #: For ``earlier``, the bytes the file holds: an earlier stored version of the page.
    earlier: bytes | None = None
    #: For ``absent``, the folders on the way to the file that aren't there, which the copy makes, shallowest first.
    missing: tuple[LibraryFolder, ...] = ()


def _missing_folders(*, folder: LibraryFolder) -> tuple[LibraryFolder, ...]:
    """The folders on the way to ``folder``, ``folder`` included, that
    aren't there, shallowest first: the ones a publish into it makes. Cowork
    never makes the first ``fixed`` names, so they never count."""
    for depth in range(folder.fixed + 1, len(folder.names) + 1):
        try:
            with _page_folder(folder=folder._replace(names=folder.names[:depth]), create=False):
                pass
        except FileNotFoundError:
            return tuple(folder._replace(names=folder.names[:each]) for each in range(depth, len(folder.names) + 1))
    return ()


def _page_copy(*, session: Session, location: PageLocation, page: LibraryPageRow) -> _PageCopy:
    """What a page's path in a new Library folder holds, opening every folder
    on the way without following a link: nothing (``absent``), a regular file
    that holds the page's head (``copied``), one that holds an earlier stored
    version of the same page (``earlier``), as a copy cut short or one from
    before a rollback leaves it, or anything else (``taken``), such as a
    different file, a part-written one, a link, a folder, or a file or a link
    where the path needs a folder."""
    try:
        with _page_folder(folder=location.folder, create=False):
            pass
    except FileNotFoundError:
        # A folder on the way isn't there yet, and the copy makes it.
        return _PageCopy(
            page=page, location=location, target="absent", missing=_missing_folders(folder=location.folder),
        )
    except OSError as error:
        if error.errno in (errno.ENOTDIR, errno.ELOOP):
            return _PageCopy(page=page, location=location, target="taken")
        raise
    read = read_named_file(
        base=location.folder.base, parts=(*location.folder.names, location.name), limit=LIBRARY_MAX_BODY_BYTES,
        host_root=location.folder.host_root,
    )
    if read == "missing":
        return _PageCopy(page=page, location=location, target="absent")
    if not isinstance(read, bytes):
        return _PageCopy(page=page, location=location, target="taken")
    if hashlib.sha256(read).hexdigest() == _head_sha256(session=session, page=page):
        return _PageCopy(page=page, location=location, target="copied")
    if _written_by_cowork(session=session, page=page, body=read, any_version=True):
        return _PageCopy(page=page, location=location, target="earlier", earlier=read)
    return _PageCopy(page=page, location=location, target="taken")


class _CopyWrite(NamedTuple):
    """A file a copy wrote in a new Library folder."""

    location: PageLocation
    #: The page's head, which the copy wrote.
    head: bytes
    #: The earlier stored version the file held before the copy replaced it, or None for a file the copy made.
    replaced: bytes | None
    #: The file the name held once the copy's publish ended, its rename, sync and time done (``file_identity``),
    #: or None when the name couldn't be looked at then, which no file at the name matches.
    identity: tuple[int, int, int, int, int] | None


def _put_back(*, write: _CopyWrite) -> None:
    """Undo one file a copy wrote, through the folder that holds it, opened
    following no link, and log a warning for each file it leaves.

    A file the copy made is checked and then unlinked by its name. The check
    passes only while the name holds the very file the copy's publish left
    there (``file_identity``), as a pasted image's put-back checks
    (``_remove_copied_image``), and that file, read whole through the same
    folder, holds the head the copy wrote (``_holds_bytes_that``). Both
    count. The identity is taken once the publish's rename, sync and time
    are done, so an editor's rename that lands before then is taken for the
    copy's file, and its other bytes keep it. A file put there since with
    the head's very bytes has another identity, and a name the publish
    couldn't look at matches no file. One case still loses an edit: an
    editor's rename that lands after the check's last read and before the
    unlink is removed.

    A file the copy replaced gets back the earlier version it held, through
    the same temporary-file rename a publish writes with
    (``dir_atomic_write``). The replace goes only while the file holds the
    head the copy wrote, read right before the rename and, on a volume that
    swaps two names in one step, again on the very file the swap took out,
    which goes back unless it holds the head. The replace still loses the
    edits ``dir_atomic_write`` names: an in-place write through a descriptor
    the editor opened before the last read and wrote after it, and, on a
    volume that can't swap, such as exFAT, a network volume or any Windows
    volume, a save that lands between the read and the rename. A crash
    between the swap and the read after it leaves the file the swap took
    out under the copy's hidden name.

    Any other file the person changed stays as it is, and so does a file
    that can't be written."""
    try:
        if write.replaced is None:
            with _page_folder(folder=write.location.folder, create=False) as folder:
                name = write.location.name
                same_file = file_identity(dir_lstat(folder, name)) == write.identity
                holds_head = same_file and _holds_bytes_that(
                    folder=folder, name=name, check=lambda body: body == write.head,
                )
                if not holds_head:
                    raise FileExistsError(errno.EEXIST, "The file changed after the copy wrote it")
                dir_unlink(folder, name)
        else:
            _publish_file(
                location=write.location, body=write.replaced,
                may_replace=lambda folder, name: _holds_bytes_that(
                    folder=folder, name=name, check=lambda body: body == write.head,
                ),
            )
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning(
            "Could not put back a file a refused Library folder copy wrote",
            extra={"event": "factory_library_copy_cleanup", "error_class": type(error).__name__},
        )


def _remove_made_folder(*, folder: LibraryFolder) -> None:
    """Remove a folder a copy made on the way to a page's file, through its
    parent and following no link, while it is empty. A folder that holds
    anything stays, such as one where the person put a file meanwhile or
    one that holds a file the put-back left."""
    try:
        with _page_folder(folder=folder._replace(names=folder.names[:-1]), create=False) as parent:
            dir_rmdir(parent, folder.names[-1])
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            logger.warning(
                "Could not remove a folder a refused Library folder copy made",
                extra={"event": "factory_library_copy_cleanup", "error_class": type(error).__name__},
            )


#: The folder of a project's Library folder that holds the images the user
#: pastes (``store_pasted_image`` in ``cowork/factory/library_files.py``).
PASTED_IMAGES_DIRNAME = "images"

#: The errors a walk or a write fails with when the sidecar may not change a
#: folder on the way to ``images/`` or ``images/`` itself, at a paste or at a
#: Save's copy of the pasted images: a mode that refuses the write (EACCES),
#: a lock flag such as Finder's Locked (EPERM), and a read-only volume
#: (EROFS).
CANNOT_WRITE_IMAGES_FOLDER = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


class _ImageCopy(NamedTuple):
    """A pasted image a copy made in a new Library folder."""

    folder: LibraryFolder
    name: str
    #: The file the copy made (``file_identity``), the only file a put-back removes at the name.
    identity: tuple[int, int, int, int, int]


def _remove_copied_image(*, image: _ImageCopy) -> None:
    """Undo one pasted image a copy made: unlink its name while it still
    holds the very file the copy made, so a file that took the name since
    stays. One that can't be removed logs a warning."""
    try:
        with _page_folder(folder=image.folder, create=False) as folder:
            if file_identity(dir_lstat(folder, image.name)) == image.identity:
                dir_unlink(folder, image.name)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning(
            "Could not put back a file a refused Library folder copy wrote",
            extra={"event": "factory_library_copy_cleanup", "error_class": type(error).__name__},
        )


def _image_file(*, folder: LibraryFolder, name: str) -> FileRead:
    """The bytes of the image at ``name`` in ``folder``, opening every folder
    on the way without following a link, or why there are none: a paste
    never stores one over ``LIBRARY_MAX_FILE_BYTES``."""
    return read_named_file(
        base=folder.base, parts=(*folder.names, name), limit=LIBRARY_MAX_FILE_BYTES, host_root=folder.host_root,
    )


def _holds_the_image(*, target: LibraryFolder, pinned: PinnedDir, name: str, image: bytes) -> bool:
    """Whether ``name`` in ``target``, which ``pinned`` holds open, holds
    ``image``: False for a name no entry has, True for a regular file of the
    very same bytes with no other name, as an earlier Save's copy leaves it.
    A copy that a crash or a quit cut short between its publish, a hard link,
    and the unlink of its staged name leaves that staged name as the image's
    second name, which the image route refuses (``read_artifact_file_entry``),
    so the staged name goes first (``dir_unlink_staged_links``). Any other
    entry refuses with ``LibraryError("library_folder_image_exists",
    path="images/<name>")``: a different image, a part-written copy, as a
    crash inside an in-place write leaves it, the very image with a second
    name of someone else's, a link, a folder, or a file the sidecar may not
    read. Nothing on disk tells a part-written copy from a person's file, so
    neither is replaced."""
    try:
        held = _image_file(folder=target, name=name)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EPERM):
            raise
        held = "not_regular"
    if held == "missing":
        return False
    if held == image and dir_unlink_staged_links(pinned, name) == 1:
        return True
    raise LibraryError("library_folder_image_exists", path=f"{PASTED_IMAGES_DIRNAME}/{name}")


def _copy_pasted_image(
    *, source: LibraryFolder, target: LibraryFolder, pinned: PinnedDir, name: str,
) -> tuple[int, int, int, int, int] | None:
    """Copy the image at ``name`` in ``source`` to ``name`` in ``target``,
    which ``pinned`` holds open, through a staged copy published only while
    no entry has the name (``dir_atomic_write`` with ``create_only``), so a
    copy cut short by a crash or a quit leaves only a hidden staged file,
    never a part-written image under its name. Only a volume with no
    exclusive publish, such as exFAT and FAT32 on macOS, has the bytes
    written in place. The copy takes the bits a new file there gets
    (``_NEW_FOLDER_FILE_MODE``). Returns the copy's ``file_identity``, or
    None when it copies nothing: for a name gone meanwhile, a link, a file
    over ``LIBRARY_MAX_FILE_BYTES`` or anything else but a regular file,
    none of which a paste makes, and for a name in ``target`` that already
    holds the very same bytes with no other name but a staged copy's
    (``_holds_the_image``). Any other entry at the name, there before the
    copy or made while it runs, refuses with
    ``LibraryError("library_folder_image_exists", path="images/<name>")``.
    An image, or a folder on the way to it, in the store that the sidecar
    may not read refuses with
    ``LibraryError("library_folder_images_unreadable")``, which blames
    Cowork's own data folder rather than the folder the person picked."""
    try:
        image = _image_file(folder=source, name=name)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EPERM):
            raise LibraryError("library_folder_images_unreadable") from error
        raise
    if not isinstance(image, bytes) or _holds_the_image(target=target, pinned=pinned, name=name, image=image):
        return None
    try:
        dir_atomic_write(pinned, name, content=image, mode=_NEW_FOLDER_FILE_MODE, create_only=True)
    except FileExistsError:
        if _holds_the_image(target=target, pinned=pinned, name=name, image=image):
            return None
        raise LibraryError("library_folder_image_exists", path=f"{PASTED_IMAGES_DIRNAME}/{name}") from None
    # A sync may have replaced the image between publication and lstat. Never record
    # the replacement as our copy, or rollback could unlink the person's file.
    identity = file_identity(dir_lstat(pinned, name))
    if _image_file(folder=target, name=name) != image:
        raise LibraryError("library_folder_image_exists", path=f"{PASTED_IMAGES_DIRNAME}/{name}")
    return identity


#: A pasted image's name (``IMAGE_ID``) wherever a page's text has it, as its link does.
_IMAGE_NAME_IN_TEXT = re.compile(IMAGE_ID.pattern.removeprefix("^").removesuffix("$").encode())

#: What, right before a link, makes it the end of a longer path or name rather than a link of its own.
_PATH_CHARACTER = re.compile(rb"[\w./\\-]")


def pasted_image_link(*, page_path: str, name: str) -> str:
    """The link a page at ``page_path`` gives the pasted image ``name``: the
    image's path in the project's Library folder, ``images/<name>``,
    relative to the page's own folder, such as ``../images/<name>`` from a
    page in ``findings/``. Both paths are rooted, so ``relpath`` never reads
    the working folder."""
    return posixpath.relpath(f"/{PASTED_IMAGES_DIRNAME}/{name}", start=f"/{posixpath.dirname(page_path)}")


def _linked_images(*, body: bytes, page_path: str) -> set[str]:
    """The pasted images' names ``body`` links, from a page at
    ``page_path``, as the paste route links one (``pasted_image_link``):
    each link that no path or name runs on into from before it."""
    linked = set()
    for found in _IMAGE_NAME_IN_TEXT.finditer(body):
        name = found.group().decode()
        link = pasted_image_link(page_path=page_path, name=name).encode()
        start = found.end() - len(link)
        if start >= 0 and body[start:found.end()] == link and not _PATH_CHARACTER.fullmatch(body[start - 1:start]):
            linked.add(name)
    return linked


def linked_pasted_images(*, session: Session, pages: Sequence[LibraryPageRow]) -> set[str]:
    """The name of each pasted image that the head of one of ``pages`` links
    from its own path (``_linked_images``), which a Save's copy puts in
    ``images/`` of the project's new Library folder."""
    return set().union(*(
        _linked_images(body=_head_body(session=session, page=page), page_path=_stored_path(page=page))
        for page in pages
    ))


def real_images_path(*, images: LibraryFolder) -> Path:
    """The real path of ``images``, a project's ``images/`` folder, as every
    agent's launch grants it (``agent_images_folder``). Only the Library
    folder's base can go through a link, since each folder below it opens
    following none, so the real path names the same folder that a paste and
    a read reach. An agent then gets each image's path in the form its read
    grant names, as a Claude Code tab's Read rule must match it."""
    return Path(os.path.realpath(images.path()))


def linked_image_files(*, roots: LibraryRoots, project_id: str, page_path: str, markdown: str) -> tuple[Path, ...]:
    """The real path (``real_images_path``) of each pasted image that ``markdown``, a page at
    ``page_path`` in project ``project_id``, links (``_linked_images``) and
    that ``images/`` of the project's Library folder
    (``LibraryRoots.project_folder``) holds as a regular file, in the order
    the text first names them. ``_linked_images`` counts only the exact
    relative link a paste writes, so a link that leads out of ``images/``,
    such as ``../../images/<name>`` from a page in ``note/``, names none.
    ``images/`` and each folder on the way below the Library folder's base
    are opened following no link (``_regular_file_sizes``), and each image
    is looked at with ``lstat``, so a link there is no image. A folder that
    isn't there, a link and a file in its place hold none; a folder the
    sidecar may not read holds none and logs a warning, so a start line or
    a ``work_item_get`` read still answers. Any other error raises. Both
    Library folders ``roots`` names are expanded and absolute already
    (``store_library_folder``, ``_own_folder``)."""
    body = markdown.encode()
    names = _linked_images(body=body, page_path=page_path)
    if not names:
        return ()
    images = roots.project_folder(project_id=project_id).below(PASTED_IMAGES_DIRNAME)
    try:
        found = _regular_file_sizes(folder=images, names=sorted(names))
    except OSError as error:
        if error.errno in (errno.ENOTDIR, errno.ELOOP):
            return ()
        if error.errno in (errno.EACCES, errno.EPERM):
            logger.warning(
                "Could not read the images folder a work item's User story links",
                extra={"event": "factory_library_images_unreadable", "error_class": type(error).__name__},
            )
            return ()
        raise
    folder = real_images_path(images=images)
    return tuple(folder / name for name in sorted(found, key=lambda name: body.find(name.encode())))


def note_image_files(*, session: Session, page_id: str | None) -> tuple[Path, ...]:
    """``linked_image_files`` for the head of the User story ``page_id``,
    read in the caller's transaction for the store ``session`` is bound to,
    or none for a work item with no User story."""
    page = session.get(LibraryPageRow, page_id) if page_id is not None else None
    if page is None:
        return ()
    roots = library_roots(session=session, db_uri=bound_db_uri(session))
    return linked_image_files(
        roots=roots, project_id=page.project_id, page_path=_stored_path(page=page),
        markdown=_markdown(body=_head_body(session=session, page=page)),
    )


def agent_images_folder(*, db_uri: str, project_id: str) -> Path | None:
    """The real path of ``images/`` in the project's Library folder
    (``LibraryRoots.project_folder``), where pasted images live, which every
    agent's launch may read. A missing ``images/`` is made the way a paste
    makes it (``store_pasted_image``): each folder on the way below the
    Library folder's base is opened following no link, and a project's own
    Library folder is never made. None, with a warning, when the folder
    can't be granted: a link or a file on the way, a project's own Library
    folder that is away, a folder the sidecar may not make, or a store with
    no database file. The launch then goes on without the grant."""
    try:
        with read_transaction(db_uri=db_uri) as session:
            folder = library_roots(session=session, db_uri=db_uri).project_folder(project_id=project_id)
        images = folder.below(PASTED_IMAGES_DIRNAME)
        with _page_folder(folder=images, create=True):
            pass
    except (OSError, ValueError) as error:
        logger.warning(
            "Could not give an agent its project's images folder to read",
            extra={"event": "factory_library_images_not_granted", "error_class": type(error).__name__},
        )
        return None
    return real_images_path(images=images)


def _copy_pasted_images(
    *, source: LibraryFolder, target: LibraryFolder, names: Sequence[str], images: list[_ImageCopy],
    folders: list[LibraryFolder],
) -> None:
    """Copy each image of ``names`` in ``source``, the project's ``images/``
    in the store's Library folder, where a paste stored it, to ``target``,
    the project's ``images/`` in its own Library folder, where its pages'
    links read it. Only a regular file under a name a paste gives an image
    (``IMAGE_ID``) counts, and each copy is published whole, only where no
    entry has its name (``_copy_pasted_image``). A regular file there that
    holds the very same bytes counts as copied, as an earlier copy or one
    from before a rollback does, once a staged name a copy cut short left
    as its second name is unlinked (``_holds_the_image``), and any other
    entry at the name refuses with
    ``LibraryError("library_folder_image_exists", path="images/<name>")``,
    as a different file or a part-written one at a page's path refuses. The
    images stay in the store's Library folder, as the pages' files do.

    Each image the copy makes joins ``images`` once it is made, and
    ``images/`` joins ``folders`` before the copy makes it, so a refused
    Save removes them (``FolderCopy.put_back``). Each refusal of ``images/``
    in the project's folder names what is wrong with it, so the window never
    blames a page or the whole folder for it:
    ``LibraryError("library_folder_images_link")`` for a link there,
    ``LibraryError("library_folder_images_not_a_folder")`` for a file, a
    FIFO or a socket, and ``LibraryError("library_folder_images_read_only")``
    for an ``images/`` the sidecar may not write in
    (``CANNOT_WRITE_IMAGES_FOLDER``). An image the store's ``images/``
    doesn't hold, there or as a regular file, is left out, since a paste
    stores none through a link, and one there the sidecar may not read
    refuses with ``LibraryError("library_folder_images_unreadable")``. When
    the store holds none of ``names`` (``_stored_images``), nothing is
    copied and no ``images/`` is made."""
    stored = _stored_images(source=source, names=names)
    names = [name for name in names if name in stored]
    if not names:
        return
    try:
        folders.extend(made for made in _missing_folders(folder=target) if made not in folders)
        with _page_folder(folder=target, create=True) as pinned:
            for name in names:
                made = _copy_pasted_image(source=source, target=target, pinned=pinned, name=name)
                if made is not None:
                    images.append(_ImageCopy(folder=target, name=name, identity=made))
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise LibraryError("library_folder_images_link") from error
        if error.errno == errno.ENOTDIR:
            raise LibraryError("library_folder_images_not_a_folder") from error
        if error.errno in CANNOT_WRITE_IMAGES_FOLDER:
            raise LibraryError("library_folder_images_read_only") from error
        raise


def _regular_file_sizes(*, folder: LibraryFolder, names: Iterable[str], one_name: bool = False) -> dict[str, int]:
    """The size of each of ``names`` that ``folder`` holds as a regular file,
    by name, from one ``lstat`` each through the folder opened once following
    no link, with ``one_name`` only a file with no other name. A folder or a
    name that isn't there holds none. Any other error raises."""
    sizes: dict[str, int] = {}
    try:
        with _page_folder(folder=folder, create=False) as pinned:
            for name in names:
                try:
                    info = dir_lstat(pinned, name)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode) and (info.st_nlink == 1 or not one_name):
                    sizes[name] = info.st_size
    except FileNotFoundError:
        pass
    return sizes


def _stored_images(*, source: LibraryFolder, names: Iterable[str]) -> dict[str, int]:
    """The size of each of ``names`` that ``source``, the project's
    ``images/`` in the store's Library folder, holds as a regular file of at
    most ``LIBRARY_MAX_FILE_BYTES``, by name: the only images a copy copies
    (``_copy_pasted_image``), found with no byte read
    (``_regular_file_sizes``). A folder or a name that isn't there, a link,
    and a file where the folder goes hold none, since a paste stores none
    there. A folder the sidecar may not read refuses with
    ``LibraryError("library_folder_images_unreadable")``, as a copy of an
    image there does, and any other error raises."""
    try:
        sizes = _regular_file_sizes(folder=source, names=names)
    except OSError as error:
        if error.errno in (errno.ENOTDIR, errno.ELOOP):
            return {}
        if error.errno in (errno.EACCES, errno.EPERM):
            raise LibraryError("library_folder_images_unreadable") from error
        raise
    return {name: size for name, size in sizes.items() if size <= LIBRARY_MAX_FILE_BYTES}


def _copy_linked_images(*, page: LibraryPageRow, body: bytes, store: Path, own: Path) -> None:
    """Once Cowork writes the page's file into ``own``, its project's own
    Library folder, or lists it there again from Archived, copy each pasted
    image ``body``, the page's head the caller read, links
    (``_linked_images``) that the project's ``images/`` in ``store``, the
    store's Library folder, holds, and that the folder's ``images/`` lacks,
    as the Save copies them (``_copy_pasted_images``). The Save copies only
    the images the pages' heads link, so a draft saved after the Save, a
    version's Restore, or an agent's or the coordinator's save that links an
    image only the store holds gets it here, and its link shows it. So does
    a page that leaves Archived, by Restore or by its Archive's Undo
    (``take_out_of_trash``), and a page whose file Restore file writes back
    (``restore_page_file``), for an image the folder lost since.

    Each publish runs it under the writer lock, so it first looks with no
    byte read: an image the store doesn't hold is left out
    (``_stored_images``), and so is one the folder's ``images/`` already
    holds as a regular file of the image's size with no other name, as the
    copy leaves it (``_regular_file_sizes``). A look at the folder's
    ``images/`` that fails leaves it to the copy, which names what is wrong
    with it. A refusal, such as another file of another size at the image's
    name, is logged as ``factory_library_image_copy_refused`` and changes
    nothing else: the page's version and its file stand, and the link shows
    the image's alt text until the folder's entry is fixed and the page is
    written again."""
    names = sorted(_linked_images(body=body, page_path=_stored_path(page=page)))
    if not names:
        return
    source = _store_folder(store=store, project_id=page.project_id).below(PASTED_IMAGES_DIRNAME)
    target = _own_folder(folder=own).below(PASTED_IMAGES_DIRNAME)
    try:
        stored = _stored_images(source=source, names=names)
        try:
            held = _regular_file_sizes(folder=target, names=stored, one_name=True)
        except OSError:
            held = {}
        _copy_pasted_images(
            source=source, target=target, names=[name for name in stored if held.get(name) != stored[name]],
            images=[], folders=[],
        )
    except (LibraryError, OSError) as error:
        logger.warning(
            "Could not copy a pasted image a page links into its project's Library folder",
            extra={
                "event": "factory_library_image_copy_refused", "page_id": page.page_id,
                "reason": error.code if isinstance(error, LibraryError) else failure_reason(error=error),
                "error_class": type(error).__name__,
            },
        )


class _KeptEdit(NamedTuple):
    """An edit in a page's file in the store that a copy kept as a version."""

    page_id: str
    version: int


class FolderCopy(NamedTuple):
    """What ``copy_pages_into_folder_in_transaction`` wrote in a new Library folder."""

    #: How many page files it wrote.
    count: int
    #: Each page file it wrote, in the order it wrote them.
    writes: tuple[_CopyWrite, ...]
    #: Each folder it made, or set out to make, on the way to a page's file or to ``images/``.
    folders: tuple[LibraryFolder, ...] = ()
    #: Each pasted image it made in ``images/``.
    images: tuple[_ImageCopy, ...] = ()
    #: Each edit in a page's file in the store it kept as a version, which its caller's write still holds.
    edits: tuple[_KeptEdit, ...] = ()

    def log_kept_edits(self) -> None:
        """Log each edit the copy kept as a version, once the caller's write
        that holds those versions commits. A write that rolls back drops
        them, and the page's next check keeps the same edit again under the
        same version number, so the copy logs none of them itself."""
        for edit in self.edits:
            _log_outside_edit(page_id=edit.page_id, version=edit.version)

    def put_back(self) -> None:
        """Leave the folder as the copy found it, for a Save whose write
        fails after the copy: undo each page file it wrote (``_put_back``)
        and each pasted image it made (``_remove_copied_image``), then
        remove each folder it made while it is empty, the deepest first
        (``_remove_made_folder``)."""
        for write in reversed(self.writes):
            _put_back(write=write)
        for image in reversed(self.images):
            _remove_copied_image(image=image)
        for folder in sorted(self.folders, key=lambda made: len(made.names), reverse=True):
            _remove_made_folder(folder=folder)


class _StoreFile(NamedTuple):
    """A page's file in the store's Library folder, as a copy read it."""

    #: What the file held and its modification time.
    snapshot: NamedFileSnapshot
    #: Whether the copy kept what the file held as a new version of the page.
    kept: bool


def _keep_store_file_edit(*, session: Session, store: Path, page: LibraryPageRow, at: datetime) -> _StoreFile | None:
    """Before a copy moves a page out of the store's Library folder, keep
    what an editor wrote to its file there as an ``external`` version
    (``_keep_outside_edit``), since nothing reads that file after the
    move. The copy's caller logs the kept version once its write commits
    (``FolderCopy.log_kept_edits``). A file that holds what Cowork can't
    keep (a link, a file over the size limit or not valid UTF-8, or one
    that can't be read) refuses with
    ``LibraryError("library_folder_page_file_unkept", path=...)``, naming
    the page's path. Returns what the file held, or None for a page whose
    stored path the store's folder can't hold, which has no file there to
    keep."""
    try:
        location = _store_page_location(store=store, page=page)
    except PageLocationError:
        return None
    try:
        # No stamp: the page's file moves to the new folder, so a stamp of this one would stand for no file of it.
        read = _StampedSnapshot(snapshot=_page_snapshot(location=location), stamp=None)
        outside = _keep_outside_edit(session=session, location=location, page=page, at=at, read=read)
    except OSError as error:
        raise LibraryError("library_folder_page_file_unkept", path=page.path) from error
    if outside in ("link", "too_large", "not_text"):
        raise LibraryError("library_folder_page_file_unkept", path=page.path)
    return _StoreFile(snapshot=read.snapshot, kept=outside == "kept")


def _copy_modified_ns(
    *, session: Session, page: LibraryPageRow, head: bytes, store_file: NamedFileSnapshot | None,
) -> int | None:
    """The modification time a copy gives a page's file in a new Library
    folder, so that the copy reads as no newer than what it holds: the time
    of the page's file in the store when that file held the head with a
    stable time, else, for a head a session or the person wrote, the time
    the head was saved. A resume preview orders an ``external`` head by its
    file's time, which it trusts only up to the head's own
    (``session_resume._note``). An ``external`` head's own time is when
    Cowork kept the edit, not when the edit was made, so for one that no
    store file holds with a stable time, None: the copy keeps the time of
    its write, later than the head's, and the preview leaves the edit
    unordered, as it did before the Save."""
    if store_file is not None and store_file.body == head and store_file.modified_ns is not None:
        return store_file.modified_ns
    version = session.get(PageVersionRow, (page.page_id, page.head_version))
    assert version is not None
    if PageActor.model_validate(version.actor).kind == "external":
        return None
    return int(version.created_at.timestamp() * 1_000_000_000)


def copy_pages_into_folder_in_transaction(
    *, session: Session, project_id: str, folder: Path, store: Path, at: datetime,
) -> FolderCopy:
    """Copy the head of each of the project's pages into ``folder``, the
    project's new Library folder, at the page's own path, in the caller's
    write. Returns what it wrote, which the caller puts back
    (``FolderCopy.put_back``) when its write fails after the copy. ``store``
    is the store's Library folder, where the project's pages' files are
    until the copy.

    Every page of the project counts: each kind, ``user_story`` and ``resume``
    among them, and the archived pages. First each page's file in the store
    keeps an edit no check has kept yet as a version
    (``_keep_store_file_edit``), so the copy writes it. Each target is then
    checked before anything is written (``_page_copy``). A regular file that
    already holds the page's head counts as copied. One that holds an
    earlier stored version of the same page is an earlier copy of the page,
    cut short by a crash, a quit or a failed commit, or left from before a
    rollback, and the head replaces it. Its bytes are in the page's
    versions, so the replace loses nothing. Either way a file was at the
    page's path before this Save, and nothing on disk tells Cowork's earlier
    copy from the person's own, such as a copy of the store's files they
    committed to git, so the page takes ``file_origin`` ``folder``: its file
    is the person's, whether the copy rewrote it or not, and Delete for good
    keeps it (``library_purge.delete_keeps_files``). Only a page whose file
    this Save makes where no file was stays ``cowork``. Each file the copy writes takes
    the modification time ``_copy_modified_ns`` gives it, so a resume
    preview still answers on an outside edit of a card after the Save as it
    did before. Anything else there refuses with
    ``LibraryError("library_folder_file_exists", path=...)``, naming the
    page's path, and nothing is written. A part-written file, as a crash
    inside the write on a volume with no exclusive publish leaves it
    (``dir_create_exclusively``), holds no stored version, so it refuses
    too: nothing on disk tells it from a person's file. Each head is then
    written through ``_publish_file``, only where no name is
    (``create_only``) for an absent file, and over an earlier copy only
    while a read right before the rename, and after it on a volume that
    swaps two names in one step, finds it still holding a stored version
    (``_still_written_by_cowork``). Only folders below ``folder`` are made.
    A name that appears or a file that changes meanwhile refuses the same
    way. A refused copy leaves the folder as it found it: each file it made
    is removed once a check finds its name holding the very file the copy
    wrote, with the head the copy wrote, and each earlier copy it replaced
    gets back the earlier version it held, which a rollback keeps, once a
    read finds it holding the head the copy wrote (``_put_back``, which
    names the edits that a put-back still loses), and each folder it made on
    the way goes while it is empty (``_remove_made_folder``). So a head the
    transaction kept from a store file's edit, which a rollback drops, never
    stays in the folder. Each page's pending marker clears, since its file in
    the new folder holds its head. Pages keep their paths and versions, and
    their files in the store's Library folder stay where they are. Last, each
    image a paste stored for the project in the store's Library folder that
    the head of one of its pages links (``_linked_images``), an archived
    page's included, since its file goes into ``folder`` too, is copied to
    ``images/`` in ``folder``, where its pages' links read it
    (``_copy_pasted_images``), and a refused copy removes those images too.
    Every other image stays private in the store, such as one the person
    removed from its page before the Save or a deleted page's, until a write
    of a page's file into the folder links it again
    (``_copy_linked_images``). The caller logs each edit the copy kept
    from a store file once its write commits (``FolderCopy.log_kept_edits``).
    """
    pages = session.exec(
        select(LibraryPageRow).where(LibraryPageRow.project_id == project_id).order_by(LibraryPageRow.path)
    ).all()
    store_files: dict[str, NamedFileSnapshot | None] = {}
    edits: list[_KeptEdit] = []
    for page in pages:
        store_file = _keep_store_file_edit(session=session, store=store, page=page, at=at)
        store_files[page.page_id] = None if store_file is None else store_file.snapshot
        if store_file is not None and store_file.kept:
            edits.append(_KeptEdit(page_id=page.page_id, version=page.head_version))
    copies = []
    for page in pages:
        copy = _page_copy(
            session=session, location=folder_page_location(folder=folder, path=_stored_path(page=page)), page=page,
        )
        if copy.target == "taken":
            raise LibraryError("library_folder_file_exists", path=page.path)
        copies.append(copy)
    writes: list[_CopyWrite] = []
    folders: list[LibraryFolder] = []
    images: list[_ImageCopy] = []
    current: LibraryPageRow | None = None
    try:
        for copy in copies:
            if copy.target == "copied":
                continue
            current = copy.page
            # Before the publish that makes them, so a publish that fails after its folders still has them removed.
            folders.extend(made for made in copy.missing if made not in folders)
            absent = copy.target == "absent"
            head = _head_body(session=session, page=copy.page)
            written = _publish_file(
                location=copy.location, body=head, create_only=absent,
                may_replace=None if absent else _still_written_by_cowork(
                    session=session, page=copy.page, any_version=True,
                ),
                modified_ns=_copy_modified_ns(
                    session=session, page=copy.page, head=head, store_file=store_files[copy.page.page_id],
                ),
            )
            writes.append(_CopyWrite(location=copy.location, head=head, replaced=copy.earlier, identity=written))
        current = None
        linked = linked_pasted_images(session=session, pages=pages)
        _copy_pasted_images(
            source=_store_folder(store=store, project_id=project_id).below(PASTED_IMAGES_DIRNAME),
            target=_own_folder(folder=folder).below(PASTED_IMAGES_DIRNAME), names=sorted(linked), images=images,
            folders=folders,
        )
    except BaseException as error:
        FolderCopy(count=len(writes), writes=tuple(writes), folders=tuple(folders), images=tuple(images)).put_back()
        if current is not None and isinstance(error, OSError) and error.errno in (
            errno.EEXIST, errno.ENOTDIR, errno.ELOOP,
        ):
            raise LibraryError("library_folder_file_exists", path=current.path) from error
        raise
    for copy in copies:
        # Its file in the new folder holds its head.
        copy.page.pending_version = None
        if copy.target != "absent":
            # A file was at its path before this Save, so it may be one the person keeps, such as one committed to git.
            copy.page.file_origin = "folder"
        session.add(copy.page)
    return FolderCopy(
        count=len(writes), writes=tuple(writes), folders=tuple(folders), images=tuple(images), edits=tuple(edits),
    )
