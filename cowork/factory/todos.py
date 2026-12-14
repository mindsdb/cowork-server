"""The person's to-dos: Drafts no agent works on, with their note, where they came from and the person's comments.

A capture makes a to-do and its note in one write. A to-do that never started can be deleted with its note. Done,
Drop and Reopen move a to-do as ``work_item_lifecycle`` says, and Start makes it a work item in place
(``cowork.factory.start_box``).
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as LookupTimeout
from contextlib import closing
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from sqlmodel import Session, col, delete, func, select, update

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import SourceContextRequest, selected_linear_connection
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    WorkItemCommentAdded, WorkItemCommentAddedData, WorkItemDeleted, WorkItemDeletedData,
)
from cowork.factory.library import (
    LibraryError, delete_work_item_note_in_transaction, owned_page, publish_pending_page,
)
from cowork.factory.models import (
    AgentsViewRow,
    AskRow,
    FactoryHostedTab,
    FactorySessionRecordRow,
    FactoryWorkItemCommentRow,
    FactoryWorkItemMember,
    FactoryWorkItemRow,
    LibraryPageRow,
    LibraryWorkItemFilterRow,
    PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.project_connections import connector_read_scope
from cowork.factory.source_text import quote_source_text
from cowork.factory.work_item_contracts import (
    SourceLink, TodoCapture, WorkItem, WorkItemComment, WorkItemComments, WorkItemCreate,
)
from cowork.factory.work_items import _owned_row, create_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: The longest a capture waits for Linear to name the ticket it links.
TICKET_LOOKUP_SECONDS = 3.0


class OriginPageUnknown(LookupError):
    """The capture's origin names a page that isn't one of the owner's listed Library pages."""


class NotRemovable(ValueError):
    """Only a to-do that never started, with no comments and an unchanged note, can be deleted."""


class NotATodo(ValueError):
    """Only a to-do takes comments."""


def _look_up_ticket(*, db_uri: str, project_id: str, ticket_ref: str) -> SourceLink | None:
    project, team = connector_read_scope(db_uri=db_uri, project_id=project_id)
    connection = selected_linear_connection(project.connections)
    if connection is None:
        return None
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        # A lookup that outlives the capture's wait still ends soon after it.
        integrations.client.timeout = httpx.Timeout(TICKET_LOOKUP_SECONDS)
        issue = integrations.read(project, SourceContextRequest(
            provider="linear", kind="issue", url=ticket_ref, connection_name=connection,
        ), linear_team=team)
    if issue.external_id != ticket_ref:
        return None
    return SourceLink(provider="linear", ref=issue.external_id, url=issue.url)


def ticket_source(*, db_uri: str, project_id: str, ticket_ref: str) -> SourceLink | None:
    """The Linear issue ``ticket_ref`` names through the Project's selected Linear connection, read outside any write,
    or None when the Project has no such connection, Linear names no such issue, the read fails or it takes longer
    than ``TICKET_LOOKUP_SECONDS``. The capture goes on either way, so each of those only logs."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="todo-ticket")
    try:
        return pool.submit(
            _look_up_ticket, db_uri=db_uri, project_id=project_id, ticket_ref=ticket_ref,
        ).result(timeout=TICKET_LOOKUP_SECONDS)
    except LookupTimeout:
        logger.info("A to-do's ticket lookup timed out, so the to-do links no ticket",
                    extra={"event": "factory_todo_ticket_unlinked", "reason": "timeout"})
    except Exception as error:
        logger.info("A to-do's ticket lookup failed, so the to-do links no ticket",
                    extra={"event": "factory_todo_ticket_unlinked", "reason": type(error).__name__})
    finally:
        pool.shutdown(wait=False)
    return None


def _link_text(*, title: str) -> str:
    """A page title as one line of Markdown link text."""
    text = " ".join(title.splitlines())
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _origin_link(*, session: Session, owner: str, capture: TodoCapture) -> str | None:
    origin = capture.origin
    if origin is None or origin.page_id is None:
        return None
    try:
        page = owned_page(session=session, owner_user_id=owner, page_id=origin.page_id)
    except LibraryError:
        raise OriginPageUnknown from None
    title = _link_text(title=page.title)
    if origin.line is None:
        return f"[{title}](library:{page.page_id})"
    return f"[{title}, line {origin.line}](library:{page.page_id}#L{origin.line})"


def _note_body(*, session: Session, owner: str, capture: TodoCapture) -> str:
    """The typed note, then the quoted selection, then the link to the page it came from, a blank line apart. With
    neither a note nor a quote, the title starts the note."""
    parts = [capture.note] if capture.note else []
    if capture.quote:
        parts.append(quote_source_text(text=capture.quote))
    if not parts:
        parts.append(capture.title)
    link = _origin_link(session=session, owner=owner, capture=capture)
    if link is not None:
        parts.append(link)
    return "\n\n".join(parts)


def capture_todo(*, db_uri: str, owner: str, capture: TodoCapture) -> WorkItem:
    """Make a Draft to-do with its note in one write. The title is stored as sent.

    Raises ``WorkItemProjectNotFound``, ``WorkItemRepositoryError`` and ``OriginPageUnknown``, each before anything
    is written."""
    sources = []
    if capture.ticket_ref is not None:
        source = ticket_source(db_uri=db_uri, project_id=capture.project_id, ticket_ref=capture.ticket_ref)
        sources = [source] if source is not None else []
    with write_transaction(db_uri=db_uri) as session:
        created = create_work_item_in_transaction(
            session=session, owner_user_id=owner, project_id=capture.project_id,
            item=WorkItemCreate(
                title=capture.title, text=_note_body(session=session, owner=owner, capture=capture), sources=sources,
                priority=capture.priority, due=capture.due,
            ),
            item_type="todo", flow_step=None, origin=capture.origin,
        )
    notifier_for(db_uri=db_uri).publish()
    assert created.notes_page_id is not None
    publish_pending_page(db_uri=db_uri, page_id=created.notes_page_id)
    return created


def _exists(session: Session, query) -> bool:
    return session.exec(query.limit(1)).first() is not None


def _removable(*, session: Session, row: FactoryWorkItemRow) -> LibraryPageRow | None:
    """The note page a to-do goes with when nothing else names the to-do: no agent, launch, ask, comment or other
    page, and its note still holds only the capture's version. None when the to-do must stay."""
    if row.item_type != "todo" or row.state != "draft" or row.first_launch_id is not None:
        return None
    if (_exists(session, select(FactoryWorkItemMember.id).where(FactoryWorkItemMember.work_item_id == row.id))
            or _exists(session, select(FactorySessionRecordRow.session_id).where(
                FactorySessionRecordRow.work_item_id == row.id))
            or _exists(session, select(FactoryHostedTab.tab_id).where(FactoryHostedTab.work_item_id == row.id))
            or _exists(session, select(AskRow.ask_id).where(AskRow.work_item_id == row.id))
            or _exists(session, select(FactoryWorkItemCommentRow.id).where(
                FactoryWorkItemCommentRow.work_item_id == row.id))
            or _exists(session, select(LibraryPageRow.page_id).where(
                LibraryPageRow.work_item_id == row.id, LibraryPageRow.page_id != row.notes_page_id))):
        return None
    note = session.get(LibraryPageRow, row.notes_page_id) if row.notes_page_id is not None else None
    if note is None or note.work_item_id != row.id:
        return None
    versions = session.exec(select(func.count()).where(PageVersionRow.page_id == note.page_id)).one()
    return note if versions == 1 else None


def delete_todo(*, db_uri: str, owner: str, work_item_id: str) -> None:
    """Delete a to-do that never started, in one write: its row and the rows that belong to it, its note page and
    any saved list filter that names it. Then append ``work_item.deleted``; the to-do's earlier events stay.

    Raises ``WorkItemNotFound``, ``NotRemovable``, or ``LibraryError`` with ``page_file_unwritable`` when the
    note's file can't be removed, which keeps everything."""
    with write_transaction(db_uri=db_uri) as session:
        row = _owned_row(session=session, owner_user_id=owner, work_item_id=work_item_id)
        note = _removable(session=session, row=row)
        if note is None:
            raise NotRemovable
        project_id = row.project_id
        # A saved list filter on the to-do would name a work item the store no longer holds.
        session.exec(update(AgentsViewRow).where(col(AgentsViewRow.work_item_id) == row.id).values(work_item_id=None))
        session.exec(delete(LibraryWorkItemFilterRow).where(col(LibraryWorkItemFilterRow.work_item_id) == row.id))
        # The comments, repositories and other child rows go with the row by their foreign keys.
        session.delete(row)
        session.flush()
        # The note's file goes last, after every refusal.
        delete_work_item_note_in_transaction(session=session, page=note)
        append_in_transaction(session=session, event=WorkItemDeleted(
            user_id=owner, project_id=project_id, work_item_id=work_item_id,
            data=WorkItemDeletedData(work_item_id=work_item_id),
        ))
    from cowork.factory.library_watcher import refresh_watch_targets

    refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish()
    # An open Library list drops the note.
    notifier_for(db_uri=db_uri).publish_state_change()


def _comment(row: FactoryWorkItemCommentRow) -> WorkItemComment:
    return WorkItemComment(id=row.id, work_item_id=row.work_item_id, body=row.body, created_at=row.created_at)


def add_comment(*, db_uri: str, owner: str, work_item_id: str, body: str) -> WorkItemComment:
    """Add the person's comment to one of their to-dos. Raises ``WorkItemNotFound`` and ``NotATodo``."""
    with write_transaction(db_uri=db_uri) as session:
        item = _owned_row(session=session, owner_user_id=owner, work_item_id=work_item_id)
        if item.item_type != "todo":
            raise NotATodo
        row = FactoryWorkItemCommentRow(
            id=str(uuid4()), owner_user_id=owner, work_item_id=item.id, body=body, created_at=datetime.now(UTC),
        )
        session.add(row)
        session.flush()
        append_in_transaction(session=session, event=WorkItemCommentAdded(
            user_id=owner, project_id=item.project_id, work_item_id=item.id,
            data=WorkItemCommentAddedData(comment_id=row.id),
        ))
        comment = _comment(row)
    notifier_for(db_uri=db_uri).publish()
    return comment


def list_comments(*, db_uri: str, owner: str, work_item_id: str) -> WorkItemComments:
    """The comments on one of the owner's work items, oldest first. Raises ``WorkItemNotFound``."""
    with read_transaction(db_uri=db_uri) as session:
        item = _owned_row(session=session, owner_user_id=owner, work_item_id=work_item_id)
        rows = session.exec(select(FactoryWorkItemCommentRow).where(
            FactoryWorkItemCommentRow.owner_user_id == owner, FactoryWorkItemCommentRow.work_item_id == item.id,
        ).order_by(col(FactoryWorkItemCommentRow.created_at), col(FactoryWorkItemCommentRow.id))).all()
        return WorkItemComments(comments=[_comment(row) for row in rows])
