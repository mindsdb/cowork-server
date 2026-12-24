"""The person's to-dos: Drafts no agent works on, with their note, where they came from and the person's comments.

A capture makes a to-do and its note in one write. A to-do that never started can be deleted with its note. Done,
Drop and Reopen move a to-do as ``work_item_lifecycle`` says, and Start makes it a work item in place
(``cowork.factory.start_box``).
"""

import logging
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as LookupTimeout
from contextlib import closing
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from sqlmodel import Session, col, delete, func, select, update

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject, SourceContextRequest, selected_linear_connection
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.factory.caller import caller_scope, in_org_mode
from cowork.factory.connector_reads import team_issue
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    WorkItemCommentAdded, WorkItemCommentAddedData, WorkItemDeleted, WorkItemDeletedData,
)
from cowork.factory.kind_of_work import starting_mode
from cowork.factory.library import (
    LibraryError, PageLocationError, delete_work_item_note_in_transaction, owned_page,
    page_file_holds_what_cowork_wrote, pages_have_files, publish_pending_page,
)
from cowork.factory.library_purge import PageFileKept, clear_own_marker, settle_and_mark_in_transaction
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
from cowork.factory.source_text import quote_source_text, strip_hidden_characters
from cowork.factory.work_item_contracts import (
    SourceLink, TodoCapture, WorkItem, WorkItemComment, WorkItemComments, WorkItemCreate,
)
from cowork.factory.work_item_repositories import (
    WorkItemProjectNotFound, local_project_in_transaction, resolve_work_item_repositories,
)
from cowork.factory.work_items import _owned_row, create_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.mindshub_client import MINDSHUB_TTL_FAIL_S, TEAMS_UNREACHABLE, MindsHubUnreachable
from cowork.services.project_access import (
    VIEWER_WORK_ITEM_REFUSAL, ProjectRoleRefused, current_viewer, project_audience, require_project_editor,
)
from cowork.services.projects import ProjectNotFoundError

logger = logging.getLogger(__name__)

#: The longest a capture waits for Linear to name the ticket it links.
TICKET_LOOKUP_SECONDS = 3.0


class OriginPageUnknown(LookupError):
    """The capture's origin names a page that isn't one of the owner's listed Library pages."""


class NotRemovable(ValueError):
    """Only a to-do that never started, with no comments and an unchanged note and note file, can be deleted."""


class NotATodo(ValueError):
    """Only a to-do takes comments."""


def _look_up_tickets(
    *, project: CodeProject, team: str, connection: str, ticket_refs: list[str],
) -> SourceLink | None:
    """The first of ``ticket_refs`` that Linear names in the Project's team, read in order."""
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        # A lookup that outlives the capture's wait still ends soon after it.
        integrations.client.timeout = httpx.Timeout(TICKET_LOOKUP_SECONDS)
        for ticket_ref in ticket_refs:
            try:
                issue = integrations.read(project, SourceContextRequest(
                    provider="linear", kind="issue", url=ticket_ref, connection_name=connection,
                ), linear_team=team)
            except DeveloperItemNotFound:
                continue
            if issue.external_id == ticket_ref:
                return SourceLink(provider="linear", ref=issue.external_id, url=issue.url)
    return None


def _look_up_in_a_daemon_thread(
    *, project: CodeProject, team: str, connection: str, ticket_refs: list[str],
) -> SourceLink | None:
    """Run the lookup on a daemon thread and wait at most ``TICKET_LOOKUP_SECONDS`` for it. httpx's timeout bounds
    each request's connect and read but not its DNS lookup, so a lookup the capture stops waiting for can run on.
    A daemon thread can't hold up the sidecar's exit while it does."""
    result: Future[SourceLink | None] = Future()

    def look_up() -> None:
        try:
            result.set_result(
                _look_up_tickets(project=project, team=team, connection=connection, ticket_refs=ticket_refs),
            )
        except Exception as error:
            result.set_exception(error)

    threading.Thread(target=look_up, name="todo-ticket", daemon=True).start()
    return result.result(timeout=TICKET_LOOKUP_SECONDS)


def ticket_source(*, db_uri: str, project_id: str, ticket_refs: list[str]) -> SourceLink | None:
    """The Linear issue that the first of ``ticket_refs`` Linear names in the Project's team, read through the
    Project's selected Linear connection outside any write. The canonical connector reader reads only the bound
    team's issues (``cowork.factory.connector_reads.team_issue``), so a word with another team's prefix costs no
    network call, and a Project with no team bound looks nothing up.

    None when the Project has no Linear team, no word is that team's, Linear names none of them, the read fails or
    it takes longer than ``TICKET_LOOKUP_SECONDS``. The capture goes on either way: a timeout or an expected
    failure logs a warning, and any other error logs its trace."""
    try:
        project, team = connector_read_scope(db_uri=db_uri, project_id=project_id)
        connection = selected_linear_connection(project.connections)
        candidates = [ref for ref in ticket_refs if team_issue(identifier=ref, team=team)]
        if team is None or connection is None or not candidates:
            return None
        return _look_up_in_a_daemon_thread(project=project, team=team, connection=connection, ticket_refs=candidates)
    except LookupTimeout:
        logger.warning("A to-do's ticket lookup timed out, so the to-do links no ticket",
                       extra={"event": "factory_todo_ticket_unlinked", "reason": "timeout"})
    except (WorkspaceError, httpx.HTTPError) as error:
        # No usable connection, a refused or unscoped read, or no network.
        logger.warning("A to-do's ticket lookup failed, so the to-do links no ticket",
                       extra={"event": "factory_todo_ticket_unlinked", "reason": type(error).__name__})
    except Exception as error:
        logger.exception("A to-do's ticket lookup failed unexpectedly, so the to-do links no ticket",
                         extra={"event": "factory_todo_ticket_unlinked", "reason": type(error).__name__})
    return None


def _link_text(*, title: str) -> str:
    """A page title as one line of Markdown link text with no hidden characters, stripped as a quote is."""
    text = " ".join(strip_hidden_characters(text=title).split())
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


def _has_text(value: str | None) -> bool:
    return value is not None and value.strip() != ""


def _note_body(*, session: Session, owner: str, capture: TodoCapture) -> str:
    """The typed note, then the quoted selection, then the link to the page it came from, a blank line apart. A note
    or quote of whitespace alone counts as none. With neither a note nor a quote, the title starts the note."""
    parts = [capture.note] if _has_text(capture.note) else []
    if _has_text(capture.quote):
        parts.append(quote_source_text(text=capture.quote))
    if not parts:
        parts.append(capture.title)
    link = _origin_link(session=session, owner=owner, capture=capture)
    if link is not None:
        parts.append(link)
    return "\n\n".join(parts)


def _require_editor(*, session: Session, project_id: str) -> None:
    """Refuse a caller in org mode who can't see the Project (``WorkItemProjectNotFound``) or can only view it
    (``ProjectRoleRefused``). While MindsHub can't say which teams the caller is in, a refusal that a team could turn
    around is ``MindsHubUnreachable`` instead. A Project the caller can't see gets it whether or not it exists, so the
    answer tells nobody that it does. The route reads the teams first (``cloud.learn_callers_teams``), so nothing here
    waits for MindsHub."""
    scoped = ScopedSession(session, caller_scope())
    viewer = current_viewer(scoped.scope)
    try:
        project = local_project_in_transaction(session=session, project_id=project_id)
    except WorkItemProjectNotFound as missing:
        # An id that isn't a UUID names no Project, whatever the teams are.
        if isinstance(missing.__cause__, ProjectNotFoundError) and viewer.teams_unanswered():
            raise _teams_unreachable() from None
        raise
    try:
        require_project_editor(scoped, project.id, refusal=VIEWER_WORK_ITEM_REFUSAL)
    except ProjectRoleRefused:
        if viewer.may_edit_through_a_team(project_audience(scoped, project)):
            raise _teams_unreachable() from None
        raise


def _teams_unreachable() -> MindsHubUnreachable:
    # MindsHub isn't asked again for the caller's teams before that time passes.
    return MindsHubUnreachable(TEAMS_UNREACHABLE, retry_after=int(MINDSHUB_TTL_FAIL_S))


def capture_todo(*, db_uri: str, owner: str, capture: TodoCapture) -> WorkItem:
    """Make a Draft to-do with its note in one write, in the mode the Project's next work item starts in, which its
    page shows and its Start keeps. ``TodoCapture`` stores the title on one line with no hidden characters.

    Raises ``WorkItemProjectNotFound``, ``WorkItemRepositoryError`` and ``OriginPageUnknown``, each before anything
    is written and before the ticket lookup calls Linear. In org mode it looks up no ticket, since the lookup reads
    the connections of a person's own computer, and raises ``ProjectRoleRefused`` for a caller who can only view the
    Project and ``MindsHubUnreachable`` for one whose teams MindsHub couldn't name. There a repository a work item
    can't take is left off the to-do, since its maker may not be allowed to fix it in the Project."""
    if in_org_mode():
        # Before the write lock, so a refusal waits for no other write.
        with Session(get_engine(db_uri)) as session:
            _require_editor(session=session, project_id=capture.project_id)
    with read_transaction(db_uri=db_uri) as session:
        # The write checks the same again; a capture it will refuse never calls Linear.
        resolve_work_item_repositories(
            session=session, project_id=capture.project_id, selection=None, leave_out_unusable=in_org_mode(),
        )
        _origin_link(session=session, owner=owner, capture=capture)
    sources = []
    if capture.ticket_refs and not in_org_mode():
        source = ticket_source(db_uri=db_uri, project_id=capture.project_id, ticket_refs=capture.ticket_refs)
        sources = [source] if source is not None else []
    with write_transaction(db_uri=db_uri) as session:
        if in_org_mode():
            # The Project's sharing can change while the write waits for its lock.
            _require_editor(session=session, project_id=capture.project_id)
        created = create_work_item_in_transaction(
            session=session, owner_user_id=owner, project_id=capture.project_id,
            item=WorkItemCreate(
                title=capture.title, text=_note_body(session=session, owner=owner, capture=capture), sources=sources,
                priority=capture.priority, due=capture.due,
            ),
            item_type="todo", flow_step=None, origin=capture.origin, leave_out_unusable_repositories=in_org_mode(),
            mode=starting_mode(session=session, owner=owner, project_id=capture.project_id, work_kind=None),
        )
    notifier_for(db_uri=db_uri).publish()
    assert created.notes_page_id is not None
    publish_pending_page(db_uri=db_uri, page_id=created.notes_page_id)
    return created


def _exists(session: Session, query) -> bool:
    return session.exec(query.limit(1)).first() is not None


def _removable(*, session: Session, row: FactoryWorkItemRow) -> LibraryPageRow | None:
    """The note page a to-do goes with when nothing else names the to-do: no agent, launch, ask, comment or other
    page, its note still holds only the capture's version, and the note's file holds what Cowork wrote there, as the
    check before a save reads it. None when the to-do must stay."""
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
    if versions != 1 or not page_file_holds_what_cowork_wrote(session=session, page=note):
        # An edit made to the note's file outside Cowork, which no version holds yet, stays with its to-do.
        return None
    return note


def delete_todo(*, db_uri: str, owner: str, work_item_id: str) -> None:
    """Delete a to-do that never started: its row and the rows that belong to it, its note page and any saved list
    filter that names it. Then append ``work_item.deleted``; the to-do's earlier events stay.

    In a project with its own Library folder, the note's file is in the folder the person picked, so a first write
    gives back a file an earlier delete of the note left aside, at the path its marker records, and records where
    this delete moves the file to check it (``settle_and_mark_in_transaction``). The delete's write removes the file
    only while it still holds the capture's version, checked on the very file (``delete_page``): an edit made there
    after the check stays, with the to-do. After the delete's write fails, a third write clears the marker while
    no file sits under its hidden name (``clear_own_marker``). A crash leaves the marker for the sidecar's next
    start, which gives the file back.

    A note whose file the Save found keeps its file, even while the folder is away. The delete records its path
    so a later listing leaves it out.

    Where a page has no file (``pages_have_files``) there is no move to record, so the delete is one write.

    Raises ``WorkItemNotFound``, ``NotRemovable``, also for the file of a note Cowork made that the delete keeps that
    way or can't reach as the folder is away, or ``LibraryError`` with ``page_file_unwritable`` when the note's file
    can't be removed, which keeps everything."""
    marked = None
    try:
        if pages_have_files():
            with write_transaction(db_uri=db_uri) as session:
                note = _removable(session=session, row=_owned_row(session=session, owner_user_id=owner,
                                                                  work_item_id=work_item_id))
                if note is None:
                    raise NotRemovable
                note_id = note.page_id
                try:
                    marked = settle_and_mark_in_transaction(session=session, page=note, keep_file=False)
                except (OSError, PageLocationError) as error:
                    raise LibraryError("page_file_unwritable") from error
        with write_transaction(db_uri=db_uri) as session:
            row = _owned_row(session=session, owner_user_id=owner, work_item_id=work_item_id)
            note = _removable(session=session, row=row)
            if note is None:
                raise NotRemovable
            project_id = row.project_id
            # A saved list filter on the to-do would name a work item the store no longer holds.
            session.exec(update(AgentsViewRow).where(col(AgentsViewRow.work_item_id) == row.id).values(
                work_item_id=None,
            ))
            session.exec(delete(LibraryWorkItemFilterRow).where(col(LibraryWorkItemFilterRow.work_item_id) == row.id))
            # The comments, repositories and other child rows go with the row by their foreign keys.
            session.delete(row)
            session.flush()
            # The note's file goes last, after every refusal.
            delete_work_item_note_in_transaction(session=session, page=note, marked=marked)
            append_in_transaction(session=session, event=WorkItemDeleted(
                user_id=owner, project_id=project_id, work_item_id=work_item_id,
                data=WorkItemDeletedData(work_item_id=work_item_id),
            ))
    except Exception as error:
        if marked is not None:
            # The delete's write rolled back. Its marker clears while no file sits under its hidden name: the move
            # never happened, or put the file back under a visible name. A moved file still there keeps it.
            clear_own_marker(db_uri=db_uri, page_id=note_id, marked=marked)
        if isinstance(error, PageFileKept):
            raise NotRemovable from None
        raise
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
