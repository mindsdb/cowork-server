"""Apply a Library selection in one transaction and undo only its surviving changes."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID

from pydantic import AwareDatetime, BaseModel
from sqlalchemy import delete, insert
from sqlmodel import Session, col, select

from cowork.factory.library import (
    LibraryError,
    LibraryRoots,
    change_read_state,
    library_roots,
    move_to_trash,
    publish_pending_page,
    take_out_of_trash,
)
from cowork.factory.library_action_contracts import LibraryActionRequest, LibraryActionResult
from cowork.factory.library_contracts import reminder_timestamp
from cowork.factory.library_watcher import refresh_watch_targets
from cowork.factory.models import LibraryActionKey, LibraryActionReceipt, LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import write_transaction

# Toasts and retried submissions can use the same receipt again after a sidecar restart.
RECEIPT_RETENTION = timedelta(days=1)


class _PageChange(BaseModel):
    page_id: str
    head_version: int
    previous_until: AwareDatetime | None = None
    previous_reminder_action: str | None = None
    previous_read_at: AwareDatetime | None = None


def _selected_pages(*, session: Session, owner: str, project: str, ids: list[str]) -> dict[str, LibraryPageRow]:
    pages = {}
    # Stay below SQLite's variable limit for a large selection.
    for offset in range(0, len(ids), 500):
        query = select(LibraryPageRow).where(
            LibraryPageRow.owner_user_id == owner, LibraryPageRow.project_id == project,
            col(LibraryPageRow.page_id).in_(ids[offset:offset + 500]),
        )
        pages.update((page.page_id, page) for page in session.exec(query))
    return pages


def _apply(
    *, session: Session, page: LibraryPageRow, request: LibraryActionRequest, opened_version: int, at: datetime,
) -> _PageChange | None:
    change = _PageChange(page_id=page.page_id, head_version=page.head_version)
    if request.action == "mark_read":
        return change if change_read_state(page=page, opened_version=opened_version, at=at) else None
    if request.action == "trash":
        return change if move_to_trash(session=session, page=page, at=at) else None

    previous = page.remind_later
    reminder = {"until": reminder_timestamp(at=request.until)} if request.until is not None else None
    if reminder == previous:
        return None
    if previous is not None:
        change.previous_until = datetime.fromisoformat(previous["until"])
    change.previous_read_at = page.read_at
    change.previous_reminder_action = page.reminder_action_id
    page.remind_later = reminder
    page.reminder_action_id = str(request.request_id)
    if request.action == "remind_now":
        page.read_at = None
    return change


def apply_action(*, db_uri: str, owner: str, request: LibraryActionRequest) -> LibraryActionResult:
    request_id = str(request.request_id)
    fingerprint = sha256(request.model_dump_json().encode()).hexdigest()
    ids = [selection.page_id for selection in request.pages]
    with write_transaction(db_uri=db_uri) as session:
        at = datetime.now(UTC)
        existing = session.get(LibraryActionReceipt, (owner, request_id))
        if existing is not None:
            if existing.created_at <= at - RECEIPT_RETENTION:
                raise LibraryError("action_expired")
            if existing.fingerprint != fingerprint:
                raise LibraryError("request_conflict")
            return LibraryActionResult(
                action_id=request.request_id, changed_page_ids=[change["page_id"] for change in existing.changes],
            )
        if session.get(LibraryActionKey, (owner, request_id)) is not None:
            raise LibraryError("action_expired")
        if request.until is not None and request.until <= at:
            raise LibraryError("reminder_in_past")
        pages = _selected_pages(session=session, owner=owner, project=request.project_id, ids=ids)
        if len(pages) != len(ids):
            raise LibraryError("not_found")
        changes = []
        for selection in request.pages:
            page = pages[selection.page_id]
            if page.trashed_at is not None:
                continue
            change = _apply(session=session, page=page, request=request, opened_version=selection.head_version, at=at)
            if change is not None:
                changes.append(change)
        # Keep expired IDs across restarts. Retrying a compacted Trash receipt
        # must never start a second Trash operation on a restored page.
        expired = (
            LibraryActionReceipt.owner_user_id == owner,
            col(LibraryActionReceipt.created_at) <= at - RECEIPT_RETENTION,
        )
        keys = select(
            LibraryActionReceipt.owner_user_id, LibraryActionReceipt.request_id, LibraryActionReceipt.project_id,
        ).where(*expired)
        session.execute(insert(LibraryActionKey).from_select(("owner_user_id", "request_id", "project_id"), keys))
        session.execute(delete(LibraryActionReceipt).where(*expired))
        session.add(LibraryActionReceipt(
            owner_user_id=owner, request_id=request_id, project_id=request.project_id, action=request.action,
            fingerprint=fingerprint, created_at=at, changes=[change.model_dump(mode="json") for change in changes],
        ))
    if changes:
        if request.action == "trash":
            refresh_watch_targets(db_uri=db_uri)
        notifier_for(db_uri=db_uri).publish()
        notifier_for(db_uri=db_uri).publish_state_change()
    return LibraryActionResult(action_id=request.request_id, changed_page_ids=[change.page_id for change in changes])


def _undo(
    *, session: Session, db_uri: str, roots: LibraryRoots, page: LibraryPageRow, change: _PageChange,
    receipt: LibraryActionReceipt, now: datetime,
) -> bool:
    if receipt.action == "trash":
        if page.trashed_at != receipt.created_at:
            return False
        take_out_of_trash(session=session, db_uri=db_uri, roots=roots, page=page)
        return True
    if page.trashed_at is not None:
        return False
    same_version = page.head_version == change.head_version
    if receipt.action == "mark_read":
        if page.read_at != receipt.created_at:
            return False
        page.read_at = None
        return True

    if page.reminder_action_id != receipt.request_id:
        return False
    # A previous reminder may have fallen due during the toast. Returning an
    # overdue page leaves it unread; a user who read it since keeps that mark.
    if change.previous_until is not None and change.previous_until <= now:
        page.remind_later = None
        page.reminder_action_id = None
        if same_version and page.read_at == change.previous_read_at:
            page.read_at = None
    else:
        page.remind_later = {"until": reminder_timestamp(at=change.previous_until)} if change.previous_until else None
        page.reminder_action_id = change.previous_reminder_action
        if receipt.action == "remind_now" and same_version and page.read_at is None:
            page.read_at = change.previous_read_at
    return True


def undo_action(*, db_uri: str, owner: str, project: str, action_id: UUID) -> LibraryActionResult:
    pending = []
    with write_transaction(db_uri=db_uri) as session:
        receipt = session.get(LibraryActionReceipt, (owner, str(action_id)))
        if receipt is None:
            key = session.get(LibraryActionKey, (owner, str(action_id)))
            if key is not None and key.project_id == project:
                raise LibraryError("action_expired")
            raise LibraryError("not_found")
        if receipt.project_id != project:
            raise LibraryError("not_found")
        now = datetime.now(UTC)
        if receipt.created_at <= now - RECEIPT_RETENTION:
            raise LibraryError("action_expired")
        if receipt.undone_page_ids is not None:
            return LibraryActionResult(action_id=action_id, changed_page_ids=receipt.undone_page_ids)
        changes = [_PageChange.model_validate(stored) for stored in receipt.changes]
        pages = _selected_pages(session=session, owner=owner, project=project, ids=[change.page_id for change in changes])
        # The Library folders, read once for every page an Undo of an Archive lists again.
        roots = library_roots(session=session, db_uri=db_uri)
        restored = []
        for change in changes:
            page = pages.get(change.page_id)
            if page is not None and _undo(
                session=session, db_uri=db_uri, roots=roots, page=page, change=change, receipt=receipt, now=now,
            ):
                restored.append(page.page_id)
                if receipt.action == "trash" and page.pending_version is not None:
                    pending.append(page.page_id)
        receipt.undone_page_ids = restored
    if restored:
        if receipt.action == "trash":
            refresh_watch_targets(db_uri=db_uri)
        notifier_for(db_uri=db_uri).publish()
        notifier_for(db_uri=db_uri).publish_state_change()
    for page_id in pending:
        publish_pending_page(db_uri=db_uri, page_id=page_id)
    return LibraryActionResult(action_id=action_id, changed_page_ids=restored)
