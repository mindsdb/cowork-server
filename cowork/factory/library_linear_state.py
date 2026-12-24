"""A Library page's sync with Linear as its stored rows tell it, with no read of Linear or of a connection."""

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from itertools import batched
from typing import NamedTuple

from sqlalchemy.orm import load_only
from sqlmodel import Session, col, select

from cowork.factory.library_contracts import PageLinearState, PageLinearSync
from cowork.factory.library_linear_contracts import ApprovedUpload
from cowork.factory.models import FindingsSyncRow, LibraryPageRow

#: How many pages one query of their rows names, to stay below SQLite's variable limit.
_PAGES_PER_READ = 500
_NEVER = datetime.min.replace(tzinfo=UTC)


class Ticket(NamedTuple):
    """The Linear ticket a work item names now, where its findings document goes."""

    project_id: str
    url: str

    def is_destination_of(self, row: FindingsSyncRow) -> bool:
        return row.destination["project_id"] == self.project_id and row.destination.get("ticket_url") == self.url


def is_refused(row: FindingsSyncRow) -> bool:
    """Whether the approval ended before its first transfer, because the page changed first."""
    return not row.enabled and row.last_error == "preview_changed"


def sync_name(row: FindingsSyncRow, *, head_version: int) -> PageLinearState:
    if is_refused(row):
        return "needs_consent"
    if not row.enabled:
        return "stopped"
    if row.last_error:
        return "unavailable"
    if row.conflict_version is not None:
        return "conflict"
    if row.common_version == head_version and row.pending_version is None:
        return "synced"
    return "pending"


def failed_image(row: FindingsSyncRow) -> str | None:
    # The row keeps the image of its last failure after a later sync clears the error.
    return row.error_image if row.last_error else None


def _approval(row: FindingsSyncRow) -> ApprovedUpload | None:
    return ApprovedUpload.model_validate(row.first_upload) if row.first_upload is not None else None


def _reserved(row: FindingsSyncRow) -> bool:
    """Whether the sync ever sent a document. One that Linear hasn't answered for has only the versions sent."""
    if row.document_url is not None or row.pending_version is not None:
        return True
    approval = _approval(row)
    return approval is not None and bool(approval.unanswered)


def _approved_last(row: FindingsSyncRow) -> tuple[datetime, datetime]:
    """Order rows by approval, since the row that synced last isn't always the one the person stopped last.

    A row approved before approvals kept their time counts as the oldest. SQLite and PostgreSQL order a missing time
    differently, so no query does this."""
    approval = _approval(row)
    return (approval and approval.approved_at) or _NEVER, row.last_synced_at or _NEVER


def _stopped(rows: Iterable[FindingsSyncRow]) -> FindingsSyncRow | None:
    """The stopped sync approved last. A sync that ended before it reserved a document put nothing in Linear, so it
    doesn't count."""
    stopped = [row for row in rows if not row.enabled and _reserved(row)]
    return max(stopped, key=_approved_last, default=None)


def _running(rows: Iterable[FindingsSyncRow]) -> FindingsSyncRow | None:
    return next((row for row in rows if row.enabled), None)


def findings_row(rows: Iterable[FindingsSyncRow]) -> FindingsSyncRow | None:
    """The row that speaks for a findings document, of the rows its present ticket allows."""
    rows = list(rows)
    return _running(rows) or _stopped(rows)


def upload_row(rows: Iterable[FindingsSyncRow]) -> FindingsSyncRow | None:
    """The row that speaks for an ordinary page: its running sync, a refused approval, or a stopped sync."""
    # Only an upload's destination has a kind. A findings document's row stays with a page that is no longer one.
    uploads = [row for row in rows if "kind" in row.destination]
    return _running(uploads) or next(filter(is_refused, uploads), None) or _stopped(uploads)


def page_syncs(*, session: Session, pages: Iterable[LibraryPageRow],
               findings: Mapping[str, Ticket | None]) -> dict[str, PageLinearSync]:
    """What the Library list shows of each linked page's sync. ``findings`` holds each findings document's ticket."""
    listed = {page.page_id: page.head_version for page in pages if page.trashed_at is None}
    stored: dict[str, list[FindingsSyncRow]] = {}
    for page_ids in batched(listed, _PAGES_PER_READ):
        # The image records can be long, and the list needs none of them.
        for row in session.exec(select(FindingsSyncRow).where(col(FindingsSyncRow.page_id).in_(page_ids)).options(
            load_only(
                FindingsSyncRow.destination, FindingsSyncRow.enabled, FindingsSyncRow.common_version,
                FindingsSyncRow.last_synced_at, FindingsSyncRow.pending_version, FindingsSyncRow.conflict_version,
                FindingsSyncRow.document_url, FindingsSyncRow.last_error, FindingsSyncRow.error_image,
                FindingsSyncRow.first_upload, raiseload=True,
            ),
        )):
            stored.setdefault(row.page_id, []).append(row)
    syncs = {}
    for page_id, rows in stored.items():
        if page_id not in findings:
            row = upload_row(rows)
        elif (ticket := findings[page_id]) is not None:
            row = findings_row(row for row in rows if row.enabled or ticket.is_destination_of(row))
        else:
            row = None
        if row is not None:
            syncs[page_id] = PageLinearSync(
                state=sync_name(row, head_version=listed[page_id]), last_synced_at=row.last_synced_at,
                error=row.last_error, error_image=failed_image(row),
            )
    return syncs
