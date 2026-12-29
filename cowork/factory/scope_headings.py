"""Give older findings pages today's headings at start.

The signed draft's section was "## Signed plan" and the first stage wrote under "### Plan". Cowork finds both by
their text, so a page that kept the old words would get a second section at its next sign-off.
"""

import logging
from datetime import UTC, datetime

from sqlmodel import col, select

from cowork.factory.findings_document import SCOPE_HEADINGS_RECEIPT, findings_page_id
from cowork.factory.library import LibraryError, _warn_and_go_on, rename_scope_headings
from cowork.factory.models import FactoryFindingsHandoff, FactoryWorkItemRow, LibraryPageRow
from cowork.factory.write_path import startup_sessions

logger = logging.getLogger(__name__)

_MESSAGE = "Could not rename a findings page's headings"
_EVENT = "factory_findings_scope_headings"


def rename_scope_headings_at_start(*, db_uri: str) -> None:
    """Run ``rename_scope_headings`` on each work item's findings page that has no receipt for it, archived ones
    included.

    Each page is one write. A page Cowork can't read is logged and keeps no receipt, so the next start or save tries
    it again and this start goes on. ``recover_pending_pages`` then publishes the files.
    """
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            shared = {
                findings_page_id(item_id, line_key=line_key, notes_page_id=note_id)
                for item_id, line_key, note_id in reader.exec(select(
                    FactoryWorkItemRow.id, FactoryWorkItemRow.line_key, FactoryWorkItemRow.notes_page_id,
                ))
            }
            done = select(FactoryFindingsHandoff.page_id).where(
                FactoryFindingsHandoff.handoff_id == SCOPE_HEADINGS_RECEIPT,
            )
            waiting = [page_id for page_id in reader.exec(select(LibraryPageRow.page_id).where(
                LibraryPageRow.kind == "findings", col(LibraryPageRow.page_id).not_in(done),
            ).order_by(LibraryPageRow.page_id)) if page_id in shared]
        for page_id in waiting:
            try:
                with _warn_and_go_on(message=_MESSAGE, event=_EVENT, page_id=page_id), writer.begin():
                    page = writer.get(LibraryPageRow, page_id)
                    if page is not None:
                        rename_scope_headings(session=writer, page=page, at=datetime.now(UTC))
            except (LibraryError, LookupError) as error:
                logger.warning(_MESSAGE, extra={
                    "event": _EVENT, "page_id": page_id, "error_class": type(error).__name__,
                    "reason": error.code if isinstance(error, LibraryError) else "no_stored_body",
                })
