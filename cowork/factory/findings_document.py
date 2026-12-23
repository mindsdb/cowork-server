"""The Library identity of a work item's shared findings document."""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from uuid import UUID, uuid5

from sqlalchemy import and_, func, tuple_
from sqlmodel import Session, col, select

from cowork.factory.dialect import contains_bytes
from cowork.factory.library_contracts import Anchor, LibraryPage
from cowork.factory.models import FactoryEventRow, FactorySessionRow, FactoryWorkItemMember, FactoryWorkItemRow, LibraryPageRow, PageBlobRow, PageVersionRow

# Work items have immutable, globally unique IDs. The same document can be located
# before its first write, and linking the item to a Linear issue never changes it.
_FINDINGS_NAMESPACE = UUID("39c1f185-d919-44db-abff-fb34602afbf1")


def findings_page_id(work_item_id: str, *, line_key: str | None = None, notes_page_id: str | None = None) -> str:
    # Replaying the integer-key migration assigns a fresh work item UUID. Its line_key marks those
    # rows and its note already has a stable page ID across replay of the same backup.
    identity = notes_page_id if line_key is not None and notes_page_id is not None else work_item_id
    return f"pg_{uuid5(_FINDINGS_NAMESPACE, identity).hex}"


def item_findings_id(*, session: Session, work_item_id: str) -> str:
    row = session.get(FactoryWorkItemRow, work_item_id)
    if row is None:
        return findings_page_id(work_item_id)
    return findings_page_id(row.id, line_key=row.line_key, notes_page_id=row.notes_page_id)


def shared_findings(page: LibraryPageRow | LibraryPage, *, session: Session) -> bool:
    return (page.work_item_id is not None and page.kind == "findings"
            and page.page_id == item_findings_id(session=session, work_item_id=page.work_item_id))


def latest_contributors(*, session: Session, page_ids: Sequence[str]) -> dict[str, tuple[str, dict, datetime]]:
    """Find each shared page's most recent member save. A later personal or Linear edit keeps its writer."""
    if not page_ids:
        return {}
    actor = col(PageVersionRow.actor)["id"].as_string()
    ranked = select(
        PageVersionRow.page_id, actor.label("writer"), PageVersionRow.created_at,
        func.row_number().over(partition_by=PageVersionRow.page_id, order_by=col(PageVersionRow.version).desc()).label("n"),
    ).join(LibraryPageRow, col(LibraryPageRow.page_id) == col(PageVersionRow.page_id)).join(
        FactoryWorkItemMember, and_(col(FactoryWorkItemMember.session_id) == actor,
                                    col(FactoryWorkItemMember.work_item_id) == col(LibraryPageRow.work_item_id)),
    ).where(col(PageVersionRow.page_id).in_(page_ids), col(PageVersionRow.actor)["kind"].as_string() == "session",
            col(PageVersionRow.restored_from).is_(None)).subquery()
    summaries = select(ranked.c.page_id, ranked.c.writer, FactorySessionRow.projection, ranked.c.created_at).join(
        LibraryPageRow, col(LibraryPageRow.page_id) == ranked.c.page_id,
    ).outerjoin(FactorySessionRow, and_(
        col(FactorySessionRow.session_id) == ranked.c.writer,
        col(FactorySessionRow.project_id) == col(LibraryPageRow.project_id),
        col(FactorySessionRow.user_id) == col(LibraryPageRow.owner_user_id),
    )).where(ranked.c.n == 1)
    return {page_id: (writer, projection or {}, saved_at) for page_id, writer, projection, saved_at in session.exec(summaries)}


def passage_writer(*, session: Session, page: LibraryPageRow, anchor: Anchor) -> str | None:
    """Identify the version that introduced the selected words in their uninterrupted run up to the anchor.

    An ambiguous passage has no single writer. Verify membership before making its author a delivery target.
    """
    versions = select(PageVersionRow.version, PageVersionRow.actor).where(
        PageVersionRow.page_id == page.page_id, PageVersionRow.version <= anchor.version,
    )
    body = session.exec(select(PageBlobRow.body).join(
        PageVersionRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
    ).where(PageVersionRow.page_id == page.page_id, PageVersionRow.version == anchor.version)).first()
    if body is None:
        return None
    quote = anchor.quote.encode()
    if not quote or quote not in body:
        return None
    if body.count(quote) > 1:
        # Use the saved surrounding text to distinguish equal passages. A single writer is required for delivery.
        quote = anchor.prefix.encode() + quote + (b"" if anchor.end_quote else anchor.suffix.encode())
        if body.count(quote) != 1:
            return None
    # Compare UTF-8 blobs inside the database so reading a passage doesn't load the whole document history.
    matching = contains_bytes(session, col(PageBlobRow.body), quote)
    if anchor.end_quote:
        matching = and_(matching, contains_bytes(session, col(PageBlobRow.body), anchor.end_quote.encode()))
    missing = select(func.max(PageVersionRow.version)).join(
        PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
    ).where(PageVersionRow.page_id == page.page_id, PageVersionRow.version <= anchor.version,
            ~matching).correlate(None).scalar_subquery()
    first = session.exec(versions.where(PageVersionRow.version > func.coalesce(missing, 0)).order_by(
        PageVersionRow.version,
    ).limit(1)).first()
    if first is None or first.actor.get("kind") != "session":
        return None
    return session.exec(select(FactoryWorkItemMember.session_id).where(
        FactoryWorkItemMember.work_item_id == page.work_item_id, FactoryWorkItemMember.session_id == first.actor["id"],
    )).first()


def findings_writer(*, session: Session, page: LibraryPageRow, anchors: Sequence[Anchor] = ()) -> str | None:
    if not shared_findings(page, session=session):
        return page.writer_session_id
    if anchors:
        unique = {(a.version, a.quote, a.end_quote, a.prefix, a.suffix): a for a in anchors}
        writers = {passage_writer(session=session, page=page, anchor=anchor) for anchor in unique.values()}
        return writers.pop() if len(writers) == 1 else None
    latest = latest_contributors(session=session, page_ids=[page.page_id]).get(page.page_id)
    return latest[0] if latest else None


def contributed_lines(*, previous: bytes, body: bytes) -> str:
    """The lines this version added or changed. Keep their spelling, order and repeated occurrences."""
    unchanged = Counter(previous.splitlines(keepends=True))
    additions = []
    for line in body.splitlines(keepends=True):
        if unchanged[line]:
            unchanged[line] -= 1
        else:
            additions.append(line)
    return b"".join(additions).decode("utf-8", "replace")


def session_report_summaries(*, session: Session, pages: Mapping[str, str]) -> dict[str, str]:
    """The latest attributed change for each session's selected shared report, in one query."""
    if not pages:
        return {}
    page_id = col(FactoryEventRow.data)["page_id"].as_string()
    summary = col(FactoryEventRow.data)["contribution_summary"].as_string()
    ranked = select(FactoryEventRow.session_id, summary.label("summary"), func.row_number().over(
        partition_by=FactoryEventRow.session_id, order_by=col(FactoryEventRow.seq).desc(),
    ).label("n")).join(LibraryPageRow, and_(
        col(LibraryPageRow.page_id) == page_id, col(LibraryPageRow.owner_user_id) == col(FactoryEventRow.user_id),
        col(LibraryPageRow.project_id) == col(FactoryEventRow.project_id),
    )).where(FactoryEventRow.kind == "report.written",
            tuple_(FactoryEventRow.session_id, page_id).in_(list(pages.items()))).subquery()
    return dict(session.exec(select(ranked.c.session_id, ranked.c.summary).where(
        ranked.c.n == 1, ranked.c.summary.is_not(None),
    )).all())
