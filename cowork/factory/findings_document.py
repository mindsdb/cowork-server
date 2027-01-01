"""The Library identity of a work item's shared findings document."""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from uuid import UUID, uuid5

from markdown_it import MarkdownIt
from sqlalchemy import and_, func, tuple_
from sqlmodel import Session, col, select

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


_READER = MarkdownIt("commonmark").enable("strikethrough")


def _passage_sections(body: bytes) -> dict[tuple[str, str], tuple[str, dict[int, int]]]:
    """Index reader text and block starts once per version, including selections across paragraphs."""
    section = stage = ""
    blocks: dict[tuple[str, str], list[tuple[int, str]]] = {}
    heading = None
    for token in _READER.parse(body.decode("utf-8", "replace")):
        if token.type == "heading_open":
            heading = token.tag
            continue
        if token.type == "inline":
            text = "".join(
                " " if part.type in ("softbreak", "hardbreak") else part.content
                for part in token.children or () if part.type != "html_inline"
            )
        elif token.type in ("fence", "code_block"):
            text = token.content
        else:
            continue
        text = " ".join(text.split())
        # Before the first named section, the title can change without moving
        # an earlier writer's report. Keep it in the same index as the opening.
        if heading == "h2" or (heading == "h1" and section):
            section, stage = text, ""
        elif heading == "h1":
            stage = ""
        elif heading == "h3":
            stage = text
        heading = None
        if text and token.map:
            blocks.setdefault((section, stage), []).append((token.map[0] + 1, text))
    indexed = {}
    for key, parts in blocks.items():
        starts = {}
        offset = 0
        for line, text in parts:
            starts[line] = offset
            offset += len(text) + 1
        indexed[key] = (" ".join(text for _, text in parts), starts)
    return indexed


def _passages_writer(*, session: Session, page: LibraryPageRow, anchors: Sequence[Anchor]) -> str | None:
    """Trace the selected words back through uninterrupted saves. A mixed or ambiguous send has no single writer."""
    if not anchors or any(not a.quote or a.page_id != page.page_id or a.version > page.head_version for a in anchors):
        return None
    versions = select(PageVersionRow.version, PageVersionRow.actor, PageBlobRow.body).join(
        PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
    ).where(PageVersionRow.page_id == page.page_id, PageVersionRow.version <= max(a.version for a in anchors)).order_by(
        col(PageVersionRow.version).desc(),
    )
    active = dict(enumerate(anchors))
    targets: dict[int, tuple[str, str]] = {}
    opening_blocks: dict[int, str] = {}
    writers: list[str | None] = [None] * len(anchors)
    rows = session.exec(versions.execution_options(yield_per=1))
    try:
        for version, actor, body in rows:
            sections = _passage_sections(body)
            for index, anchor in list(active.items()):
                if version > anchor.version:
                    continue
                if version == anchor.version:
                    target = next((key for key, (_, starts) in sections.items() if anchor.block_line in starts), None)
                    if target is None:
                        return None
                    targets[index] = target
                if index not in targets:
                    return None
                text, starts = sections.get(targets[index], ("", {}))
                start = text.find(anchor.quote)
                end = start + len(anchor.quote)
                if start < 0 or (anchor.end_quote and text.find(anchor.end_quote, end) < 0):
                    del active[index]
                    continue
                if text.find(anchor.quote, start + 1) >= 0:
                    return None
                if targets[index] == ("", ""):
                    # A new summary can reuse a few words from the old one. Follow only intact blocks.
                    if anchor.end_quote:
                        end = text.index(anchor.end_quote, end) + len(anchor.end_quote)
                    left = max(offset for offset in starts.values() if offset <= start)
                    right = next((offset - 1 for offset in starts.values() if offset >= end), len(text))
                    block = text[left:right]
                    if opening_blocks.setdefault(index, block) != block:
                        del active[index]
                        continue
                if version == anchor.version:
                    line = max(line for line, offset in starts.items() if offset <= start)
                    if line != anchor.block_line:
                        return None
                writers[index] = actor.get("id") if actor.get("kind") == "session" else None
            if not active:
                break
    finally:
        rows.close()
    writer = writers[0]
    if writer is None or any(other != writer for other in writers):
        return None
    return session.exec(select(FactoryWorkItemMember.session_id).where(
        FactoryWorkItemMember.work_item_id == page.work_item_id, FactoryWorkItemMember.session_id == writer,
    )).first()


def passage_writer(*, session: Session, page: LibraryPageRow, anchor: Anchor) -> str | None:
    return _passages_writer(session=session, page=page, anchors=[anchor])


def findings_writer(*, session: Session, page: LibraryPageRow, anchors: Sequence[Anchor] = ()) -> str | None:
    if not shared_findings(page, session=session):
        return page.writer_session_id
    if anchors:
        return _passages_writer(session=session, page=page, anchors=anchors)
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
