"""Give the pages of each work item from an earlier build their present form, once, at start.

That build added a signed plan to the text the work item's page already held, and quoted it under Signed plan on the
Findings. The conversion makes the plan the User story's whole text, as its sign-off saves it now
(``library.save_signed_user_story``). It moves the text around the plan to the Findings, under Earlier description, and
puts one line that names the version in place of the quote. A plan or a quote the user edited stays as it is.

Every text it takes off a page stays in that page's versions, and it writes nothing to Linear.
"""

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import NamedTuple

from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, select

from cowork.db.migration_backup import failure_reason
from cowork.factory import library
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.dialect import bound_db_uri
from cowork.factory.findings_document import findings_page_id
from cowork.factory.findings_section import _LEADING_BLANK_LINES, _appended_text, sections, unclosed_block_end
from cowork.factory.findings_stages import EARLIER_DESCRIPTION, demoted, section_text, with_section
from cowork.factory.handoffs import stage_names
from cowork.factory.library_contracts import PageActor
from cowork.factory.models import (
    AskRow, FactoryFindingsHandoff, FactoryWorkItemRow, FindingsSyncRow, LibraryPageRow, PageBlobRow, PageVersionRow,
)
from cowork.factory.user_story import newest_plan_sign_off, plan_sign_offs
from cowork.factory.user_story_text import state_lines
from cowork.factory.write_path import startup_sessions

logger = logging.getLogger(__name__)

_COWORK = PageActor(kind="auto", id=None)


class _Earlier(NamedTuple):
    """What the User story held around the signed plan."""

    #: That text without the plan, or an empty text when the page held the plan alone.
    text: str
    #: The version of the User story that holds it with the plan, as the page stood.
    version: int
    #: Whether someone other than the user may have written it, so an agent reads it as reference data.
    untrusted: bool


def convert_work_items_at_start(*, db_uri: str) -> None:
    """Convert each work item that has no receipt yet (``library.USER_STORY_CONVERTED``), each in a write of its own
    that holds both pages' versions and the receipt. The caller publishes the pages after (``recover_pending_pages``).

    A work item whose write fails keeps both pages as they were and no receipt, so the next start tries it again, and
    the start goes on. While another process holds the writer, the rest wait for the next start too."""
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            converted = set(reader.exec(select(FactoryFindingsHandoff.page_id).where(
                FactoryFindingsHandoff.handoff_id == library.USER_STORY_CONVERTED,
            )))
            items = reader.exec(select(FactoryWorkItemRow.id, FactoryWorkItemRow.notes_page_id).where(
                FactoryWorkItemRow.item_type == "work_item",
            )).all()
        for item_id, story_id in items:
            if library.converted_receipt_page(work_item_id=item_id, notes_page_id=story_id) in converted:
                continue
            try:
                with writer.begin():
                    _convert(session=writer, item_id=item_id)
            except Exception as error:
                # Any error, since one work item's page must never keep Cowork from starting.
                cause = (error.orig or error) if isinstance(error, OperationalError) else error
                logger.warning("Could not convert a work item's pages, so the next start tries again", extra={
                    "event": "factory_user_story_unconverted", "work_item_id": item_id,
                    "error_class": type(error).__name__,
                    "reason": error.code if isinstance(error, library.LibraryError) else failure_reason(error=cause),
                })
                if isinstance(error, OperationalError) and library._sqlite_busy(error=error):
                    return


def _convert(*, session: Session, item_id: str) -> None:
    """Convert one work item's pages in the caller's write. An open conflict with Linear, or a page whose file can't
    be read, raises, so that write changes nothing. A page whose file the user deleted or moved gets its new version
    and no file."""
    item = session.get(FactoryWorkItemRow, item_id)
    if item is None or item.item_type != "work_item":
        return
    findings = _findings(session=session, item=item)
    story = None if item.notes_page_id is None else library._own_user_story(
        session=session, owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
        page_id=item.notes_page_id,
    )
    pages = [page for page in (story, findings) if page is not None]
    syncs = session.exec(select(FindingsSyncRow).where(
        col(FindingsSyncRow.page_id).in_([page.page_id for page in pages]), col(FindingsSyncRow.enabled).is_(True),
    )).all()
    if any(sync.conflict_version is not None for sync in syncs):
        raise library.LibraryError("sync_conflict")
    roots = library.library_roots(session=session, db_uri=bound_db_uri(session))
    if library._own_folder_is_away(roots=roots, project_id=item.project_id):
        # The files there may hold an edit that no version has yet.
        raise library.LibraryError("page_file_unreadable")
    at = datetime.now(UTC)
    without_file = []
    for page in pages:
        file = library._keep_outside_edit_before_save(session=session, page=page, at=at)
        # The call refuses a link and a file it can't keep, so a body that isn't bytes means no file at the page's path.
        # A page whose write still waits has no file yet, and this start writes it.
        if not isinstance(file.body, bytes) and page.pending_version is None:
            without_file.append(page)
    updated = [(page, page.updated_at) for page in pages]

    for sync in syncs:
        if story is not None and sync.page_id == story.page_id:
            # The user approved an upload of the text the page held before, and an upload sends each later version by
            # itself. From now on a sign-off replaces that whole text and agents change the page, so the upload stops
            # for every work item, also for one whose text stays as it is here.
            sync.enabled, sync.last_error = False, None
    signed = newest_plan_sign_off(session=session, item=item)
    if story is not None and signed is not None:
        earlier = _keep_the_plan_alone(session=session, story=story, signed=signed, at=at)
        head = library._markdown(body=library._head_body(session=session, page=findings))
        markdown = _with_plan_named(session=session, item=item, findings=findings, markdown=head, story=story)
        if earlier is not None and earlier.text:
            synced = any(sync.page_id == findings.page_id for sync in syncs)
            markdown = _with_earlier_description(
                markdown=markdown, earlier=earlier, stages=tuple(stage_names(item).values()),
                text_stays=synced or earlier.untrusted,
            )
        if markdown != head:
            library._save_version(
                session=session, page=findings, body=library._body_bytes(markdown=markdown), actor=_COWORK,
                base_version=findings.head_version, at=at, summary="Updated from the User story",
            )
    for page, updated_at in updated:
        # Cowork's own change moves no page up a list.
        page.updated_at = updated_at
    for page in without_file:
        # The user deleted or moved the file, so the new version waits for their "Restore file" and not for the publish.
        page.pending_version = None
    library.record_converted(session=session, item=item)


def _findings(*, session: Session, item: FactoryWorkItemRow) -> LibraryPageRow:
    """The work item's Findings, an archived page included, which ``library.ensure_findings_page`` refuses."""
    page = session.get(LibraryPageRow, findings_page_id(
        item.id, line_key=item.line_key, notes_page_id=item.notes_page_id,
    ))
    if page is None or (page.owner_user_id, page.project_id, page.work_item_id, page.kind) != (
        item.owner_user_id, item.project_id, item.id, "findings",
    ):
        raise library.LibraryError("not_found")
    return page


def _signed_version(*, session: Session, story: LibraryPageRow, signed: AskRow) -> int | None:
    """The version of the User story that this sign-off's own save made, or None for a plan an earlier build signed."""
    return session.exec(select(PageVersionRow.version).where(
        PageVersionRow.page_id == story.page_id, PageVersionRow.save_id == signed.ask_id,
    )).first()


def _as_the_earlier_build_added_it(plan: str) -> str:
    """The signed ``plan`` as the earlier build added it to the page: without the blank lines it starts with, and with
    an open code fence or comment closed at the margin. That build read a fence right after a list mark as text."""
    text = _LEADING_BLANK_LINES.sub("", plan)
    end = unclosed_block_end(text, in_items=False)
    return text if end is None else text + ("" if text.endswith(("\n", "\r")) else "\n") + end.strip()


def _keep_the_plan_alone(*, session: Session, story: LibraryPageRow, signed: AskRow, at: datetime) -> _Earlier | None:
    """Save the signed plan as the User story's whole text, under its sign-off's id, which makes that version the
    signed one, and answer what stood around it.

    None, with nothing saved, for a page that doesn't hold the plan just as the earlier build added it, such as one
    the user edited, and for a plan whose sign-off saved it alone, where the user wrote the text around it since."""
    draft = _as_the_earlier_build_added_it(signed.summary)
    if not draft.strip() or _signed_version(session=session, story=story, signed=signed) is not None:
        return None
    head = library._markdown(body=library._head_body(session=session, page=story))
    span = library._draft_span(head=head, draft=draft)
    if span is None:
        return None
    start, end = span
    # Each part closes a code fence or a comment it leaves open, so the first never takes in the second.
    around = (_appended_text(markdown=part.rstrip()) for part in (head[:start].removeprefix("\ufeff"), head[end:]))
    earlier = _Earlier(
        text="\n\n".join(part for part in around if part), version=story.head_version,
        untrusted=library._outside_edit_in_own_folder_in_transaction(
            session=session, page=story, version=story.head_version,
        ),
    )
    library._save_version(
        session=session, page=story, body=library._body_bytes(markdown=signed.summary), actor=_COWORK,
        base_version=story.head_version, at=at, summary="Kept the signed plan alone", save_id=signed.ask_id,
        agent_state_lines=len(state_lines(signed.summary)),
    )
    return earlier


def _version_that_holds(*, session: Session, story: LibraryPageRow, draft: str) -> int | None:
    """The newest version of the User story that holds ``draft`` as an earlier build added it, or None."""
    versions = select(PageVersionRow.version, PageBlobRow.body).join(
        PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
    ).where(PageVersionRow.page_id == story.page_id).order_by(col(PageVersionRow.version).desc())
    with session.exec(versions.execution_options(yield_per=1)) as rows:
        return next((version for version, body in rows
                     if library._draft_span(head=library._markdown(body=body), draft=draft) is not None), None)


def _with_plan_named(
    *, session: Session, item: FactoryWorkItemRow, findings: LibraryPageRow, markdown: str, story: LibraryPageRow,
) -> str:
    """The Findings with one line in place of the plan's quote, which names the version of the User story that holds
    that plan and so stays true after a later sign-off. A quote the user edited stays, and so does one of a plan that
    no version holds."""
    span = library._untouched_signed_block(session=session, page=findings, body=markdown)
    if span is None:
        return markdown
    start, end = span
    quote = markdown[start:end].splitlines()
    # The quoted plan isn't the newest one when the user signed another before the work item was converted.
    signed = next((sign_off for sign_off in session.exec(plan_sign_offs(item=item)).all()
                   if ["> " + line for line in sign_off.summary.splitlines()] == quote), None)
    if signed is None:
        return markdown
    version = _signed_version(session=session, story=story, signed=signed) or _version_that_holds(
        session=session, story=story, draft=_as_the_earlier_build_added_it(signed.summary),
    )
    if version is None:
        return markdown
    return f"{markdown[:start]}Version {version} of the User story holds the plan that was quoted here.{markdown[end:]}"


def _with_earlier_description(*, markdown: str, earlier: _Earlier, stages: Sequence[str], text_stays: bool) -> str:
    """The Findings with what stood around the plan under Earlier description, below any text the user has there. Its
    headings move down, so none of them starts a section of the page or opens an ask.

    One line that names the version stands in for the text when ``text_stays``: when the page goes to Linear by
    itself, and when an agent couldn't tell on the Findings that someone else may have written it. So it does for a
    text that would take the page past its size limit or still start a section there."""
    kept = _appended_text(markdown=section_text(markdown, title=EARLIER_DESCRIPTION))

    def added(text: str) -> str:
        return with_section(markdown, title=EARLIER_DESCRIPTION, stages=stages,
                            text=f"{kept}\n\n{text}" if kept else text)

    if not text_stays:
        moved = added(demoted(earlier.text))
        if len(moved.encode("utf-8")) <= LIBRARY_MAX_BODY_BYTES and _other_sections(moved) == _other_sections(markdown):
            return moved
    return added(f"The earlier description is version {earlier.version} of the User story.")


def _other_sections(markdown: str) -> list[str]:
    return [name for name, _ in sections(markdown=markdown) if name != f"## {EARLIER_DESCRIPTION}"]
