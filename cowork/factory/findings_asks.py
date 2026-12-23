"""Keep one Inbox ask for each open question on a findings page.

Every version of a findings page goes through ``cowork.factory.library._save_version``,
which calls ``sync_page_asks_in_transaction`` in the same write. The sync reads
the head's "Needs your word" section (``cowork.factory.findings_section``) and
brings the page's asks in line with it: one open ``question`` ask per open
item, at most ``MAX_OPEN_ASKS`` a page, each at its item's line. A Library
question carries no harness, and its writer's end, turn end, relaunch and
restart leave it open (``cowork.factory.ask_broker.withdrawable`` and
``AskBroker.recover``). Only the window's answer route answers it
(``cowork.factory.library.answer_page_question_in_transaction``).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import NamedTuple
from uuid import uuid4

from sqlmodel import Session, col, select

from cowork.coding.redaction import sanitize
from cowork.factory.ask_broker import record_opening_in_transaction, withdraw_in_transaction
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, AnswerHistoryWithdrawal
from cowork.factory.findings_document import shared_findings
from cowork.factory.findings_section import NeedsYourWordItem, answer_line, read_needs_your_word
from cowork.factory.models import AskRow, LibraryPageRow

#: Items past this many open asks on one page show on the page only, until an ask closes.
MAX_OPEN_ASKS = 10

#: The page kind whose "Needs your word" section opens asks.
FINDINGS_KIND = "findings"

DROPPED_REASON = "A newer version of the page is available"
ANSWERED_ON_PAGE_REASON: AnswerHistoryWithdrawal = "answered on the page"
TRASHED_REASON = "The page was archived"

class CrossedAnswer(NamedTuple):
    """An Inbox answer that a writer's save based on an earlier version left out, to write back under its item."""
    item: NeedsYourWordItem
    ask: AskRow


class PageAskSync(NamedTuple):
    """What a sync left for the caller's write to finish."""
    #: The Inbox answers to write back under their items, as one more version by the user.
    crossed: list[CrossedAnswer]
    #: Whether the read model changed with no event: an ask kept at its item's new line.
    moved: bool


def _page_asks(*, session: Session, page: LibraryPageRow) -> list[AskRow]:
    """The page's questions in the order they opened, by the event stream's sequence rather than the clock, so
    the last one per key is its latest."""
    return list(session.exec(
        select(AskRow).where(
            AskRow.page_id == page.page_id, AskRow.user_id == page.owner_user_id, AskRow.project_id == page.project_id,
            AskRow.kind == "question",
        ).order_by(AskRow.opened_seq, AskRow.ask_id)
    ).all())


def _open_ask(*, session: Session, page: LibraryPageRow, item: NeedsYourWordItem, at: datetime, writer: str | None) -> None:
    # Bound and redact the question as the opening's display would, so the
    # display matches it and the ask stays answerable in the Inbox.
    text = sanitize(item.text)
    ask = Ask(
        ask_id=f"pq_{uuid4().hex}", kind="question", session_id=writer,
        work_item_id=page.work_item_id, harness=None, summary=text,
        questions=[AskQuestion(text=text)], answerable_in=["inbox"], opened_at=at,
        page_id=page.page_id, line=item.line, item_key=item.key,
    )
    record_opening_in_transaction(
        db=session, ask=ask, user_id=page.owner_user_id, project_id=page.project_id, source="sidecar",
    )


def same_question(ask: AskRow, item: NeedsYourWordItem) -> bool:
    """A key follows a moved question. It cannot transfer an answer to a different prompt."""
    return bool(ask.questions) and ask.questions[0].get("text") == sanitize(item.text)


def _crossed(*, latest: AskRow | None, crossing_base: int | None) -> bool:
    """Whether the save that dropped this item's answer line was based on a version before the version
    that last wrote the Inbox answer."""
    return (latest is not None and latest.state == "answered" and latest.answer_version is not None
            and latest.answer_text is not None and crossing_base is not None and crossing_base < latest.answer_version)


def sync_page_asks_in_transaction(
    *, session: Session, page: LibraryPageRow, markdown: str, crossing_base: int | None, contributor: str | None = None,
) -> PageAskSync:
    """Bring a findings page's asks in line with ``markdown``, its new head, in the caller's write.

    ``crossing_base`` is the base version of a writer's ``library_write`` or
    of the user's save from the editor, and None for every other version: a
    restored version, an outside edit, an answer's version or a Restore of
    an archived page. The result lists the Inbox answers such a save dropped although
    it was based on a version before them; the caller writes those back as a
    version by the user, and no ask opens for them.
    """
    if page.kind != FINDINGS_KIND or page.trashed_at is not None:
        return PageAskSync(crossed=[], moved=False)
    at = datetime.now(UTC)
    shared = shared_findings(page, session=session)
    items = {item.key: item for item in read_needs_your_word(markdown, shared=shared)}
    asks = _page_asks(session=session, page=page)
    latest: dict[str, AskRow] = {}
    for row in asks:
        if row.item_key is not None:
            latest[row.item_key] = row
    open_asks = 0
    moved = False
    kept: set[str] = set()
    for row in asks:
        if row.state != "open":
            continue
        item = items.get(row.item_key or "")
        if item is None or not same_question(row, item):
            withdraw_in_transaction(session=session, row=row, reason=DROPPED_REASON)
        elif item.answered:
            # Only the window's answer route answers the ask; any other answer line is no answer from the user.
            withdraw_in_transaction(session=session, row=row, reason=ANSWERED_ON_PAGE_REASON)
        else:
            if row.line != item.line:
                row.line = item.line
                session.add(row)
                moved = True
            kept.add(item.key)
            open_asks += 1
    crossed: list[CrossedAnswer] = []
    # The bytes the write-back may add before the page passes the size limit. An answer that doesn't fit reads as
    # dropped by a later version, so its item opens a new ask, and the writer's save still succeeds.
    room = LIBRARY_MAX_BODY_BYTES - len(markdown.encode("utf-8"))
    for item in items.values():
        if item.answered:
            continue
        if item.key in kept:
            continue
        previous = latest.get(item.key)
        if previous is not None and not same_question(previous, item):
            previous = None
        if _crossed(latest=previous, crossing_base=crossing_base):
            assert previous is not None and previous.answer_text is not None
            # The answer's line and its line break, CRLF at most.
            size = len(answer_line(previous.answer_text).encode("utf-8")) + 2
            if size <= room:
                room -= size
                crossed.append(CrossedAnswer(item=item, ask=previous))
                continue
        if open_asks < MAX_OPEN_ASKS:
            writer = page.writer_session_id
            if shared:
                # Keep the originating session through another contributor's save or a restore.
                writer = previous.session_id if previous is not None else contributor
            _open_ask(session=session, page=page, item=item, at=at, writer=writer)
            open_asks += 1
    page.open_asks = open_asks
    session.add(page)
    return PageAskSync(crossed=crossed, moved=moved)


def withdraw_page_asks_in_transaction(*, session: Session, page: LibraryPageRow) -> None:
    """Withdraw the page's open asks as it is archived. Restore opens them again from its head."""
    for row in session.exec(select(AskRow).where(
        AskRow.page_id == page.page_id, AskRow.user_id == page.owner_user_id, AskRow.project_id == page.project_id,
        AskRow.state == "open", col(AskRow.kind) == "question",
    )).all():
        withdraw_in_transaction(session=session, row=row, reason=TRASHED_REASON)
    page.open_asks = 0
    session.add(page)
