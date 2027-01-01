"""A Library page's local margin conversations.

The reader alone matches rendered text. Each of its writes names the head
it matched and the revision of the conversation it showed. The send owns its
delivery and the agent's answer, including late answers and queue edits.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import or_
from sqlmodel import Session, col, select

from cowork.factory import tray
from cowork.factory.findings_document import findings_writer
from cowork.factory.contract import TRAY_LINE_MAX, TRAY_NOTE_MAX_CHARS
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.library_contracts import ANCHOR_QUOTE_PART, Anchor
from cowork.factory.models import LibraryPageRow, LibraryThreadReplyRow, LibraryThreadRow, LibraryTraySendRow
from cowork.factory.notifier import notifier_for
from cowork.factory.tray_contracts import TRAY_OPEN_STATES, TrayReason, TrayRecipient
from cowork.factory.tray_joins import send_changed
from cowork.factory.tray_message import typed_note
from cowork.factory.write_path import read_transaction, write_transaction


# The Library reader in cowork mirrors these bodies and responses in library/threadModel.ts.
class ThreadCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    anchor: Anchor
    text: str = Field(min_length=1, max_length=TRAY_NOTE_MAX_CHARS)


class ThreadChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["resolve", "reopen", "reanchor", "orphan", "move"]
    revision: int = Field(ge=1, strict=True)
    version: int = Field(ge=1, strict=True)
    anchor: Anchor | None = None
    line: int | None = Field(default=None, strict=True, ge=1, le=TRAY_LINE_MAX)

    @model_validator(mode="after")
    def _selection(self) -> Self:
        if (self.action == "reanchor") != (self.anchor is not None):
            raise ValueError("Only re-anchoring takes a new selection")
        if (self.action == "move") != (self.line is not None):
            raise ValueError("Only a matched passage takes a line")
        return self


class ThreadEntry(BaseModel):
    author: str
    text: str
    created_at: AwareDatetime
    send_id: str | None


class ReturnedDelivery(BaseModel):
    send_id: str
    request_id: str | None
    reason: TrayReason
    agent_name: str


class LibraryThread(BaseModel):
    thread_id: str
    page_id: str
    anchor: Anchor
    matched_version: int
    matched_line: int
    state: Literal["open", "orphaned", "resolved"]
    revision: int
    to: TrayRecipient
    entries: list[ThreadEntry]
    send_ids: list[str]
    returned: list[ReturnedDelivery]
    resolve_wait: Literal["sending", "queued"] | None


def _check_head(*, page: LibraryPageRow, version: int) -> None:
    if version != page.head_version:
        raise tray.TrayError(code="stale_passage")


def _check_anchor(*, page: LibraryPageRow, anchor: Anchor) -> None:
    tray._require_utf8(texts=(anchor.quote, anchor.end_quote, anchor.prefix, anchor.suffix))
    if (
        anchor.page_id != page.page_id or anchor.block_line > TRAY_LINE_MAX or not typed_note(note=anchor.quote)
        or (anchor.end_quote is not None and len(anchor.quote) > ANCHOR_QUOTE_PART)
    ):
        raise tray.TrayError(code="invalid_argument")
    _check_head(page=page, version=anchor.version)


@dataclass
class _Conversation:
    row: LibraryThreadRow
    sends: list[LibraryTraySendRow] = field(default_factory=list)
    entries: list[ThreadEntry] = field(default_factory=list)
    returned: list[ReturnedDelivery] = field(default_factory=list)
    picked_recipient: TrayRecipient | None = None
    last_answer_at: datetime | None = None
    last_answer_from: TrayRecipient | None = None

    def add_send(self, *, send: LibraryTraySendRow, text: str, request_id: str | None) -> None:
        # The user may send the local comment itself as the first Reply.
        if text and not self.sends and text == self.row.comment:
            self.entries[0].send_id = send.send_id
        elif text:
            self.entries.append(ThreadEntry(author="user", text=text, created_at=send.created_at, send_id=send.send_id))
        self.sends.append(send)
        # A removed reply stays in this conversation even when Sent omits the returned delivery.
        if send.state == "returned":
            self.returned.append(ReturnedDelivery(
                send_id=send.send_id, request_id=request_id, reason=send.reason, agent_name=send.agent_name,
            ))
        reply_at = send.reply_at or send.answered_at
        if send.reply and reply_at is not None:
            if self.last_answer_at is None or reply_at >= self.last_answer_at:
                self.last_answer_at, self.last_answer_from = reply_at, send.recipient_kind
            self.entries.append(ThreadEntry(
                author=send.agent_name, text=send.reply, created_at=reply_at, send_id=send.send_id,
            ))

    def resolved_count(self) -> int:
        return sum(send.state == "resolved" for send in self.sends)

    def state(self) -> str:
        # A resolution through Sent closes the conversation too, once no send still needs an answer.
        if self.resolved_count() > self.row.resolved_at_reopen and not any(
            send.state in TRAY_OPEN_STATES for send in self.sends
        ):
            return "resolved"
        return self.row.state

    def wait(self) -> Literal["sending", "queued"] | None:
        waiting = {tray.resolve_wait(send=send) for send in self.sends}
        if "sending" in waiting:
            return "sending"
        if "queued" in waiting:
            return "queued"
        return None

    def view(self, *, session: Session, page: LibraryPageRow) -> LibraryThread:
        anchor = Anchor.model_validate(self.row.anchor)
        recipient = self.picked_recipient
        if recipient is None and self.sends and self.row.thread_id.startswith("snd_"):
            recipient = self.last_answer_from or self.sends[0].recipient_kind
        if recipient is None:
            recipient = self.sends[-1].recipient_kind if self.sends else "writer"
        return LibraryThread(
            thread_id=self.row.thread_id, page_id=page.page_id, anchor=anchor,
            matched_version=self.row.matched_version or anchor.version,
            matched_line=self.row.matched_line or anchor.block_line,
            state=self.state(), revision=self.row.revision, to=recipient if findings_writer(session=session, page=page, anchors=[anchor]) else "coordinator",
            entries=sorted(self.entries, key=lambda entry: entry.created_at),
            send_ids=[send.send_id for send in self.sends], resolve_wait=self.wait(),
            returned=self.returned,
        )


def _conversations(
    *, session: Session, page: LibraryPageRow, thread_id: str | None = None,
) -> dict[str, _Conversation]:
    """Group both kinds in two page queries and a batch of their sent passages.

    Old and new tray sends use the first passage as their anchor until the reader
    changes the thread. A later reply's send never becomes a second thread.
    """
    rows = select(LibraryThreadRow).where(
        LibraryThreadRow.page_id == page.page_id, LibraryThreadRow.owner_user_id == page.owner_user_id,
    )
    deliveries = select(LibraryTraySendRow, LibraryThreadReplyRow).outerjoin(
        LibraryThreadReplyRow, col(LibraryThreadReplyRow.send_id) == col(LibraryTraySendRow.send_id),
    ).where(
        LibraryTraySendRow.owner_user_id == page.owner_user_id, LibraryTraySendRow.page_id == page.page_id,
        LibraryTraySendRow.project_id == page.project_id,
    )
    if thread_id is not None:
        rows = rows.where(LibraryThreadRow.thread_id == thread_id)
        deliveries = deliveries.where(or_(
            LibraryTraySendRow.send_id == thread_id, LibraryThreadReplyRow.thread_id == thread_id,
        ))
    groups: dict[str, _Conversation] = {}
    for row in session.exec(rows):
        group = _Conversation(row=row)
        if row.comment is not None:
            group.entries.append(ThreadEntry(author="user", text=row.comment, created_at=row.created_at, send_id=None))
        groups[row.thread_id] = group

    # The unlinked roots come first (NULL), then each thread's replies in click order.
    pairs = session.exec(deliveries.order_by(col(LibraryThreadReplyRow.revision).nulls_first())).all()
    carried = tray._carried_by_send(session=session, send_ids=[send.send_id for send, _ in pairs])
    for send, reply in pairs:
        notes = carried[send.send_id]
        if reply is not None:
            group = groups.get(reply.thread_id)
            if group is None or reply.owner_user_id != page.owner_user_id:
                continue
            text = notes[0][0].note if notes else reply.text
            if reply.to_explicit is True:
                group.picked_recipient = reply.recipient
            elif reply.to_explicit is None:
                # The preceding reader stored only its final selection, including transfers.
                group.picked_recipient = send.recipient_kind
        else:
            group = groups.get(send.send_id)
            if group is None:
                if not notes or send.state == "returned":
                    continue
                first, note = notes[0]
                anchor = Anchor.model_validate(note.anchor).model_copy(update={
                    "version": first.resolved_version, "block_line": first.line,
                })
                group = _Conversation(row=LibraryThreadRow(
                    thread_id=send.send_id, owner_user_id=page.owner_user_id, page_id=page.page_id,
                    anchor=anchor.model_dump(mode="json"), created_at=send.created_at, state="open", revision=1,
                    opening_text=tray.opening_message(send=send, carried=notes),
                ))
                groups[send.send_id] = group
            text = group.row.opening_text
        group.add_send(send=send, text=text or "", request_id=reply.request_id if reply else None)
    return groups


def _conversation(*, session: Session, page: LibraryPageRow, thread_id: str) -> _Conversation:
    key = tray.hex_id_key(text=thread_id, prefix="th_") or tray.send_key(thread_id)
    if key is not None:
        group = _conversations(session=session, page=page, thread_id=key).get(key)
        if group is not None:
            return group
    raise tray.TrayError(code="not_found")


class PassageWriter(BaseModel):
    """The agent that wrote a selected passage of a page. Mirrored in cowork's src/shared/factory-contract.ts."""

    #: None when a person wrote it, or no single agent did.
    session_id: str | None


def read_passage_writer(*, db_uri: str, owner_user_id: str, page_id: str, anchor: Anchor) -> PassageWriter:
    with read_transaction(db_uri=db_uri) as session:
        page = tray._owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        return PassageWriter(session_id=findings_writer(session=session, page=page, anchors=[anchor]))


def list_threads(*, db_uri: str, owner_user_id: str, page_id: str) -> list[LibraryThread]:
    with read_transaction(db_uri=db_uri) as session:
        page = tray._owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        groups = _conversations(session=session, page=page)
        ordered = sorted(groups.values(), key=lambda group: (group.row.created_at, group.row.thread_id))
        return [group.view(session=session, page=page) for group in ordered]


def create_thread(*, db_uri: str, owner_user_id: str, page_id: str, create: ThreadCreate) -> LibraryThread:
    """Record a private comment. Only the later Reply path creates a delivery."""
    tray._require_utf8(texts=(create.text,))
    if typed_note(note=create.text) is None:
        raise tray.TrayError(code="invalid_argument")
    with write_transaction(db_uri=db_uri) as session:
        page = tray._owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        existing = session.exec(select(LibraryThreadRow).where(
            LibraryThreadRow.owner_user_id == owner_user_id, LibraryThreadRow.request_id == str(create.request_id),
        )).one_or_none()
        if existing is not None:
            if (
                existing.page_id != page_id or existing.comment != create.text
                or Anchor.model_validate(existing.original_anchor) != create.anchor
            ):
                raise tray.TrayError(code="request_conflict")
            return _conversation(session=session, page=page, thread_id=existing.thread_id).view(session=session, page=page)
        _check_anchor(page=page, anchor=create.anchor)
        anchor = create.anchor.model_dump(mode="json")
        row = LibraryThreadRow(
            thread_id=f"th_{uuid4().hex}", page_id=page.page_id, owner_user_id=page.owner_user_id,
            state="open", revision=1, anchor=anchor, original_anchor=anchor, comment=create.text,
            request_id=str(create.request_id), created_at=datetime.now(UTC),
        )
        session.add(row)
        session.flush()
        return _conversation(session=session, page=page, thread_id=row.thread_id).view(session=session, page=page)


def _resolve(*, session: Session, group: _Conversation) -> set[str]:
    """Settle the whole conversation in one write, with the tray's delivery guards."""
    wait = group.wait()
    if wait is not None:
        raise tray.TrayError(code="send_queued" if wait == "queued" else "delivery_pending")
    writers_to_release: set[str] = set()
    for send in group.sends:
        if send.state == "returned" and tray._closed(session=session, send=send):
            continue
        changed, writer = tray.resolve_in_transaction(session=session, send=send)
        if not changed:
            continue
        if writer is not None:
            writers_to_release.add(writer)
        send.updated_at = datetime.now(UTC)
        session.add(send)
        session.flush()
        append_in_transaction(session=session, event=send_changed(session=session, send=send, source="window"))
    group.row.state = "resolved"
    return writers_to_release


def change_thread(
    *, db_uri: str, owner_user_id: str, page_id: str, thread_id: str, change: ThreadChange,
) -> LibraryThread:
    writers_to_release: set[str] = set()
    with write_transaction(db_uri=db_uri) as session:
        page = tray._owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        group = _conversation(session=session, page=page, thread_id=thread_id)
        row = group.row
        _check_head(page=page, version=change.version)
        if change.revision != row.revision:
            raise tray.TrayError(code="request_conflict")
        state = group.state()
        if change.action == "move" and state == "open":
            anchor = Anchor.model_validate(row.anchor)
            if change.version == (row.matched_version or anchor.version):
                if change.line != (row.matched_line or anchor.block_line):
                    raise tray.TrayError(code="request_conflict")
            else:
                row.matched_version, row.matched_line = change.version, change.line
                session.add(row)
            return group.view(session=session, page=page)
        if change.action == "resolve" and state in ("open", "orphaned"):
            writers_to_release = _resolve(session=session, group=group)
        elif change.action == "reopen" and state == "resolved":
            row.state = "open"
            row.resolved_at_reopen = group.resolved_count()
        elif change.action == "orphan" and state == "open":
            row.state = "orphaned"
        elif change.action == "reanchor" and state == "orphaned" and change.anchor is not None:
            _check_anchor(page=page, anchor=change.anchor)
            row.anchor = change.anchor.model_dump(mode="json")
            row.matched_version, row.matched_line = change.anchor.version, change.anchor.block_line
            row.state = "open"
        else:
            raise tray.TrayError(code="request_conflict")
        row.revision += 1
        session.add(row)
        result = group.view(session=session, page=page)
    for writer in writers_to_release:
        tray.give_branch_back(db_uri=db_uri, owner=owner_user_id, session_id=writer)
    if change.action == "resolve" and result.send_ids:
        notifier_for(db_uri=db_uri).publish()
    return result


def replayed_reply(
    *, session: Session, owner_user_id: str, thread_id: str, revision: int, version: int,
    request_id: UUID | str, to: TrayRecipient, text: str, to_explicit: bool | None = None,
) -> str | None:
    """Return the original receipt even if the page, selection or recipient has since changed."""
    prior = session.exec(select(LibraryThreadReplyRow).where(
        LibraryThreadReplyRow.owner_user_id == owner_user_id, LibraryThreadReplyRow.request_id == str(request_id),
    )).one_or_none()
    if prior is None:
        return None
    if (prior.thread_id, prior.text, prior.recipient, prior.revision, prior.version, prior.to_explicit) != (
        thread_id, text, to, revision, version, to_explicit,
    ):
        raise tray.TrayError(code="request_conflict")
    return prior.send_id


def prepare_reply(
    *, session: Session, owner_user_id: str, page_id: str, thread_id: str, revision: int, version: int,
    request_id: UUID | str, to: TrayRecipient, text: str, to_explicit: bool | None = None,
) -> tuple[Anchor, str | None]:
    """Check the displayed thread and replay a lost receipt before any new delivery.

    Runs inside the same write as link_reply. Only the stored selection goes
    to the recipient. The reader supplies the line where that selection moved.
    """
    page = tray._owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
    group = _conversation(session=session, page=page, thread_id=thread_id)
    row = group.row
    anchor = Anchor.model_validate(row.anchor)
    existing = replayed_reply(
        session=session, owner_user_id=owner_user_id, thread_id=thread_id, revision=revision,
        version=version, request_id=request_id, to=to, text=text, to_explicit=to_explicit,
    )
    if existing is not None:
        return anchor, existing
    _check_head(page=page, version=version)
    if revision != row.revision:
        raise tray.TrayError(code="request_conflict")
    if group.state() != "open":
        raise tray.TrayError(code="send_not_open")
    # Materialize an existing tray send's thread only when first changed.
    session.add(row)
    session.flush()
    return anchor, None


def link_reply(
    *, session: Session, owner_user_id: str, page_id: str, thread_id: str, request_id: UUID | str,
    send_id: str, to: TrayRecipient, text: str, to_explicit: bool | None = None,
) -> None:
    """Bind the new send to its thread before the transaction announces it."""
    page = tray._owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
    row = session.get(LibraryThreadRow, thread_id)
    if row is None or row.owner_user_id != owner_user_id or row.page_id != page_id:
        raise tray.TrayError(code="not_found")
    session.add(LibraryThreadReplyRow(
        send_id=send_id, thread_id=row.thread_id, owner_user_id=owner_user_id, request_id=str(request_id),
        revision=row.revision, version=page.head_version, recipient=to, text=text, to_explicit=to_explicit,
    ))
    row.revision += 1
    session.add(row)
    session.flush()
