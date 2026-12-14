"""Text sends: the user's text from Chat or the coordinator's panel, which
desktop main keeps in a hosted tab's queue and types as the user's own input.

Desktop main makes each record's id and writes its state
(``write_send_record``). A ``queued`` write creates the record, or updates a
queued one at a later release check or an Edit with new text, and answers
with a fresh read of the writer's state, by the rules the tray's release
follows (``tray.queue_outcome``). ``written`` keeps only the SHA-256 and
length of the text's comparison form, and drops the text. ``tab_gone`` and ``removed`` close the record
unsent and keep the text until a box takes the words back
(``take_send_record``), so desktop main's start read at its next app run
returns words that no box took (``queued_sends``). A records delete of the
session deletes its records, a closed one whose words no box took included
(``records_delete``), except a ``queued`` one while the session's launch is
open, which it closes for good without its text
(``close_send_records_at_records_delete``).

The prompt that carried a written text gets a ``typed`` span over the text,
in the join that labels a tray send's prompt spans (``typed_record_labels``),
so the rule card's quote check counts the user's words from Chat and the
panel as typed. A fixed line that desktop main supplies, a Deliver now's or a
Sign off's, gets no span, since no person typed its words.
"""

import hashlib
from datetime import UTC, datetime
from typing import Literal

import sqlalchemy as sa
from sqlalchemy import and_, or_
from sqlmodel import Session, col, select

from cowork.factory.events import PromptSpan, TurnStarted
from cowork.factory.mail_wake import acknowledge_delivery, refresh_mail
from cowork.factory.notifier import notifier_for
from cowork.factory.models import FactorySendRecordRow, FactorySessionRow, MailMessage
from cowork.factory.send_record_contracts import (
    QueuedSends,
    SendRecordAnswer,
    SendRecordReason,
    SendRecordRefusal,
    SendRecordRow,
    SendRecordWrite,
)
from cowork.factory.session_launches import agent_names, last_launch_state_in_transaction
from cowork.factory.session_state import held_mail_ids
from cowork.factory.sign_off_line import claim_typed_line
from cowork.factory.tray import (
    TRAY_SENDING_TIMEOUT,
    count_send_now,
    hex_id_key,
    launch_writer_answer,
    queue_outcome,
    queued_tray_sends,
)
from cowork.factory.tray_message import submitted_positions, submitted_text
from cowork.factory.tray_turns import NO_TYPING_READS, UNSTORED_SEQ, TypingReads, launch_of, typing_reads
from cowork.factory.write_path import write_transaction

#: The harnesses whose hosted tab a text send types into.
_TYPED_HARNESSES = ("claude_code", "codex_tab")
#: The boxes whose text is a fixed line that desktop main supplies, which no box takes back once it closed unsent.
_FIXED_LINE_BOXES = ("mail_delivery", "sign_off_delivery")


class SendRecordError(Exception):
    """A send-record refusal. The route answers each code with its own status."""

    def __init__(self, *, code: SendRecordRefusal) -> None:
        super().__init__(code)
        self.code: SendRecordRefusal = code


def record_key(record_id: str) -> str | None:
    """The record id desktop main makes, ``rec_`` and 32 lowercase hex
    digits (``SEND_RECORD_ID_PATTERN``), rebuilt from its number
    (``tray.hex_id_key``), or None for any other text."""
    return hex_id_key(text=record_id, prefix="rec_")


#: The characters of a text send's words that desktop main's typing drops
#: and Claude Code's submit would turn into a line feed (``submitted_text``):
#: VT, FF and NEL.
_DROPPED_BY_TYPING = str.maketrans("", "", "\x0b\x0c\x85")


def _comparison_form(*, text: str) -> str:
    """The form in which a text send's words compare with the end of a
    prompt for the typed mark. Desktop main's typing drops VT, FF, NEL and
    each tab, so the form drops them too: the first three before it reads
    the text as Claude Code submits it (``submitted_text``), which would
    turn them into line feeds, and each tab after. The form has no spaces or
    line feeds at the end, since desktop main types a space after a closing
    picker token such as ``@file``."""
    return submitted_text(text=text.translate(_DROPPED_BY_TYPING)).replace("\t", "").rstrip(" \n")


def _text_sha256(*, text: str) -> str:
    """The lowercase hex SHA-256 of ``text``'s UTF-8, a comparison form."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _keep_digest(*, record: FactorySendRecordRow) -> None:
    """Keep the SHA-256 and length of the record's text in its comparison
    form, which the typed mark matches a prompt's end against, for its move
    to ``written``."""
    assert record.text is not None
    form = _comparison_form(text=record.text)
    record.text_sha256 = _text_sha256(text=form)
    record.text_length = len(form)


def _row(*, record: FactorySendRecordRow) -> SendRecordRow:
    return SendRecordRow(
        record_id=record.record_id, session_id=record.session_id, agent_name=record.agent_name,
        box=record.box, state=record.state, reason=record.reason, text=record.text,
        created_at=record.created_at, updated_at=record.updated_at, written_at=record.written_at,
        taken_at=record.taken_at,
    )


def _claim_mail_batch(*, session: Session, owner: str, project: str, write: SendRecordWrite) -> list[str]:
    # The write transaction serializes the claim across all desktop controls.
    # A removed record releases its claim. A written record advances the mailbox.
    refresh_mail(session=session, session_id=write.session_id, user_id=owner, project_id=project)
    row = session.get(FactorySessionRow, write.session_id)
    if row is None or (row.user_id, row.project_id) != (owner, project):
        raise SendRecordError(code="not_found")
    batch = row.projection.get("mail_batch_id")
    if batch is None or (write.mail_batch_id is not None and write.mail_batch_id != batch):
        raise SendRecordError(code="send_record_closed")
    record = FactorySendRecordRow
    if session.exec(select(record.record_id).where(
        record.owner_user_id == owner, record.session_id == write.session_id,
        record.box == "mail_delivery", record.state == "queued",
    ).limit(1)).first():
        raise SendRecordError(code="send_record_queued")
    return held_mail_ids(row.projection["mail_holds"])


def _acknowledge_written_mail(*, session: Session, record: FactorySendRecordRow) -> None:
    if record.box != "mail_delivery" or record.state != "written":
        return
    if record.mail_ids is None:
        acknowledge_delivery(session=session, session_id=record.session_id, user_id=record.owner_user_id,
                             through=record.created_at, project_id=record.project_id)
        return
    session.execute(sa.update(MailMessage).where(
        MailMessage.user_id == record.owner_user_id, MailMessage.project_id == record.project_id,
        MailMessage.to_session == record.session_id, col(MailMessage.id).in_(record.mail_ids),
        col(MailMessage.manually_delivered_at).is_(None),
    ).values(manually_delivered_at=record.written_at))
    refresh_mail(session=session, session_id=record.session_id, user_id=record.owner_user_id, project_id=record.project_id)


def write_send_record(
    *, db_uri: str, owner_user_id: str, record_id: str, write: SendRecordWrite,
) -> SendRecordAnswer:
    """Record desktop main's write of the owner's text send ``record_id``, a
    key the route rebuilt (``record_key``).

    ``queued`` creates the record, or updates a queued one with the write's
    text, and answers with the writer's state from the session's newest
    launch (``tray.launch_writer_answer``), by ``tray.queue_outcome``'s
    rules: ``to_type`` keeps that ``writer_state`` on the record and answers
    the typing reads, ``queued`` keeps the hold, ``needs_you``,
    ``no_input_state`` or ``stopped``, as the record's reason, and a writer
    whose terminal is gone moves the record to ``tab_gone``, with no
    ``delivered``. ``written`` keeps the SHA-256 and length of the text's
    comparison form (``_keep_digest``), drops the text, and keeps the
    ``writer_state`` of the last answer and Cowork's Enter as
    ``written_at``, a time from the future read as now; with ``send_now`` it
    counts one ``redirect`` on the writer's latest turn, running or ended,
    after the write commits (``tray.count_send_now``). ``tab_gone`` and
    ``removed`` close the record unsent and keep the text until a box takes
    it back (``take_send_record``).

    A record no longer ``queued`` answers as it stands to a write that
    repeats its state, and refuses any other with ``send_record_closed``. A
    record a records delete closed refuses every write with
    ``send_record_closed``, so desktop main drops the item rather than
    make the record again. A session that has no launch in the owner's
    account, and a write other than ``queued`` on a record that doesn't
    exist, are ``not_found``; a session whose harness types no text is
    ``harness_not_supported``; and a write that names another session or
    box than the record's is ``invalid_argument``."""
    redirect_at: datetime | None = None
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySendRecordRow, record_id)
        if record is not None and record.owner_user_id != owner_user_id:
            raise SendRecordError(code="not_found")
        if record is not None and record.records_deleted_at is not None:
            raise SendRecordError(code="send_record_closed")
        latest = last_launch_state_in_transaction(session=session, session_id=write.session_id)
        if latest is None or latest[0].user_id != owner_user_id:
            raise SendRecordError(code="not_found")
        launch, active = latest
        harness = launch.harness
        if harness is None or harness not in _TYPED_HARNESSES:
            raise SendRecordError(code="harness_not_supported")
        now = datetime.now(UTC)
        if record is None:
            if write.state != "queued":
                raise SendRecordError(code="not_found")
            mail_ids = (_claim_mail_batch(session=session, owner=owner_user_id, project=launch.project_id, write=write)
                        if write.box == "mail_delivery" else None)
            if write.box == "sign_off_delivery":
                assert write.ask_id is not None
                if not claim_typed_line(session=session, owner=owner_user_id, project_id=launch.project_id,
                                        ask_id=write.ask_id, session_id=write.session_id):
                    raise SendRecordError(code="send_record_closed")
            names = agent_names(
                session=session, user_id=owner_user_id, project_id=launch.project_id, session_ids=[write.session_id],
            )
            record = FactorySendRecordRow(
                record_id=record_id, owner_user_id=owner_user_id, project_id=launch.project_id, mail_ids=mail_ids,
                session_id=write.session_id, agent_name=names.get(write.session_id, write.session_id),
                harness=harness, box=write.box, state="queued", launch_seq=launch.seq,
                created_at=now, updated_at=now,
            )
        elif (record.session_id, record.box) != (write.session_id, write.box):
            raise SendRecordError(code="invalid_argument")
        elif record.state != "queued" and record.state != write.state:
            raise SendRecordError(code="send_record_closed")
        delivered: Literal["to_type", "queued"] | None = None
        reads = NO_TYPING_READS
        if record.state == "queued":
            record.updated_at = now
        if record.state != "queued":
            # Older clients may have recovered the typed record without advancing the mailbox.
            _acknowledge_written_mail(session=session, record=record)
        elif write.state == "queued":
            assert write.text is not None
            record.text = write.text
            record.launch_seq = launch.seq
            answer = launch_writer_answer(session=session, launch=launch, active=active, screen=write.screen)
            outcome = queue_outcome(answer=answer, send_now=write.send_now)
            if outcome.delivered == "to_type":
                record.writer_state = outcome.writer_state
                record.reason = None
                delivered = "to_type"
                reads = typing_reads(session=session, launch=launch)
            elif outcome.delivered == "queued":
                record.writer_state = None
                record.reason = outcome.reason
                delivered = "queued"
            else:
                _close(record=record, state="tab_gone", reason=None)
        elif write.state == "written":
            assert write.entered_at is not None
            _keep_digest(record=record)
            record.written_at = min(write.entered_at.astimezone(UTC), now)
            record.launch_seq = launch.seq
            _close(record=record, state="written", reason=None)
            _acknowledge_written_mail(session=session, record=record)
            if write.send_now:
                redirect_at = record.written_at
        else:
            _close(record=record, state=write.state, reason=write.reason)
        session.add(record)
        session.flush()
        answered = _answer(record=record, delivered=delivered, reads=reads)
    if write.state == "written" and write.box == "mail_delivery":
        notifier_for(db_uri=db_uri).publish_state_change()
    if redirect_at is not None:
        count_send_now(db_uri=db_uri, session_id=write.session_id, at=redirect_at)
    return answered


def take_send_record(*, db_uri: str, owner_user_id: str, record_id: str) -> SendRecordRow:
    """A box took back the words of the owner's text send ``record_id``, a
    key the route rebuilt (``record_key``), after the record closed unsent.
    The first take sets ``taken_at`` and drops the text, so no later start
    read returns the words again (``queued_sends``); a take of a record
    already taken answers it as it stands. A record still ``queued`` is
    refused with ``send_record_queued``, since desktop main may still type
    it, and one the owner doesn't hold is ``not_found``."""
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySendRecordRow, record_id)
        if record is None or record.owner_user_id != owner_user_id:
            raise SendRecordError(code="not_found")
        if record.state == "queued":
            raise SendRecordError(code="send_record_queued")
        if record.taken_at is None:
            record.taken_at = record.updated_at = datetime.now(UTC)
            record.text = None
            session.add(record)
            session.flush()
        return _row(record=record)


def close_send_records_at_records_delete(*, session: Session, session_id: str) -> int:
    """At a records delete of an agent whose launch stays open, close each of
    its ``queued`` send records for good: ``removed`` with no reason, with
    ``records_deleted_at`` set, and with the text, its digest, the writer's
    answer and the typed mark dropped. Desktop main may still hold the item
    in its queue, and its next write gets ``send_record_closed``, so it drops
    the item rather than make the record again and type the text. No read
    lists such a record, and no prompt marks it. The delete removes every
    other record of the session, and every one once the launch is closed.
    Runs in the delete's transaction; the number of records it closed."""
    now = datetime.now(UTC)
    record = FactorySendRecordRow
    return session.execute(sa.update(record).where(
        col(record.session_id) == session_id, col(record.state) == "queued",
    ).values(
        state="removed", reason=None, text=None, text_sha256=None, text_length=None, writer_state=None,
        typed_at=None, mail_ids=None, updated_at=now, records_deleted_at=now,
    )).rowcount


def _close(
    *, record: FactorySendRecordRow, state: Literal["written", "tab_gone", "removed"],
    reason: SendRecordReason | None,
) -> None:
    """Move the record to its final ``state`` with ``reason``. A written
    record drops its text, which went into the writer's tab, and keeps the
    ``writer_state`` it was typed at. A record that closed unsent keeps its
    text until a box takes the words back (``take_send_record``)."""
    record.state = state
    record.reason = reason
    if state == "written":
        record.text = None
    else:
        record.writer_state = None
        if record.box in _FIXED_LINE_BOXES:
            # A fixed line has no box to go back to.
            record.text = None
            record.mail_ids = None


def _answer(
    *, record: FactorySendRecordRow, delivered: Literal["to_type", "queued"] | None = None,
    reads: TypingReads = NO_TYPING_READS,
) -> SendRecordAnswer:
    return SendRecordAnswer(
        record=_row(record=record), delivered=delivered, harness=record.harness,
        writer_state=record.writer_state if delivered == "to_type" else None,
        asked_since_prompt=reads.asked_since_prompt, recent_prompts=reads.recent_prompts,
    )


def queued_sends(*, db_uri: str, owner_user_id: str) -> QueuedSends:
    """Desktop main's start read, at the first sidecar ready of an app run
    for each store, of the owner's sends that wait in its queue and of the
    words it owes a box, each list oldest first. Nothing types on its own
    after a restart, so desktop main returns each one.

    A ``queued`` record whose text a prompt already took as typed
    (``typed_at``) was typed, though its ``written`` write never landed:
    the read first closes it as ``written`` at that prompt, with the
    digest of its text kept and the text dropped. The read then lists the
    ``queued`` tray sends with their notes, the other ``queued`` records
    with their text, and the records that closed ``tab_gone`` or
    ``removed`` with their text, whose words no box took back yet."""
    record = FactorySendRecordRow
    owned = record.owner_user_id == owner_user_id
    recovered_mail = False
    with write_transaction(db_uri=db_uri) as session:
        now = datetime.now(UTC)
        for typed in session.exec(select(record).where(
            owned, record.state == "queued", col(record.typed_at).is_not(None),
        )).all():
            _keep_digest(record=typed)
            typed.written_at = typed.typed_at
            typed.updated_at = now
            _close(record=typed, state="written", reason=None)
            _acknowledge_written_mail(session=session, record=typed)
            recovered_mail |= typed.box == "mail_delivery"
            session.add(typed)
        session.flush()
        oldest_first = (col(record.created_at), col(record.record_id))
        queued = session.exec(select(record).where(
            owned, record.state == "queued", col(record.typed_at).is_(None),
        ).order_by(*oldest_first)).all()
        returned = session.exec(select(record).where(
            owned, col(record.state).in_(("tab_gone", "removed")), col(record.text).is_not(None),
            col(record.taken_at).is_(None),
        ).order_by(*oldest_first)).all()
        answer = QueuedSends(
            tray=queued_tray_sends(session=session, owner_user_id=owner_user_id),
            records=[_row(record=found) for found in queued],
            returned=[_row(record=found) for found in returned],
        )
    if recovered_mail:
        notifier_for(db_uri=db_uri).publish_state_change()
    return answer


def typed_record_labels(*, session: Session, started: TurnStarted, at: datetime) -> list[PromptSpan]:
    """The ``typed`` span of the text send the prompt ``started``, stamped
    ``at``, carries at its end, as typed alone or after the user's draft by
    Send anyway, and the record it marks; empty when it carries none. A
    fixed line's record (``_FIXED_LINE_BOXES``) is marked with no span.

    The prompt carries a record's text when the end of the prompt's
    comparison form (``_comparison_form``) has the SHA-256 and length of the
    text's, since desktop main's typing and Claude Code's submit both change
    the text a little. The span runs on the prompt from the first character
    of that end the comparison keeps to the last (``submitted_positions``).
    Each record marks one turn at most. The candidates are the unmarked
    records of the session's newest launch placed at or before ``at`` and
    no more than ``TRAY_SENDING_TIMEOUT`` before it, and the longest text
    that matches marks the prompt, so an older text that ends a newer one
    never takes the newer one's mark. Among equals a written record goes
    before a queued one, since Cowork's Enter is proof that it typed, and
    then the oldest. A
    written record is placed at Cowork's Enter (``written_at``). The
    prompt's hook can land before desktop main's written write, so a
    ``queued`` record whose latest answer was ``to_type`` counts too, placed
    at that answer, and its written write keeps the mark."""
    prompt = started.data.prompt
    if not prompt or started.session_id is None:
        return []
    launch = launch_of(session=session, session_id=started.session_id, seq=UNSTORED_SEQ)
    if launch is None:
        return []
    earliest = at - TRAY_SENDING_TIMEOUT
    record = FactorySendRecordRow
    candidates = session.exec(select(record).where(
        record.session_id == started.session_id, record.owner_user_id == started.user_id,
        record.project_id == started.project_id, record.launch_seq == launch.seq, col(record.typed_at).is_(None),
        or_(
            and_(record.state == "written", col(record.written_at) <= at, col(record.written_at) >= earliest),
            and_(
                record.state == "queued", col(record.writer_state).is_not(None),
                col(record.updated_at) <= at, col(record.updated_at) >= earliest,
            ),
        ),
    )).all()
    if not candidates:
        return []
    # The prompt's comparison form, each character with the place in the prompt it comes from.
    visible, kept = submitted_positions(text=prompt)
    form = [(char, place) for char, place in zip(visible, kept, strict=True) if char != "\t"]
    while form and form[-1][0] in " \n":
        form.pop()
    compared = "".join(char for char, _ in form)
    matched: list[tuple[int, FactorySendRecordRow]] = []
    for found in candidates:
        if found.state == "written":
            digest, length = found.text_sha256, found.text_length
        else:
            assert found.text is not None
            text = _comparison_form(text=found.text)
            digest, length = _text_sha256(text=text), len(text)
        if length is None or not 0 < length <= len(compared):
            continue
        if _text_sha256(text=compared[len(compared) - length:]) != digest:
            continue
        matched.append((length, found))
    if not matched:
        return []
    # The longest text first, then a written record before a queued one, then the oldest record.
    length, found = min(matched, key=lambda match: (
        -match[0], match[1].state != "written", match[1].written_at or match[1].updated_at, match[1].record_id,
    ))
    found.typed_at = at
    session.add(found)
    if found.box in _FIXED_LINE_BOXES:
        # Cowork's fixed line is no person's words, so the rule card's quote check never counts it as typed. The mark
        # stays, so the start read still closes the record as written (queued_sends).
        return []
    return [PromptSpan(start=form[len(form) - length][1], end=form[-1][1] + 1, origin="typed")]
