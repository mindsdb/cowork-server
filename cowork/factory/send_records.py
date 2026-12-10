"""Text sends: the user's text from Chat or the coordinator's panel, which
desktop main keeps in a hosted tab's queue and types as the user's own input.

Desktop main makes each record's id and writes its state
(``write_send_record``). A ``queued`` write creates the record, or updates a
queued one at a later release check or an Edit with new text, and answers
with a fresh read of the writer's state, by the rules the tray's release
follows (``tray.release_send``). ``written`` keeps only the text's SHA-256 and
length, and ``tab_gone`` and ``removed`` close the record unsent; each drops
the text. A records delete of the session deletes its records
(``records_delete``), except a ``queued`` one while the session's launch is
open, which it closes for good (``close_send_records_at_records_delete``).

The prompt that carried a written text gets a ``typed`` span over the text,
in the join that labels a tray send's prompt spans (``typed_record_labels``),
so the rule card's quote check counts the user's words from Chat and the
panel as typed.
"""

import hashlib
import re
from datetime import UTC, datetime
from typing import Literal

import sqlalchemy as sa
from sqlalchemy import and_, or_
from sqlmodel import Session, col, select

from cowork.factory.events import PromptSpan, TurnStarted
from cowork.factory.models import FactorySendRecordRow
from cowork.factory.send_record_contracts import (
    SEND_RECORD_ID_PATTERN,
    QueuedSends,
    SendRecordAnswer,
    SendRecordReason,
    SendRecordRefusal,
    SendRecordRow,
    SendRecordWrite,
)
from cowork.factory.session_launches import agent_names, last_launch_state_in_transaction
from cowork.factory.tray import (
    _HOLD_ANSWERS,
    _SEND_NOW_ANSWERS,
    NO_TYPING_READS,
    TRAY_SENDING_TIMEOUT,
    TypingReads,
    count_send_now,
    launch_writer_answer,
    queued_tray_sends,
    typing_reads,
)
from cowork.factory.tray_turns import UNSTORED_SEQ, launch_of
from cowork.factory.write_path import read_transaction, write_transaction

#: The harnesses whose hosted tab a text send types into.
_TYPED_HARNESSES = ("claude_code", "codex_tab")


class SendRecordError(Exception):
    """A send-record refusal. The route answers each code with its own status."""

    def __init__(self, *, code: SendRecordRefusal) -> None:
        super().__init__(code)
        self.code: SendRecordRefusal = code


def _text_sha256(*, text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _row(*, record: FactorySendRecordRow) -> SendRecordRow:
    return SendRecordRow(
        record_id=record.record_id, session_id=record.session_id, agent_name=record.agent_name,
        box=record.box, state=record.state, reason=record.reason, text=record.text,
        created_at=record.created_at, updated_at=record.updated_at, written_at=record.written_at,
    )


def write_send_record(
    *, db_uri: str, owner_user_id: str, record_id: str, write: SendRecordWrite,
) -> SendRecordAnswer:
    """Record desktop main's write of the owner's text send ``record_id``.

    ``queued`` creates the record, or updates a queued one with the write's
    text, and answers with the writer's state from the session's newest
    launch (``tray.launch_writer_answer``): ``idle`` or ``working`` answers
    ``to_type`` with the typing reads and keeps that ``writer_state`` on the
    record; ``needs_you``, ``no_input_state`` or ``stopped`` answers
    ``queued`` with that reason on the record. With ``send_now``,
    ``no_input_state`` answers ``to_type`` as a working writer's, and
    ``needs_you`` and ``stopped`` still hold. A writer whose terminal is gone moves the record to
    ``tab_gone``, with no ``delivered``. ``written`` keeps the text's SHA-256
    and length, the ``writer_state`` of the last answer and Cowork's Enter as
    ``written_at``, a time from the future read as now; with ``send_now`` it
    counts one ``redirect`` on the writer's latest turn, running or ended,
    after the write commits (``tray.count_send_now``). ``tab_gone`` and ``removed`` close the record.
    Each of these drops the text.

    A record no longer ``queued`` answers as it stands to a write that
    repeats its state, and refuses any other with ``send_record_closed``. A
    record a records delete closed refuses every write with
    ``send_record_closed``, so desktop main drops the item rather than
    make the record again. A session that has no launch in the owner's
    account, and a write other than ``queued`` on a record that doesn't
    exist, are ``not_found``; a
    session whose harness types no text is ``harness_not_supported``; and a
    write that names another session or box than the record's is
    ``invalid_argument``."""
    if re.fullmatch(SEND_RECORD_ID_PATTERN, record_id) is None:
        raise SendRecordError(code="invalid_argument")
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
            names = agent_names(
                session=session, user_id=owner_user_id, project_id=launch.project_id, session_ids=[write.session_id],
            )
            record = FactorySendRecordRow(
                record_id=record_id, owner_user_id=owner_user_id, project_id=launch.project_id,
                session_id=write.session_id, agent_name=names.get(write.session_id, write.session_id),
                harness=harness, box=write.box, state="queued", launch_seq=launch.seq,
                created_at=now, updated_at=now,
            )
        elif (record.session_id, record.box) != (write.session_id, write.box):
            raise SendRecordError(code="invalid_argument")
        elif record.state != "queued":
            if record.state != write.state:
                raise SendRecordError(code="send_record_closed")
            return _answer(record=record)
        delivered: Literal["to_type", "queued"] | None = None
        reads = NO_TYPING_READS
        record.updated_at = now
        if write.state == "queued":
            assert write.text is not None
            record.text = write.text
            record.launch_seq = launch.seq
            answer = launch_writer_answer(session=session, launch=launch, active=active, screen=write.screen)
            if answer in ("idle", "working") or (write.send_now and answer in _SEND_NOW_ANSWERS):
                record.writer_state = "idle" if answer == "idle" else "working"
                record.reason = None
                delivered = "to_type"
                reads = typing_reads(session=session, launch=launch)
            elif answer in _HOLD_ANSWERS:
                record.writer_state = None
                record.reason = answer
                delivered = "queued"
            else:
                _close(record=record, state="tab_gone", reason=None)
        elif write.state == "written":
            assert record.text is not None and write.entered_at is not None
            record.text_sha256 = _text_sha256(text=record.text)
            record.text_length = len(record.text)
            record.written_at = min(write.entered_at.astimezone(UTC), now)
            record.launch_seq = launch.seq
            _close(record=record, state="written", reason=None)
            if write.send_now:
                redirect_at = record.written_at
        else:
            _close(record=record, state=write.state, reason=write.reason)
        session.add(record)
        session.flush()
        answered = _answer(record=record, delivered=delivered, reads=reads)
    if redirect_at is not None:
        count_send_now(db_uri=db_uri, session_id=write.session_id, at=redirect_at)
    return answered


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
        typed_at=None, updated_at=now, records_deleted_at=now,
    )).rowcount


def _close(
    *, record: FactorySendRecordRow, state: Literal["written", "tab_gone", "removed"],
    reason: SendRecordReason | None,
) -> None:
    """Move the record to its final ``state`` with ``reason`` and drop its
    text. A written record keeps the ``writer_state`` it was typed at."""
    record.state = state
    record.reason = reason
    record.text = None
    if state != "written":
        record.writer_state = None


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
    """The owner's sends that wait in desktop main's queue, oldest first:
    the ``queued`` tray sends with their notes, and the ``queued`` send
    records with their text. Desktop main reads them at the first sidecar
    ready of an app run, and returns each one, since nothing types on its
    own after a restart."""
    with read_transaction(db_uri=db_uri) as session:
        records = session.exec(select(FactorySendRecordRow).where(
            FactorySendRecordRow.owner_user_id == owner_user_id, FactorySendRecordRow.state == "queued",
        ).order_by(col(FactorySendRecordRow.created_at), col(FactorySendRecordRow.record_id))).all()
        return QueuedSends(
            tray=queued_tray_sends(session=session, owner_user_id=owner_user_id),
            records=[_row(record=record) for record in records],
        )


def typed_record_labels(*, session: Session, started: TurnStarted, at: datetime) -> list[PromptSpan]:
    """The ``typed`` span of the text send the prompt ``started``, stamped
    ``at``, carries at its end, as typed alone or after the user's draft by
    Send anyway, and the record it marks; empty when it carries none.

    The prompt carries a record's text when its last ``length`` code points
    have the text's SHA-256 and length. Each record marks one turn at most:
    the oldest unmarked one of the session's newest launch, placed at or
    before ``at`` and no more than ``TRAY_SENDING_TIMEOUT`` before it. A
    written record is placed at Cowork's Enter (``written_at``). The prompt's
    hook can land before desktop main's written write, so a ``queued``
    record whose latest answer was ``to_type`` counts too, placed at that
    answer, and its written write keeps the mark."""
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
    for found in sorted(candidates, key=lambda row: (row.written_at or row.updated_at, row.record_id)):
        if found.state == "written":
            digest, length = found.text_sha256, found.text_length
        else:
            assert found.text is not None
            digest, length = _text_sha256(text=found.text), len(found.text)
        if length is None or not 0 < length <= len(prompt):
            continue
        if _text_sha256(text=prompt[len(prompt) - length:]) != digest:
            continue
        found.typed_at = at
        session.add(found)
        return [PromptSpan(start=len(prompt) - length, end=len(prompt), origin="typed")]
    return []
