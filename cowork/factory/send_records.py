"""Text sends: the user's text from Chat or the coordinator's panel, which
desktop main keeps in a hosted tab's queue and types as the user's own input.

Desktop main makes each record's id and writes its state
(``write_send_record``). A ``queued`` write creates the record, or updates a
queued one at a later release check or an Edit with new text, and answers
with a fresh read of the writer's state, by the rules the tray's release
follows (``tray.queue_outcome``). ``written`` keeps the SHA-256 and length
of the text's comparison form beside the text. ``tab_gone`` and ``removed``
close the record unsent and keep the text until a box takes the words back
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

After its typing a record follows the writer's turns as a tray send does
(``tray_joins``), with the same checks and the same reasons. The prompt that
carried its text reads it (``read``), and that prompt's turn is its reading
turn. A ``written`` record no prompt carried by its submit check
(``TRAY_SUBMIT_CHECK_SECONDS`` after Cowork's Enter) needs attention as
``typed_not_sent``, and a prompt that carries it later still reads it. A
record typed into a tab whose hooks can't confirm a prompt has no such check
and stays ``written`` until the writer's launch ends, when it needs attention
(``attend_records_at_launch_end``). A ``queued`` one that waits in desktop main's queue
past its check (``TRAY_QUEUED_CHECK_SECONDS`` after the later of its queuing
and the writer's last turn end) needs attention as ``queued_too_long``,
unless it waits on the user's dialog (``needs_you``). The background worker settles
both checks (``tray_checks``). A Stop that ends the reading turn answers a
record with its reply, which Chat and the coordinator's panel both show, and
a coordinator-panel record also when the writer sent the user a message in
the turn (``mail_send`` to ``"user"``) or the Stop opened its change card; a
Stop without that answer leaves it ``finished_unanswered``. Every other end of
the reading turn, the launch's end and an app quit move it to
``needs_attention`` (``tray_joins.end_outcome``). A record keeps its text
until it is ``answered`` or ``resolved``, so the user's Retry or Ask again,
desktop main's ``queued`` write of the same text under the same id on a
record in ``SEND_RECORD_RETRY_STATES``, can type it again. The user's
Resolve closes a stalled record (``resolve_send_record``), and the box that
sent a session's records lists them after their typing
(``list_send_records``). Each move after the typing, and each move a write
makes of a record it doesn't create, stores a ``send_record.changed``
event.
"""

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal, NamedTuple

import sqlalchemy as sa
from sqlalchemy import ColumnElement, and_, or_
from sqlmodel import Session, col, select

from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    FactoryEvent,
    MailSent,
    PromptSpan,
    SendRecordChanged,
    SendRecordChangedData,
    SessionLaunchingData,
    TurnEnded,
    TurnStarted,
)
from cowork.factory.mail_wake import acknowledge_delivery, refresh_mail
from cowork.factory.measurement_contracts import EventSource
from cowork.factory.models import AskRow, FactoryEventRow, FactorySendRecordRow, FactorySessionRow, MailMessage
from cowork.factory.notifier import notifier_for
from cowork.factory.plan_line import claim_plan_line, line_still_due
from cowork.factory.send_record_contracts import (
    COORDINATOR_LINE_BOXES,
    SEND_RECORD_AFTER_STATES,
    SEND_RECORD_RETRY_STATES,
    QueuedSends,
    SendRecordAnswer,
    SendRecordList,
    SendRecordReason,
    SendRecordRefusal,
    SendRecordRow,
    SendRecordWrite,
    coordinator_line,
)
from cowork.factory.session_launches import (
    active_agent_launch_in_transaction, agent_names, last_launch_state_in_transaction, stored_projection,
)
from cowork.factory.session_state import held_mail_ids
from cowork.factory.kept_asks import (
    KeptAnswerInvalid, card_holds_record, claim_kept_line, clear_kept_sent, settle_kept_record_in_transaction,
)
from cowork.factory.sign_off_line import claim_typed_line, queued_line_still_due
from cowork.factory.tray import (
    TRAY_SENDING_TIMEOUT,
    QueueOutcome,
    WriterAnswer,
    count_send_now,
    hex_id_key,
    launch_writer_answer,
    queue_outcome,
    queued_tray_sends,
)
from cowork.factory.tray_contracts import TrayAttentionReason
from cowork.factory.tray_joins import (
    QUEUED_CHECK,
    SUBMIT_CHECK,
    attend,
    beyond_confirming,
    end_outcome,
    hook_turn_ran,
    hooks_can_confirm,
    mailed_user,
    prompt_check,
    queue_check,
    stop_reply,
    turn_end_check,
)
from cowork.factory.tray_message import submitted_positions, submitted_text
from cowork.factory.tray_turns import (
    NO_TYPING_READS,
    UNSTORED_SEQ,
    LaunchTurns,
    Place,
    TypingReads,
    launch_of,
    typing_reads,
)
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, ItemType
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

#: The harnesses whose hosted tab a text send types into.
_TYPED_HARNESSES = ("claude_code", "codex_tab")
#: The boxes whose text is a fixed line, which desktop main supplies or, for a kept card's line, the sidecar builds,
#: and which no box takes back once it closed unsent.
_FIXED_LINE_BOXES = ("mail_delivery", "sign_off_delivery", "plan_delivery", *COORDINATOR_LINE_BOXES, "kept_ask")
#: The fixed lines whose record closes at its typing and drops its text: a mail delivery's, and a kept card's, which
#: holds the user's answer.
_CLOSED_AT_TYPING_BOXES = ("mail_delivery", "kept_ask")
#: The item each coordinator line names: the Start box's new work item, or Capture's new to-do.
_LINE_ITEM_TYPES: dict[str, ItemType] = {"coordinator_prepare": "work_item", "coordinator_suggest": "todo"}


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
        taken_at=record.taken_at, read_at=record.read_at, answered_at=record.answered_at,
        resolved_at=record.resolved_at,
    )


def record_changed(*, record: FactorySendRecordRow, source: EventSource) -> SendRecordChanged:
    """The event that tells the window and desktop main a record's state
    changed: ``sidecar`` for a move of the sidecar's own, ``window`` for one
    a route made at desktop main's call."""
    return SendRecordChanged(
        user_id=record.owner_user_id, project_id=record.project_id, session_id=record.session_id,
        harness=record.harness, source=source, at=record.updated_at,
        data=SendRecordChangedData(
            record_id=record.record_id, box=record.box, state=record.state, reason=record.reason,
        ),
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


def _outdated_coordinator_line(*, write: SendRecordWrite) -> bool:
    """Whether ``write`` queues a coordinator line whose text isn't the box's line for its item. Desktop main holds its
    own copy of each line, so a shell from before a line's words changed sends the old ones until it relaunches. The
    refusal is ``send_record_closed``, which every shell answers by dropping the item, so the sends behind it go on."""
    if write.state != "queued" or write.box not in COORDINATOR_LINE_BOXES:
        return False
    assert write.work_item_id is not None
    return write.text != coordinator_line(box=write.box, work_item_id=write.work_item_id)


def _check_coordinator_line(*, session: Session, owner: str, launch: FactoryEventRow, write: SendRecordWrite) -> None:
    """Refuse a coordinator line (``COORDINATOR_LINE_BOXES``) for another tab than a coordinator's, with
    ``invalid_argument``. Refuse with ``not_found`` a coordinator that isn't the project's current one, the session
    of its newest open coordinator launch, so a coordinator a replacement took over from gets no line; and an item
    that isn't an open one of the owner's in the coordinator's project, of the type the box names: a work item for
    ``coordinator_prepare`` and a to-do for ``coordinator_suggest``. ``_outdated_coordinator_line`` checked that the
    text is the box's line for that id. Every write that sets a record's text runs it, so desktop main's release check drops a
    queued line whose coordinator or item changed since it queued, such as a to-do a Start made a work item."""
    assert write.work_item_id is not None
    if SessionLaunchingData.model_validate(launch.data).flow_agent != "coordinator":
        raise SendRecordError(code="invalid_argument")
    current = active_agent_launch_in_transaction(
        session=session, user_id=owner, project_id=launch.project_id, flow_agent="coordinator",
    )
    if current is None or current.session_id != write.session_id:
        raise SendRecordError(code="not_found")
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=write.work_item_id)
    except WorkItemNotFound:
        raise SendRecordError(code="not_found") from None
    if (item.project_id != launch.project_id or item.state in CLOSED_WORK_ITEM_STATES
            or item.item_type != _LINE_ITEM_TYPES[write.box]):
        raise SendRecordError(code="not_found")


def _plan_line_hold(*, outcome: QueueOutcome, answer: WriterAnswer) -> SendRecordReason | None:
    """Why a plan's line (``cowork.factory.plan_line``) waits where ``outcome`` would type it, or None: it types only
    into an idle writer, so it never joins a running turn, Send now or not. A running turn holds it as
    ``writer_working``, and a writer whose state can't be read as ``no_input_state``, since Cowork can't tell whether
    a turn runs then."""
    if outcome.delivered != "to_type" or outcome.writer_state == "idle":
        return None
    return "writer_working" if answer == "working" else "no_input_state"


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
    ``delivered``. A record that stays ``queued`` gets its queue check
    (``tray_joins.queue_check``). A ``queued`` write on a record in
    ``SEND_RECORD_RETRY_STATES`` with ``retry`` is the user's Retry or Ask
    again: it drops everything the record's last typing left
    (``_clear_typing``) and goes on as a first ``queued`` write. Without
    ``retry`` it is desktop main's release check of an item still in its
    queue, which the record answers as it stands, with no ``delivered``. ``written`` keeps the SHA-256 and length
    of the text's comparison form (``_keep_digest``) beside the text, the
    ``writer_state`` of the last answer, or the write's own when desktop
    main typed into a turn that answer missed, and Cowork's Enter as
    ``written_at``, a time from the future read as now, and sets the
    record's submit check (``tray_joins.prompt_check``); a record whose
    prompt the hook already marked (``typed_record_labels``) is read at that
    prompt. With ``send_now`` it counts one ``redirect`` on the writer's
    latest turn, running or ended, after the write commits
    (``tray.count_send_now``). ``tab_gone`` and ``removed`` close the record
    unsent and keep the text until a box takes it back
    (``take_send_record``).

    A record no longer ``queued`` answers as it stands to a write that
    repeats its state, and to a ``written`` write once Cowork's Enter typed
    it (``written_at``), whatever became of it after; it refuses any other
    with ``send_record_closed``. A record a records delete closed refuses
    every write with ``send_record_closed``, so desktop main drops the item
    rather than make the record again. A session that has no launch in the
    owner's account, and a write other than ``queued`` on a record that
    doesn't exist, are ``not_found``; a session whose harness types no text
    is ``harness_not_supported``; and a write that names another session or
    box than the record's is ``invalid_argument``. Each ``queued`` write of a
    coordinator line checks its coordinator and its item again
    (``_check_coordinator_line``), and one whose words aren't this sidecar's closes the record ``removed`` and is
    refused with ``send_record_closed`` (``_outdated_coordinator_line``). A plan's line, a Sign off's line and a
    declared stop's line must still be due before they type
    (``plan_line.line_still_due``, ``sign_off_line.queued_line_still_due``),
    or the record closes ``removed`` as ``not_due``. A write
    that moves a record it doesn't create stores a change event for each
    move.

    A ``kept_ask`` record's create claims its kept card and takes the card's line as its text
    (``kept_asks.claim_kept_line``), and every later ``queued`` write checks that the card is still open and Sent
    for it: a card a Dismiss, a Drop, End agent or a done exit closed closes the record ``removed`` and refuses the
    write with ``send_record_closed``. Each move of the record settles its card
    (``kept_asks.settle_kept_record_in_transaction``)."""
    redirect_at: datetime | None = None
    changes: list[SendRecordChanged] = []
    kept_changed = False
    line_closed = False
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
        before: str | None = None
        repeat = False
        if record is None:
            if write.state != "queued":
                raise SendRecordError(code="not_found")
            mail_ids = (_claim_mail_batch(session=session, owner=owner_user_id, project=launch.project_id, write=write)
                        if write.box == "mail_delivery" else None)
            if write.box == "sign_off_delivery":
                assert write.ask_id is not None
                if not claim_typed_line(session=session, owner=owner_user_id, project_id=launch.project_id,
                                        ask_id=write.ask_id, session_id=write.session_id, text=write.text):
                    raise SendRecordError(code="send_record_closed")
            if _outdated_coordinator_line(write=write):
                raise SendRecordError(code="send_record_closed")
            if write.box == "plan_delivery":
                assert write.ask_id is not None and write.text is not None
                if not claim_plan_line(session=session, owner=owner_user_id, project_id=launch.project_id,
                                       ask_id=write.ask_id, session_id=write.session_id, text=write.text):
                    raise SendRecordError(code="send_record_closed")
            kept_text = None
            if write.box == "kept_ask":
                assert write.ask_id is not None and write.kept is not None
                try:
                    kept_text = claim_kept_line(
                        session=session, owner=owner_user_id, project_id=launch.project_id, ask_id=write.ask_id,
                        session_id=write.session_id, line=write.kept, at=now,
                    )
                except KeptAnswerInvalid:
                    raise SendRecordError(code="invalid_argument") from None
                if kept_text is None:
                    raise SendRecordError(code="send_record_closed")
                kept_changed = True
            names = agent_names(
                session=session, user_id=owner_user_id, project_id=launch.project_id, session_ids=[write.session_id],
            )
            record = FactorySendRecordRow(
                record_id=record_id, owner_user_id=owner_user_id, project_id=launch.project_id, mail_ids=mail_ids,
                session_id=write.session_id, agent_name=names.get(write.session_id, write.session_id),
                harness=harness, box=write.box, state="queued", launch_seq=launch.seq, ask_id=write.ask_id,
                text=kept_text, created_at=now, updated_at=now,
            )
        elif (record.session_id, record.box) != (write.session_id, write.box) or (
            record.box == "kept_ask" and write.state == "queued" and write.ask_id != record.ask_id
        ):
            raise SendRecordError(code="invalid_argument")
        elif record.state != "queued":
            if write.state == "queued" and record.state in SEND_RECORD_RETRY_STATES and write.retry:
                before = record.state
                _clear_typing(record=record)
            elif write.state == "queued" and record.state in SEND_RECORD_RETRY_STATES:
                return _answer(record=record)
            elif record.state == write.state or (write.state == "written" and record.written_at is not None):
                repeat = True
            else:
                raise SendRecordError(code="send_record_closed")
        else:
            before = record.state
        delivered: Literal["to_type", "queued"] | None = None
        reads = NO_TYPING_READS
        if not repeat:
            record.updated_at = now
        if repeat:
            # A repeat answers the record as it stands. Older clients may have
            # recovered a typed mail delivery without advancing the mailbox.
            _acknowledge_written_mail(session=session, record=record)
        elif (write.state == "queued" and record.box == "kept_ask"
              and not card_holds_record(session=session, record=record)):
            # The card closed after the click, so its line never types. The close commits before the refusal.
            _close(record=record, state="removed", reason=None)
            line_closed = True
        elif _outdated_coordinator_line(write=write):
            # An older shell queued these words before this sidecar started. The close commits before the refusal.
            _close(record=record, state="removed", reason=None)
            line_closed = True
        elif write.state == "queued":
            if write.box in COORDINATOR_LINE_BOXES:
                # The create, a release check and a Retry each set the text, so each checks the line's item again.
                _check_coordinator_line(session=session, owner=owner_user_id, launch=launch, write=write)
            if record.box != "kept_ask":
                # A kept card's line is the sidecar's, which the create stored.
                assert write.text is not None
                record.text = write.text
            record.launch_seq = launch.seq
            answer = launch_writer_answer(session=session, launch=launch, active=active, screen=write.screen)
            outcome = queue_outcome(answer=answer, send_now=write.send_now)
            if write.box == "sign_off_delivery" and outcome.delivered == "to_type":
                # The input box can clear before the interrupt is confirmed. Keep the line queued until Stop settles.
                state = stored_projection(session=session, session_id=write.session_id)
                if state is not None and (state.stop_attempt is not None or state.state == "stopped"):
                    outcome = QueueOutcome(delivered="queued", reason="stopped")
            plan_hold = _plan_line_hold(outcome=outcome, answer=answer) if write.box == "plan_delivery" else None
            record.state = "queued"
            if (write.box == "plan_delivery" and outcome.delivered != "held" and write.ask_id is not None
                    and not line_still_due(session=session, ask_id=write.ask_id, session_id=write.session_id)):
                # A revised plan, a turn that moved the agent on or another conversation made the line stale since it
                # queued (plan_line.moved_on_since).
                _close(record=record, state="removed", reason="not_due")
            elif (write.box == "sign_off_delivery" and outcome.delivered != "held"
                    and not queued_line_still_due(session=session, record=record,
                                                  typing=outcome.delivered == "to_type")):
                # Resume already moved the agent on, or the answer to a declared stop can no longer go by itself.
                _close(record=record, state="removed", reason="not_due")
            elif plan_hold is not None:
                record.writer_state = None
                record.reason = plan_hold
                delivered = "queued"
            elif outcome.delivered == "to_type":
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
            if record.box not in _FIXED_LINE_BOXES:
                queue_check(send=record, now=now)
        elif write.state == "written":
            assert write.entered_at is not None
            record.launch_seq = launch.seq
            if record.box in _CLOSED_AT_TYPING_BOXES:
                _keep_digest(record=record)
                record.written_at = min(write.entered_at.astimezone(UTC), now)
                _close(record=record, state="written", reason=None)
                _acknowledge_written_mail(session=session, record=record)
            else:
                record.writer_state = write.writer_state or record.writer_state
                _type(session=session, record=record, at=min(write.entered_at.astimezone(UTC), now))
                if record.writer_state == "working" and hook_turn_ran(session=session, send=record, at=now):
                    # Typed at the next step of a running turn: its check starts at that turn's end.
                    record.check_due_at = None
            if write.send_now:
                redirect_at = record.written_at
        else:
            _close(record=record, state=write.state, reason=write.reason)
        if not repeat and settle_kept_record_in_transaction(session=session, record=record):
            kept_changed = True
        # A fixed line is shown nowhere after its typing, so its moves write no event.
        if before is not None and record.state != before and record.box not in _FIXED_LINE_BOXES:
            changes.append(record_changed(record=record, source="window"))
        # A fixed line's prompt marks it, and it never reads.
        if not repeat and record.state == "written" and record.typed_at is not None and record.box not in _FIXED_LINE_BOXES:
            _read(record=record, at=record.typed_at)
            changes.append(record_changed(record=record, source="window"))
        session.add(record)
        session.flush()
        for change in changes:
            append_in_transaction(session=session, event=change)
        answered = _answer(record=record, delivered=delivered, reads=reads)
    if line_closed:
        raise SendRecordError(code="send_record_closed")
    if changes:
        notifier_for(db_uri=db_uri).publish()
    if (write.state == "written" and write.box == "mail_delivery") or kept_changed:
        notifier_for(db_uri=db_uri).publish_state_change()
    if redirect_at is not None:
        count_send_now(db_uri=db_uri, session_id=write.session_id, at=redirect_at)
    return answered


def take_send_record(*, db_uri: str, owner_user_id: str, record_id: str) -> SendRecordRow:
    """A box took back the words of the owner's text send ``record_id``, a
    key the route rebuilt (``record_key``), after the record closed unsent.
    The first take sets ``taken_at`` and drops the text, so no later start
    read returns the words again (``queued_sends``); a take of a record
    already taken answers it as it stands, and so does a take of a record
    that Cowork typed, whose text stays for the user's Retry. A record still
    ``queued`` is refused with ``send_record_queued``, since desktop main may
    still type it, and one the owner doesn't hold is ``not_found``."""
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySendRecordRow, record_id)
        if record is None or record.owner_user_id != owner_user_id:
            raise SendRecordError(code="not_found")
        if record.state == "queued":
            raise SendRecordError(code="send_record_queued")
        if record.taken_at is None and record.state in _UNSENT_STATES:
            record.taken_at = record.updated_at = datetime.now(UTC)
            record.text = None
            session.add(record)
            session.flush()
        return _row(record=record)


def resolve_send_record(*, db_uri: str, owner_user_id: str, record_id: str) -> SendRecordRow:
    """The user's Resolve of the owner's text send ``record_id``, a key the
    route rebuilt (``record_key``): a record in ``SEND_RECORD_RETRY_STATES``
    moves to ``resolved``, keeps its reason and drops its text, which no
    Retry needs anymore. A record already resolved answers as it stands, any
    other is refused with ``send_record_not_open``, and one the owner
    doesn't hold is ``not_found``."""
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySendRecordRow, record_id)
        if record is None or record.owner_user_id != owner_user_id:
            raise SendRecordError(code="not_found")
        if record.state == "resolved":
            return _row(record=record)
        if record.state not in SEND_RECORD_RETRY_STATES:
            raise SendRecordError(code="send_record_not_open")
        record.state = "resolved"
        record.resolved_at = record.updated_at = datetime.now(UTC)
        record.text = None
        record.check_due_at = None
        session.add(record)
        session.flush()
        append_in_transaction(session=session, event=record_changed(record=record, source="window"))
        row = _row(record=record)
    notifier_for(db_uri=db_uri).publish()
    return row


def list_send_records(*, db_uri: str, owner_user_id: str, session_id: str) -> SendRecordList:
    """The owner's records to ``session_id`` in ``SEND_RECORD_AFTER_STATES``,
    oldest first, each with its text, which the box that sent them shows."""
    record = FactorySendRecordRow
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(record).where(
            record.owner_user_id == owner_user_id, record.session_id == session_id, col(record.box).not_in(_FIXED_LINE_BOXES),
            col(record.state).in_(sorted(SEND_RECORD_AFTER_STATES)),
        ).order_by(col(record.created_at), col(record.record_id))).all()
        return SendRecordList(records=[_row(record=found) for found in rows])


def close_send_records_at_records_delete(*, session: Session, session_id: str) -> int:
    """At a records delete of an agent whose launch stays open, close each of
    its ``queued`` send records for good: ``removed`` with no reason, with
    ``records_deleted_at`` set, and with the text, its digest, the writer's
    answer, the typed mark and the queue check dropped. Desktop main may
    still hold the item in its queue, and its next write gets
    ``send_record_closed``, so it drops the item rather than make the record
    again and type the text. No read lists such a record, and no prompt
    marks it. The delete removes every other record of the session, and
    every one once the launch is closed. Runs in the delete's transaction;
    the number of records it closed."""
    now = datetime.now(UTC)
    record = FactorySendRecordRow
    kept_cards = session.exec(select(AskRow).where(col(AskRow.ask_id).in_(select(record.ask_id).where(
        col(record.session_id) == session_id, col(record.state) == "queued", record.box == "kept_ask",
    )), AskRow.kind == "kept_ask", AskRow.state == "open")).all()
    for card in kept_cards:
        # The line never reached the agent, so its kept card takes a new click.
        clear_kept_sent(row=card)
        session.add(card)
    return session.execute(sa.update(record).where(
        col(record.session_id) == session_id, col(record.state) == "queued",
    ).values(
        state="removed", reason=None, text=None, text_sha256=None, text_length=None, writer_state=None,
        typed_at=None, reading_turn_index=None, check_due_at=None, mail_ids=None, updated_at=now,
        records_deleted_at=now,
    )).rowcount


#: The states of a record that closed unsent, whose text waits for a box to
#: take the words back.
_UNSENT_STATES = ("tab_gone", "removed")


def _close(
    *, record: FactorySendRecordRow, state: Literal["written", "tab_gone", "removed"], reason: SendRecordReason | None,
) -> None:
    """Close the record as ``state`` with ``reason``: a mail delivery at its
    typing (``written``), which drops its fixed text, or any record unsent
    (``tab_gone``, ``removed``), which keeps its text until a box takes the
    words back (``take_send_record``). A mail delivery closed unsent drops
    its text and releases its mail batch instead."""
    record.state = state
    record.reason = reason
    record.check_due_at = None
    if state == "written":
        record.text = None
    else:
        record.writer_state = None
        if record.box in _FIXED_LINE_BOXES:
            # A fixed line has no box to go back to.
            record.text = None
            record.mail_ids = None


def _type(*, session: Session, record: FactorySendRecordRow, at: datetime) -> None:
    """Move the record to ``written`` at Cowork's Enter ``at``: it keeps its
    text for a later Retry, the digest the typed mark matches a prompt's end
    against, and the ``writer_state`` it was typed at, and waits for the
    prompt that carries it until its submit check, which a writer whose
    hooks can't confirm a prompt has none of (``tray_joins.prompt_check``)."""
    _keep_digest(record=record)
    record.written_at = at
    record.state = "written"
    record.reason = None
    # A fixed line wants no answer, so nothing checks that a prompt carried it.
    if record.box not in _FIXED_LINE_BOXES:
        prompt_check(session=session, send=record, since=at)


def _read(*, record: FactorySendRecordRow, at: datetime) -> None:
    """Move the record to ``read`` at ``at``, the prompt that carried its
    text, whose turn the record keeps as its reading turn."""
    record.state = "read"
    record.reason = None
    record.read_at = at
    record.check_due_at = None


def _clear_typing(*, record: FactorySendRecordRow) -> None:
    """Drop what the record's last typing left: its Enter and digest, its
    typed mark and reading turn, its read time and its check, so the user's
    Retry or Ask again types it as a first send and its prompt marks it
    again."""
    record.reason = None
    record.text_sha256 = record.text_length = None
    record.written_at = record.typed_at = record.read_at = record.check_due_at = None
    record.reading_turn_index = None


def _answer_record(*, record: FactorySendRecordRow, at: datetime) -> None:
    """Mark the record answered at ``at`` and drop its text, which no Retry needs anymore."""
    record.state = "answered"
    record.reason = None
    record.updated_at = at
    record.answered_at = record.answered_at or at
    record.text = None
    record.check_due_at = None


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
    the read first moves it to ``written`` at that prompt, with its text and
    the digest of its text kept, and reads it at that prompt, except a fixed
    line, which stays ``written`` and writes no event. The read then
    lists the ``queued`` tray sends with their notes, the other ``queued``
    records with their text, and the records that closed ``tab_gone`` or
    ``removed`` with their text, whose words no box took back yet."""
    record = FactorySendRecordRow
    owned = record.owner_user_id == owner_user_id
    changes: list[SendRecordChanged] = []
    closed_at_typing = False
    with write_transaction(db_uri=db_uri) as session:
        now = datetime.now(UTC)
        for typed in session.exec(select(record).where(
            owned, record.state == "queued", col(record.typed_at).is_not(None),
        )).all():
            assert typed.typed_at is not None
            typed.updated_at = now
            if typed.box in _CLOSED_AT_TYPING_BOXES:
                # A mail delivery's fixed text closes at its typing and advances the mailbox. A kept card's line
                # closes too, which drops the user's answer and answers the card.
                _keep_digest(record=typed)
                typed.written_at = typed.typed_at
                _close(record=typed, state="written", reason=None)
                _acknowledge_written_mail(session=session, record=typed)
                settle_kept_record_in_transaction(session=session, record=typed)
                closed_at_typing = True
            else:
                _type(session=session, record=typed, at=typed.typed_at)
                # A fixed line's prompt marks it, and it never reads.
                if typed.box not in _FIXED_LINE_BOXES:
                    _read(record=typed, at=typed.typed_at)
                    changes.append(record_changed(record=typed, source="window"))
            session.add(typed)
        session.flush()
        for change in changes:
            append_in_transaction(session=session, event=change)
        oldest_first = (col(record.created_at), col(record.record_id))
        queued = session.exec(select(record).where(
            owned, record.state == "queued", col(record.typed_at).is_(None),
        ).order_by(*oldest_first)).all()
        returned = session.exec(select(record).where(
            owned, col(record.state).in_(_UNSENT_STATES), col(record.text).is_not(None),
            col(record.taken_at).is_(None),
        ).order_by(*oldest_first)).all()
        read = QueuedSends(
            tray=queued_tray_sends(session=session, owner_user_id=owner_user_id),
            records=[_row(record=found) for found in queued],
            returned=[_row(record=found) for found in returned],
        )
    if changes:
        notifier_for(db_uri=db_uri).publish()
    if closed_at_typing:
        notifier_for(db_uri=db_uri).publish_state_change()
    return read


def _unmarked_records(*, session: Session, launch: FactoryEventRow, at: datetime) -> Sequence[FactorySendRecordRow]:
    """The text sends to the writer of ``launch``, its newest launch, that no prompt marked yet and that a prompt
    stamped ``at`` can carry (``typed_record_labels`` names them)."""
    earliest = at - TRAY_SENDING_TIMEOUT
    record = FactorySendRecordRow
    return session.exec(select(record).where(
        record.session_id == launch.session_id, record.owner_user_id == launch.user_id,
        record.project_id == launch.project_id, record.launch_seq == launch.seq, col(record.typed_at).is_(None),
        or_(
            and_(record.state == "written", col(record.written_at) <= at, or_(
                col(record.written_at) >= earliest,
                and_(col(record.box).not_in(_FIXED_LINE_BOXES), or_(
                    col(record.check_due_at).is_(None), col(record.check_due_at) >= earliest + SUBMIT_CHECK,
                )),
            )),
            and_(record.state == "needs_attention", record.reason == "typed_not_sent", col(record.written_at) <= at),
            and_(
                record.state == "queued", col(record.writer_state).is_not(None),
                col(record.updated_at) <= at, col(record.updated_at) >= earliest,
            ),
        ),
    )).all()


class _TextDigest(NamedTuple):
    """The SHA-256 of a text's comparison form and that form's length, as a ``written`` record keeps them."""

    sha256: str | None
    length: int | None


def _digest_of(*, text: str) -> _TextDigest:
    form = _comparison_form(text=text)
    return _TextDigest(sha256=_text_sha256(text=form), length=len(form))


def _text_digest(*, record: FactorySendRecordRow) -> _TextDigest:
    """The digest of the text of ``record``, one of ``_unmarked_records``. A ``queued`` one has none stored yet."""
    if record.state != "queued":
        return _TextDigest(sha256=record.text_sha256, length=record.text_length)
    assert record.text is not None
    return _digest_of(text=record.text)


def sent_from_cowork(*, session: Session, launch: FactoryEventRow, prompt: str, at: datetime) -> bool:
    """Whether ``prompt``, stamped ``at``, is the whole text of a text send that no prompt carried yet, so the user
    sent it from Chat or the coordinator's panel. A prompt that only ends with a send's text doesn't count, since
    another session's message can end with the same words."""
    records = _unmarked_records(session=session, launch=launch, at=at)
    return bool(records) and _digest_of(text=prompt) in [_text_digest(record=record) for record in records]


class TypedMark(NamedTuple):
    """The ``typed`` span a prompt carries over a text send's words, and the
    change event of the record the prompt read."""

    spans: list[PromptSpan]
    changed: SendRecordChanged | None = None


def typed_record_labels(*, session: Session, started: TurnStarted, at: datetime) -> TypedMark:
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
    no more than ``TRAY_SENDING_TIMEOUT`` before it, where a record typed at
    the next step of a running turn counts from that turn's end, when its
    submit check starts, and counts while the turn runs, as a record with no
    submit check always counts; and the
    ``needs_attention`` records no prompt carried by their submit check
    (``typed_not_sent``), however long before: the user may submit the text
    that waits in the input late. The longest text that matches marks the
    prompt, so an older text that ends a newer one never takes the newer
    one's mark. Among equals a record Cowork's Enter typed goes before a
    queued one, since that Enter is proof that it typed, and then the
    oldest. A typed record is placed at Cowork's Enter (``written_at``). The
    prompt's hook can land before desktop main's written write, so a
    ``queued`` record whose latest answer was ``to_type`` counts too, placed
    at that answer, and its written write keeps the mark.

    The mark keeps the prompt's turn as the record's reading turn, and
    reads a typed record at ``at``; a ``queued`` one is read at its written
    write (``write_send_record``)."""
    prompt = started.data.prompt
    if not prompt or started.session_id is None:
        return TypedMark(spans=[])
    launch = launch_of(session=session, session_id=started.session_id, seq=UNSTORED_SEQ)
    if launch is None:
        return TypedMark(spans=[])
    candidates = _unmarked_records(session=session, launch=launch, at=at)
    if not candidates:
        return TypedMark(spans=[])
    # The prompt's comparison form, each character with the place in the prompt it comes from.
    visible, kept = submitted_positions(text=prompt)
    form = [(char, place) for char, place in zip(visible, kept, strict=True) if char != "\t"]
    while form and form[-1][0] in " \n":
        form.pop()
    compared = "".join(char for char, _ in form)
    matched: list[tuple[int, FactorySendRecordRow]] = []
    for found in candidates:
        digest, length = _text_digest(record=found)
        if length is None or not 0 < length <= len(compared):
            continue
        if _text_sha256(text=compared[len(compared) - length:]) != digest:
            continue
        matched.append((length, found))
    if not matched:
        return TypedMark(spans=[])
    # The longest text first, then a typed record before a queued one, then the oldest record.
    length, found = min(matched, key=lambda match: (
        -match[0], match[1].written_at is None, match[1].written_at or match[1].updated_at, match[1].record_id,
    ))
    found.typed_at = at
    found.reading_turn_index = started.data.turn_index
    changed = None
    # A fixed line, a mail delivery's nudge or a Sign off's line, wants no
    # answer: its prompt marks it, and it never reads.
    if found.state != "queued" and found.box not in _FIXED_LINE_BOXES:
        _read(record=found, at=at)
        found.updated_at = at
        changed = record_changed(record=found, source="sidecar")
    session.add(found)
    if found.box in _FIXED_LINE_BOXES:
        # Cowork's fixed line is no person's words, so the rule card's quote check never counts it as typed. The mark
        # stays, so the start read still closes the record as written (queued_sends).
        return TypedMark(spans=[], changed=changed)
    return TypedMark(spans=[PromptSpan(start=form[len(form) - length][1], end=form[-1][1] + 1, origin="typed")],
                     changed=changed)


def _writer_records(
    *, session: Session, session_id: str, user_id: str, project_id: str, matching: ColumnElement[bool],
) -> list[FactorySendRecordRow]:
    """The writer's records that match ``matching``, oldest first."""
    record = FactorySendRecordRow
    return list(session.exec(select(record).where(
        record.session_id == session_id, record.owner_user_id == user_id, record.project_id == project_id,
        matching,
    ).order_by(col(record.created_at), col(record.record_id))).all())


def settle_records_at_turn_end(*, session: Session, end: FactoryEvent, row: FactoryEventRow,
                               opened_change_card: bool) -> None:
    """At the writer's turn end ``end``, stored as ``row``: move the queue
    check of each ``queued`` record that has one on to count from the end
    when that is later than its queuing, start the submit check of each
    ``written`` record typed at the next step of the ended turn, and settle each ``read`` record
    whose reading turn the end ended in the writer's newest launch, with the
    tray's outcome of that end (``tray_joins.end_outcome``). A Stop answers a
    record when it ends the reading turn as its own with a reply, which Chat
    and the coordinator's panel both show, and a coordinator-panel record
    also when the writer sent the user a message in the reading turn
    (``tray_joins.mailed_user``) or the Stop opened the writer's change card
    (``opened_change_card``), which waits on the user as the turn's answer;
    a Stop without that answer leaves the record
    ``finished_unanswered``, and every other end moves it to
    ``needs_attention``. Runs in the transaction that stores ``end``, after
    it is stored (``tray_joins.read_drained_sends``)."""
    if end.session_id is None:
        return
    record = FactorySendRecordRow

    def writer_records(*, matching: ColumnElement[bool]) -> list[FactorySendRecordRow]:
        assert end.session_id is not None
        return _writer_records(
            session=session, session_id=end.session_id, user_id=end.user_id, project_id=end.project_id,
            matching=matching,
        )

    for queued in writer_records(matching=and_(record.state == "queued", col(record.check_due_at).is_not(None))):
        assert queued.check_due_at is not None
        queued.check_due_at = max(queued.check_due_at, row.at + QUEUED_CHECK)
        session.add(queued)
    # A record typed at the next step of the turn this end ended, that no
    # prompt carried yet, gets its submit check from the end.
    for typed in writer_records(matching=and_(
        record.state == "written", record.writer_state == "working", col(record.box).not_in(_FIXED_LINE_BOXES),
        col(record.check_due_at).is_(None), col(record.written_at) <= row.at,
    )):
        turn_end_check(session=session, send=typed, at=row.at)
        session.add(typed)
    outcome = end_outcome(end=end)
    if outcome is None:
        return
    reading = writer_records(matching=and_(
        record.state == "read", col(record.box).not_in(_FIXED_LINE_BOXES), col(record.reading_turn_index).is_not(None),
    ))
    launch = launch_of(session=session, session_id=end.session_id, seq=UNSTORED_SEQ) if reading else None
    if launch is None:
        return
    place = Place(at=row.at, seq=row.seq)
    turns = LaunchTurns(session=session, launch=launch)
    ending = turns.ended_at(place=place)
    replied = turns.replied_at(place=place)
    reply: str | None = None
    if isinstance(end, TurnEnded):
        closed = turns.list_closed(prompt_id=end.prompt_id)
        ending |= closed
        replied |= closed
        reply = stop_reply(data=row.data)
    for found in reading:
        assert found.reading_turn_index is not None
        if found.launch_seq != launch.seq or found.reading_turn_index not in ending:
            continue
        if outcome != "stop":
            attend(send=found, reason=outcome, at=row.at)
        else:
            assert isinstance(end, TurnEnded)
            if end.data.user_stop:
                continue
            mailed = None
            if found.box == "dock":
                read = Place(at=found.read_at or found.created_at, seq=0)
                after = turns.drain(turn_index=found.reading_turn_index) or read
                mailed = mailed_user(session=session, send=found, after=after, until=place)
            if reply is not None and found.reading_turn_index in replied:
                _answer_record(record=found, at=row.at)
            elif mailed is not None:
                _answer_record(record=found, at=mailed)
            elif found.box == "dock" and opened_change_card:
                _answer_record(record=found, at=row.at)
            else:
                found.state = "finished_unanswered"
                found.reason = None
                found.updated_at = row.at
        session.add(found)
        append_in_transaction(session=session, event=record_changed(record=found, source="sidecar"))


def answer_records_with_mail(*, session: Session, mail: MailSent, row: FactoryEventRow) -> None:
    """Answer each ``read`` coordinator-panel record of the sender's whose
    reading turn runs in its newest launch, out of Claude Code's queue, when
    the sender sent the user a message, stored as ``row``. A Chat record
    waits for its reply (``settle_records_at_turn_end``), as a panel record
    with no message does. Runs in the
    transaction that stores ``mail``, after it is stored
    (``tray_joins.answer_sends_with_mail``), which only calls it for a
    message to the user."""
    if mail.session_id is None:
        return
    record = FactorySendRecordRow
    reading = _writer_records(
        session=session, session_id=mail.session_id, user_id=mail.user_id, project_id=mail.project_id,
        matching=and_(record.state == "read", record.box == "dock", col(record.reading_turn_index).is_not(None)),
    )
    launch = launch_of(session=session, session_id=mail.session_id, seq=UNSTORED_SEQ) if reading else None
    if launch is None:
        return
    turns = LaunchTurns(session=session, launch=launch)
    for found in reading:
        assert found.reading_turn_index is not None
        if found.launch_seq != launch.seq or not turns.is_open(turn_index=found.reading_turn_index):
            continue
        if turns.waits_in_queue(turn_index=found.reading_turn_index):
            continue
        _answer_record(record=found, at=row.at)
        session.add(found)
        append_in_transaction(session=session, event=record_changed(record=found, source="sidecar"))


def attend_records_at_launch_end(
    *, session: Session, session_id: str, user_id: str, project_id: str, before: int, at: datetime,
    attention: TrayAttentionReason,
) -> None:
    """When the writer's launch stored before ``before`` ends at ``at``, a
    newer launch starts or Cowork quits, move each record of an older launch
    that a prompt read to ``needs_attention`` for ``attention``, as a read
    tray send moves (``tray_joins.return_undrainable_sends``). A ``queued``
    record that a prompt marked, whose written write never landed, is
    typed and read at that prompt first. A ``written`` record no prompt
    carried waits for its submit check. One with no check moves the same way
    where no hook could report that prompt
    (``tray_joins.beyond_confirming``), and otherwise for
    ``typed_not_sent``: it was typed under a turn that never ended, and it
    went with the process that held it."""
    record = FactorySendRecordRow
    for found in _writer_records(
        session=session, session_id=session_id, user_id=user_id, project_id=project_id,
        matching=and_(col(record.launch_seq) < before, col(record.box).not_in(_FIXED_LINE_BOXES), or_(
            record.state == "read",
            and_(record.state == "queued", col(record.reading_turn_index).is_not(None)),
            and_(record.state == "written", col(record.check_due_at).is_(None)),
        )),
    ):
        lost = found.state == "written" and not beyond_confirming(session=session, send=found, before=before)
        if found.state == "queued":
            assert found.typed_at is not None
            _type(session=session, record=found, at=found.typed_at)
            _read(record=found, at=found.typed_at)
        attend(send=found, reason="typed_not_sent" if lost else attention, at=at)
        session.add(found)
        append_in_transaction(session=session, event=record_changed(record=found, source="sidecar"))


def due_records(*, now: datetime) -> tuple[ColumnElement[bool], ...]:
    """The records whose check fell due by ``now`` and that still wait on
    it: a ``written`` one no prompt carried, and a ``queued`` one no prompt
    marked that doesn't wait on the user's dialog (``needs_you``)."""
    record = FactorySendRecordRow
    return (
        col(record.check_due_at).is_not(None), col(record.check_due_at) <= now,
        or_(
            record.state == "written",
            and_(record.state == "queued", col(record.typed_at).is_(None),
                 or_(col(record.reason).is_(None), record.reason != "needs_you")),
        ),
    )


def settle_due_records(*, session: Session, now: datetime) -> int:
    """Move each record whose check fell due by ``now`` to
    ``needs_attention`` at ``now``, ``typed_not_sent`` or
    ``queued_too_long``, with its change event; how many moved. A
    ``written`` record whose writer's hooks can no longer confirm a prompt
    drops its check instead (``tray_joins.hooks_can_confirm``). Runs under
    the writer lock (``tray_checks.settle_due_sends``)."""
    record = FactorySendRecordRow
    due = session.exec(select(record).where(*due_records(now=now)).order_by(
        col(record.check_due_at), col(record.record_id),
    )).all()
    moved: list[FactorySendRecordRow] = []
    for found in due:
        session.add(found)
        if found.state == "written" and not hooks_can_confirm(session=session, send=found):
            found.check_due_at = None
            continue
        attend(send=found, reason="queued_too_long" if found.state == "queued" else "typed_not_sent", at=now)
        moved.append(found)
    session.flush()
    for found in moved:
        append_in_transaction(session=session, event=record_changed(record=found, source="sidecar"))
    return len(moved)
