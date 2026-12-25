"""A tray send's change event, and its joins on its recipient's turns and saves.

A send is read when its recipient's UserPromptSubmit holds the whole message:
the send id and every typed part, in order (``holds_whole_message``). When
Claude Code queued that prompt under a running turn (``tray_turns``), the user
can still take it back into the input, so the send stays ``next_step`` until
the prompt's queue drains, and the join on the turn end that drains it reads
the send at that end's time. When the prompt's hook lands after that turn
end, the prompt's own join reads the send at that time. The send's reading
turn is the prompt's turn: the turn it ran as on its own, the running turn a
tool step folded it into, or the drained turn Claude Code ran it in after
the turn end. It is answered when a turn end that ends the reading turn
carries a reply, or when the recipient saves the send's page while the
reading turn is open. An edit of the page's file made outside Cowork, which
the sidecar keeps as an ``external`` version, answers the send only when the
reading turn ran when the sidecar kept it and holds the recipient's own
Edit, Write or MultiEdit step on that file that made it. The step's
PostToolUse can reach the sidecar before or after the edit, so the join runs
at each (``answer_sends_with_outside_edit`` and
``answer_sends_at_edit_step``). A step made the kept edit when it came
after the sidecar kept the page's previous version and after the join that
last answered the send, so a step an earlier answer used makes no later
version. When the step's PostToolUse lands after the keep, the step made
the newest edit kept in the reading turn only while the file still holds
that edit, since the step wrote the file before its PostToolUse. A send
read at a drain is also answered by the newest version of its page the
recipient saved, or made with such a step, in the reading turn before the
read: after the drain when Claude Code ran the prompt in a drained turn,
and after the prompt when a tool step folded it into the running turn. A
join that fails is logged and changes nothing, so it never fails the hook,
the turn end or the save it runs in.

A send the user took back is read again only by a prompt whose hook started
at or after the take-back key: the user submitted the message again. With
``restored`` evidence that time is when desktop main's mirror first drew
Cowork's message back in the input box, key or no key, as when the user's
UserPromptSubmit hook blocks the prompt. A prompt's hook starts at its
Enter, and the relay says when its shim started
(``TurnStartedData.hook_started_at``); without that start, the prompt's own
time stands in. A prompt whose hook started before the key or the draw and
lands after its report is the prompt the user took back, whatever order the
two reached the sidecar in. When the key's screen showed that it put the prompt back in
the input (``fresh`` or ``restored``), that prompt's turn ends as it lands,
since Claude Code runs nothing (``tray_phantoms``). A read send whose reading
turn the user's own Esc or Ctrl+C stops before it shows anything returns at
that Interrupt when desktop main reported the key first (``_return_restored``). A ``typed`` or ``next_step`` send that no prompt of the
writer's newest launch can read anymore, since Claude Code's queue goes with
its process, returns with ``not_delivered`` when that launch ends or a newer
one starts.

A returned send that is not closed (``closed_for_good``) is read too when the
prompt holds its whole message, as when the user submits again what a
blocking hook or a restore left for them to submit. Its notes then leave the
tray, and desktop main, which watches a send until the sidecar closes it,
watches that read as any other. Such a send closes for good once a newer
send to the same writer carries one of its notes (``close_carried_returns``),
or when the writer holds more than ``TRAY_REOPENABLE_KEPT`` of them, oldest
first. A records delete of the writer closes each of its sends that may
still change (``close_sends_at_records_delete``), since the turns they wait
on go with it. A send the user's stopping hook returned closes at once: Claude Code
keeps the stopped prompt in the writer's conversation. Back to tray
(``tray.take_back_send``) keeps an answered send's reply, ``answered_at``
and ``answered_version``, since that send never reads again and the
writer's answer still stands. Every other return clears them
(``return_send``), so a reply with the same text answers the send's next
read. A closed send is never read again: its notes stay in the tray, and the
writer may get them twice. A later prompt that holds a closed send's whole
message only becomes the prompt whose turn desktop main's later reports of it
end (``tray._end_closed_send_turn``). A prompt that holds only part of a
message, as when the user's Enter cut Cowork's typing short, reads no send: a
sending send goes back to the tray on desktop main's report, and a returned
one keeps its notes there. The prompt still labels the page's text it holds.

A prompt the stream will store cut, but not redacted, keeps the digest of
its whole text (``prompt_digest`` on its ``turn.started``), so desktop main
can confirm the submit of a message over 8,192 characters. The prompt's text
itself is stored cut, as before.
"""

import logging
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from operator import attrgetter
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, get_args

from pydantic import BaseModel, ValidationError
from sqlalchemy import ColumnElement, and_, or_, true
from sqlmodel import Session, col, select

from cowork.coding.redaction import redact_text
from cowork.factory.claude_hook_mapping import HookObservation
from cowork.factory.claude_hook_watch import policy_at
from cowork.factory.contract import TRAY_QUEUED_CHECK_SECONDS, TRAY_SUBMIT_CHECK_SECONDS
from cowork.factory.event_stream import append_in_transaction, bounded_data
from cowork.factory.events import (
    FactoryEvent,
    STREAM_SOURCES,
    MailSent,
    PromptSpan,
    Stopped,
    ToolUsed,
    TraySendChanged,
    TraySendChangedData,
    TurnEnded,
    TurnEndedData,
    TurnStarted,
)
from cowork.factory.mail import USER_RECIPIENT
from cowork.factory.measurement_contracts import EventSource
from cowork.factory.findings_document import shared_findings
from cowork.factory.models import (
    FactoryClaudeHookState,
    FactoryEventRow,
    FactorySessionRow,
    LibraryPageRow,
    LibraryTraySendNoteRow,
    LibraryTraySendRow,
    PageVersionRow,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.tray_contracts import (
    TRAY_OPEN_STATES,
    TRAY_REOPENABLE_KEPT,
    TRAY_REOPENABLE_REASONS,
    TrayAttentionReason,
    TrayReason,
    TrayTakeBackEvidence,
)
from cowork.factory.tray_message import (
    TrayMessagePart,
    TraySpanLabel,
    holds_whole_message,
    prompt_digest,
    prompt_spans,
)
from cowork.factory.tray_phantoms import restored_prompt_end
from cowork.factory.tray_reopen import reopen_go_used, withdraw_reopen
from cowork.factory.tray_turns import (
    UNSTORED_SEQ,
    LaunchTurns,
    PendingEnd,
    PendingPrompt,
    Place,
    launch_events,
    launch_of,
    placed_after,
    placed_before,
    stored_prompt_digest,
)

logger = logging.getLogger(__name__)

#: The states a send moves to ``read`` from, beside a ``needs_attention``
#: send that no prompt held in time (``typed_not_sent``): its message may
#: still wait in the writer's input, and the user may submit it late.
UNREAD_STATES = ("sending", "typed", "next_step", "returned")
#: The states a send is answered from.
READ_STATES = ("read", "answered")
#: The states of a send typed into the writer that only a prompt can still read.
_TYPED_STATES = ("typed", "next_step")
#: A send id as ``tray.send_notes`` makes it, which every message carries.
_SEND_ID = re.compile(r"snd_[0-9a-f]{32}")
#: The take-back evidence that says Claude Code runs nothing of Cowork's
#: prompt: the key put it back in the input, or the user's hook stopped it.
_PUT_BACK: frozenset[TrayTakeBackEvidence] = frozenset({"fresh", "restored", "stopped"})
#: The take-back evidence that says the input box held Cowork's message
#: again, or Claude Code drew the stop row for it, key or no key.
DRAWN_EVIDENCE: frozenset[TrayTakeBackEvidence] = frozenset({"restored", "stopped"})
#: The returns of a send whose message Cowork typed and entered, which
#: desktop main keeps reporting on after the sidecar closes them, so a later
#: prompt that holds their message is the one those reports name.
_ENTERED_RETURNS: frozenset[TrayReason] = frozenset({"taken_back", "taken_back_by_user", "stopped_by_hook"})
#: How long a typed send waits for the prompt that holds its message
#: (``TRAY_SUBMIT_CHECK_SECONDS``), and a queued send waits in desktop main's
#: queue (``TRAY_QUEUED_CHECK_SECONDS``), before it reads Needs attention.
SUBMIT_CHECK = timedelta(seconds=TRAY_SUBMIT_CHECK_SECONDS)
QUEUED_CHECK = timedelta(seconds=TRAY_QUEUED_CHECK_SECONDS)
#: The Claude Code tools whose step writes the file its input's ``file_path`` names.
EditTool = Literal["Edit", "Write", "MultiEdit"]
EDIT_TOOLS: tuple[EditTool, ...] = get_args(EditTool)


class CheckedSend(Protocol):
    """A tray send or a text send's record (``send_records``): the fields
    its timed checks and its move to ``needs_attention`` read and write."""

    state: str
    reason: str | None
    updated_at: datetime
    check_due_at: datetime | None


class WriterSend(Protocol):
    """A tray send or a text send's record: the writer it went to."""

    owner_user_id: str
    project_id: str
    session_id: str


class TypedSend(CheckedSend, WriterSend, Protocol):
    """A tray send or a text send's record that Cowork typed into its writer's tab, in the turn ``writer_state``
    names."""

    harness: str
    writer_state: str | None
    reading_turn_index: int | None


class _EditInput(BaseModel):
    """The file an Edit, Write or MultiEdit step's input names."""

    file_path: str


class _EditStep(BaseModel):
    """A stored ``tool.used`` of a successful Edit, Write or MultiEdit step,
    as far as it names the file the step wrote."""

    tool_name: EditTool
    success: Literal[True]
    input: _EditInput


def closed_for_good(*, send: LibraryTraySendRow, launch: FactoryEventRow | None, active: bool) -> bool:
    """Whether the sidecar closed ``send`` for good, so that no later prompt,
    restore, key report or Stop changes it, against the newest launch of its
    writer, ``launch``, open when ``active``. A resolved send is closed. So is
    a returned one, unless the user's key or a restore returned it
    (``TRAY_REOPENABLE_REASONS``) in the writer's launch that still runs and
    the sidecar has not closed it since (``closed_at``): the user can submit
    that message again from the input or the prompt history, and desktop main
    watches the send until it closes. Claude Code's input goes with its
    process, so the launch's end or a newer launch closes such a send too."""
    if send.state == "resolved":
        return True
    if send.state != "returned":
        return False
    if send.reason not in TRAY_REOPENABLE_REASONS or send.closed_at is not None:
        return True
    return launch is None or not active or send.taken_back_at is None or send.taken_back_at < launch.at


def send_changed(
    *, session: Session, send: LibraryTraySendRow, source: EventSource, at: datetime | None = None,
) -> TraySendChanged:
    """The event that tells the window a send's state changed, at ``at`` when
    the change happened before the send's update: a take-back's key."""
    return TraySendChanged(
        user_id=send.owner_user_id, project_id=send.project_id, session_id=send.session_id,
        harness=send.harness, work_item_id=send.work_item_id, source=source, at=at or send.updated_at,
        data=TraySendChangedData(
            send_id=send.send_id, page_id=send.page_id, state=send.state, reason=send.reason,
            note_count=send.note_count,
        ),
    )


def _late(*, send: LibraryTraySendRow) -> bool:
    """Whether ``send`` is a ``needs_attention`` send no prompt held in time,
    which a prompt that holds its whole message still reads: the user
    submitted the waiting message late or the reopened writer reported its prompt late."""
    return send.state == "needs_attention" and send.reason in ("typed_not_sent", "reopen_unconfirmed")


def attend(*, send: CheckedSend, reason: TrayAttentionReason, at: datetime) -> None:
    """Move ``send`` to ``needs_attention`` for ``reason`` at ``at``. A tray
    send's notes stay out of the tray, and a record keeps its text; only the
    user's Retry types either again (``tray.retry_send``,
    ``send_records.write_send_record``). Its reading turn and delivery stay
    for the record."""
    send.state = "needs_attention"
    send.reason = reason
    send.updated_at = at
    send.check_due_at = None


def submit_check(*, send: CheckedSend, since: datetime) -> None:
    """Set a typed send's check, due ``TRAY_SUBMIT_CHECK_SECONDS`` after
    ``since``: Cowork's Enter, the latest ``written`` report, or the end of
    the writer's turn the send was typed under (``tray_checks``)."""
    send.check_due_at = since + SUBMIT_CHECK


def hooks_can_confirm(*, session: Session, send: WriterSend) -> bool:
    """Whether a hook of the send's hosted writer can confirm the prompt that
    holds its message (``SessionProjection.hooks_can_confirm``). A writer
    with no Agents row has no cause against it. A Claude Code row learns that
    its hooks went off only from a later turn no hook opened, so a hook
    policy of the launch that names a cause (``ClaudeHookPolicy``) counts
    from its report until a hook arrives after it."""
    row = session.get(FactorySessionRow, send.session_id)
    if row is not None and not SessionProjection.model_validate(row.projection).hooks_can_confirm:
        return False
    launch = launch_of(session=session, session_id=send.session_id, seq=UNSTORED_SEQ)
    policy = policy_at(session=session, launch=launch, at=datetime.now(UTC)) if launch is not None else None
    if policy is None or policy.cause is None:
        return True
    state = session.get(FactoryClaudeHookState, send.session_id)
    heard = state.last_accepted_at if state is not None and state.launch_seq == policy.launch_seq else None
    return heard is not None and heard >= policy.at


def prompt_check(*, session: Session, send: TypedSend, since: datetime) -> None:
    """Set the check of a message Cowork typed into a hosted tab
    (``submit_check``), or none while no hook of the tab can confirm its
    prompt (``hooks_can_confirm``), since the check would call a message the
    agent read unsent. The message then stays as it was typed until the
    writer's launch ends, when it needs attention (``beyond_confirming``)."""
    if hooks_can_confirm(session=session, send=send):
        submit_check(send=send, since=since)
    else:
        send.check_due_at = None


def turn_end_check(*, session: Session, send: TypedSend, at: datetime) -> None:
    """Start the check of a message typed at the next step of the turn that
    ended at ``at`` (``prompt_check``). A message typed while the tab's
    hooks reported no turn that ran gets none: the turn that ended isn't the
    one it was typed under."""
    if _typed_under_turn(session=session, send=send, end=at):
        prompt_check(session=session, send=send, since=at)


def _typed_under_turn(*, session: Session, send: TypedSend, end: datetime) -> bool:
    """Whether a turn that the hooks of the writer's newest launch reported,
    and that began before desktop main reported the message typed, had no
    end before ``end`` (``LaunchTurns.ran_to``). A turn that ended earlier
    started the message's check then, which may have been dropped since."""
    launch = launch_of(session=session, session_id=send.session_id, seq=UNSTORED_SEQ)
    return launch is not None and LaunchTurns(session=session, launch=launch).ran_to(
        place=Place(at=send.updated_at, seq=UNSTORED_SEQ), end=end,
    )


def hook_turn_ran(*, session: Session, send: TypedSend, at: datetime) -> bool:
    """Whether a turn that the hooks of the writer's newest launch reported
    ran at ``at``, by the agent list too (``LaunchTurns.runs_unlisted_at``).
    Its end then starts the check of a message typed under it
    (``turn_end_check``)."""
    launch = launch_of(session=session, session_id=send.session_id, seq=UNSTORED_SEQ)
    return launch is not None and LaunchTurns(session=session, launch=launch).runs_unlisted_at(
        place=Place(at=at, seq=UNSTORED_SEQ),
    )


def _went_with_its_turn(*, session: Session, send: TypedSend, before: int) -> bool:
    """Whether a turn that the hooks of the writer's newest launch stored
    before ``before`` reported, and that began before desktop main reported
    the message typed, never ended: Claude Code's or Codex's queue still held
    the message."""
    launch = launch_of(session=session, session_id=send.session_id, seq=before)
    return launch is not None and LaunchTurns(session=session, launch=launch).never_ended_from(
        place=Place(at=send.updated_at, seq=UNSTORED_SEQ),
    )


def beyond_confirming(*, session: Session, send: TypedSend, before: int = UNSTORED_SEQ) -> bool:
    """Whether Cowork typed and entered ``send``, a tray send or a text
    send's record that waits for its prompt, where no hook could report that
    prompt, so a missing prompt says nothing of whether the writer read it:
    it has no submit check (``prompt_check``), and one typed into a working
    writer no hook-reported turn that still runs, whose end would start that
    check (``turn_end_check``). A turn that ended with no check left says
    the tab's hooks stopped. ``before`` as in ``_went_with_its_turn``."""
    if send.harness in STREAM_SOURCES or send.check_due_at is not None or send.reading_turn_index is not None:
        return False
    if send.state not in (*_TYPED_STATES, "written"):
        return False
    return send.writer_state != "working" or not _went_with_its_turn(session=session, send=send, before=before)


def queue_check(*, send: CheckedSend, now: datetime) -> None:
    """Set or keep a ``queued`` send's check after its move to ``queued`` or
    a change of its reason at ``now``. A send that waits on the user's
    dialog (``needs_you``) gets none, and a send whose check already runs
    keeps it, so the check counts from the later of its queuing (or the end
    of its ``needs_you`` wait) and the writer's last turn end, which each turn
    end moves on (``read_drained_sends``)."""
    if send.state != "queued" or send.reason == "needs_you":
        send.check_due_at = None
    elif send.check_due_at is None:
        send.check_due_at = now + QUEUED_CHECK


@contextmanager
def _join(*, session: Session, join: str) -> Iterator[None]:
    """Run a join in a savepoint. A failure rolls the join back, is logged, and goes no further."""
    # The caller's own pending writes flush first, so an error in them is never logged as the join's.
    session.flush()
    try:
        with session.begin_nested():
            yield
    except Exception:
        logger.exception("A tray send join failed", extra={"event": "factory_tray_join_failed", "join": join})


def _writer_sends(
    *, session: Session, session_id: str | None, user_id: str, project_id: str, matching: ColumnElement[bool],
) -> Sequence[LibraryTraySendRow]:
    """The writer's sends that match ``matching``, oldest first."""
    return session.exec(select(LibraryTraySendRow).where(
        LibraryTraySendRow.session_id == session_id, LibraryTraySendRow.owner_user_id == user_id,
        LibraryTraySendRow.project_id == project_id, matching,
    ).order_by(col(LibraryTraySendRow.created_at), col(LibraryTraySendRow.send_id))).all()


def notes_on_their_way(*, session: Session, owner: str, session_id: str, queued: bool = True) -> bool:
    """Whether Library notes the user sent the writer will still start or join a turn of its own: a send in its queue,
    unless ``queued`` leaves that out, on its way to it, or typed with no prompt that read it yet. A stalled send waits for the user's Retry
    (``TRAY_RETRY_STATES``), and a ``proposed`` one for the go that reopens an ended writer."""
    return session.exec(select(LibraryTraySendRow.send_id).where(
        LibraryTraySendRow.session_id == session_id, LibraryTraySendRow.owner_user_id == owner,
        col(LibraryTraySendRow.state).in_(("sending", *(("queued",) if queued else ()), *_TYPED_STATES)),
    ).limit(1)).first() is not None


def _recipient_sends(*, session: Session, event: FactoryEvent, states: Sequence[str]) -> Sequence[LibraryTraySendRow]:
    return _writer_sends(
        session=session, session_id=event.session_id, user_id=event.user_id, project_id=event.project_id,
        matching=col(LibraryTraySendRow.state).in_(states),
    )


def _with_whole_prompt_digest(*, started: TurnStarted) -> TurnStarted:
    """``started`` with the digest of its whole prompt when the stream will
    store the prompt changed and redaction changed nothing, so only the cut
    changed it. A prompt redaction changes keeps no digest: its submit never
    confirms, and the prompt's text is never sent."""
    prompt = started.data.prompt
    if not prompt or bounded_data(event=started).get("prompt") == prompt or redact_text(prompt) != prompt:
        return started
    data = started.data.model_copy(update={"prompt_digest": prompt_digest(text=prompt)})
    return started.model_copy(update={"data": data})


def _taken_back_after(*, send: LibraryTraySendRow, began: datetime) -> bool:
    """Whether a key, a restore or a stop row that desktop main reported for
    the returned or resolved ``send`` came after a prompt whose hook began
    at ``began``: that prompt is the one the report took back."""
    return send.state in ("returned", "resolved") and send.taken_back_at is not None and began < send.taken_back_at


def _tracked_when_closed(*, send: LibraryTraySendRow) -> bool:
    """Whether desktop main still reports on the prompt of ``send`` once the
    sidecar closed it for good: a resolved send, or a return of a message
    Cowork entered (``_ENTERED_RETURNS``)."""
    return send.state == "resolved" or send.reason in _ENTERED_RETURNS


def prompt_began(*, at: datetime, hook_started_at: datetime | None) -> datetime:
    """When a prompt stamped ``at`` was submitted, as far as the sidecar
    knows: when Cowork's relay started its UserPromptSubmit, which Claude
    Code runs at the prompt's Enter, and else ``at``. Never after ``at``."""
    return at if hook_started_at is None else min(hook_started_at, at)


def _stored_start(*, row: FactoryEventRow) -> datetime | None:
    """The relay's start a stored ``turn.started`` holds, or None."""
    started = row.data.get("hook_started_at") if isinstance(row.data, dict) else None
    return datetime.fromisoformat(started) if isinstance(started, str) else None


def taken_back_before_relay(*, send: LibraryTraySendRow, key: datetime | None, began: datetime | None) -> bool:
    """Whether the take-back ``key`` came at or after Cowork's Enter and
    before the sidecar answered the hook of the first prompt that read the
    send (``relayed_at``), and not before that hook started (``began``, the
    relay's start, None when the relay sent none). Claude Code 2.1.337 puts
    the prompt that Enter submitted back in its input for an Esc or Ctrl+C
    that lands then: with an Interrupt when the prompt's hooks already ran,
    and with none when the key cancels a hook still running, Cowork's relay
    included, since Claude Code waits for its answer. A key while a slower
    hook of the user's own still runs falls after ``relayed_at``: only the
    screen's evidence at the key returns that send (``tray._take_back``). A
    prompt whose hook started after the key is the user's own submit, as
    after a key whose restore no prompt reached, so it reads the send; when
    the key did put that prompt back, desktop main's ``restored`` report at
    the restore's draw returns it. A returned send's key belongs to an
    earlier prompt."""
    return (
        send.state != "returned" and send.entered_at is not None and send.relayed_at is not None
        and key is not None and send.entered_at <= key < send.relayed_at and (began is None or began <= key)
    )


class _PendingQueue(NamedTuple):
    """``LaunchTurns.place`` of a prompt the stream is about to store, and
    the turn end that drained it into a drained turn (``LaunchTurns.drain``)."""

    queued: bool
    drained_at: datetime | None
    ended_at: datetime | None = None
    drain: Place | None = None


def _prompt_queue(*, session: Session, started: TurnStarted, at: datetime) -> _PendingQueue:
    """Whether Claude Code queued the prompt ``started`` holds, which isn't
    stored yet, under a running turn of the writer's newest launch, and when
    a turn end stored before it drained that queue."""
    assert started.session_id is not None
    launch = launch_of(session=session, session_id=started.session_id, seq=UNSTORED_SEQ)
    if launch is None:
        return _PendingQueue(queued=False, drained_at=None)
    stored = bounded_data(event=started)
    prompt = PendingPrompt(
        place=Place(at=at, seq=UNSTORED_SEQ), turn_index=started.data.turn_index, prompt_id=started.prompt_id,
        digest=stored_prompt_digest(data=stored), started_at=started.data.hook_started_at,
    )
    turns = LaunchTurns(session=session, launch=launch, prompt=prompt)
    queue = turns.place(turn_index=started.data.turn_index)
    return _PendingQueue(
        queued=queue.queued, drained_at=queue.drained_at, ended_at=queue.ended_at,
        drain=turns.drain(turn_index=started.data.turn_index),
    )


def _named_sends(*, session: Session, started: TurnStarted, prompt: str) -> Sequence[LibraryTraySendRow]:
    """The recipient's sends, in any state, whose ids the prompt names. Only
    those are read, so a prompt costs the same whatever the writer's send
    history holds."""
    ids = set(_SEND_ID.findall(prompt))
    if not ids:
        return []
    return _writer_sends(
        session=session, session_id=started.session_id, user_id=started.user_id, project_id=started.project_id,
        matching=col(LibraryTraySendRow.send_id).in_(sorted(ids)),
    )


def _read(
    *, session: Session, started: TurnStarted, relayed_at: datetime | None,
) -> tuple[TurnStarted, list[FactoryEvent]]:
    """Read and label the sends the prompt ``started`` holds, and label the
    text send it carries as typed and read it (``send_records.typed_record_labels``).
    ``relayed_at`` is when the sidecar answers the prompt's hook, its
    receipt by default."""
    prompt = started.data.prompt
    if not prompt:
        return started, []
    at = started.at or datetime.now(UTC)
    began = prompt_began(at=at, hook_started_at=started.data.hook_started_at)
    relay_began = None if started.data.hook_started_at is None else began
    queue: _PendingQueue | None = None
    labels: list[PromptSpan] = []
    changes: list[FactoryEvent] = []
    restored: TurnEnded | None = None
    writer: tuple[FactoryEventRow | None, bool] | None = None
    for send in _named_sends(session=session, started=started, prompt=prompt):
        parts = [TrayMessagePart.model_validate(part) for part in send.parts]
        # A message cut short still marks the page's text it holds, and so
        # does one the user submits again from Claude Code's history.
        labels.extend(prompt_spans(
            prompt=prompt, parts=parts, spans=[TraySpanLabel.model_validate(span) for span in send.spans],
        ))
        # A proposed send reads at the first prompt of the launch that reopened its ended writer.
        if not (
            send.state in (*UNREAD_STATES, "resolved") or _late(send=send)
            or (send.state == "proposed" and reopen_go_used(session=session, send=send))
        ) or not holds_whole_message(prompt=prompt, send_id=send.send_id, parts=parts):
            continue
        closed = send.state == "resolved"
        if send.state == "returned":
            if writer is None:
                assert started.session_id is not None
                newest = launch_of(session=session, session_id=started.session_id, seq=UNSTORED_SEQ)
                writer = (newest, newest is not None)
            closed = closed_for_good(send=send, launch=writer[0], active=writer[1])
        if closed and not _tracked_when_closed(send=send):
            continue
        if _taken_back_after(send=send, began=began):
            # A report took this prompt back after its hook started; the hook
            # landed after the report.
            assert send.taken_back_at is not None
            if send.taken_back_evidence in _PUT_BACK and restored is None:
                if queue is None:
                    queue = _prompt_queue(session=session, started=started, at=at)
                if not queue.queued:
                    # The key put the prompt back in the input, so Claude Code runs nothing.
                    restored = restored_prompt_end(prompt=started, at=max(at, send.taken_back_at))
                elif send.taken_back_evidence in DRAWN_EVIDENCE and queue.drained_at is None:
                    # The box holds the queued prompt, which a hook blocked
                    # or Up took back, or a hook stopped it, so it never
                    # drains. The turn it queued under runs on.
                    restored = restored_prompt_end(prompt=started, at=max(at, send.taken_back_at), historical=True)
            continue
        if closed:
            # The user submitted a closed send's message again: the send
            # stays as it is, and desktop main's later reports of this
            # prompt end its turn (``tray._end_closed_send_turn``).
            send.reading_turn_index = started.data.turn_index
            send.reading_prompt_id = started.prompt_id
            session.add(send)
            continue
        if send.relayed_at is None:
            send.relayed_at = max(at, relayed_at or at)
        if taken_back_before_relay(send=send, key=send.taken_back_at, began=relay_began):
            # The user's key came between Cowork's Enter and this prompt's
            # relay, and put the prompt back in the input.
            assert send.taken_back_at is not None
            return_taken_back(session=session, send=send, taken_at=send.taken_back_at, evidence=None)
            send.updated_at = at
            session.add(send)
            changes.append(send_changed(session=session, send=send, source="sidecar"))
            continue
        if queue is None:
            queue = _prompt_queue(session=session, started=started, at=at)
        before = (send.state, send.reason)
        send.reason = None
        send.check_due_at = None
        send.reading_turn_index = started.data.turn_index
        send.reading_prompt_id = started.prompt_id
        if queue.queued and queue.drained_at is None:
            # The user can take the prompt back until its queue drains, so the
            # turn end that drains it reads the send (``read_drained_sends``).
            send.state = "next_step"
        else:
            # A prompt's hook that lands after the turn end that drained its
            # queue reads the send at that end's time.
            send.state = "read"
            send.read_at = queue.drained_at or at
        session.add(send)
        if (send.state, send.reason) != before:
            send.updated_at = send.read_at or at
            changes.append(send_changed(session=session, send=send, source="sidecar"))
        if queue.drained_at is not None:
            changes.extend(_answer_with_save(
                session=session, send=send, after=queue.drain or Place(at=at, seq=UNSTORED_SEQ),
                drained=queue.drained_at, until=queue.ended_at,
            ))
    if restored is not None:
        changes.append(restored)
    # send_records imports tray, which imports this module.
    from cowork.factory.send_records import typed_record_labels

    typed = typed_record_labels(session=session, started=started, at=at)
    labels.extend(typed.spans)
    if typed.changed is not None:
        changes.append(typed.changed)
    if not labels:
        return started, changes
    # The send's labels name what Cowork typed: the user's notes and the
    # page's fenced text, and a text send's words the user typed in Chat or
    # the coordinator's panel. A span desktop main's input receipt gave the
    # same text says less, as one that reads the fence as typed.
    kept = [span for span in started.data.spans if not any(
        span.start < label.end and label.start < span.end for label in labels
    )]
    data = started.data.model_copy(update={"spans": sorted([*kept, *labels], key=attrgetter("start", "end"))})
    return started.model_copy(update={"data": data}), changes


def _replied_turns(*, session: Session, ended: TurnEnded) -> frozenset[int]:
    """The turns ``ended``, which isn't stored yet, ends with its reply in
    the writer's newest launch: its own, the turns that share its prompt id
    and that a tool step folded into it, and a drained turn's prompts. A
    turn it ends that had ended before, with no end of its own in view, as
    when the agent list saw it end and the end is a later prompt's whose
    hook never came, takes no reply (``LaunchTurns.replied_at``). A turn of
    its own prompt id that the agent list's end closed before a prompt with
    a new id came takes it, though the late Stop ends nothing, so a send
    that turn read is still answered (``LaunchTurns.list_closed``)."""
    assert ended.session_id is not None
    launch = launch_of(session=session, session_id=ended.session_id, seq=UNSTORED_SEQ)
    if launch is None:
        return frozenset()
    place = Place(at=ended.at or datetime.now(UTC), seq=UNSTORED_SEQ)
    end = PendingEnd(place=place, turn_index=ended.data.turn_index, prompt_id=ended.prompt_id)
    turns = LaunchTurns(session=session, launch=launch, end=end)
    return turns.replied_at(place=place) | turns.list_closed(prompt_id=ended.prompt_id)


def stop_reply(*, data: object) -> str | None:
    """The reply a turn end's ``data``, as the stream stores it, carries
    when the turn stopped with one."""
    try:
        ended = TurnEndedData.model_validate(data)
    except ValidationError:
        return None
    if ended.reason != "stop" or ended.reply is None or not ended.reply.strip():
        return None
    return ended.reply


def _reply(*, ended: TurnEnded) -> str | None:
    """The reply ``ended`` carries, as the stream stores it, when the turn stopped with one."""
    return None if ended.data.reason != "stop" else stop_reply(data=bounded_data(event=ended))


def _stored_reply(*, session: Session, end: Place) -> tuple[str, datetime] | None:
    """The reply of the stored turn end at ``end``, and its time, when the
    turn stopped with one. A ``stopped`` event carries none."""
    row = session.get(FactoryEventRow, end.seq)
    if row is None or row.kind != "turn.ended":
        return None
    reply = stop_reply(data=row.data)
    return None if reply is None else (reply, row.at)


def answered_sends(*, session: Session, ended: TurnEnded) -> list[LibraryTraySendRow]:
    """The read sends whose reading turn ``ended``, which isn't stored yet,
    ends, when it carries a reply to answer them with."""
    if _reply(ended=ended) is None:
        return []
    sends = _recipient_sends(session=session, event=ended, states=READ_STATES)
    if not sends:
        return []
    reading = _replied_turns(session=session, ended=ended)
    return [send for send in sends if send.reading_turn_index in reading]


def _answer(*, session: Session, ended: TurnEnded) -> list[TraySendChanged]:
    """Answer with the reply of ``ended`` each read send whose reading turn ``ended`` ends."""
    reply = _reply(ended=ended)
    if reply is None:
        return []
    return _answer_with_reply(
        session=session, sends=answered_sends(session=session, ended=ended), reply=reply,
        at=ended.at or datetime.now(UTC),
    )


def _answer_with_reply(
    *, session: Session, sends: Sequence[LibraryTraySendRow], reply: str, at: datetime,
) -> list[TraySendChanged]:
    """Answer each of ``sends`` with ``reply``, the reply of a turn end at ``at``."""
    changes = []
    for send in sends:
        if send.reply == reply:
            continue
        send.state = "answered"
        send.reply = reply
        send.reply_at = at
        send.updated_at = at
        send.answered_at = send.answered_at or at
        session.add(send)
        changes.append(send_changed(session=session, send=send, source="sidecar"))
    return changes


def return_send(*, send: LibraryTraySendRow, reason: TrayReason, at: datetime) -> None:
    """Return ``send`` to the tray for ``reason`` at ``at``, so its notes come
    back. A prompt that reads it later is the user's own submit, not Cowork's
    Enter, so the send drops its delivery (``entered_at``), its reading turn
    and read time, its reply and answer, and the hooks row desktop main
    reported after Cowork's Enter. Back to tray (``tray.take_back_send``)
    keeps its own code: it keeps the send's reading turn and an answered
    send's reply."""
    send.state = "returned"
    send.reason = reason
    send.updated_at = at
    clear_typing(send=send)


def clear_typing(*, send: LibraryTraySendRow) -> None:
    """Drop what Cowork's typing of ``send`` left: its Enter, its reading
    turn and read time, its reply and answer, the hooks row desktop main
    reported after the Enter, and its check (``return_send``)."""
    send.entered_at = None
    send.read_at = None
    send.reading_turn_index = None
    send.reading_prompt_id = None
    send.reply = None
    send.reply_at = None
    send.answered_at = None
    send.answered_version = None
    send.hooks_running_at = None
    send.hooks_done_at = None
    send.check_due_at = None


def return_taken_back(
    *, session: Session, send: LibraryTraySendRow, taken_at: datetime, evidence: TrayTakeBackEvidence | None,
    reason: TrayReason = "taken_back",
) -> None:
    """Return ``send`` to the tray as taken back by the user's key at
    ``taken_at``, with what the screen showed at the key, ``evidence``, for
    ``reason``: ``taken_back``, or ``stopped_by_hook`` when the user's hook
    stopped the prompt, which closes the send for good (``return_send``). A
    return that may still read closes the writer's oldest such sends past
    ``TRAY_REOPENABLE_KEPT`` for good."""
    return_send(send=send, reason=reason, at=taken_at)
    send.taken_back_at = taken_at
    send.taken_back_evidence = evidence
    session.add(send)
    if reason in TRAY_REOPENABLE_REASONS:
        _close_surplus_returns(session=session, send=send)


def _reopenable_returns(*, session: Session, send: LibraryTraySendRow, matching: ColumnElement[bool]) -> list[
    LibraryTraySendRow
]:
    """The writer's returned sends that may still read and that match
    ``matching``, oldest first, against the writer's newest launch."""
    session.flush()
    launch = launch_of(session=session, session_id=send.session_id, seq=UNSTORED_SEQ)
    found = _writer_sends(
        session=session, session_id=send.session_id, user_id=send.owner_user_id, project_id=send.project_id,
        matching=and_(
            LibraryTraySendRow.state == "returned", col(LibraryTraySendRow.reason).in_(TRAY_REOPENABLE_REASONS),
            col(LibraryTraySendRow.closed_at).is_(None), matching,
        ),
    )
    return [row for row in found if not closed_for_good(send=row, launch=launch, active=launch is not None)]


def _close_for_good(*, session: Session, sends: Sequence[LibraryTraySendRow]) -> None:
    """Close each of ``sends`` for good. Its state and reason stay, and the
    open list (``tray.list_sends``) drops it, which ends desktop main's watch."""
    now = datetime.now(UTC)
    for send in sends:
        send.closed_at = now
        session.add(send)


def _close_surplus_returns(*, session: Session, send: LibraryTraySendRow) -> None:
    """Close for good the writer's oldest returned sends that may still
    read, past the newest ``TRAY_REOPENABLE_KEPT``."""
    kept = _reopenable_returns(session=session, send=send, matching=true())
    _close_for_good(session=session, sends=kept[:max(0, len(kept) - TRAY_REOPENABLE_KEPT)])


def close_carried_returns(*, session: Session, send: LibraryTraySendRow) -> None:
    """Close for good each of the writer's returned sends that may still
    read and that carry one of the notes ``send`` now carries to the same
    writer: the user sent those notes again, so a resubmit of the older
    message would give the writer the notes twice and take them out of the
    tray for the wrong send."""
    notes = select(LibraryTraySendNoteRow.note_id).where(LibraryTraySendNoteRow.send_id == send.send_id)
    carrying = select(LibraryTraySendNoteRow.send_id).where(col(LibraryTraySendNoteRow.note_id).in_(notes))
    _close_for_good(session=session, sends=_reopenable_returns(session=session, send=send, matching=and_(
        col(LibraryTraySendRow.send_id).in_(carrying), LibraryTraySendRow.send_id != send.send_id,
        col(LibraryTraySendRow.created_at) <= send.created_at,
    )))


#: The ``needs_attention`` reasons of a send whose reading turn a stop
#: ended that the user's own Esc or Ctrl+C may have made: desktop main's
#: report of the key and Claude Code's Interrupt land in either order, and
#: Cowork's Stop lands before the Interrupt of its key, so the key may yet
#: say the stop put the prompt back in the input.
_STOPPED_READS: frozenset[TrayAttentionReason] = frozenset({"writer_stopped", "writer_interrupted"})


def working(*, send: LibraryTraySendRow) -> bool:
    """Whether the user's take-back may still return ``send`` as a ``read``
    one: it is ``read``, or a stop moved it to ``needs_attention``
    (``_STOPPED_READS``)."""
    return send.state == "read" or (send.state == "needs_attention" and send.reason in _STOPPED_READS)


def _return_restored(*, session: Session, ended: TurnEnded) -> list[TraySendChanged]:
    """Return each read send whose reading turn ``ended``, which isn't stored
    yet, ends with the user's own Esc or Ctrl+C and puts its prompt back in
    Claude Code's input (``LaunchTurns.restores``), when desktop main reported
    a take-back key after the prompt and by ``ended``. Desktop main reports
    the key at once, and Claude Code's Interrupt hook lands about 100 ms
    after it, so ``record_delivery`` keeps that key (``taken_back_at``) on a
    send it still finds read."""
    if not ended.data.user_stop:
        return []
    assert ended.session_id is not None
    sends = [
        send for send in _recipient_sends(session=session, event=ended, states=("read", "needs_attention"))
        if working(send=send) and send.taken_back_at is not None and send.reading_turn_index is not None
    ]
    launch = launch_of(session=session, session_id=ended.session_id, seq=UNSTORED_SEQ) if sends else None
    if launch is None:
        return []
    at = ended.at or datetime.now(UTC)
    place = Place(at=at, seq=UNSTORED_SEQ)
    turns = LaunchTurns(session=session, launch=launch, end=PendingEnd(
        place=place, turn_index=ended.data.turn_index, prompt_id=ended.prompt_id, user_stop=True,
    ))
    # Cowork's Stop may have ended the reading turn before this Interrupt of
    # the same Esc landed (``LaunchTurns.confirmed_at``).
    ending = turns.ended_at(place=place) | turns.confirmed_at(place=place)
    changes = []
    for send in sends:
        assert send.taken_back_at is not None and send.reading_turn_index is not None
        prompt = _reading_prompt(session=session, send=send)
        if prompt is None or prompt.seq < launch.seq or send.reading_turn_index not in ending:
            continue
        if not prompt_began(at=prompt.at, hook_started_at=_stored_start(row=prompt)) <= send.taken_back_at <= at:
            continue
        if not turns.restores(turn_index=send.reading_turn_index, prompt=Place(at=prompt.at, seq=prompt.seq)):
            continue
        return_taken_back(session=session, send=send, taken_at=send.taken_back_at, evidence=None)
        send.updated_at = at
        session.add(send)
        changes.append(send_changed(session=session, send=send, source="sidecar"))
    return changes


def observe_tray_turns(
    *, session: Session, observations: Sequence[HookObservation], relayed_at: datetime | None = None,
) -> list[HookObservation]:
    """The hook's observations, a prompt the stream will cut with its whole
    digest and a prompt that carries a send's id labeled with the send's
    spans, then the change event of each send the observations read,
    answered or returned, and the restored end of a prompt a take-back key
    put back in the input before its hook landed (``_read``). ``relayed_at``
    is when the sidecar answers the hook, which ends a prompt's relay. Each
    observation keeps its cut fields, and the events this adds have none."""
    if not any(isinstance(observation.event, (TurnStarted, TurnEnded)) for observation in observations):
        return list(observations)
    observed: list[HookObservation] = []
    changes: list[FactoryEvent] = []
    joined = False
    with _join(session=session, join="turn"):
        for observation in observations:
            event = observation.event
            if isinstance(event, TurnStarted):
                event, read = _read(
                    session=session, started=_with_whole_prompt_digest(started=event), relayed_at=relayed_at,
                )
                changes.extend(read)
            elif isinstance(event, TurnEnded):
                changes.extend(_answer(session=session, ended=event))
                changes.extend(_return_restored(session=session, ended=event))
            observed.append(observation._replace(event=event))
        session.flush()
        joined = True
    return [*observed, *(HookObservation(change) for change in changes)] if joined else list(observations)


def _reading_prompt(*, session: Session, send: LibraryTraySendRow) -> FactoryEventRow | None:
    """The ``turn.started`` of the prompt that holds the send's whole message: the first prompt of the send's
    reading turn that names the send, else that turn's first prompt. A Codex tab runs a message entered while a turn
    runs in that turn, so one turn can hold several prompts (``codex_hook_adapter``), and the one that names the send
    places its take-back and its put-back turn end."""
    prompts = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == send.session_id, FactoryEventRow.user_id == send.owner_user_id,
        FactoryEventRow.project_id == send.project_id, FactoryEventRow.kind == "turn.started",
        FactoryEventRow.source == "hook",
        col(FactoryEventRow.turn_index) == send.reading_turn_index,
    ).order_by(col(FactoryEventRow.seq))).all()
    named = (row for row in prompts if send.send_id in str(row.data.get("prompt") or ""))
    return next(named, prompts[0] if prompts else None)


class ReadingPrompt(NamedTuple):
    """The prompt that holds a send's whole message, whether Claude Code
    queued it, and when the user could no longer take it back."""

    place: Place
    #: Whether Claude Code queued the prompt under a running turn. A prompt
    #: of a launch that is no longer the writer's newest counts as queued.
    queued: bool
    #: The prompt queue's drain, or the prompt's own time when Claude Code
    #: didn't queue it. None while the prompt is still queued, and when its
    #: launch is no longer the writer's newest, whose queue went with its
    #: process.
    drained_at: datetime | None
    #: The end of the prompt's reading turn (``PromptQueue.ended_at``).
    ended_at: datetime | None = None
    #: When Cowork's relay started the prompt's hook, never after ``place``;
    #: None when the relay sent no start.
    began: datetime | None = None
    #: The turn end that drained the prompt into a drained turn, which
    #: starts there (``LaunchTurns.drain``).
    drain: Place | None = None
    #: The turn end that ended the reading turn as its own
    #: (``LaunchTurns.own_end``).
    end: Place | None = None


def reading_prompt(
    *, session: Session, send: LibraryTraySendRow, before: int = UNSTORED_SEQ,
) -> ReadingPrompt | None:
    """The prompt that holds the send's whole message, against the writer's
    newest launch stored before ``before``; None when no prompt does."""
    if send.reading_turn_index is None:
        return None
    prompt = _reading_prompt(session=session, send=send)
    if prompt is None:
        return None
    place = Place(at=prompt.at, seq=prompt.seq)
    started = _stored_start(row=prompt)
    began = None if started is None else prompt_began(at=prompt.at, hook_started_at=started)
    launch = launch_of(session=session, session_id=send.session_id, seq=before)
    if launch is None or launch.seq > prompt.seq:
        return ReadingPrompt(place=place, queued=True, drained_at=None, began=began)
    turns = LaunchTurns(session=session, launch=launch)
    queue = turns.place(turn_index=send.reading_turn_index)
    return ReadingPrompt(
        place=place, queued=queue.queued, drained_at=queue.drained_at if queue.queued else prompt.at,
        ended_at=queue.ended_at, began=began, drain=turns.drain(turn_index=send.reading_turn_index),
        end=turns.own_end(turn_index=send.reading_turn_index),
    )


def _answer_with_save(
    *, session: Session, send: LibraryTraySendRow, after: Place, drained: datetime, until: datetime | None,
) -> list[TraySendChanged]:
    """Answer a send read at a drain with the newest version of its page the
    recipient saved in the reading turn, or made there with its own Edit,
    Write or MultiEdit tool (``_edit_tool_version``), whichever is higher:
    after ``after`` and by the end of that turn, ``until``, or since
    ``after`` while it runs, as such a save or edit in the reading turn
    answers a send read at its prompt. ``after`` is the drain when Claude
    Code ran the prompt in a drained turn, which starts there: a save before
    it came in the turn the prompt queued under, whose notes the writer did
    not hold yet. It is the prompt when a tool step folded the prompt into
    the running turn, which holds its notes from that step."""
    if send.state != "read":
        return []
    data = col(FactoryEventRow.data)
    saved = session.exec(select(data["version"].as_integer()).where(
        FactoryEventRow.session_id == send.session_id, FactoryEventRow.user_id == send.owner_user_id,
        FactoryEventRow.project_id == send.project_id, FactoryEventRow.kind == "report.written",
        data["page_id"].as_string() == send.page_id, placed_after(place=after),
        true() if until is None else col(FactoryEventRow.at) <= until,
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(1)).first()
    edited = _edit_tool_version(session=session, send=send, after=after, until=until)
    version = max((found for found in (saved, edited) if found is not None), default=None)
    if version is None:
        return []
    send.state = "answered"
    send.answered_version = version
    send.answered_at = send.answered_at or drained
    send.updated_at = drained
    session.add(send)
    return [send_changed(session=session, send=send, source="sidecar")]


def _edit_tool_version(
    *, session: Session, send: LibraryTraySendRow, after: Place, until: datetime | None,
) -> int | None:
    """The newest ``external`` version of the send's page the sidecar kept
    after ``after`` and by ``until`` that a step of the recipient's own
    Edit, Write or MultiEdit tool on the page's file in that span made
    (``_made_by_step``). The edit joins skip a send that is not read yet, so
    a send read at a drain looks back at the edits they skipped then. The
    file then shows nothing of what it held at a step, so a step whose
    PostToolUse landed after the sidecar kept its edit counts too. A page
    whose stored path no Library folder holds answers None, with one warning
    (``_library_file``)."""
    kept = [
        version for version, at in session.exec(select(PageVersionRow.version, PageVersionRow.created_at).where(
            PageVersionRow.page_id == send.page_id, col(PageVersionRow.actor)["kind"].as_string() == "external",
            col(PageVersionRow.created_at) >= after.at,
            true() if until is None else col(PageVersionRow.created_at) <= until,
        ).order_by(col(PageVersionRow.version).desc())).all()
        if after < Place(at=at, seq=UNSTORED_SEQ)
    ]
    page = session.get(LibraryPageRow, send.page_id) if kept else None
    if page is None:
        return None
    file = _library_file(session=session, page=page)
    if file is None:
        # The library imports this module, so its import waits for the call.
        from cowork.factory.library import warn_unplaced

        warn_unplaced(event="factory_tray_join_unplaced", join="edit_tool_answer", count=1)
        return None
    steps = _file_steps(session=session, file=file, matching=(
        FactoryEventRow.session_id == send.session_id, FactoryEventRow.user_id == send.owner_user_id,
        FactoryEventRow.project_id == send.project_id, placed_after(place=after),
        true() if until is None else col(FactoryEventRow.at) <= until,
    ))
    return next((
        version for version in kept
        if _made_by_step(session=session, send=send, version=version, steps=steps)
    ), None)


def read_drained_sends(*, session: Session, end: FactoryEvent, row: FactoryEventRow, opened_change_card: bool) -> None:
    """At a turn end of the recipient's, stored as ``row``, read each
    ``next_step`` send whose whole message a queued prompt holds, once that
    prompt's queue drained, at the time it drained (``_read_drained``), then
    settle each ``read`` send whose reading turn the end ended
    (``_settle_ended_reads``) and move the writer's sends' checks on
    (``_move_checks``), and then do the same for the writer's text send
    records (``send_records.settle_records_at_turn_end``), which
    ``opened_change_card`` says whether the end opened the writer's change
    card for. Runs in the transaction that stores ``end``, after it is
    stored."""
    _read_drained_at_end(session=session, end=end)
    with _join(session=session, join="turn_end"):
        _move_checks(session=session, end=end, at=row.at)
        if isinstance(end, TurnEnded) and STREAM_SOURCES.get(end.harness) == end.source:
            for send in _recipient_sends(session=session, event=end, states=READ_STATES):
                if send.harness == end.harness and send.reading_turn_index == end.data.turn_index:
                    settle_native_send(session=session, send=send, ended=end.data, at=row.at)
        for change in _settle_ended_reads(session=session, end=end, row=row):
            append_in_transaction(session=session, event=change)
    # send_records imports tray, which imports this module.
    from cowork.factory.send_records import settle_records_at_turn_end

    with _join(session=session, join="send_record_turn_end"):
        settle_records_at_turn_end(session=session, end=end, row=row, opened_change_card=opened_change_card)


def _read_drained_at_end(*, session: Session, end: FactoryEvent) -> None:
    with _join(session=session, join="drain"):
        pending = session.exec(select(LibraryTraySendRow).where(
            LibraryTraySendRow.session_id == end.session_id, LibraryTraySendRow.owner_user_id == end.user_id,
            LibraryTraySendRow.project_id == end.project_id, LibraryTraySendRow.state == "next_step",
            col(LibraryTraySendRow.reading_turn_index).is_not(None), col(LibraryTraySendRow.read_at).is_(None),
        ).order_by(col(LibraryTraySendRow.created_at), col(LibraryTraySendRow.send_id))).all()
        changes: list[TraySendChanged] = []
        for send in pending:
            reading = reading_prompt(session=session, send=send)
            if reading is None or reading.drained_at is None:
                continue
            changes.extend(_read_drained(session=session, send=send, reading=reading, drained=reading.drained_at))
        for change in changes:
            append_in_transaction(session=session, event=change)


#: What a turn end does to a ``read`` send whose reading turn it ends:
#: ``stop`` answers it or leaves it unanswered (``_settle_ended_reads``), and
#: every other value moves it to ``needs_attention`` with that reason.
EndOutcome = Literal["stop"] | TrayAttentionReason

#: The outcome of each reason a writer's own ``turn.ended`` gives.
_TURN_END_OUTCOMES: dict[str, EndOutcome] = {
    "stop": "stop", "interrupt": "writer_interrupted", "interrupted": "writer_interrupted", "failed": "turn_error",
    "unknown": "turn_error",
}


def end_outcome(*, end: FactoryEvent) -> EndOutcome | None:
    """What ``end`` does to the ``read`` sends whose reading turn it ends.
    Only the writer's own hooks and Cowork's Stop settle a send: the agent
    list's end may come before the Stop whose reply answers it
    (``LaunchTurns.list_closed``), and the sidecar's own ends close a turn
    a take-back put back or no hook confirmed."""
    if isinstance(end, Stopped):
        return "writer_stopped"
    if end.source != "hook":
        return None
    if isinstance(end, TurnEnded):
        return _TURN_END_OUTCOMES[end.data.reason]
    return {"failed": "writer_failed", "limit.reached": "writer_limited"}.get(end.kind)


def settle_native_send(*, session: Session, send: LibraryTraySendRow, ended: TurnEndedData, at: datetime) -> None:
    """Use the result of the specific engine or Anton turn which read the send."""
    changes: list[TraySendChanged]
    outcome = _TURN_END_OUTCOMES[ended.reason]
    if outcome == "stop" and ended.reply and ended.reply.strip():
        changes = _answer_with_reply(session=session, sends=[send], reply=ended.reply, at=at)
    elif send.state == "answered":
        return
    else:
        if outcome == "stop":
            send.state, send.reason = "finished_unanswered", None
            send.updated_at = at
        else:
            attend(send=send, reason=outcome, at=at)
        session.add(send)
        changes = [send_changed(session=session, send=send, source="sidecar")]
    for change in changes:
        append_in_transaction(session=session, event=change)


def _settle_ended_reads(*, session: Session, end: FactoryEvent, row: FactoryEventRow) -> list[TraySendChanged]:
    """Settle each ``read`` send whose reading turn ``end``, stored as
    ``row``, ended in the writer's newest launch. The joins that answer a
    send and return one the user took back ran first, so a send still
    ``read`` here has no answer. A Stop answers it when the writer sent the
    user a message in the turn (``mailed_user``) and leaves it
    ``finished_unanswered`` otherwise; every other end moves it to
    ``needs_attention`` (``end_outcome``)."""
    outcome = end_outcome(end=end)
    if outcome is None or end.session_id is None:
        return []
    sends = [send for send in _recipient_sends(session=session, event=end, states=("read",))
             if send.reading_turn_index is not None]
    launch = launch_of(session=session, session_id=end.session_id, seq=UNSTORED_SEQ) if sends else None
    if launch is None:
        return []
    place = Place(at=row.at, seq=row.seq)
    turns = LaunchTurns(session=session, launch=launch)
    ending = turns.ended_at(place=place)
    if isinstance(end, TurnEnded):
        ending |= turns.list_closed(prompt_id=end.prompt_id)
    changes = []
    for send in sends:
        if send.reading_turn_index not in ending:
            continue
        if outcome != "stop":
            attend(send=send, reason=outcome, at=row.at)
        else:
            assert isinstance(end, TurnEnded)
            if end.data.user_stop:
                continue
            reading = reading_prompt(session=session, send=send)
            mailed = None if reading is None else mailed_user(
                session=session, send=send, after=reading.drain or reading.place, until=place,
            )
            if mailed is not None:
                _answer_with_mail(send=send, at=mailed)
            else:
                send.state = "finished_unanswered"
                send.reason = None
                send.updated_at = row.at
        session.add(send)
        changes.append(send_changed(session=session, send=send, source="sidecar"))
    return changes


def _move_checks(*, session: Session, end: FactoryEvent, at: datetime) -> None:
    """At the writer's turn end at ``at``: a ``next_step`` send no prompt
    holds, typed before the end under the turn it ended, gets its submit
    check, due ``TRAY_SUBMIT_CHECK_SECONDS`` after the end, when the
    writer's hooks can confirm it (``turn_end_check``); and the check
    of each ``queued`` send that has one counts from the end when that is
    later than its queuing (``queue_check``)."""
    sends = _writer_sends(
        session=session, session_id=end.session_id, user_id=end.user_id, project_id=end.project_id,
        matching=or_(
            and_(or_(LibraryTraySendRow.state == "next_step",
                     and_(LibraryTraySendRow.state == "sending", LibraryTraySendRow.harness == "codex_engine",
                          col(LibraryTraySendRow.engine_instruction_id).is_not(None))),
                 col(LibraryTraySendRow.reading_turn_index).is_(None),
                 or_(col(LibraryTraySendRow.check_due_at).is_(None), LibraryTraySendRow.harness == "anton"),
                 col(LibraryTraySendRow.entered_at) <= at),
            and_(LibraryTraySendRow.state == "queued", col(LibraryTraySendRow.check_due_at).is_not(None)),
        ),
    )
    for send in sends:
        if send.state in {"next_step", "sending"}:
            if send.harness in STREAM_SOURCES:
                if isinstance(end, TurnEnded) and end.source == STREAM_SOURCES[send.harness]:
                    send.check_due_at = at + QUEUED_CHECK
            else:
                turn_end_check(session=session, send=send, at=at)
        else:
            assert send.check_due_at is not None
            send.check_due_at = max(send.check_due_at, at + QUEUED_CHECK)
        session.add(send)


def mailed_user(*, session: Session, send: WriterSend, after: Place, until: Place | None) -> datetime | None:
    """When the send's recipient last sent the user a message
    (``mail.sent`` to ``mail.USER_RECIPIENT``) after ``after`` and by
    ``until``, or since ``after`` with no ``until``; None when it sent none."""
    data = col(FactoryEventRow.data)
    return session.exec(select(FactoryEventRow.at).where(
        FactoryEventRow.session_id == send.session_id, FactoryEventRow.user_id == send.owner_user_id,
        FactoryEventRow.project_id == send.project_id, FactoryEventRow.kind == "mail.sent",
        data["to_session_id"].as_string() == USER_RECIPIENT, placed_after(place=after),
        true() if until is None else placed_before(place=until),
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(1)).first()


def _reading_turn_open(*, session: Session, send: LibraryTraySendRow, turns: LaunchTurns | None) -> bool:
    if send.reading_turn_index is None:
        return False
    if send.harness not in STREAM_SOURCES:
        return turns is not None and turns.is_open(turn_index=send.reading_turn_index)
    if send.reading_prompt_id is None:
        return False
    # Native runs carry unique turn ids, including after an event deletion resets a turn counter.
    latest = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == send.session_id, FactoryEventRow.user_id == send.owner_user_id,
        FactoryEventRow.project_id == send.project_id, FactoryEventRow.source == STREAM_SOURCES[send.harness],
        col(FactoryEventRow.kind).in_(("turn.started", "turn.ended", "interrupted", "session.ended")),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    return latest is not None and latest.kind == "turn.started" and latest.data.get("engine_turn_id") == send.reading_prompt_id


def _answer_with_mail(*, send: LibraryTraySendRow, at: datetime) -> None:
    """Answer ``send`` with the recipient's message to the user at ``at``."""
    send.state = "answered"
    send.reason = None
    send.updated_at = at
    send.answered_at = send.answered_at or at


def answer_sends_with_mail(*, session: Session, mail: MailSent, row: FactoryEventRow) -> None:
    """Mark each read send of the sender's answered when it sent the user a
    message, stored as ``row``, while the send's reading turn is open in
    its newest launch, as a save of the page in the reading turn answers it
    (``answer_sends_with_version``). A turn end looks back for such a
    message too (``_settle_ended_reads``, ``_read_drained``). The message
    answers the sender's coordinator-panel records the same way
    (``send_records.answer_records_with_mail``). Runs in the transaction
    that stores ``mail``, after it is stored."""
    if mail.data.to_session_id != USER_RECIPIENT or mail.session_id is None:
        return
    with _join(session=session, join="mail"):
        sends = [send for send in _recipient_sends(session=session, event=mail, states=("read",))
                 if send.reading_turn_index is not None]
        turns = _writer_turns(session=session, session_id=mail.session_id) if sends else None
        for send in sends:
            assert send.reading_turn_index is not None
            if _reading_turn_open(session=session, send=send, turns=turns):
                _answer_with_mail(send=send, at=row.at)
                session.add(send)
                append_in_transaction(session=session, event=send_changed(session=session, send=send, source="sidecar"))
    # send_records imports tray, which imports this module.
    from cowork.factory.send_records import answer_records_with_mail

    with _join(session=session, join="send_record_mail"):
        answer_records_with_mail(session=session, mail=mail, row=row)


def _read_drained(
    *, session: Session, send: LibraryTraySendRow, reading: ReadingPrompt, drained: datetime,
) -> list[TraySendChanged]:
    """Read ``send`` at ``drained``, the drain of its queued prompt, and
    answer it with a save of its page in the reading turn, or an edit of
    its file the recipient's Edit tool made there (``_answer_with_save``).
    When a turn end already ended the reading turn as its own, as when a
    tool step folded the prompt into the turn that end ended, that end's
    reply answers the send too; a prompt drained into a drained turn is
    answered by that turn's own end when it comes. The reply is read from
    the end's stored row, since the event that runs the drain may carry
    none: Cowork's confirmed Stop drains the send at a ``stopped`` event,
    and a Stop hook that Cowork's Stop in flight held (``session_rows``) is
    replayed with its turn's boundary facts alone when that stop resolves
    without the writer's own Esc."""
    send.state = "read"
    send.read_at = send.updated_at = drained
    session.add(send)
    changes = [send_changed(session=session, send=send, source="sidecar"), *_answer_with_save(
        session=session, send=send, after=reading.drain or reading.place, drained=drained,
        until=reading.ended_at,
    )]
    replied = None if reading.end is None else _stored_reply(session=session, end=reading.end)
    if replied is not None:
        reply, at = replied
        changes.extend(_answer_with_reply(session=session, sends=[send], reply=reply, at=at))
    if send.state == "read":
        until = None if reading.ended_at is None else Place(at=reading.ended_at, seq=UNSTORED_SEQ)
        mailed = mailed_user(session=session, send=send, after=reading.drain or reading.place, until=until)
        if mailed is not None:
            _answer_with_mail(send=send, at=mailed)
            session.add(send)
            changes.append(send_changed(session=session, send=send, source="sidecar"))
    return changes


def return_undrainable_sends(*, session: Session, end: FactoryEvent, row: FactoryEventRow) -> None:
    """When the writer's launch ends, or a newer launch starts, return with
    ``not_delivered`` each ``typed`` or ``next_step`` send that no prompt
    can read anymore: one no prompt holds, and one whose queued prompt
    hadn't drained when the launch ended, since Claude Code's queue went
    with its process. One typed where no hook could report its prompt moves
    to ``needs_attention`` as a ``read`` one does below, since the writer may
    have read it (``beyond_confirming``). A ``next_step`` send whose prompt drained in that
    launch, which a failed drain join left behind, is read at that drain
    instead, the launch a newer one replaced included. A ``read`` send no
    turn end settled moves to ``needs_attention``: ``writer_interrupted`` at
    the writer's ``interrupted``, as at a quit of Cowork's while its turn
    ran, and ``writer_ended`` at the launch's end, as after a kill of the
    writer's process, which stores the launcher's ``failed`` and then this
    end, or at a newer launch. A text send's record the writer read moves
    the same way (``send_records.attend_records_at_launch_end``). A
    ``proposed`` send whose go reopened its writer, and which no prompt read,
    moves the same way at the launch's end. A new launch interrupts every such
    send except the one that opened it. Runs in the transaction that stores ``end`` as ``row``, after it
    is stored."""
    assert end.session_id is not None
    _return_undrainable(
        session=session, session_id=end.session_id, user_id=end.user_id, project_id=end.project_id,
        before=row.seq, at=row.at, attention="writer_interrupted" if end.kind == "interrupted" else "writer_ended",
        kept_send_id=end.data.reopen_send_id if end.kind == "session.launching" else None,
        proposed_attention="writer_interrupted" if end.kind in ("interrupted", "session.launching") else "writer_ended",
    )


def return_sends_at_quit(*, session: Session, launch: FactoryEventRow, at: datetime, keep_queued: bool = False) -> None:
    """At a quit of Cowork that stores no end of the writer's launch, as
    when the writer is idle, settle the writer's queued and sending sends
    (``return_unwritten_sends_at_quit``), return the sends no prompt can
    read anymore, as ``return_undrainable_sends`` does, since Claude Code's
    input and queue go with its process, and move a ``read`` send, a
    ``proposed`` send whose go reopened the writer, and a typed send no hook
    could confirm (``beyond_confirming``) to ``needs_attention`` with
    ``writer_interrupted``. ``keep_queued`` as in
    ``return_unwritten_sends_at_quit``."""
    assert launch.session_id is not None
    return_unwritten_sends_at_quit(session=session, launch=launch, at=at, keep_queued=keep_queued)
    _return_undrainable(
        session=session, session_id=launch.session_id, user_id=launch.user_id, project_id=launch.project_id,
        before=UNSTORED_SEQ, at=at, attention="writer_interrupted",
        kept_send_id=None, proposed_attention="writer_interrupted",
    )


def return_unwritten_sends_at_quit(
    *, session: Session, launch: FactoryEventRow, at: datetime, keep_queued: bool = False,
) -> None:
    """At any quit of Cowork, settle each of the writer's sends that has no
    ``written`` report. A ``queued`` one moves to ``needs_attention`` with
    ``writer_ended``: its notes stay out of the tray, and the user's Retry
    types it again. A ``sending`` one no prompt holds, which a release moved
    to ``sending`` when the quit came before desktop main reported its
    typing, returns with ``restarted``, closes for good, and its notes come
    back to the tray. Desktop main types nothing more after a quit and
    reports nothing, so this is the backstop its read of the queued sends at
    the next app run's start would otherwise be
    (``FACTORY_QUEUED_SENDS_PATH``), and a sending send doesn't wait for the
    sending clock to return it as lost. Every quit runs it: one that stores
    no end of the launch (``return_sends_at_quit``), one that stores the
    writer's ``interrupted``, and one at a Stopped writer, which stores
    nothing. With ``keep_queued``, a ``queued`` send stays: at the stop of
    Codex's trust step (``session_launches.runs_the_trust_step``), which
    desktop main stops the same way for its Start or Resume, and at the end
    of a process that desktop main relaunches
    (``contract.HostedTabExit.relaunching``). Its queue then types the send
    into the agent that starts. After a real quit of the trust step, that
    read at the next start returns it."""
    assert launch.session_id is not None
    with _join(session=session, join="quit"):
        sends = _writer_sends(
            session=session, session_id=launch.session_id, user_id=launch.user_id, project_id=launch.project_id,
            matching=or_(
                LibraryTraySendRow.state == "queued",
                and_(LibraryTraySendRow.state == "sending", col(LibraryTraySendRow.reading_turn_index).is_(None)),
            ),
        )
        if keep_queued:
            sends = [send for send in sends if send.state != "queued"]
        for send in sends:
            if send.state == "queued":
                attend(send=send, reason="writer_ended", at=at)
            else:
                return_send(send=send, reason="restarted", at=at)
            session.add(send)
        session.flush()
        for send in sends:
            append_in_transaction(session=session, event=send_changed(session=session, send=send, source="sidecar"))


def close_sends_at_records_delete(*, session: Session, session_id: str, user_id: str) -> None:
    """Close for good each of ``user_id``'s sends to ``session_id`` that may
    still change, in the transaction of a records delete of that session
    (``records_delete``), which removes the prompts, turns and saves every
    later read, drain or answer of them would come from.

    An ``answered`` send is resolved: the writer replied to its message or
    saved its page in the reading turn, so the writer has its notes, and
    they stay with the send, which the Sent tab lists with its reply. Every
    other open send returns with ``not_delivered``, and its notes come back
    to the tray: a ``queued`` one, which desktop main drops from its queue
    when its next release is refused with ``send_not_queued``, a
    ``sending``, ``typed`` or ``next_step`` one, which no
    prompt read, and a ``read`` one, which no answer settled and whose prompt
    a user's hook may still put back in the input. The writer may get those
    notes twice, and the window's words for that reason tell the person to
    check the writer's tab first. A returned send that may still read
    (``TRAY_REOPENABLE_REASONS``) closes for good (``closed_at``), so no
    resubmit of its message reads it; its notes are in the tray already.
    Each send that changes state gets its change event, of a kind the delete
    keeps, so the window reloads the page's tray."""
    now = datetime.now(UTC)
    sends = session.exec(select(LibraryTraySendRow).where(
        LibraryTraySendRow.session_id == session_id, LibraryTraySendRow.owner_user_id == user_id,
        or_(col(LibraryTraySendRow.state).in_(TRAY_OPEN_STATES), and_(
            LibraryTraySendRow.state == "returned", col(LibraryTraySendRow.reason).in_(TRAY_REOPENABLE_REASONS),
            col(LibraryTraySendRow.closed_at).is_(None),
        )),
    ).order_by(col(LibraryTraySendRow.created_at), col(LibraryTraySendRow.send_id))).all()
    _close_for_good(session=session, sends=[send for send in sends if send.state == "returned"])
    changed = [send for send in sends if send.state != "returned"]
    for send in changed:
        if send.state == "answered":
            send.state = "resolved"
            send.resolved_at = now
            send.updated_at = now
        else:
            if send.state == "proposed":
                withdraw_reopen(session=session, send=send)
            return_send(send=send, reason="not_delivered", at=now)
        session.add(send)
    session.flush()
    for send in changed:
        append_in_transaction(session=session, event=send_changed(session=session, send=send, source="sidecar"))


def _return_undrainable(
    *, session: Session, session_id: str, user_id: str, project_id: str, before: int, at: datetime,
    attention: TrayAttentionReason, kept_send_id: str | None, proposed_attention: TrayAttentionReason,
) -> None:
    """Settle unread reopens except the one that belongs to the new launch."""
    with _join(session=session, join="launch_end"):
        sends = _writer_sends(
            session=session, session_id=session_id, user_id=user_id, project_id=project_id,
            matching=col(LibraryTraySendRow.state).in_((*_TYPED_STATES, "read", "proposed")),
        )
        changes: list[TraySendChanged] = []
        for send in sends:
            if send.state == "proposed":
                if send.send_id != kept_send_id and reopen_go_used(session=session, send=send):
                    attend(send=send, reason=proposed_attention, at=at)
                    session.add(send)
                    changes.append(send_changed(session=session, send=send, source="sidecar"))
                continue
            if send.state == "read":
                attend(send=send, reason=attention, at=at)
                session.add(send)
                changes.append(send_changed(session=session, send=send, source="sidecar"))
                continue
            reading = reading_prompt(session=session, send=send, before=before)
            if reading is not None and reading.drained_at is not None:
                changes.extend(_read_drained(session=session, send=send, reading=reading, drained=reading.drained_at))
                if send.state == "read":
                    attend(send=send, reason=attention, at=at)
                    session.add(send)
                    changes.append(send_changed(session=session, send=send, source="sidecar"))
                continue
            if reading is None and beyond_confirming(session=session, send=send, before=before):
                attend(send=send, reason=attention, at=at)
                session.add(send)
                changes.append(send_changed(session=session, send=send, source="sidecar"))
                continue
            return_send(send=send, reason="not_delivered", at=at)
            session.add(send)
            changes.append(send_changed(session=session, send=send, source="sidecar"))
        for change in changes:
            append_in_transaction(session=session, event=change)
    # send_records imports tray, which imports this module.
    from cowork.factory.send_records import attend_records_at_launch_end

    with _join(session=session, join="send_record_launch_end"):
        attend_records_at_launch_end(
            session=session, session_id=session_id, user_id=user_id, project_id=project_id, before=before, at=at,
            attention=attention,
        )


def _writer_turns(*, session: Session, session_id: str) -> LaunchTurns | None:
    """The turns of the writer's newest launch, by its own hooks' turn starts and ends."""
    launch = launch_of(session=session, session_id=session_id, seq=UNSTORED_SEQ)
    return None if launch is None else LaunchTurns(session=session, launch=launch)


def _page_sends(
    *, session: Session, page: LibraryPageRow, matching: ColumnElement[bool],
) -> Sequence[LibraryTraySendRow]:
    """The read sends on ``page`` that match ``matching``, oldest first."""
    return session.exec(select(LibraryTraySendRow).where(
        LibraryTraySendRow.page_id == page.page_id, LibraryTraySendRow.owner_user_id == page.owner_user_id,
        LibraryTraySendRow.project_id == page.project_id, col(LibraryTraySendRow.state).in_(READ_STATES),
        col(LibraryTraySendRow.reading_turn_index).is_not(None), matching,
    ).order_by(col(LibraryTraySendRow.created_at), col(LibraryTraySendRow.send_id))).all()


def _answer_with_version(*, session: Session, send: LibraryTraySendRow, version: int) -> None:
    """Answer ``send`` with ``version`` of its page, unless it holds that
    version or a newer one already, as when a save came before a late edit
    step's join."""
    if send.answered_version is not None and send.answered_version >= version:
        return
    send.state = "answered"
    send.answered_version = version
    send.updated_at = datetime.now(UTC)
    send.answered_at = send.answered_at or send.updated_at
    session.add(send)
    append_in_transaction(session=session, event=send_changed(session=session, send=send, source="sidecar"))


def answer_sends_with_version(
    *, session: Session, page: LibraryPageRow, session_id: str, version: int, markdown: str,
) -> None:
    """Mark each read send on ``page`` answered when its recipient saved
    ``version`` while the reading turn is open in the recipient's newest
    launch, by its own hooks' turn starts and ends (``tray_turns``).
    Versions record no turn, so the save's turn is the recipient's open
    turn. A save of the recipient's own findings page in ``markdown`` also
    answers each of its read sends on another page whose thread address
    (``library:<page_id>#<send_id>``) the save holds, since the message asks
    for the replies there under that address; that answer names no version,
    which is always one of the send's own page."""
    with _join(session=session, join="version"):
        sends = _page_sends(session=session, page=page, matching=LibraryTraySendRow.session_id == session_id)
        shared = shared_findings(page, session=session)
        elsewhere = [
            send for send in _writer_read_sends(session=session, page=page, session_id=session_id)
            if f"library:{send.page_id}#{send.send_id}" in markdown
        ] if page.kind == "findings" and (shared or page.writer_session_id == session_id) else []
        turns = _writer_turns(session=session, session_id=session_id) if sends or elsewhere else None
        for send in [*sends, *elsewhere]:
            assert send.reading_turn_index is not None
            if not _reading_turn_open(session=session, send=send, turns=turns):
                continue
            if send.page_id == page.page_id:
                _answer_with_version(session=session, send=send, version=version)
            elif send.state != "answered":
                send.state = "answered"
                send.updated_at = datetime.now(UTC)
                send.answered_at = send.answered_at or send.updated_at
                session.add(send)
                append_in_transaction(session=session, event=send_changed(session=session, send=send, source="sidecar"))


def _writer_read_sends(*, session: Session, page: LibraryPageRow, session_id: str) -> Sequence[LibraryTraySendRow]:
    """The read sends to ``session_id`` on pages other than ``page``, in
    ``page``'s owner and project, oldest first."""
    return session.exec(select(LibraryTraySendRow).where(
        LibraryTraySendRow.session_id == session_id, LibraryTraySendRow.page_id != page.page_id,
        LibraryTraySendRow.owner_user_id == page.owner_user_id, LibraryTraySendRow.project_id == page.project_id,
        col(LibraryTraySendRow.state).in_(READ_STATES), col(LibraryTraySendRow.reading_turn_index).is_not(None),
    ).order_by(col(LibraryTraySendRow.created_at), col(LibraryTraySendRow.send_id))).all()


def _names_file(*, path: str, file: Path) -> bool:
    """Whether ``path``, which a tool step named, is ``file``: an absolute
    path that spells the file as the Library publishes it, or as that
    resolves through links. An agent wrote ``path``, so it is only compared
    as text and never looked up on disk."""
    if not os.path.isabs(path):
        return False
    return os.path.normpath(path) in {os.path.normpath(file), os.path.realpath(file)}


def _file_steps(*, session: Session, file: Path, matching: Sequence[ColumnElement[bool]]) -> list[Place]:
    """Where the recipient's successful Edit, Write and MultiEdit steps that
    match ``matching`` and wrote ``file`` sit, its agents' included, as their
    PostToolUse reported them, oldest first."""
    data = col(FactoryEventRow.data)
    steps = session.exec(select(FactoryEventRow.at, FactoryEventRow.seq, data["input"]["file_path"].as_string()).where(
        *matching, FactoryEventRow.kind == "tool.used", FactoryEventRow.source == "hook",
        data["tool_name"].as_string().in_(EDIT_TOOLS), data["success"].as_boolean().is_(True),
    ).order_by(col(FactoryEventRow.at), col(FactoryEventRow.seq))).all()
    return [Place(at=at, seq=seq) for at, seq, path in steps if path is not None and _names_file(path=path, file=file)]


def _last_answer(*, session: Session, send: LibraryTraySendRow) -> int | None:
    """Where the join that last answered ``send`` sits in the stream: the
    ``seq`` of its newest ``tray_send.changed`` from the sidecar with state
    ``answered``, which each answer stores in its join's transaction, after
    the step or the keep it used; None when no join answered it. The send's
    ``answered_at`` keeps its first answer only, and its ``updated_at``
    moves with any change, and holds the drain's time when a drain answered
    it, so neither marks the join."""
    data = col(FactoryEventRow.data)
    return session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == send.session_id, FactoryEventRow.user_id == send.owner_user_id,
        FactoryEventRow.project_id == send.project_id, FactoryEventRow.kind == "tray_send.changed",
        FactoryEventRow.source == "sidecar", data["send_id"].as_string() == send.send_id,
        data["state"].as_string() == "answered",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _made_by_step(*, session: Session, send: LibraryTraySendRow, version: int, steps: Sequence[Place]) -> bool:
    """Whether one of ``steps``, the recipient's steps on the page's file in
    the reading turn, can have made ``version`` of the send's page: a step
    placed after the sidecar kept the page's previous version, and stored
    after the join that last answered the send (``_last_answer``). A step
    placed before that keep wrote that version or an older one, and a step
    an earlier answer of the send used made the version that answer gave,
    as when the sidecar kept the step's edit before its PostToolUse landed.
    The edit kept as ``version`` is then someone else's, as the person's own
    edit after the writer's."""
    previous = session.exec(select(PageVersionRow.created_at).where(
        PageVersionRow.page_id == send.page_id, PageVersionRow.version == version - 1,
    )).first()
    answered = _last_answer(session=session, send=send)
    return any(
        (previous is None or Place(at=previous, seq=UNSTORED_SEQ) < step) and (answered is None or answered < step.seq)
        for step in steps
    )


def _library_file(*, session: Session, page: LibraryPageRow) -> Path | None:
    """Where the Library publishes ``page``'s file. None for a page whose
    stored path no Library folder holds, as a listed page of a deleted
    project that had its own folder: no step can have written its file, so a
    join leaves only that page's file out and goes on for the others."""
    # The library imports this module, so its import waits for the call.
    from cowork.factory.library import PageLocationError, page_file_path

    try:
        return page_file_path(session=session, page=page)
    except PageLocationError:
        return None


def answer_sends_with_outside_edit(
    *, session: Session, page: LibraryPageRow, file: Path, version: int, edited_at: datetime,
) -> None:
    """Mark each read send on ``page`` answered with ``version``, an edit of
    the page's ``file`` made outside Cowork that the sidecar kept at
    ``edited_at``, when the recipient made it with its own Edit, Write or
    MultiEdit tool, which saves no version of its own: the send's reading
    turn ran at ``edited_at``, as its prompt came and left any queue it
    waited in before the edit, and that turn holds the recipient's step on
    ``file`` placed after the sidecar kept the page's previous version and
    after the join that last answered the send (``_made_by_step``). An edit
    the person, an editor or another program made answers no send,
    whichever agents of the project work then, and so does one after the
    edit the writer's step made. The step's PostToolUse can land after the
    sidecar keeps the edit, and its own join answers the send then
    (``answer_sends_at_edit_step``). A take-back whose screen shows Cowork's
    message back in the input still returns the answered send
    (``tray._take_back``)."""
    with _join(session=session, join="outside_edit"):
        edited = Place(at=edited_at, seq=UNSTORED_SEQ)
        for send in _page_sends(session=session, page=page, matching=true()):
            assert send.reading_turn_index is not None
            launch = launch_of(session=session, session_id=send.session_id, seq=UNSTORED_SEQ)
            if launch is None:
                continue
            turns = LaunchTurns(session=session, launch=launch)
            if not turns.runs_turn_at(turn_index=send.reading_turn_index, place=edited):
                continue
            steps = [
                step for step in _file_steps(session=session, file=file, matching=launch_events(launch=launch))
                if turns.runs_turn_at(turn_index=send.reading_turn_index, place=step)
            ]
            if _made_by_step(session=session, send=send, version=version, steps=steps):
                _answer_with_version(session=session, send=send, version=version)


def _edited_path(*, step: ToolUsed, row: FactoryEventRow) -> str | None:
    """The path of the file ``step``, stored as ``row``, wrote, as the
    stream stores it, when it is a successful Edit, Write or MultiEdit step
    of the recipient's; None for any other step."""
    if step.source != "hook" or step.data.tool_name not in EDIT_TOOLS or not step.data.success:
        return None
    try:
        return _EditStep.model_validate(row.data).input.file_path
    except ValidationError:
        return None


def _kept_edit(
    *, session: Session, page: LibraryPageRow, turns: LaunchTurns, turn_index: int, since: datetime,
) -> PageVersionRow | None:
    """The newest ``external`` version of ``page`` the sidecar kept while
    ``turn_index`` ran, from ``since``, its prompt's time, on."""
    kept = session.exec(select(PageVersionRow).where(
        PageVersionRow.page_id == page.page_id, col(PageVersionRow.actor)["kind"].as_string() == "external",
        col(PageVersionRow.created_at) >= since,
    ).order_by(col(PageVersionRow.version).desc())).all()
    return next((
        version for version in kept
        if turns.runs_turn_at(turn_index=turn_index, place=Place(at=version.created_at, seq=UNSTORED_SEQ))
    ), None)


def answer_sends_at_edit_step(*, session: Session, step: ToolUsed, row: FactoryEventRow) -> None:
    """At the recipient's Edit, Write or MultiEdit step ``step``, stored as
    ``row``, mark each of its read sends answered whose reading turn holds
    the step and whose page's file is the file the step wrote, with the
    newest edit of that file the sidecar kept as an ``external`` version
    while the reading turn ran, when the file still holds that version.
    Claude Code's PostToolUse for the step can land after the sidecar keeps
    the step's edit (``answer_sends_with_outside_edit``). The step wrote the
    file before its PostToolUse, so a file that holds something else holds
    an edit the sidecar has yet to keep, the step's own, and that version is
    the person's or another program's; the keep's join answers the send
    then. Runs in the transaction that stores ``step``, after it is
    stored."""
    path = _edited_path(step=step, row=row)
    if path is None or step.session_id is None:
        return
    with _join(session=session, join="edit_step"):
        sends = [
            send for send in _recipient_sends(session=session, event=step, states=READ_STATES)
            if send.reading_turn_index is not None
        ]
        launch = launch_of(session=session, session_id=step.session_id, seq=row.seq) if sends else None
        if launch is None:
            return
        # The library imports this module, so its import waits for the call.
        from cowork.factory.library import page_file_sha256, warn_unplaced

        turns = LaunchTurns(session=session, launch=launch)
        placed = Place(at=row.at, seq=row.seq)
        unplaced: set[str] = set()
        for send in sends:
            assert send.reading_turn_index is not None
            prompt = _reading_prompt(session=session, send=send)
            page = session.get(LibraryPageRow, send.page_id)
            if prompt is None or page is None or not turns.runs_turn_at(
                turn_index=send.reading_turn_index, place=placed,
            ):
                continue
            file = _library_file(session=session, page=page)
            if file is None:
                unplaced.add(page.page_id)
                continue
            if not _names_file(path=path, file=file):
                continue
            kept = _kept_edit(
                session=session, page=page, turns=turns, turn_index=send.reading_turn_index, since=prompt.at,
            )
            if kept is not None and kept.sha256 == page_file_sha256(session=session, page=page):
                _answer_with_version(session=session, send=send, version=kept.version)
        if unplaced:
            warn_unplaced(event="factory_tray_join_unplaced", join="edit_step", count=len(unplaced))
