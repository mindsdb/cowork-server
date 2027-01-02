"""A Pause: the agent writes its resume card, then stops.

The person's own Pause first stops the running turn (``cowork.factory.wrap_up_interrupt``, the attempt's ``interrupt``
step). This module is the ``note`` step, which every Pause ends in. A Pause that a work item's close or a coordinator's
Replace asks for starts here and lets the running turn end on its own.

The step holds a Working row in Stopping until its running turn ends. Desktop main then claims a single-use grant,
types ``WRAP_UP_TEXT`` once, and reports the receipt, as it does for Stop now's key
(``cowork.factory.stop_commands``). The turn that text opens carries ``opened_by`` "wrap_up". When it ends, the
row reads Stopped, with "wrote its note" when the agent called ``resume_card_write`` during it.

The attempt's phases (``session_stops.StopPhase``):

- ``awaiting_turn_end``: a turn runs, or the agent waits mid-turn on an ask or a usage limit. Nothing is typed.
  A turn that starts meanwhile becomes the one it waits for.
- ``pending_outside``: the turn ended, but the agent waits outside it on background tasks, crons or a set wait,
  so the row reads "Writes its note and pauses when its wait ends" with Stop now, or "Pause not finished" once
  the text went in. A turn that starts later puts the wrap-up back to ``awaiting_turn_end``, or to the ``interrupt``
  step when it opened by itself before the text went.
- ``ready``, ``claimed``, ``authorized``, ``dispatched``: the grant and the one typing, as for a key. A receipt
  that typed nothing (``unconfirmed``, ``no_row`` or ``dialog``, or a claim that expired) puts the wrap-up back to
  ``ready``, and the next claim waits ``WRAP_UP_RETRY_AFTER``. When a turn started since the text went ready, it
  waits for that turn's end instead. A ``draft`` reason makes the row say the wrap-up waits for the user's own
  unsent text. Once ``WRAP_UP_LIMIT`` passed since the text went ready and it still didn't go, the row reads
  "Wrap-up not finished" with what kept it and keeps Stop now, and the claims go on. The limit never stops the
  agent: Cowork can't tell that an agent it couldn't reach is idle.
- ``typed_not_sent``: the typing stopped after it wrote, before Enter, so the text may sit in the agent's box. It
  never types again: the row asks the user to press Enter or use Stop now. The next turn is the wrap-up's, unless
  another Claude Code session's message opened it: the text still sits in the box then, so the wrap-up waits on. Nor
  is a turn that such a message opened while the text was being typed.
- ``wrap_up_running``: the turn the text opened runs. After ``NOTE_LIMIT`` the row reads "Pause not finished" and
  keeps Stop. A note that lands later still ends in Paused.
- ``wrap_up_done``: that turn ended. ``session_rows`` appends the ``stopped`` event that moves the row to Stopped.

Once the text went in with its Enter, the end of the first turn after the one the wrap-up waited for ends the wrap-up,
whoever opened it: Claude Code's agent list reports a turn's start as the user's.

A Code mode engine agent has no terminal, so the sidecar gives its engine the text (``cowork.factory.engine_wrap_up``):
once the turn the person's Pause cut has ended, or at once for a close or a Replace, whose attempt starts ``ready`` and
whose text the engine runs as its next turn.
An Anton agent's chat has no terminal either: once its reply ends, the sidecar claims the ready text and starts the
chat's next turn on it in this process (``cowork.factory.anton_wrap_up``).
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from cowork.factory import wrap_up_interrupt
from cowork.factory.events import STREAM_SOURCES, Stopped, StoppedData
from cowork.factory.measurement_contracts import UNATTENDED_OPENERS
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.write_path import read_transaction

if TYPE_CHECKING:
    from datetime import datetime

    from sqlmodel import Session

    from cowork.factory.contract import WrapUpCause
    from cowork.factory.session_state import LineArguments, LineCode, SessionProjection
    from cowork.factory.session_stops import StopAttempt, StopPhase


#: How long a wrap-up that a receipt sent back to ``ready`` waits before desktop main may claim it again, so an
#: agent's box that stays busy doesn't add a receipt at every stop-ready poll.
WRAP_UP_RETRY_AFTER = timedelta(seconds=10)
#: How long a wrap-up's text may stay ungiven after it went ready, or given with no turn opened, before the row
#: stops saying the agent is writing its note. A receipt that typed nothing at or after it names what kept the text
#: (``_overdue``), and a Stop now then stops an agent whose text opened no turn with no key (``_stale``). A restored
#: Claude Code tab can show a dialog for tens of seconds, so a shorter limit would name a slow restore.
WRAP_UP_LIMIT = timedelta(seconds=45)
#: How long the turn that writes the note may run before the row reads "Pause not finished". Notes took 10 to 59
#: seconds on every harness when this was set.
NOTE_LIMIT = timedelta(minutes=2)
#: The phases in which desktop main holds or used the grant to type the text. A Claude Code or Codex tab prompt of
#: exactly ``WRAP_UP_TEXT`` in one of them opens the wrap-up's turn (``claude_hook_adapter``, ``codex_hook_adapter``).
TYPING_PHASES = frozenset({"claimed", "authorized", "dispatched", "typed_not_sent"})
#: The grant's steps a receipt moves the attempt through, each from the phase before it.
_GRANT_STEPS = frozenset({"claimed", "authorized", "dispatched"})
#: The phases in which the text went in once ``sent_at`` is set.
_SENT_PHASES = frozenset({"authorized", "dispatched", "typed_not_sent"})
#: The phases in which the text is typed or went in, so its turn may open at any moment.
_TURN_ABOUT_TO_OPEN = frozenset({"authorized", "dispatched", "wrap_up_running"})
#: The phases in which the row keeps saying the wrap-up waits for the user's unsent text.
_DRAFT_PHASES = frozenset({"ready", "claimed", "authorized", "awaiting_turn_end"})
#: The events that settle an ask (``session_state._ask``).
_ASK_SETTLEMENTS = frozenset({"ask.sent", "ask.answered", "ask.withdrawn", "ask.expired"})
_GAPS = frozenset({"unconfirmed", "no_row", "dialog"})
#: The phases between the text going ready and its typing, through which the attempt keeps ``ready_since`` and
#: ``overdue``. ``ready`` keeps them only on a receipt's retry.
_GRANT_HELD = frozenset({"claimed", "authorized"})
#: The harnesses whose text is typed into an idle terminal, so a turn opens at once when it went in. An engine's
#: text is ``dispatched`` when it is queued, behind a turn that may still run.
_TYPED_INTO_TERMINAL = frozenset({"claude_code", "codex_tab"})
#: The lines of a row that Stop's wrap-up stopped (feedback). A writer's go waits for its Resume then
#: (``cowork.factory.engine_plan_go``).
STOPPED_LINES: frozenset[LineCode] = frozenset({"stopped_wrote_note", "stopped_no_note"})


def _args(**values) -> LineArguments:
    from cowork.factory.session_state import LineArguments
    return LineArguments(**values)


def _harness_source(*, row: SessionProjection) -> str:
    return STREAM_SOURCES.get(row.harness, "hook")


def outside_cause(*, row: SessionProjection) -> WrapUpCause:
    """Why an agent waiting outside its turn hasn't wrapped up."""
    if row.background_tasks:
        return "background_tasks"
    if row.recurring_crons:
        return "recurring_crons"
    return "waiting_set"


def _line(*, row: SessionProjection, attempt: StopAttempt) -> tuple[LineCode, LineArguments, str | None]:
    """The row's line, its arguments and its action while the wrap-up runs."""
    if attempt.step == "interrupt":
        return wrap_up_interrupt.line(row=row, attempt=attempt)
    if attempt.phase == "pending_outside":
        if attempt.sent_at is None:
            # The agent waits outside its turn before the text went: it writes its note once that wait ends.
            return "stop_wrap_up_waits_outside", _args(), "stop_now"
        cause = row.line_args.cause if row.line_code == "stop_wrap_up_unfinished" else outside_cause(row=row)
        return "stop_wrap_up_unfinished", _args(cause=cause), "stop_now"
    if row.state == "needs_you":
        return "stop_wrap_up_waits_ask", _args(), "stop_now"
    if row.state == "limit_reached":
        return "stop_wrap_up_waits_limit", row.line_args, None
    if attempt.phase == "typed_not_sent":
        return "stop_wrap_up_typed_not_sent", _args(), "stop_now"
    if attempt.phase in _DRAFT_PHASES and row.line_code == "stop_wrap_up_waits_draft":
        return "stop_wrap_up_waits_draft", _args(), "stop_now"
    if attempt.overdue is not None and (attempt.overdue == "note_running" or not attempt.turn_open):
        # The text didn't go within the limit, or its turn ran past its own. A turn that opened before the text went is
        # what the text waits for now.
        return "stop_wrap_up_unfinished", _args(cause=attempt.overdue), "stop_now"
    return "stopping_wrap_up", _args(), "stop_now"


def show(*, row: SessionProjection, attempt: StopAttempt, at: datetime) -> SessionProjection:
    """The row with ``attempt`` current: Stopping while its turn runs or its text waits, and the state the agent
    is in while it waits on an ask, a limit or work outside its turn."""
    state = row.state
    if state in {"working", "idle", "stopping"} and attempt.phase != "pending_outside":
        state = "stopping"
    elif attempt.phase == "pending_outside" and state not in {"waiting_outside", "stopping"}:
        state = "stopping"
    line, args, action = _line(row=row.model_copy(update={"state": state}), attempt=attempt)
    pending = state in {"needs_you", "limit_reached", "waiting_outside"}
    return row.model_copy(update={
        "state": state, "state_since": at if state != row.state else row.state_since,
        "stop_attempt": attempt, "stop_pending": "wrap_up" if pending else None,
        "line_code": line, "line_args": args, "action_code": action,
        "last_signal_at": max(row.last_signal_at, at),
    })


def _phase(*, attempt: StopAttempt, phase: StopPhase, at: datetime, **changes) -> StopAttempt:
    """``attempt`` moved to ``phase`` at ``at``. Only a receipt that typed nothing sets ``retry``.

    The text's wait counts from the move to ``ready`` and runs on through a retry and the grant's steps, so
    ``ready_since`` and ``overdue`` stay through those. Every other move ends that wait."""
    if phase in _GRANT_HELD or (phase == "ready" and changes.get("retry") is True):
        wait = {"ready_since": attempt.ready_since or at, "overdue": attempt.overdue}
    else:
        wait = {"ready_since": at if phase == "ready" else None, "overdue": None}
    return attempt.model_copy(update={"phase": phase, "phase_at": at, "retry": False, **wait, **changes})


def _overdue(*, row: SessionProjection, attempt: StopAttempt, event: FactoryEventRow) -> StopAttempt:
    """The ``ready`` attempt after the receipt ``event`` typed nothing, with what kept the text once
    ``WRAP_UP_LIMIT`` passed since it went ready. A wait the row already names, the user's unsent text, an ask or
    a usage limit, doesn't count toward the limit and starts it over."""
    if event.data.get("reason") == "draft" or row.state in {"needs_you", "limit_reached"}:
        return attempt.model_copy(update={"ready_since": event.at, "overdue": None})
    if event.at < (attempt.ready_since or event.at) + WRAP_UP_LIMIT:
        return attempt
    outcome = event.data.get("outcome")
    cause: WrapUpCause = outcome if outcome in {"dialog", "no_row"} else "not_typed"
    return attempt.model_copy(update={"overdue": cause})


def _stale(*, row: SessionProjection, attempt: StopAttempt, at: datetime) -> bool:
    """Whether the text was granted or went in ``WRAP_UP_LIMIT`` before ``at``, so no turn is about to open on it.
    A turn that did open keeps Stop now's key whatever this answers (``replace_for_stop_now``)."""
    waits = attempt.phase == "authorized" or (attempt.phase == "dispatched" and row.harness in _TYPED_INTO_TERMINAL)
    return waits and attempt.phase_at is not None and at >= attempt.phase_at + WRAP_UP_LIMIT


def is_current(*, row: SessionProjection, attempt_id: str | None) -> bool:
    """Whether ``attempt_id`` is still ``row``'s Stop wrap-up, so the text the sidecar gives for it may run and the
    turn it opens is the wrap-up's. A turn that names no attempt is never the wrap-up's."""
    attempt = row.stop_attempt
    return attempt is not None and attempt.how == "wrap_up" and attempt.id == attempt_id


def current_wrap_up(*, db_uri: str, session_id: str, attempt_id: str) -> SessionProjection | None:
    """The agent's row while ``attempt_id`` is still its Stop wrap-up (``is_current``), read in a transaction of its
    own; None once a Stop now replaced the wrap-up, or the agent ended or has no row."""
    from cowork.factory.session_state import SessionProjection

    with read_transaction(db_uri=db_uri) as reader:
        stored = reader.get(FactorySessionRow, session_id)
        row = None if stored is None else SessionProjection.model_validate(stored.projection)
    return row if row is not None and is_current(row=row, attempt_id=attempt_id) else None


def text_typed(*, db: Session, session_id: str) -> bool:
    """Whether desktop main holds or used the grant to type Stop's text into this agent: only then is a prompt
    with that exact text the wrap-up's turn, never text the user typed on their own."""
    from cowork.factory.session_state import SessionProjection

    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return False
    attempt = SessionProjection.model_validate(stored.projection).stop_attempt
    return attempt is not None and attempt.how == "wrap_up" and attempt.step == "note" and attempt.phase in TYPING_PHASES


def past_limit(*, row: SessionProjection, at: datetime) -> bool:
    """Whether the row's Pause went past its limit at ``at`` with no receipt to say so: the turn it stops still runs, or
    the turn that writes its note does. The stop-ready poll records that as ``overdue`` (``stop_commands``)."""
    attempt = row.stop_attempt
    if attempt is None or attempt.how != "wrap_up" or attempt.overdue is not None:
        return False
    if attempt.step == "interrupt":
        since = wrap_up_interrupt.overdue_since(row=row, attempt=attempt)
        return since is not None and at >= since + wrap_up_interrupt.INTERRUPT_LIMIT
    # An ask in the note's turn moves the row to Needs you, so the time it waited doesn't count.
    return (row.state == "stopping" and _note_runs(row=row, attempt=attempt)
            and at >= max(attempt.phase_at or attempt.requested_at, row.state_since) + NOTE_LIMIT)


def _note_runs(*, row: SessionProjection, attempt: StopAttempt) -> bool:
    """Whether the turn that writes the note runs. An agent whose hooks don't arrive reports its turns through Claude
    Code's agent list, which names no opener, so a turn that opened after the text went in is the note's."""
    typed = attempt.phase == "dispatched" and row.harness in _TYPED_INTO_TERMINAL and attempt.turn_open
    return attempt.phase == "wrap_up_running" or (typed and attempt.message_turn != row.turn_index)


def claimable(*, attempt: StopAttempt, at: datetime) -> bool:
    """Whether desktop main may claim the ready wrap-up ``attempt`` at ``at``: not while it waits
    ``WRAP_UP_RETRY_AFTER`` after a receipt that typed nothing."""
    return not attempt.retry or attempt.phase_at is None or at >= attempt.phase_at + WRAP_UP_RETRY_AFTER


def request(*, row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    """The user's Stop on a row with no stop in flight. An idle agent's attempt starts ``ready`` with no turn to
    wait for, so the claim stops it with nothing typed (``stop_commands.claim_stop``)."""
    # An idle tab at its sign-off still owes a note. Only an already idle row can keep its previous one.
    already_idle = row.state == "idle" and not any(ask.kind == "sign_off" for ask in row.released_asks.values())
    interrupts = event.data.get("interrupt_turn") is True
    row = row.for_stop(how="wrap_up", at=event.at, stops_turn=interrupts)
    if interrupts and wrap_up_interrupt.in_a_turn(row=row):
        return wrap_up_interrupt.request(row=row, event=event, attempt=attempt)
    attempt = attempt.model_copy(update={"interrupt_turn": interrupts})
    if row.state == "idle":
        phase: StopPhase = "ready"
    elif row.state == "waiting_outside":
        phase = "pending_outside"
    elif row.harness == "codex_engine" and row.state == "working":
        phase = "ready"
    else:
        phase = "awaiting_turn_end"
    attempt = _phase(attempt=attempt, phase=phase, at=event.at,
                     turn_open=row.state not in {"idle", "waiting_outside"} and not row.idle_under_ask)
    if phase == "ready" and already_idle:
        return row.model_copy(update={"stop_attempt": attempt, "last_signal_at": max(row.last_signal_at, event.at)})
    return show(row=row, attempt=attempt, at=event.at)


def replace_for_stop_now(*, row: SessionProjection, at: datetime) -> SessionProjection:
    """Drop the wrap-up so a Stop now at ``at`` starts its own attempt. With no turn open, the row reads idle, so
    the claim stops it at once; with a turn open, or about to open on the text desktop main types, Stop now's key
    interrupts it. A claimed grant types nothing once Stop now replaces it, since its ``authorized`` receipt is
    then stale. Text that opened no turn within ``WRAP_UP_LIMIT`` opens none (``_stale``), so that row reads idle
    too: a key would find no turn to interrupt, and the stop would never confirm.

    An Anton agent's ``authorized`` grant opens no turn once Stop now replaces it: the sidecar reads the attempt
    again before it starts the turn, and cancels a turn that starts after the replacement
    (``cowork.factory.anton_wrap_up``). So that row reads idle too, and Stop now names no ended run."""
    attempt = row.stop_attempt
    state = row.state
    if row.state == "stopping":
        about_to_open = attempt is not None and attempt.phase in _TURN_ABOUT_TO_OPEN and not (
            row.harness == "anton" and attempt.phase == "authorized"
        ) and not _stale(row=row, attempt=attempt, at=at)
        runs = attempt is not None and (attempt.turn_open or about_to_open)
        state = "working" if runs else "idle"
    return row.model_copy(update={
        "state": state, "stop_attempt": None, "stop_pending": None, "action_code": None,
        "line_code": "idle" if state == "idle" else ("working" if state == "working" else row.line_code),
        "line_args": _args() if state in {"idle", "working"} else row.line_args,
    })


def feedback(*, row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    """Desktop main's receipts for the grant and the typing, and the ``stopped`` event that ends the wrap-up."""
    from cowork.factory.session_stops import _PREVIOUS_PHASE

    if event.source not in {"window", "sidecar"}:
        return row
    if attempt.step == "interrupt":
        return row if event.kind == "stopped" else wrap_up_interrupt.feedback(row=row, event=event, attempt=attempt)
    if event.kind == "stopped":
        idle_stop = attempt.phase == "ready" and row.state == "idle"
        if attempt.phase != "wrap_up_done" and not idle_stop:
            return row
        wrote = event.data.get("wrote_note") is True
        line: LineCode = "stopped_wrote_note" if wrote else ("stopped" if idle_stop else "stopped_no_note")
        return row.model_copy(update={
            "state": "stopped", "state_since": event.at if row.state != "stopped" else row.state_since,
            "stop_attempt": None, "stop_pending": None, "line_code": line, "line_args": _args(),
            "action_code": "resume", "last_signal_at": max(row.last_signal_at, event.at), "background_tasks": 0,
        })
    outcome = event.data.get("outcome")
    if outcome == "overdue" and _note_runs(row=row, attempt=attempt) and attempt.overdue is None:
        return show(row=row, attempt=attempt.model_copy(update={"overdue": "note_running"}), at=event.at)
    if outcome in _GRANT_STEPS and _PREVIOUS_PHASE.get(outcome) == attempt.phase:
        changes = {"sent_at": event.at} if outcome == "dispatched" else {}
        return show(row=row, attempt=_phase(attempt=attempt, phase=outcome, at=event.at, **changes), at=event.at)
    if outcome == "typed_not_sent" and attempt.phase == "authorized":
        # Some of the text may sit in the agent's box without Enter, so it never types again. The turn the user's
        # Enter opens, with or without words of their own, is the wrap-up's. It comes after a turn that another
        # session's message opened during the typing.
        after = attempt.turn_index if attempt.message_turn is None else max(attempt.message_turn, attempt.turn_index or 0)
        typed = _phase(attempt=attempt, phase="typed_not_sent", at=event.at, sent_at=event.at, turn_index=after)
        return show(row=row, attempt=typed, at=event.at)
    if outcome in _GAPS and attempt.phase in {"ready", "claimed", "authorized"}:
        # Desktop main typed nothing: the agent's box held the user's text or was busy, its terminal was gone or
        # showed a dialog, or the claim expired. With no turn started since the text went ready, the text is
        # claimed again after a short wait, and Stop now stays offered meanwhile. A turn that started since makes
        # the text ready at its end, and the next command names that turn.
        index = row.stop_turn_index
        if attempt.turn_open and index != attempt.turn_index:
            if attempt.interrupt_turn and attempt.message_turn == index:
                return wrap_up_interrupt.start_again(row=row, attempt=attempt, at=event.at)
            waiting = _phase(attempt=attempt, phase="awaiting_turn_end", at=event.at, turn_index=index)
        else:
            retried = _phase(attempt=attempt, phase="ready", at=event.at, turn_index=index, retry=True)
            waiting = _overdue(row=row, attempt=retried, event=event)
        line = "stop_wrap_up_waits_draft" if event.data.get("reason") == "draft" else "stopping_wrap_up"
        return show(row=row.model_copy(update={"line_code": line}), attempt=waiting, at=event.at)
    return row


def begin_note(*, row: SessionProjection, attempt: StopAttempt, phase: StopPhase, turn_open: bool,
               at: datetime) -> SessionProjection:
    """The row with ``attempt`` in the ``note`` step, after its ``interrupt`` step: its text waits for the turn that
    runs, or goes now."""
    asks = attempt.model_copy(update={"step": "note", "deferred": True, "allowed_tool": False, "tool_name": None,
                                      "tool_use_id": None, "awaits_continuation": False, "released_at": None})
    readied = _phase(attempt=asks, phase=phase, at=at, turn_index=row.stop_turn_index, turn_open=turn_open)
    return show(row=row, attempt=readied, at=at)


def follow(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
           attempt: StopAttempt) -> SessionProjection:
    """Carry the wrap-up through one harness or tool signal, from the row the event made (``reduced``)."""
    # The end of the turn the Stop waited on counts even when its time is earlier than the Stop's: an engine
    # stamps its own event time, and a turn can end just before the click and reach the sidecar just after it.
    waited_end = (event.kind == "turn.ended" and attempt.turn_index is not None
                  and event.data.get("turn_index") == attempt.turn_index)
    if event.at < attempt.requested_at and not waited_end:
        if (attempt.step == "interrupt" and event.kind == "turn.started" and reduced.turn_index != current.turn_index
                and wrap_up_interrupt.in_a_turn(row=reduced)):
            return wrap_up_interrupt.earlier_prompt_started(reduced=reduced, attempt=attempt)
        return reduced
    if attempt.step == "interrupt":
        ended = wrap_up_interrupt.ended_turn(current=current, reduced=reduced, event=event, attempt=attempt)
        if ended is not None:
            return ended
    if reduced.state in {"done", "interrupted", "failed", "stopped"}:
        return reduced.model_copy(update={"stop_attempt": None, "stop_pending": None})
    if event.kind == "conversation.started" and reduced.conversation_count != current.conversation_count:
        # A /clear, /resume or fork leaves the conversation the note was asked of.
        state = "working" if reduced.state == "stopping" else reduced.state
        line = state if state in {"working", "idle"} else reduced.line_code
        return reduced.model_copy(update={"state": state, "line_code": line, "action_code": None,
                                          "stop_attempt": None, "stop_pending": None})
    if attempt.step == "interrupt":
        return wrap_up_interrupt.follow(current=current, reduced=reduced, event=event, attempt=attempt)
    at = event.at
    typed = attempt.sent_at is not None
    if (event.kind == "limit.resumed" and event.source == "hook" and attempt.interrupt_turn and attempt.turn_open
            and not typed and attempt.phase == "awaiting_turn_end"):
        # The turn that runs is Claude Code's own continuation after a limit, which its hook reported as the user's.
        return wrap_up_interrupt.start_again(row=reduced, attempt=attempt, at=at)
    if event.kind == "resume_card.written" and event.source == "mcp":
        if typed or attempt.phase in {"authorized", "dispatched", "wrap_up_running"}:
            return show(row=reduced, attempt=attempt.model_copy(update={"wrote_note": True}), at=at)
        return reduced
    if event.kind == "waiting.outside" and event.source == "mcp" and not attempt.wrote_note:
        waiting = reduced.model_copy(update={"line_code": "stop_wrap_up_unfinished", "line_args": _args(cause="waiting_set")})
        return show(row=waiting, attempt=_phase(attempt=attempt, phase="pending_outside", at=at), at=at)
    # An agent followed by Claude Code's agent list while its hooks don't arrive reports its turns from there.
    own_source = event.source == _harness_source(row=current) or (
        current.harness == "claude_code" and event.source == "agent_view" and not current.seen_hook
    )
    if event.kind == "turn.started" and own_source and reduced.turn_index != current.turn_index:
        index = reduced.turn_index
        if event.data.get("opened_by") == "wrap_up" and attempt.phase in TYPING_PHASES | {"ready"}:
            running = _phase(attempt=attempt, phase="wrap_up_running", at=at, turn_index=index,
                             sent_at=attempt.sent_at or at, turn_open=True)
            return show(row=reduced, attempt=running, at=at)
        if attempt.phase == "typed_not_sent" and event.data.get("opened_by") in UNATTENDED_OPENERS:
            # Another session's message, or Claude Code's own notice of a finished background task, sent none of the
            # text, which still sits in the box. Only a turn after this one is the wrap-up's, so this turn's end leaves
            # it waiting.
            return show(row=reduced, attempt=attempt.model_copy(update={"turn_index": index, "turn_open": True}), at=at)
        if attempt.phase == "typed_not_sent":
            # The user sent the typed text, with or without words of their own.
            running = _phase(attempt=attempt, phase="wrap_up_running", at=at, turn_index=index, turn_open=True)
            return show(row=reduced, attempt=running, at=at)
        # Desktop main types only once it holds the grant, so a note that is only claimed typed nothing yet.
        if (attempt.interrupt_turn and not typed
                and attempt.phase in {"ready", "claimed", "awaiting_turn_end", "pending_outside"}
                and wrap_up_interrupt.takes_the_key(row=reduced, event=event, attempt=attempt)):
            return wrap_up_interrupt.start_again(row=reduced, attempt=attempt, at=at)
        if attempt.phase in {"ready", "pending_outside", "awaiting_turn_end"}:
            # The user's own prompt, or a background task's notice, opened a turn before the text went. The text
            # waits for this turn's end, and the command then names this turn.
            waiting = _phase(attempt=attempt, phase="awaiting_turn_end", at=at, turn_index=index, turn_open=True)
            return show(row=reduced, attempt=waiting, at=at)
        # A turn that starts while desktop main holds the grant, or after the text went in. ``turn_index`` keeps the
        # turn the wrap-up waited for, so a receipt that typed nothing sees that a turn started since (``feedback``).
        message_turn = index if event.data.get("opened_by") in UNATTENDED_OPENERS else attempt.message_turn
        opened = attempt.model_copy(update={"turn_open": True, "message_turn": message_turn})
        return show(row=reduced, attempt=opened, at=at)
    # An answer that leaves the row with no turn running, as a sign-off's answer after its turn ended does, counts
    # as the end of the turn the ask held.
    left_ask = (event.kind in _ASK_SETTLEMENTS and current.state == "needs_you"
                and reduced.state in {"idle", "waiting_outside"})
    if ((event.kind == "turn.ended" and own_source) or left_ask) and reduced.state in {"idle", "waiting_outside"}:
        closed = attempt.model_copy(update={"turn_open": False})
        ended = event.data.get("turn_index") if event.kind == "turn.ended" else reduced.turn_index
        # Once the text went in, the first later turn's end is the wrap-up's, whoever opened that turn.
        later = typed and attempt.phase in _SENT_PHASES and (
            attempt.turn_index is None or (isinstance(ended, int) and ended > attempt.turn_index)
        )
        if attempt.phase == "wrap_up_running" or later or (typed and attempt.phase in {"awaiting_turn_end", "pending_outside"}):
            # The text went once. The turn that took it ends the wrap-up, unless the agent left work running
            # outside its turn, or set a wait, before it wrote its note.
            outside = reduced.state == "waiting_outside" or attempt.phase == "pending_outside"
            if outside and not attempt.wrote_note:
                return show(row=reduced, attempt=_phase(attempt=closed, phase="pending_outside", at=at), at=at)
            return show(row=reduced, attempt=_phase(attempt=closed, phase="wrap_up_done", at=at), at=at)
        if attempt.phase in {"awaiting_turn_end", "pending_outside"}:
            phase: StopPhase = "pending_outside" if reduced.state == "waiting_outside" else "ready"
            readied = _phase(attempt=closed, phase=phase, at=at, turn_index=reduced.stop_turn_index)
            return show(row=reduced, attempt=readied, at=at)
        return show(row=reduced, attempt=closed, at=at)
    if event.kind == "waiting.cleared" and attempt.phase == "pending_outside":
        if reduced.state == "idle" and not typed:
            readied = _phase(attempt=attempt, phase="ready", at=at, turn_index=reduced.stop_turn_index, turn_open=False)
            return show(row=reduced, attempt=readied, at=at)
        if reduced.state == "working":
            return show(row=reduced, attempt=_phase(attempt=attempt, phase="awaiting_turn_end", at=at, turn_open=True),
                        at=at)
    if reduced.state in {"needs_you", "limit_reached", "working", "idle", "waiting_outside"} or reduced != current:
        return show(row=reduced, attempt=attempt, at=at)
    return reduced


def confirmation(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
                 attempt: StopAttempt) -> Stopped | None:
    """The ``stopped`` event for a wrap-up turn that just ended. It names no turn: the turn's own end closed its
    record, so the stop doesn't close it again as an interrupted turn (``measurement_timing``)."""
    done = reduced.stop_attempt
    if done is None or done.id != attempt.id or done.phase != "wrap_up_done" or attempt.phase == "wrap_up_done":
        return None
    return Stopped(
        user_id=event.user_id, project_id=event.project_id, work_item_id=current.work_item_id,
        session_id=current.session_id, harness=current.harness,
        harness_session_id=attempt.harness_session_id or event.harness_session_id,
        source="sidecar", at=event.at, source_event_id=f"stopped:{attempt.id}",
        data=StoppedData(attempt_id=attempt.id, how="wrap_up", wrote_note=done.wrote_note),
    )
