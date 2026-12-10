"""Stop's wrap-up: the agent writes its resume card, then stops.

Stop holds a Working row in Stopping until its running turn ends. Desktop main then claims a single-use grant,
types ``WRAP_UP_TEXT`` once, and reports the receipt, as it does for Stop now's key
(``cowork.factory.stop_commands``). The turn that text opens carries ``opened_by`` "wrap_up". When it ends, the
row reads Stopped, with "wrote its note" when the agent called ``resume_card_write`` during it.

The attempt's phases (``session_stops.StopPhase``):

- ``awaiting_turn_end``: a turn runs, or the agent waits mid-turn on an ask or a usage limit. Nothing is typed.
- ``pending_outside``: the turn ended, but the agent waits outside it on background tasks, crons or a set wait,
  so the row reads "Wrap-up not finished" with Stop now. A turn that starts later puts the wrap-up back to
  ``awaiting_turn_end``.
- ``ready``, ``claimed``, ``authorized``, ``dispatched``: the grant and the one typing, as for a key. A refused
  or lost grant goes back to ``awaiting_turn_end`` and never types twice.
- ``wrap_up_running``: the turn the text opened runs.
- ``wrap_up_done``: that turn ended. ``session_rows`` appends the ``stopped`` event that moves the row to Stopped.

A Code mode engine agent has no terminal: the sidecar queues the text into its engine at the click
(``cowork.factory.engine_wrap_up``), so its attempt starts ``ready`` and the engine runs the text as its next turn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cowork.factory.events import STREAM_SOURCES, Stopped, StoppedData

if TYPE_CHECKING:
    from datetime import datetime

    from cowork.factory.models import FactoryEventRow
    from cowork.factory.session_state import LineArguments, LineCode, SessionProjection, WrapUpCause
    from cowork.factory.session_stops import StopAttempt, StopPhase


#: The phases in which no turn runs and nothing has been typed: a Stop now replacing the wrap-up stops at once.
_NO_TURN = frozenset({"ready", "pending_outside"})
#: The phases in which desktop main holds or used the grant to type the text.
_TYPING = frozenset({"claimed", "authorized", "dispatched"})
_GAPS = frozenset({"unconfirmed", "no_row", "dialog"})


def _args(**values) -> LineArguments:
    from cowork.factory.session_state import LineArguments
    return LineArguments(**values)


def _harness_source(row: SessionProjection) -> str:
    return STREAM_SOURCES.get(row.harness, "hook")


def outside_cause(row: SessionProjection) -> WrapUpCause:
    """Why an agent waiting outside its turn hasn't wrapped up."""
    if row.background_tasks:
        return "background_tasks"
    if row.recurring_crons:
        return "recurring_crons"
    return "waiting_set"


def _line(row: SessionProjection, attempt: StopAttempt) -> tuple[LineCode, LineArguments, str | None]:
    """The row's line, its arguments and its action while the wrap-up runs."""
    if attempt.phase == "pending_outside":
        cause = row.line_args.cause if row.line_code == "stop_wrap_up_unfinished" else outside_cause(row)
        return "stop_wrap_up_unfinished", _args(cause=cause), "stop_now"
    if row.state == "needs_you":
        return "stop_wrap_up_waits_ask", _args(), "stop_now"
    if row.state == "limit_reached":
        return "stop_wrap_up_waits_limit", row.line_args, None
    return "stopping_wrap_up", _args(), "stop_now"


def show(row: SessionProjection, attempt: StopAttempt, *, at: datetime) -> SessionProjection:
    """The row with ``attempt`` current: Stopping while its turn runs or its text waits, and the state the agent
    is in while it waits on an ask, a limit or work outside its turn."""
    state = row.state
    if state in {"working", "idle", "stopping"} and attempt.phase != "pending_outside":
        state = "stopping"
    elif attempt.phase == "pending_outside" and state not in {"waiting_outside", "stopping"}:
        state = "stopping"
    line, args, action = _line(row.model_copy(update={"state": state}), attempt)
    pending = state in {"needs_you", "limit_reached", "waiting_outside"}
    return row.model_copy(update={
        "state": state, "state_since": at if state != row.state else row.state_since,
        "stop_attempt": attempt, "stop_pending": "wrap_up" if pending else None,
        "line_code": line, "line_args": args, "action_code": action,
        "last_signal_at": max(row.last_signal_at, at),
    })


def _phase(attempt: StopAttempt, phase: StopPhase, *, at: datetime, **changes) -> StopAttempt:
    return attempt.model_copy(update={"phase": phase, "phase_at": at, **changes})


def request(row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    """The user's Stop on a row with no stop in flight. An idle agent's attempt starts ``ready`` with no turn to
    wait for, so the claim stops it with nothing typed (``stop_commands.claim_stop``)."""
    if row.state == "idle":
        phase: StopPhase = "ready"
    elif row.state == "waiting_outside":
        phase = "pending_outside"
    elif row.harness == "codex_engine" and row.state == "working":
        phase = "ready"
    else:
        phase = "awaiting_turn_end"
    attempt = _phase(attempt, phase, at=event.at)
    if phase == "ready" and row.state == "idle":
        return row.model_copy(update={"stop_attempt": attempt, "last_signal_at": max(row.last_signal_at, event.at)})
    return show(row, attempt, at=event.at)


def replace_for_stop_now(row: SessionProjection) -> SessionProjection:
    """Drop the wrap-up so a Stop now starts its own attempt. With no turn running, the row reads idle, so the
    claim stops it at once; with a turn running or about to run, Stop now's key interrupts it."""
    attempt = row.stop_attempt
    state = row.state
    if row.state == "stopping":
        state = "idle" if attempt is not None and attempt.phase in _NO_TURN else "working"
    return row.model_copy(update={
        "state": state, "stop_attempt": None, "stop_pending": None, "action_code": None,
        "line_code": "idle" if state == "idle" else ("working" if state == "working" else row.line_code),
        "line_args": _args() if state in {"idle", "working"} else row.line_args,
    })


def feedback(row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    """Desktop main's receipts for the grant and the typing, and the ``stopped`` event that ends the wrap-up."""
    if event.source not in {"window", "sidecar"}:
        return row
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
    previous = {"claimed": "ready", "authorized": "claimed", "dispatched": "authorized"}
    if previous.get(outcome) == attempt.phase:
        changes = {"sent_at": event.at} if outcome == "dispatched" else {}
        return show(row, _phase(attempt, outcome, at=event.at, **changes), at=event.at)
    if outcome in _GAPS and attempt.phase in {"ready", "claimed", "authorized"}:
        # Desktop main typed nothing: the agent's terminal was busy, gone or showed a dialog, or the claim
        # expired. The next turn end makes the text ready again, and Stop now stays offered meanwhile.
        return show(row, _phase(attempt, "awaiting_turn_end", at=event.at), at=event.at)
    return row


def follow(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
           attempt: StopAttempt) -> SessionProjection:
    """Carry the wrap-up through one harness or tool signal, from the row the event made (``reduced``)."""
    # The end of the turn the Stop waited on counts even when its time is earlier than the Stop's: an engine
    # stamps its own event time, and a turn can end just before the click and reach the sidecar just after it.
    waited_end = (event.kind == "turn.ended" and attempt.turn_index is not None
                  and event.data.get("turn_index") == attempt.turn_index)
    if event.at < attempt.requested_at and not waited_end:
        return reduced
    if reduced.state in {"done", "interrupted", "failed", "stopped"}:
        return reduced.model_copy(update={"stop_attempt": None, "stop_pending": None})
    if event.kind == "conversation.started" and reduced.conversation_count != current.conversation_count:
        # A /clear, /resume or fork leaves the conversation the note was asked of.
        state = "working" if reduced.state == "stopping" else reduced.state
        line = state if state in {"working", "idle"} else reduced.line_code
        return reduced.model_copy(update={"state": state, "line_code": line, "action_code": None,
                                          "stop_attempt": None, "stop_pending": None})
    at = event.at
    typed = attempt.sent_at is not None
    if event.kind == "resume_card.written" and event.source == "mcp":
        if typed or attempt.phase in {"authorized", "dispatched", "wrap_up_running"}:
            return show(reduced, attempt.model_copy(update={"wrote_note": True}), at=at)
        return reduced
    if event.kind == "waiting.outside" and event.source == "mcp" and not attempt.wrote_note:
        attempt = _phase(attempt, "pending_outside", at=at)
        return show(reduced.model_copy(update={"line_code": "stop_wrap_up_unfinished",
                                               "line_args": _args(cause="waiting_set")}), attempt, at=at)
    # An agent followed by Claude Code's agent list while its hooks don't arrive reports its turns from there.
    own_source = event.source == _harness_source(current) or (
        current.harness == "claude_code" and event.source == "agent_view" and not current.seen_hook
    )
    if event.kind == "turn.started" and own_source and reduced.turn_index != current.turn_index:
        if event.data.get("opened_by") == "wrap_up" and attempt.phase in _TYPING | {"ready"}:
            return show(reduced, _phase(attempt, "wrap_up_running", at=at, turn_index=reduced.turn_index,
                                        sent_at=attempt.sent_at or at), at=at)
        if attempt.phase in {"ready", "pending_outside"}:
            # The user's own prompt, or a background task's notice, opened a turn before the text went.
            return show(reduced, _phase(attempt, "awaiting_turn_end", at=at, turn_index=reduced.turn_index), at=at)
        return show(reduced, attempt, at=at)
    if event.kind == "turn.ended" and own_source and reduced.state in {"idle", "waiting_outside"}:
        if attempt.phase == "wrap_up_running" or (typed and attempt.phase in {"awaiting_turn_end", "pending_outside"}):
            # The text went once. The turn that took it ends the wrap-up, unless the agent left work running
            # outside its turn, or set a wait, before it wrote its note.
            outside = reduced.state == "waiting_outside" or attempt.phase == "pending_outside"
            if outside and not attempt.wrote_note:
                return show(reduced, _phase(attempt, "pending_outside", at=at), at=at)
            return show(reduced, _phase(attempt, "wrap_up_done", at=at), at=at)
        if attempt.phase in {"awaiting_turn_end", "pending_outside"}:
            phase: StopPhase = "pending_outside" if reduced.state == "waiting_outside" else "ready"
            return show(reduced, _phase(attempt, phase, at=at), at=at)
        return show(reduced, attempt, at=at)
    if event.kind == "waiting.cleared" and attempt.phase == "pending_outside":
        if reduced.state == "idle" and not typed:
            return show(reduced, _phase(attempt, "ready", at=at), at=at)
        if reduced.state == "working":
            return show(reduced, _phase(attempt, "awaiting_turn_end", at=at), at=at)
    if reduced.state in {"needs_you", "limit_reached", "working", "idle", "waiting_outside"} or reduced != current:
        return show(reduced, attempt, at=at)
    return reduced


def confirmation(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
                 attempt: StopAttempt) -> Stopped | None:
    """The ``stopped`` event for a wrap-up turn that just ended."""
    done = reduced.stop_attempt
    if done is None or done.id != attempt.id or done.phase != "wrap_up_done" or attempt.phase == "wrap_up_done":
        return None
    return Stopped(
        user_id=event.user_id, project_id=event.project_id, work_item_id=current.work_item_id,
        session_id=current.session_id, harness=current.harness,
        harness_session_id=attempt.harness_session_id or event.harness_session_id,
        source="sidecar", at=event.at, source_event_id=f"stopped:{attempt.id}",
        data=StoppedData(attempt_id=attempt.id, how="wrap_up", turn_index=done.turn_index, wrote_note=done.wrote_note),
    )
