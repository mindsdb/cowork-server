"""A Pause's first step: stop the agent's running turn, so Cowork can ask for its note at once.

The step sends one key, the one a Stop sends, under a Stop's rules: an open ask, the tool its answer allowed and a
usage limit each hold it (``session_stops.move_waiting_key``). The key goes through desktop main on every harness: Esc
in a Claude Code or Codex tab, and the turn's cancel on Code mode and Anton. The row reads Pausing, "Stopping its
turn", from the click.

The end of the turn, whoever caused it and in whatever order it and the key's receipt arrive, moves the same attempt
to the ``note`` step (``cowork.factory.session_wrap_up``). A key never ends the Pause itself, so the step takes no
``stopped`` receipt, no watch and no Force stop.

A key that didn't go is claimed again after ``session_wrap_up.WRAP_UP_RETRY_AFTER``. Once ``INTERRUPT_LIMIT`` passed,
the row reads "Pause not finished" with what kept the turn running and offers Stop. The turn's end still leads to the
note after that.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from cowork.factory.events import STREAM_SOURCES
from cowork.factory.measurement_contracts import UNATTENDED_OPENERS

if TYPE_CHECKING:
    from datetime import datetime

    from cowork.factory.contract import WrapUpCause
    from cowork.factory.models import FactoryEventRow
    from cowork.factory.session_state import LineArguments, LineCode, SessionProjection
    from cowork.factory.session_stops import StopAttempt


#: How long the running turn may outlive the click, or the key, before the row reads "Pause not finished".
INTERRUPT_LIMIT = timedelta(seconds=20)
#: How long a Stop takes over the key a Pause sent to a tab. Desktop main reports a Codex tab's key as unconfirmed 10
#: seconds after it went, and only a Stop's attempt can take that receipt, so an older key is not one a Stop waits on.
TAKE_OVER_LIMIT = timedelta(seconds=8)
#: The phases in which the key went, or may have.
_KEY_PHASES = frozenset({"authorized", "dispatched"})
#: The phases whose key nothing holds, so the turn's end is due.
_DUE_PHASES = frozenset({"ready", "claimed", *_KEY_PHASES})
_GRANT_STEPS = frozenset({"claimed", "authorized", "dispatched"})
#: What kept the key from going, by the receipt that says so.
_GAP_CAUSES: dict[str, WrapUpCause] = {
    "dialog": "turn_dialog", "no_row": "turn_no_row", "unconfirmed": "turn_running",
}


def in_a_turn(*, row: SessionProjection) -> bool:
    """Whether the agent is inside a turn that a key can stop."""
    return row.state in {"working", "needs_you", "limit_reached"} and not row.idle_under_ask


def _moved(*, attempt: StopAttempt, at: datetime, **changes) -> StopAttempt:
    """``attempt`` in this step after a move at ``at``. ``ready_since`` and ``overdue`` run on through a retry and the
    grant, so they count one wait for the turn's end."""
    return attempt.model_copy(update={"step": "interrupt", "phase_at": at, "retry": False, "turn_open": True, **changes})


def _key_for(*, row: SessionProjection, attempt: StopAttempt, at: datetime, **changes) -> SessionProjection:
    """The row with a new key due for the turn that runs now."""
    from cowork.factory.session_stops import key_phase
    from cowork.factory.session_wrap_up import show

    fresh = _moved(attempt=attempt, at=at, phase=key_phase(row=row), turn_index=row.stop_turn_index, ready_since=at,
                   overdue=None, key_at=None, **changes)
    return show(row=row, attempt=fresh, at=at)


def request(*, row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    """The person's Pause on an agent inside a turn."""
    return _key_for(row=row, attempt=attempt.model_copy(update={"interrupt_turn": True}), at=event.at)


def line(*, row: SessionProjection, attempt: StopAttempt) -> tuple[LineCode, LineArguments, str | None]:
    """The row's line, its arguments and its action during this step."""
    from cowork.factory.session_state import LineArguments

    if row.state == "needs_you":
        return "stop_wrap_up_waits_ask", LineArguments(), "stop_now"
    if row.state == "limit_reached":
        return "stop_wrap_up_waits_limit", row.line_args, None
    if attempt.overdue is not None:
        return "stop_wrap_up_unfinished", LineArguments(cause=attempt.overdue), "stop_now"
    return "stopping_turn", LineArguments(), "stop_now"


def _key_out(*, attempt: StopAttempt | None) -> bool:
    return (attempt is not None and attempt.how == "wrap_up" and attempt.step == "interrupt"
            and attempt.phase in _KEY_PHASES and attempt.overdue is None)


def key_went(*, row: SessionProjection, at: datetime) -> bool:
    """Whether a Pause's key is on its way to the turn, so a Stop at ``at`` takes that key over. A tab's key that didn't
    end its turn in ``TAKE_OVER_LIMIT`` may end none, and a Stop then sends its own. A stream's cancel names its turn,
    so the first one still counts."""
    attempt = row.stop_attempt
    if not _key_out(attempt=attempt):
        return False
    return row.harness in STREAM_SOURCES or attempt.key_at is None or at < attempt.key_at + TAKE_OVER_LIMIT


def take_over(*, row: SessionProjection, attempt: StopAttempt) -> SessionProjection:
    """A Stop on a Pause whose key is on its way: the same attempt, now a Stop's. It keeps ``phase_at``, so the receipt
    of the key still counts."""
    from cowork.factory.session_state import LineArguments

    # A stream's cancel that was accepted is never sent again (``SessionProjection.awaiting_engine_cancel``).
    accepted = attempt.phase == "dispatched" and row.harness in STREAM_SOURCES
    stop = attempt.model_copy(update={
        "how": "now", "step": "note", "interrupt_turn": False, "sent_at": attempt.key_at, "deferred": False,
        "phase": "awaiting_confirmation" if accepted else attempt.phase, "turn_open": False, "ready_since": None,
    })
    return row.model_copy(update={
        "state": "working" if row.state == "stopping" else row.state, "stop_attempt": stop, "stop_pending": None,
        "line_code": "stopping_now", "line_args": LineArguments(), "action_code": None,
    })


def overdue_since(*, row: SessionProjection, attempt: StopAttempt) -> datetime | None:
    """When the wait for the turn's end began, while nothing the row already names holds the key."""
    if row.state != "stopping" or attempt.phase not in _DUE_PHASES:
        return None
    return attempt.key_at or attempt.ready_since


def feedback(*, row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    """The key's receipts, and the sidecar's own ``overdue``."""
    from cowork.factory.session_stops import _PREVIOUS_PHASE, key_phase
    from cowork.factory.session_wrap_up import show

    outcome = event.data.get("outcome")
    if outcome == "overdue" and attempt.overdue is None and attempt.phase in _DUE_PHASES:
        return show(row=row, attempt=attempt.model_copy(update={"overdue": "turn_running"}), at=event.at)
    if outcome == "awaiting_confirmation" and attempt.phase == "authorized":
        # The cancel was accepted, or its answer was lost. Either way the turn's own end says what followed.
        outcome = "dispatched"
    if outcome in _GRANT_STEPS and _PREVIOUS_PHASE[outcome] == attempt.phase:
        sent = {"key_at": event.at, "overdue": None} if outcome == "dispatched" else {}
        return show(row=row, attempt=_moved(attempt=attempt, at=event.at, phase=outcome, **sent), at=event.at)
    if outcome in _GAP_CAUSES and attempt.phase in {"ready", "claimed", "authorized"}:
        late = event.at >= (attempt.ready_since or event.at) + INTERRUPT_LIMIT
        kept = _moved(attempt=attempt, at=event.at, phase=key_phase(row=row), retry=True,
                      overdue=_GAP_CAUSES[outcome] if late else attempt.overdue)
        return show(row=row, attempt=kept, at=event.at)
    return row


def ended_turn(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
               attempt: StopAttempt) -> SessionProjection | None:
    """The row in the ``note`` step when ``event`` ended the turn, or None. A Code mode or Anton turn that the key ended
    reads Stopped in the row's own reduction. Here the agent goes on to its note."""
    from cowork.factory.session_wrap_up import begin_note

    if event.kind != "turn.ended" or event.data.get("turn_index") != reduced.turn_index:
        return None
    cancelled = reduced.state == "stopped" and current.harness in STREAM_SOURCES
    if cancelled or reduced.state in {"idle", "waiting_outside"}:
        # Background work the agent left running outlives the turn, and the note doesn't wait for it.
        idle = reduced.model_copy(update={"state": "idle"})
        return begin_note(row=idle, attempt=attempt, phase="ready", turn_open=False, at=event.at)
    if reduced.state == "needs_you" and reduced.idle_under_ask:
        return begin_note(row=reduced, attempt=attempt, phase="awaiting_turn_end", turn_open=False, at=event.at)
    return None


def takes_the_key(*, row: SessionProjection, event: FactoryEventRow) -> bool:
    """Whether the turn ``event`` started is one the person didn't ask for after the Pause, so the key goes to it too.
    Code runs a message that waited in its queue once the turn before it ends, and reports it as the user's."""
    return event.data.get("opened_by") in UNATTENDED_OPENERS or row.harness == "codex_engine"


def start_again(*, row: SessionProjection, attempt: StopAttempt, at: datetime) -> SessionProjection:
    """Back to this step for a turn that runs on its own, before the note's text went."""
    return _key_for(row=row, attempt=attempt, at=at)


def earlier_turn_ended(*, current: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """Claude Code's Interrupt hook named a turn before the row's: the key ended that turn, and the prompt queued behind
    it runs now. That turn gets a key of its own."""
    attempt = current.stop_attempt
    if (not _key_out(attempt=attempt) or event.kind != "turn.ended"
            or event.data.get("reason") != "interrupt" or event.at < attempt.requested_at):
        return current
    return _key_for(row=current, attempt=attempt, at=event.at)


def follow(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
           attempt: StopAttempt) -> SessionProjection:
    """Carry the step through one signal that ended no turn, from the row the event made (``reduced``)."""
    from cowork.factory.session_stops import limit_passed, move_waiting_key
    from cowork.factory.session_wrap_up import begin_note, show

    if event.kind == "turn.started" and reduced.turn_index != current.turn_index:
        if takes_the_key(row=reduced, event=event):
            return _key_for(row=reduced, attempt=attempt, at=event.at)
        if attempt.awaits_continuation:
            # Claude Code goes on after the limit with a prompt of its own, which its hook reports as the user's.
            return _key_for(row=reduced, attempt=attempt, at=event.at, awaits_continuation=False)
        # The person sent a prompt after the Pause, so that turn runs and the note waits for its end.
        return begin_note(row=reduced, attempt=attempt, phase="awaiting_turn_end", turn_open=True, at=event.at)
    if attempt.phase in _KEY_PHASES:
        if limit_passed(current=current, reduced=reduced, event=event):
            # The limit cut the turn before the key did, and Claude Code goes on with it now.
            return _key_for(row=reduced, attempt=attempt, at=event.at)
        moved = None
    else:
        moved = move_waiting_key(current=current, reduced=reduced, event=event, attempt=attempt)
    if moved is None:
        return show(row=reduced, attempt=attempt, at=event.at)
    released = moved.phase == "ready"
    kept = _moved(attempt=moved, at=event.at, ready_since=event.at if released else moved.ready_since,
                  overdue=None if released else moved.overdue)
    return show(row=reduced, attempt=kept, at=event.at)
