"""Reduce a user's stop against the turn and desktop dispatch that it belongs to."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from cowork.factory import session_wrap_up, wrap_up_interrupt
from cowork.factory.contract import COWORK_TOOL_PREFIX, StopHow, StopStep, WrapUpCause
from cowork.factory.events import STREAM_SOURCES, Stopped, StoppedData
from cowork.factory.linear_contracts import APPROVED_LINEAR_DECISIONS
from cowork.factory.models import FactoryEventRow
from cowork.factory.permission_choices import ALLOWS

if TYPE_CHECKING:
    from cowork.factory.session_state import SessionProjection


StopPhase = Literal[
    "pending_ask", "pending_tool", "pending_limit", "ready", "claimed", "authorized", "dispatched",
    "force_offered", "force_claimed", "force_authorized", "forced", "awaiting_confirmation",
    # A Stop's wrap-up (cowork.factory.session_wrap_up). ``pending_outside``: the agent waits outside its turn on
    # background tasks, crons or a set wait. ``awaiting_turn_end``: its running turn hasn't ended, so nothing is
    # typed yet. ``ready`` to ``dispatched`` then grant and record the one typing of WRAP_UP_TEXT, as for a key.
    # ``typed_not_sent``: the typing stopped before Enter, so some of the text may sit in the agent's box.
    # ``wrap_up_running``: the turn that text opened runs. ``wrap_up_done``: it ended, and ``stopped`` follows.
    "pending_outside", "awaiting_turn_end", "typed_not_sent", "wrap_up_running", "wrap_up_done",
]


class StopAttempt(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    #: ``now`` is Stop; ``wrap_up`` is Pause, which types WRAP_UP_TEXT once no turn runs.
    how: StopHow = "now"
    #: A Pause's step. In ``interrupt`` the phases ``pending_*`` to ``dispatched`` are the key's that stops the running
    #: turn (``cowork.factory.wrap_up_interrupt``); in ``note`` they are the text's.
    step: StopStep = "note"
    #: A Pause that stops the running turn first (``StopRequestedData.interrupt_turn``).
    interrupt_turn: bool = False
    #: When a Pause's key went. ``sent_at`` stays the text's time alone.
    key_at: AwareDatetime | None = None
    #: What kept a Pause's key from going at the last receipt that said so, until the key goes.
    key_gap: WrapUpCause | None = None
    #: Whether a Pause's key cut the turn it waited on, rather than the turn ending by itself. Code runs the next
    #: message of its queue only after a turn that wasn't cut.
    turn_cut: bool = False
    #: The Paused line a key puts back once it ends a turn that a finished background task opened in a paused agent
    #: (``wrap_up_interrupt.pause_again``). Its note is already written, so none is asked for.
    rests_as: Literal["stopped_wrote_note", "stopped_no_note"] | None = None
    phase: StopPhase
    requested_at: AwareDatetime
    phase_at: AwareDatetime | None = None
    sent_at: AwareDatetime | None = None
    turn_index: int | None
    deferred: bool
    harness_session_id: str | None = None
    tool_use_id: str | None = None
    tool_name: str | None = None
    # An adapter can finish the tool by ending its turn instead of publishing tool.used.
    allowed_tool: bool = False
    #: The person answered Continue at the stop the agent's skill declares, while the Stop waited for its asks.
    continued: bool = False
    # Keep journal offsets rather than copying potentially sensitive adapter payloads.
    held_end_seq: int | None = None
    confirmation_seq: int | None = None
    #: The wrap-up turn called ``resume_card_write`` (a ``resume_card.written`` event).
    wrote_note: bool = False
    #: A Stop's wrap-up: whether the agent is inside a turn, as the turn starts and ends since the Stop say. A turn
    #: that starts while desktop main holds the grant sets it, so a receipt that typed nothing then waits for that
    #: turn's end (``session_wrap_up.feedback``).
    turn_open: bool = False
    #: A Stop's wrap-up that a receipt sent back to ``ready`` after typing nothing: the next claim waits
    #: ``session_wrap_up.WRAP_UP_RETRY_AFTER`` from ``phase_at``.
    retry: bool = False
    #: A Stop's wrap-up: when its text became ready to type, kept through the receipts that typed nothing and the
    #: claims between them, so ``session_wrap_up.WRAP_UP_LIMIT`` counts one wait.
    ready_since: AwareDatetime | None = None
    #: A Stop's wrap-up whose text didn't go within ``session_wrap_up.WRAP_UP_LIMIT``: what kept it, which the row's
    #: line names until the text goes or the wait starts over.
    overdue: WrapUpCause | None = None
    #: A Stop's wrap-up: the newest turn that Claude Code opened by itself (``UNATTENDED_OPENERS``), for another
    #: session's message or a finished background task, while desktop main held the grant. It carried none of the
    #: text, so a ``typed_not_sent`` receipt waits for a turn after it.
    message_turn: int | None = None
    #: A Stop now that ``limit.resumed`` released before any prompt followed the limit: Claude Code's own continuation
    #: prompt, which its hook reports as the user's, opens the next turn, and the key goes to that turn.
    awaits_continuation: bool = False
    #: A Stop now whose key a usage limit held: when that key was last released (``_released``).
    released_at: AwareDatetime | None = None
    #: A Stop now that ``awaits_continuation``, already granted to desktop main when a prompt opened the next turn: that
    #: turn, which the key goes to once desktop main says that it sent none.
    next_turn: int | None = None


_PENDING = {"pending_ask", "pending_tool", "pending_limit"}
_DELIVERED = {"dispatched", "force_offered", "force_claimed", "force_authorized", "forced", "awaiting_confirmation"}
_PREVIOUS_PHASE = {
    "claimed": "ready", "authorized": "claimed", "dispatched": "authorized", "force_offered": "dispatched",
    "force_claimed": "force_offered", "force_authorized": "force_claimed", "forced": "force_authorized",
}
#: How long a key that a usage limit held goes back to ``ready`` after desktop main sent none (``_not_sent``).
_STALE_READING_LIMIT = timedelta(minutes=1)
_GAP_LINES = {"no_row": "stop_no_row", "dialog": "stop_dialog", "unconfirmed": "stop_unconfirmed"}
#: The decisions that let the asking agent's tool run, so a Stop now that waited on the ask waits for that tool too.
#: A Linear card names what it approved as its decision, and its write to Linear is still under way.
_ALLOWING_DECISIONS = frozenset({"allow", *ALLOWS}) | APPROVED_LINEAR_DECISIONS


def _same_tool(*, used: object, allowed: str) -> bool:
    """Whether a ``tool.used`` event's tool name is the allowed tool's. A Codex engine's event names a Cowork tool
    without ``COWORK_TOOL_PREFIX``, so an ask's grant and the tool's use can spell the same tool two ways."""
    return isinstance(used, str) and used.removeprefix(COWORK_TOOL_PREFIX) == allowed.removeprefix(COWORK_TOOL_PREFIX)


def _phase(*, row: SessionProjection, attempt: StopAttempt, phase: StopPhase, event: FactoryEventRow) -> SessionProjection:
    changes = {"phase": phase, "phase_at": event.at}
    if phase == "dispatched" and attempt.sent_at is None:
        changes["sent_at"] = event.at
    if phase == "awaiting_confirmation" and attempt.sent_at is None:
        # The engine may have accepted the request before the HTTP reply was lost.
        changes["sent_at"] = event.at
    attempt = attempt.model_copy(update=changes)
    if attempt.id in row.past_stops:
        return row.model_copy(update={"past_stops": {**row.past_stops, attempt.id: attempt}})
    line, action = "stopping_now", None
    if phase == "force_offered":
        line, action = "stop_force_offered", "force_stop"
    elif phase in {"pending_ask", "pending_tool"}:
        line, action = "stop_pending_ask", "stop_now"
    elif phase == "pending_limit":
        line = "stop_pending_limit"
    elif phase == "awaiting_confirmation":
        line = "stop_codex_unconfirmed" if row.harness == "codex_tab" else "stop_unconfirmed"
    return row.model_copy(update={
        "stop_attempt": attempt, "stop_pending": "now" if phase in _PENDING else None,
        "line_code": line, "action_code": action, "last_signal_at": max(row.last_signal_at, event.at),
    })


def forget_stop(row: SessionProjection, attempt: StopAttempt, *, line: str | None = None) -> SessionProjection:
    if attempt.id in row.past_stops:
        remaining = dict(row.past_stops)
        del remaining[attempt.id]
        return row.model_copy(update={"past_stops": remaining})
    return row.model_copy(update={
        "stop_attempt": None, "stop_pending": None, "line_code": line or row.line_code,
        "action_code": None if line else row.action_code,
    })


def stop_in_doubt(*, row: SessionProjection) -> bool:
    """Whether the row's Stop now waited on a usage limit when a prompt opened the turn that runs.

    Claude Code goes on after a limit with a prompt of its own, which its hook reports as the user's. Its
    ``limit.resumed`` then releases the stop's key. A turn that ends without one was the user's own, which took the
    stop back. Until one of them tells, the row reads Working and takes a new Stop or Stop now."""
    attempt = row.stop_attempt
    return attempt is not None and attempt.phase == "pending_limit" and row.state == "working"


def key_phase(*, row: SessionProjection) -> StopPhase:
    """The phase of a key on ``row``: it waits while the agent waits on an ask or a usage limit."""
    waits: dict[str, StopPhase] = {"needs_you": "pending_ask", "limit_reached": "pending_limit"}
    return waits.get(row.state, "ready")


def _released(*, row: SessionProjection, attempt: StopAttempt, event: FactoryEventRow) -> SessionProjection:
    """Release the key of a Stop now that a usage limit held, as far as the row lets it go."""
    attempt = attempt.model_copy(update={"released_at": event.at})
    return _phase(row=row, attempt=attempt, phase=key_phase(row=row), event=event)


def _not_sent(*, row: SessionProjection, attempt: StopAttempt, event: FactoryEventRow) -> SessionProjection | None:
    """The row with a key that a usage limit held back in its wait, after desktop main says that it sent none; None when
    the stop ends there. The reading behind that receipt can be from before the turn the key is for, so the next claim
    reads again, for ``_STALE_READING_LIMIT`` after the release. A limit or an ask that came since holds the key."""
    if attempt.released_at is None or row.state not in {"working", "limit_reached", "needs_you"}:
        return None
    if attempt.id in row.past_stops:
        if attempt.next_turn is None or attempt.next_turn != row.turn_index or row.stop_attempt is not None:
            return None
        row = forget_stop(row, attempt)
        attempt = attempt.model_copy(update={"turn_index": attempt.next_turn, "next_turn": None})
    phase = key_phase(row=row)
    if phase == "ready" and event.at - attempt.released_at >= _STALE_READING_LIMIT:
        return None
    attempt = attempt.model_copy(update={"confirmation_seq": None, "held_end_seq": None})
    return _phase(row=row, attempt=attempt, phase=phase, event=event)


def _request(*, row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    how = event.data.get("how")
    if event.source not in {"window", "sidecar"} or how not in {"now", "wrap_up"}:
        return row
    attempt_id = event.data.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        return row
    if row.stop_attempt is not None and row.stop_attempt.how == "wrap_up" and how == "now" and row.stop_attempt.id != attempt_id:
        # Stop now during a Stop's wrap-up replaces it.
        row = session_wrap_up.replace_for_stop_now(row=row, at=event.at)
    if (row.stop_attempt is not None and row.stop_attempt.id == attempt_id and how == "now"
            and wrap_up_interrupt.key_went(row=row, at=event.at)):
        # A Pause's key is on its way to the turn, so this Stop takes that key over and sends no second one.
        return wrap_up_interrupt.take_over(row=row.for_stop(how="now", at=event.at), attempt=row.stop_attempt)
    if row.stop_attempt is not None and row.stop_attempt.id != attempt_id and stop_in_doubt(row=row):
        row = forget_stop(row, row.stop_attempt)
    if row.stop_attempt is not None:
        if (event.data.get("interrupt_pending") is True and row.stop_attempt.id == attempt_id
                and row.stop_attempt.phase in {"pending_ask", "pending_tool"}):
            return _phase(row=row.for_stop(how="now", at=event.at), attempt=row.stop_attempt, phase="ready", event=event)
        return row
    if row.state not in {"working", "idle", "waiting_outside", "needs_you", "limit_reached", "stopping"}:
        return row
    if how == "wrap_up":
        if row.state == "stopping":
            return row
        attempt = StopAttempt(
            id=attempt_id, how="wrap_up", phase="awaiting_turn_end", turn_index=row.stop_turn_index,
            harness_session_id=row.harness_session_id, requested_at=event.at, deferred=True,
        )
        return session_wrap_up.request(row=row, event=event, attempt=attempt)
    row = row.for_stop(how="now", at=event.at)
    phase = key_phase(row=row)
    attempt = StopAttempt(
        id=attempt_id, phase=phase, turn_index=row.stop_turn_index, harness_session_id=row.harness_session_id,
        requested_at=event.at, deferred=phase in _PENDING,
    )
    return _phase(row=row, attempt=attempt, phase=phase, event=event)


def _feedback(*, row: SessionProjection, event: FactoryEventRow, attempt: StopAttempt) -> SessionProjection:
    if event.source not in {"window", "sidecar"}:
        return row
    if attempt.how == "wrap_up":
        return session_wrap_up.feedback(row=row, event=event, attempt=attempt) if attempt == row.stop_attempt else row
    if event.kind == "stopped":
        if (attempt.phase not in _DELIVERED and row.state not in {"idle", "waiting_outside"}
                and event.data.get("no_process") is not True):
            return row
        if attempt.sent_at and event.at < attempt.sent_at:
            return row
        turn_index = event.data.get("turn_index")
        if turn_index is not None and attempt.turn_index is not None and turn_index != attempt.turn_index:
            return row
        historical = attempt.id in row.past_stops
        row = forget_stop(row, attempt)
        queued = event.data.get("next_prompt") is True
        if (historical and not queued) or event.data.get("preserve_current_turn"):
            return row
        state = "working" if queued else "stopped"
        next_line = "stopped_then_sent"
        if event.data.get("next_peer_message") is True:
            next_line = "stopped_then_peer_message"
        elif event.data.get("next_task_notification") is True:
            # Claude Code went on by itself, so the line names no message.
            next_line = "working"
        return row.model_copy(update={
            "state": state, "state_since": event.at if state != row.state else row.state_since,
            "line_code": next_line if queued else "stopped", "line_args": type(row.line_args)(),
            "action_code": None if queued else "resume", "last_signal_at": max(row.last_signal_at, event.at),
            "background_tasks": 0, "last_stop_sent_at": attempt.sent_at,
        })
    outcome = event.data.get("outcome")
    if outcome == "idle_observed":
        if attempt.phase in {"force_claimed", "force_authorized"} and attempt.confirmation_seq is None:
            return row.model_copy(update={"stop_attempt": attempt.model_copy(update={"confirmation_seq": event.seq})})
        return row
    if outcome == "awaiting_confirmation" and row.harness in {"codex_tab", "codex_engine", "anton"}:
        if attempt.phase == "dispatched" or (attempt.phase == "authorized" and row.harness in STREAM_SOURCES):
            return _phase(row=row, attempt=attempt, phase="awaiting_confirmation", event=event)
        return row
    if attempt.phase_at is not None:
        # Desktop sends ISO milliseconds while SQLite keeps microseconds.
        earliest = attempt.phase_at.replace(microsecond=attempt.phase_at.microsecond // 1000 * 1000)
        if event.at < earliest:
            return row
    if _PREVIOUS_PHASE.get(outcome) == attempt.phase or (
        outcome == "force_offered" and attempt.phase == outcome and row.line_code != "stop_force_offered"
    ):
        if outcome.startswith("force") and row.harness != "claude_code":
            return row
        return _phase(row=row, attempt=attempt, phase=outcome, event=event)
    line = _GAP_LINES.get(outcome)
    if line is None:
        return row
    if outcome == "unconfirmed" and row.harness == "codex_tab":
        line = "stop_codex_unconfirmed"
    if attempt.phase in {"claimed", "authorized"}:
        # Desktop main reports a gap in these phases only when it wrote no key.
        waiting = _not_sent(row=row, attempt=attempt, event=event)
        if waiting is not None:
            return waiting
        if row.released_asks and row.stop_attempt == attempt and row.state == "working":
            # No key went out. A question can still hold the current turn, unless it settled during dispatch.
            row = row.model_copy(update={
                "state": "needs_you", "state_since": event.at,
                "blocking_asks": {**row.blocking_asks, **row.released_asks}, "released_asks": {},
            })
        return forget_stop(row, attempt, line=line)
    if attempt.phase in _DELIVERED:
        if attempt.held_end_seq is not None and not (attempt.phase == "force_authorized" and attempt.confirmation_seq):
            return forget_stop(row, attempt)
        if attempt.id in row.past_stops:
            if attempt.phase == "force_authorized":
                return _phase(row=row, attempt=attempt, phase="dispatched", event=event)
            return row
        if attempt.phase in {"force_offered", "force_claimed", "force_authorized"}:
            # Require two new busy reads after the gap. Never reissue the original Esc.
            attempt = attempt.model_copy(update={"phase": "dispatched"})
        return row.model_copy(update={"stop_attempt": attempt, "line_code": line, "action_code": None})
    return row


def _same_conversation(attempt: StopAttempt, event: FactoryEventRow) -> bool:
    return not (attempt.harness_session_id and event.harness_session_id
                and attempt.harness_session_id != event.harness_session_id)


def signal_attempt(row: SessionProjection, event: FactoryEventRow) -> StopAttempt | None:
    if event.kind == "turn.ended":
        for attempt in row.past_stops.values():
            if attempt.turn_index == event.data.get("turn_index") and _same_conversation(attempt, event):
                return attempt
    return row.stop_attempt


def _terminal_signal(row: SessionProjection, event: FactoryEventRow) -> bool:
    if event.kind == "stop.updated" and event.data.get("outcome") == "idle_observed":
        return row.harness == "claude_code" and event.source in {"window", "sidecar"}
    if event.kind != "turn.ended":
        return False
    reason = event.data.get("reason")
    if row.harness == "claude_code":
        return event.source == "agent_view" and reason in {"unknown", "interrupt"}
    # The source whose interrupted turn end confirms a stop, for a harness that reports its own turns.
    return reason == "interrupt" and event.source == STREAM_SOURCES.get(row.harness, "hook")


def _queued_prompt(row: SessionProjection, attempt: StopAttempt, event: FactoryEventRow) -> bool:
    return (row.harness == "claude_code" and event.source == "hook" and event.kind == "turn.started"
            and event.data.get("opened_by") in {"user", "peer_message", "task_notification"} and attempt.turn_index is not None
            and event.data.get("turn_index", -1) > attempt.turn_index)


def confirmation(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
                 attempt: StopAttempt) -> Stopped | None:
    if event.at < (attempt.sent_at or attempt.requested_at) or not _same_conversation(attempt, event):
        return None
    if (current.harness_session_id and event.harness_session_id and event.harness_session_id != current.harness_session_id):
        return None
    if attempt.id not in current.past_stops and stop_in_doubt(row=current):
        # ``apply_stop`` settles it: the end of the user's own turn takes the stop back.
        return None
    watched_idle = event.kind == "stop.updated" and event.data.get("outcome") == "idle_observed"
    if watched_idle and attempt.phase in {"force_claimed", "force_authorized"}:
        return None
    turn = attempt.turn_index if watched_idle else event.data.get("turn_index")
    same_turn = turn is not None and (attempt.turn_index is None or attempt.turn_index == turn)
    queued = _queued_prompt(current, attempt, event)
    completed_tool = (attempt.allowed_tool or (attempt.deferred and attempt.phase in {"ready", "claimed", "pending_tool"}))
    tool_end = (completed_tool and same_turn and event.kind == "turn.ended"
                and event.source in {"hook", "engine", "anton_stream", "agent_view"}
                and reduced.state in {"idle", "waiting_outside"})
    if not tool_end and not (attempt.phase in _DELIVERED and attempt.phase != "force_authorized"
                              and (queued or ((same_turn or watched_idle) and _terminal_signal(current, event)))):
        return None
    historical = attempt.id in reduced.past_stops
    preserve = (queued and reduced.state != "working") or (
        historical and (not queued or reduced.turn_index != turn or reduced.stop_attempt is not None)
    )
    return Stopped(
        user_id=event.user_id, project_id=event.project_id, work_item_id=current.work_item_id,
        session_id=current.session_id, harness=current.harness, harness_session_id=attempt.harness_session_id or event.harness_session_id,
        source="sidecar" if attempt.deferred else "window", at=event.at, source_event_id=f"stopped:{attempt.id}",
        data=StoppedData(attempt_id=attempt.id, how="force" if attempt.phase == "forced" and event.at >= (attempt.phase_at or attempt.requested_at) else "now",
                         turn_index=attempt.turn_index if queued else turn, next_prompt=queued,
                         next_peer_message=queued and event.data["opened_by"] == "peer_message",
                         next_task_notification=queued and event.data["opened_by"] == "task_notification",
                         preserve_current_turn=preserve),
    )


def _permitted_tool(current: SessionProjection, reduced: SessionProjection):
    return next((ask for seq, ask in current.blocking_asks.items() if seq not in reduced.blocking_asks), None)


def _allows_a_tool(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow) -> bool:
    """Whether ``event`` answered an ask of the agent's with a decision that lets its tool run. An Anton approval card
    names its option as the decision, so its answer says whether it approved."""
    return (event.kind in {"ask.sent", "ask.answered"}
            and (event.data.get("decision") in _ALLOWING_DECISIONS or event.data.get("approved") is True)
            and current.blocking_asks.keys() != reduced.blocking_asks.keys())


def limit_passed(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow) -> bool:
    """Whether the usage limit that held the agent let go. A Codex tab's completed sampling request ends its limit as
    limit.resumed does (``session_state._codex_model_request``), so it releases a held key too."""
    return (event.source == "hook" and reduced.state == "working" and (
        event.kind == "limit.resumed" or (event.kind == "model_request.observed" and current.state == "limit_reached")
    ))


def move_waiting_key(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow,
                     attempt: StopAttempt) -> StopAttempt | None:
    """``attempt``, whose key hasn't gone, in the phase ``event`` moves it to, or None when it moves nothing. An open
    ask, the tool that its answer allowed and a usage limit each hold the key until they pass."""
    if attempt.phase == "pending_ask" and current.state == "needs_you" and reduced.state == "working":
        allowed = _allows_a_tool(current=current, reduced=reduced, event=event)
        ask = _permitted_tool(current, reduced) if allowed else None
        return attempt.model_copy(update={
            "phase": "pending_tool" if allowed else "ready", "allowed_tool": allowed,
            "tool_name": ask.tool_name if ask else None, "tool_use_id": ask.tool_use_id if ask else None,
        })
    if (attempt.phase == "pending_tool" and event.kind == "tool.used" and event.source in {"hook", "engine", "anton_stream"}
            and event.at >= (attempt.phase_at or attempt.requested_at)
            and (not attempt.tool_use_id or event.data.get("tool_use_id") == attempt.tool_use_id)
            and (not attempt.tool_name
                 or _same_tool(used=event.data.get("tool_name"), allowed=attempt.tool_name))):
        return attempt.model_copy(update={"phase": "ready"})
    if attempt.phase == "pending_limit" and limit_passed(current=current, reduced=reduced, event=event):
        return attempt.model_copy(update={
            "phase": key_phase(row=reduced), "released_at": event.at, "awaits_continuation": event.kind == "limit.resumed",
        })
    if reduced.state in {"needs_you", "limit_reached"} and reduced.state != current.state:
        return attempt.model_copy(update={"phase": key_phase(row=reduced), "deferred": True, "awaits_continuation": False})
    return None


def apply_stop(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    if event.kind == "stop.requested":
        return _request(row=current, event=event)
    if event.kind in {"stop.updated", "stopped"}:
        attempt = current.stop_by_id(event.data.get("attempt_id"))
        return _feedback(row=current, event=event, attempt=attempt) if attempt else reduced
    if current.stop_attempt is not None and current.stop_attempt.how == "wrap_up":
        return session_wrap_up.follow(current=current, reduced=reduced, event=event, attempt=current.stop_attempt)
    if event.kind == "conversation.started" and reduced.conversation_count != current.conversation_count:
        changes = {"past_stops": {}}
        if current.stop_attempt:
            changes.update(stop_attempt=None, stop_pending=None, action_code=None,
                           line_code="stopping_now" if reduced.state == "stopping" else reduced.state)
        return reduced.model_copy(update=changes)
    attempt = signal_attempt(current, event)
    if attempt is None or not _same_conversation(attempt, event):
        return reduced
    if event.at < attempt.requested_at:
        return reduced
    historical = attempt.id in current.past_stops
    same_end = event.kind == "turn.ended" and event.data.get("turn_index") == attempt.turn_index
    if historical:
        if same_end and not _terminal_signal(current, event) and current.harness != "claude_code":
            return forget_stop(reduced, attempt)
        if same_end and attempt.phase in {"authorized", "force_authorized"} and _terminal_signal(current, event):
            attempt = attempt.model_copy(update={"confirmation_seq": event.seq, "held_end_seq": event.seq})
            return reduced.model_copy(update={"past_stops": {**reduced.past_stops, attempt.id: attempt}})
        return reduced
    if reduced.state in {"done", "interrupted", "failed"}:
        return forget_stop(reduced, attempt)
    if stop_in_doubt(row=current):
        if event.kind == "limit.resumed" and event.source == "hook" and reduced.state == "working":
            return _released(row=reduced, attempt=attempt, event=event)
        if reduced.state == "limit_reached":
            return _phase(row=reduced, attempt=attempt, phase="pending_limit", event=event)
        if reduced.state == "working" and reduced.turn_index == current.turn_index:
            return reduced
        # The turn ended, or an ask or another prompt came, and no limit.resumed did, so the user took the stop back.
        return forget_stop(reduced, attempt)
    if event.kind == "turn.started" and reduced.turn_index != current.turn_index:
        by_user = event.data.get("opened_by") == "user"
        moved = attempt.model_copy(update={"turn_index": reduced.turn_index})
        if attempt.phase == "pending_limit" and by_user and current.harness == "claude_code" and reduced.state == "working":
            # Either the user's own prompt or Claude Code's continuation after the limit (``stop_in_doubt``).
            return reduced.model_copy(update={"stop_attempt": moved, "stop_pending": None})
        if attempt.phase == "pending_limit" and not by_user:
            # The user asked for this stop and sent nothing since, so a turn that another session's message starts gets
            # the waiting key. A turn that leaves the usage limit in place leaves the key waiting.
            return _released(row=reduced, attempt=moved, event=event)
        if attempt.awaits_continuation and attempt.phase in {"ready", "claimed"}:
            # The continuation prompt opens the turn that the key is for. A claim made before it named the turn that
            # the limit ended, so its receipts are stale and the next claim names this turn.
            moved = moved.model_copy(update={"awaits_continuation": not by_user})
            return _released(row=reduced, attempt=moved, event=event)
        if attempt.phase in {"authorized", "force_authorized"} or (
            current.harness in STREAM_SOURCES and attempt.phase in _DELIVERED
        ):
            if attempt.confirmation_seq is None and _queued_prompt(current, attempt, event):
                attempt = attempt.model_copy(update={"confirmation_seq": event.seq})
            if attempt.awaits_continuation:
                attempt = attempt.model_copy(update={"next_turn": reduced.turn_index, "awaits_continuation": not by_user})
            return forget_stop(reduced, attempt).model_copy(update={"past_stops": {**reduced.past_stops, attempt.id: attempt}})
        if attempt.phase in _DELIVERED and _queued_prompt(current, attempt, event):
            return reduced
        return forget_stop(reduced, attempt)
    if event.kind == "ask.returned" and attempt.allowed_tool:
        # The agent never applied the sent allow, so no allowed tool runs.
        attempt = attempt.model_copy(update={"allowed_tool": False, "tool_name": None, "tool_use_id": None})
        reduced = reduced.model_copy(update={"stop_attempt": attempt})
    if attempt.phase in _DELIVERED or attempt.phase == "authorized":
        if _allows_a_tool(current=current, reduced=reduced, event=event):
            return reduced.model_copy(update={"stop_attempt": attempt.model_copy(update={"allowed_tool": True})})
        if event.kind == "turn.ended" and (same_end or attempt.turn_index is None):
            if attempt.phase in {"authorized", "force_authorized"} and _terminal_signal(current, event):
                return reduced.model_copy(update={"stop_attempt": attempt.model_copy(
                    update={"confirmation_seq": event.seq, "held_end_seq": event.seq},
                )})
            natural_hook = current.harness == "claude_code" and event.source == "hook" and event.data.get("reason") in {"stop", "interrupt", "unknown"}
            if natural_hook and reduced.state in {"idle", "waiting_outside"} and not attempt.allowed_tool:
                if current.line_code in _GAP_LINES.values():
                    return forget_stop(reduced, attempt)
                if event.at >= (attempt.sent_at or attempt.phase_at or attempt.requested_at):
                    return current.model_copy(update={"stop_attempt": attempt.model_copy(
                        update={"held_end_seq": attempt.held_end_seq or event.seq},
                    )})
            if not _terminal_signal(current, event) and not attempt.allowed_tool and reduced.state in {"idle", "stopped"}:
                return forget_stop(reduced, attempt)
        if attempt.phase == "authorized" and reduced.state in {"needs_you", "limit_reached"} and reduced.state != current.state:
            # The grant became stale before delivery was proved. Hold it to prevent another grant.
            return reduced
    else:
        moved = move_waiting_key(current=current, reduced=reduced, event=event, attempt=attempt)
        if moved is not None:
            return _phase(row=reduced, attempt=moved, phase=moved.phase, event=event)
        if attempt.phase == "pending_ask" and event.kind == "ask.answered" and event.data.get("decision") == "continue_step":
            attempt = attempt.model_copy(update={"continued": True})
            reduced = reduced.model_copy(update={"stop_attempt": attempt})
        if attempt.phase == "pending_ask" and attempt.continued and reduced.state in {"idle", "waiting_outside"}:
            # The agent ended its turn at the stop its skill declares, so once its last ask closes, the person's
            # Continue leaves it between turns. The Stop settles there, and Resume then carries the answer.
            return _phase(row=reduced, attempt=attempt, phase="ready", event=event)
        if not attempt.deferred and event.kind == "turn.ended" and reduced.state in {"idle", "waiting_outside", "stopped"}:
            return forget_stop(reduced, attempt)
    if reduced.state == current.state and reduced.line_code != current.line_code:
        return reduced.model_copy(update={"line_code": current.line_code, "action_code": current.action_code})
    return reduced
