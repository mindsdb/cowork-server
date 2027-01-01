"""Commit one authenticated Claude Code observation and its receipt together."""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from sqlalchemy import and_, func, or_
from sqlmodel import Session, col, select

from cowork.coding.redaction import redact_text
from cowork.factory import events, hook_inputs
from cowork.factory.claude_permission_asks import (
    ClaudePermissions, HookReply, PermissionChanges, opens_dialog, switch_asks,
)
from cowork.factory.claude_hook_mapping import HookObservation, hook_envelope, map_observation
from cowork.factory.claude_mail_feedback import admitted_feedback, feedback_tab, feedback_transcript, retain_unmatched_feedback, settled_feedback
from cowork.factory.claude_transcript import mail_prompt_origin
from cowork.factory.mail_wake import (
    NATIVE_FEEDBACK_PREFIX, NATIVE_FEEDBACK_SUFFIX, ambiguous_wake_line, issued_wake_id, observe_wake_delivery, pending_wake_line,
)
from cowork.factory.contract import SESSION_ID_PATTERN, WRAP_UP_TEXT
from cowork.factory.event_stream import append_in_transaction, bounded_data
from cowork.factory.measurement_boundaries import last_turn_index, recorded_boundary
from cowork.factory.measurement_contracts import UNATTENDED_OPENERS
from cowork.factory.models import (
    FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryPromptSubmission,
)
from cowork.factory.peer_sends import apply_delivery_notice, reads_as_peer_prompt, record_send
from cowork.factory.prompt_origins import (
    TASK_NOTIFICATION_TAG, consume_terminal_spans, move_receipt_past_turn, opens_with_start_line,
    reads_as_scheduled_prompt, remember_scheduled_prompts, start_line_spans, typed_in_window,
)
from cowork.factory.resume_effort import observe_stop_effort
from cowork.factory.send_records import sent_from_cowork
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_rows import finish_managed_hook_gap
from cowork.factory.session_wrap_up import text_typed
from cowork.factory.tray_joins import answered_sends, observe_tray_turns
from cowork.factory.tray_turns import UNSTORED_SEQ, LaunchTurns, PendingEnd, Place
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

if TYPE_CHECKING:
    from cowork.factory.hooks import ReceivedHook

logger = logging.getLogger(__name__)


def _ended_by_agent_list(*, db: Session, session_id: str, launch_seq: int, turn_index: int) -> bool:
    """Whether the agent list stored this turn's end during this launch."""
    return recorded_boundary(
        db, session_id, turn_index, "turn.ended", after_seq=launch_seq, source="agent_view",
    ) is not None


def _ended_restored(*, db: Session, session_id: str, launch_seq: int, turn_index: int) -> bool:
    """Whether the sidecar's restored end already ended this turn and settled
    the writer during this launch: the take-back that put its prompt back in
    the input (``tray_phantoms``). A historical one, of a queued prompt,
    leaves the turn it queued under to end it."""
    data = col(FactoryEventRow.data)
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
        FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "sidecar",
        data["restored"].as_boolean().is_(True), data["historical"].as_boolean().is_not(True),
        col(FactoryEventRow.turn_index) == turn_index,
    ).limit(1)).first() is not None


def _kept_after_agent_list(*, db: Session, launch: FactoryEventRow, ended: events.TurnEnded) -> bool:
    """Whether the tray still needs a hook end of a turn the agent list
    ended first: the agent list's end places no turn of the writer's hooks
    (``tray_turns``), so without this end a prompt queued under the turn
    never drains, or drains at a later end, the user's own Esc never puts
    the turn's prompt back, and the turn's reply never answers the send it
    read (``tray_joins``). Nor does a turn of the writer's hooks that ended
    in view of the agent list alone ever end when the end is a later
    prompt's whose hook never came, whose reply answers none of its sends
    (``LaunchTurns.replied_at``)."""
    assert ended.at is not None
    place = Place(at=ended.at, seq=UNSTORED_SEQ)
    turns = LaunchTurns(session=db, launch=launch, end=PendingEnd(
        place=place, turn_index=ended.data.turn_index, prompt_id=ended.prompt_id, user_stop=ended.data.user_stop,
    ))
    closed = turns.ended_at(place=place)
    return (turns.drains_at(place=place) or any(turns.place(turn_index=index).queued for index in closed)
            or bool(closed - turns.replied_at(place=place))
            or (ended.data.user_stop and bool(closed | turns.confirmed_at(place=place)))
            or bool(answered_sends(session=db, ended=ended)))


def _receipt(db: Session, hook: ReceivedHook, launch_seq: int) -> FactoryClaudeHookState:
    session_id = hook.capability.session_id
    state = db.get(FactoryClaudeHookState, session_id)
    if state is None:
        previous = db.exec(select(FactoryEventRow.harness_session_id).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq, FactoryEventRow.source == "hook",
            col(FactoryEventRow.kind).in_(("session.started", "conversation.started")),
            col(FactoryEventRow.harness_session_id).is_not(None),
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        state = FactoryClaudeHookState(
            session_id=session_id, launch_seq=launch_seq, last_received_at=hook.received_at,
            turn_index=0, harness_session_id=previous,
        )
    elif state.launch_seq != launch_seq:
        # Turn indexes span the Cowork session. A new launch gets its own first SessionStart.
        state.launch_seq = launch_seq
        state.last_accepted_at = None
        state.harness_session_id = None
        state.pending_end_reason = None
        state.expected_restore_id = None
    # A previous build, or the agent list while no hook arrived in any launch, may
    # have stored later turns. A prompt then takes the next index, and a Stop the
    # list's open turn.
    state.turn_index = max(state.turn_index, last_turn_index(db=db, session_id=session_id) or 0)
    state.last_received_at = max(hook.received_at, state.last_received_at)
    db.add(state)
    return state


def _session_started(hook: ReceivedHook, tab: FactoryHostedTab | None, *, legacy_restore: bool) -> events.SessionStarted:
    payload = hook.payload
    assert isinstance(payload, hook_inputs.SessionStart)
    return events.SessionStarted(**hook_envelope(hook=hook), data=events.SessionStartedData(
        cwd=payload.cwd or (tab.cwd if tab else ""), model=payload.model, permission_mode=payload.permission_mode,
        legacy_restore=legacy_restore,
    ))


def _lifecycle(
    hook: ReceivedHook, state: FactoryClaudeHookState, tab: FactoryHostedTab | None,
) -> list[events.FactoryEvent]:
    payload = hook.payload
    envelope = hook_envelope(hook=hook)
    previous = state.harness_session_id
    if isinstance(payload, hook_inputs.SessionEnd):
        state.harness_session_id = payload.session_id
        state.pending_end_reason = redact_text(payload.reason)[:256]
        if state.conversation_ended:
            return [events.ConversationEnded(**envelope, data=events.ReasonData(reason=payload.reason))]
        # Only a subsequent start in the same process, or the launcher's exit,
        # distinguishes an ambiguous conversation change from an actual process exit.
        return []

    assert isinstance(payload, hook_inputs.SessionStart)
    pending = None if state.conversation_ended else state.pending_end_reason
    state.pending_end_reason = None
    if payload.source == "compact":
        # This start proves the process survived. Compact keeps its conversation and never confirms an end.
        return []
    result: list[events.FactoryEvent] = []
    if pending is not None:
        result.append(events.ConversationEnded(
            **{**envelope, "harness_session_id": previous}, data=events.ReasonData(reason=pending),
        ))
    if previous is None:
        result.append(_session_started(hook, tab, legacy_restore=state.expected_restore_id is not None))
        state.expected_restore_id = None
    elif payload.source in ("clear", "resume", "fork"):
        result.append(events.ConversationStarted(**envelope, data=events.ConversationStartedData(
            opened_by=payload.source, previous_harness_session_id=previous,
        )))
    state.harness_session_id = payload.session_id
    if tab is not None:
        tab.harness_session_id = payload.session_id
    return result


def _writer_opener():
    """Prompts and sidecar mail wakes open the writer's turns."""
    return or_(FactoryEventRow.source == "hook", and_(
        FactoryEventRow.source == "sidecar", col(FactoryEventRow.data)["opened_by"].as_string() == "mail",
    ))


def _own_turn(*, db: Session, state: FactoryClaudeHookState) -> int:
    """The writer's current turn by its own hooks: the newest turn a prompt of
    its hooks opened in this launch, and ``state.turn_index`` before the first.
    The agent list's turns raise ``state.turn_index`` (``_receipt``), so a
    prompt takes the index after them, but they open no turn of the writer's
    hooks (``tray_turns``)."""
    newest = db.exec(select(func.max(col(FactoryEventRow.turn_index))).where(
        FactoryEventRow.session_id == state.session_id, FactoryEventRow.seq > state.launch_seq,
        FactoryEventRow.kind == "turn.started", _writer_opener(),
    )).one()
    return state.turn_index if newest is None else newest


def _historic(*, db: Session, state: FactoryClaudeHookState, turn_index: int, seq: int) -> bool:
    """Whether ``turn_index``, whose newest opener is at ``seq``, is no longer
    the writer's current turn by its own hooks (``_own_turn``)."""
    # /resume can return to the same harness ID after leaving it, even with no new prompts.
    return turn_index != _own_turn(db=db, state=state) or db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == state.session_id, FactoryEventRow.seq > seq,
        col(FactoryEventRow.kind).in_(("session.started", "conversation.started")),
    ).limit(1)).first() is not None


def _openers(*, hook: ReceivedHook, state: FactoryClaudeHookState):
    """Each turn that the writer's own prompts opened in the hook's conversation, with the stream order of its newest."""
    index = col(FactoryEventRow.turn_index)
    return select(index, func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == state.session_id, FactoryEventRow.harness_session_id == hook.payload.session_id,
        FactoryEventRow.seq > state.launch_seq, col(FactoryEventRow.kind).in_(("turn.started", "mail.wake_observed")),
        _writer_opener(),
    ).group_by(index)


def _carrying_turn(*, db: Session, hook: ReceivedHook, state: FactoryClaudeHookState) -> tuple[int, int] | None:
    """The newest turn whose prompt carried the hook's prompt ID, with its newest opener's stream order."""
    return db.exec(_openers(hook=hook, state=state).where(FactoryEventRow.prompt_id == hook.payload.prompt_id).order_by(
        col(FactoryEventRow.turn_index).desc(),
    ).limit(1)).first()


def _prompt_turn(*, db: Session, hook: ReceivedHook, state: FactoryClaudeHookState) -> tuple[int | None, bool]:
    """Resolve a supplied prompt ID without assigning a conflicting observation to the newest turn.

    Claude Code gives a prompt submitted while a turn runs that running
    turn's prompt ID, so the turns of the prompts queued under a turn share
    its ID. A tool step with that ID belongs to the newest of them, since it
    folds their prompts into the running turn."""
    newest = _carrying_turn(db=db, hook=hook, state=state)
    if newest is not None:
        turn_index, seq = newest
        return turn_index, _historic(db=db, state=state, turn_index=turn_index, seq=seq)
    # Older harnesses omit prompt_id on the opener. Preserve their existing attribution.
    known = db.exec(_openers(hook=hook, state=state).where(
        col(FactoryEventRow.turn_index) == state.turn_index, col(FactoryEventRow.prompt_id).is_not(None),
    )).first()
    return (state.turn_index, False) if known is None else (None, True)


def _joined_turn(
    *, db: Session, hook: ReceivedHook, state: FactoryClaudeHookState, launch: FactoryEventRow,
) -> int | None:
    """The turn a message from another session joined, or None when it opens a turn of its own.

    Claude Code 2.1.355 holds such a message until the running turn's next
    step and fires its hook as it folds the message in, under the turn's
    prompt ID. A drained turn's ID is one no prompt carried, and so is the ID
    of a turn a mail wake opened when the wake left no receipt. A message
    that comes after the turn's end gets a prompt ID of its own. A
    StopFailure ends a turn too, and so does an end only the agent list saw."""
    if hook.payload.prompt_id is None:
        return None
    carrying = _carrying_turn(db=db, hook=hook, state=state)
    if carrying is not None:
        return carrying[0]
    drained = LaunchTurns(session=db, launch=launch).drained_turn(place=Place(at=hook.received_at, seq=UNSTORED_SEQ))
    if drained is not None:
        return drained
    unidentified = db.exec(_openers(hook=hook, state=state).where(
        col(FactoryEventRow.turn_index) == state.turn_index,
    ).having(func.count(col(FactoryEventRow.prompt_id)) == 0)).first()
    if unidentified is None:
        return None
    turn_index, seq = unidentified
    ended = (
        _turn_end_recorded(db=db, session_id=state.session_id, turn_index=turn_index)
        or _failed_after(db=db, session_id=state.session_id, seq=seq)
        or _ended_by_agent_list(db=db, session_id=state.session_id, launch_seq=state.launch_seq, turn_index=turn_index)
    )
    return None if ended else turn_index


def _opened_by(
    *, db: Session, hook: ReceivedHook, state: FactoryClaudeHookState, launch: FactoryEventRow,
    payload: hook_inputs.UserPromptSubmit, origin: Literal["native", "human", "unknown"],
) -> events.TurnOpener:
    """Who opens the turn of the prompt ``payload``. A prompt that reads as another session's, as a finished background
    task's or as a scheduled one is the user's only when the window's receipt shows that the user submitted it, or
    Cowork's record shows that the user sent it from Chat or the coordinator's panel, since the user's turns can grant
    what no other turn may. ``origin`` is what the transcript says of a prompt that reads as a background task's, and
    ``human`` makes it the user's too. A scheduled prompt's turn reads ``task_notification``, as a background task's
    does: Claude Code opened both by itself."""
    if opens_with_start_line(db=db, session_id=state.session_id, prompt=payload.prompt):
        return "start_line"
    if payload.prompt == WRAP_UP_TEXT and text_typed(db=db, session_id=state.session_id):
        return "wrap_up"
    unattended: events.TurnOpener
    if reads_as_peer_prompt(payload.prompt):
        unattended = "peer_message"
    elif (payload.prompt.startswith(TASK_NOTIFICATION_TAG) and origin != "human") or reads_as_scheduled_prompt(
        db=db, launch_seq=state.launch_seq, prompt=payload.prompt,
    ):
        unattended = "task_notification"
    else:
        return "user"
    by_user = typed_in_window(
        db=db, launch_seq=state.launch_seq, native_turn=f"{payload.session_id}:{state.turn_index + 1}",
        prompt=payload.prompt, at=hook.received_at,
    ) or sent_from_cowork(session=db, launch=launch, prompt=payload.prompt, at=hook.received_at)
    return "user" if by_user else unattended


def _turn_end_recorded(*, db: Session, session_id: str, turn_index: int) -> bool:
    """Whether the writer's own hooks or Cowork's Stop ended ``turn_index``.
    The agent list's ``turn.ended`` ends no turn of the writer's hooks (``tray_turns``)."""
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, col(FactoryEventRow.turn_index) == turn_index,
        or_(and_(FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook"), FactoryEventRow.kind == "stopped"),
    ).limit(1)).first() is not None


def _failed_after(*, db: Session, session_id: str, seq: int) -> bool:
    """Whether a StopFailure ended the turn whose newest opener is at ``seq``. Its ``failed`` or ``limit.reached``
    names no turn, so its place in the stream says which turn it ended. A historical one ended an earlier turn. Claude
    Code goes on after a usage limit in a turn of its own, so a limit that passed ended its turn too."""
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > seq, FactoryEventRow.source == "hook",
        col(FactoryEventRow.kind).in_(("failed", "limit.reached")),
        col(FactoryEventRow.data)["historical"].as_boolean().is_not(True),
    ).limit(1)).first() is not None


def _opener_seq(*, db: Session, state: FactoryClaudeHookState, turn_index: int) -> int:
    """The stream order of the newest prompt of the writer's own hooks that opened ``turn_index``."""
    return db.exec(select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == state.session_id, FactoryEventRow.seq > state.launch_seq,
        FactoryEventRow.kind == "turn.started", _writer_opener(),
        col(FactoryEventRow.turn_index) == turn_index,
    )).one() or state.launch_seq


def _ended_turn(
    *, db: Session, hook: ReceivedHook, state: FactoryClaudeHookState, launch: FactoryEventRow, at: datetime,
) -> tuple[int | None, bool]:
    """The turn a Stop or an Interrupt with a prompt ID, stored at ``at``,
    ends: the newest of the turns it ends (``tray_turns.LaunchTurns``).

    The Stop of a turn whose queued prompts no tool step folded ends only
    that turn, so it names it, as historical once a queued prompt's turn
    started after it: Claude Code runs those prompts as a drained turn,
    and the writer works on. That turn's own end carries a prompt ID no
    prompt carried, and it names the newest prompt it ran. The end of a
    turn no hook opened, as a teammate's message opens one of the lead's,
    ends no turn here, and when it drains the prompts queued under it, it
    names an earlier turn, as historical: the newest that carries its
    prompt ID, or else the newest that ended. An end that ends no running
    turn and drains nothing is resolved by its prompt ID alone
    (``_prompt_turn``)."""
    place = Place(at=at, seq=UNSTORED_SEQ)
    prompt_id = hook.payload.prompt_id
    turns = LaunchTurns(session=db, launch=launch, end=PendingEnd(place=place, turn_index=None, prompt_id=prompt_id))
    ended = turns.ended_at(place=place)
    if not ended:
        earlier = turns.ended_before(prompt_id=prompt_id, place=place) if turns.drains_at(place=place) else None
        if earlier is not None:
            return earlier, True
        return _prompt_turn(db=db, hook=hook, state=state)
    turn_index = max(ended)
    seq = _opener_seq(db=db, state=state, turn_index=turn_index)
    return turn_index, _historic(db=db, state=state, turn_index=turn_index, seq=seq)


def _answered_hook(*, hook: ReceivedHook) -> bool:
    """Whether the hook's observation takes the time the sidecar answers it,
    not its receipt: Claude Code drains its queue only after a Stop's hooks
    answer."""
    return isinstance(hook.payload, hook_inputs.Stop)


def feedback_candidate(hook: ReceivedHook) -> str | None:
    payload = hook.payload
    if (not isinstance(payload, hook_inputs.UserPromptSubmit) or payload.agent_id or payload.agent_type
            or not payload.prompt_id or not payload.prompt.startswith(NATIVE_FEEDBACK_PREFIX)
            or not payload.prompt.endswith(NATIVE_FEEDBACK_SUFFIX)):
        return None
    line = payload.prompt[len(NATIVE_FEEDBACK_PREFIX):-len(NATIVE_FEEDBACK_SUFFIX)]
    return line if len(line) <= 512 and "\n" not in line else None


def feedback_origin(hook: ReceivedHook) -> Literal["native", "human", "unknown"]:
    """What the transcript says of a prompt that starts as a background task's: ``human`` when the user submitted it,
    ``native`` when it is a mail wake Cowork still waits on, and ``unknown`` for anything else. Claude Code can write
    the prompt's line after the hook's answer, so ``unknown`` never says that the user didn't submit it."""
    payload = hook.payload
    if (not isinstance(payload, hook_inputs.UserPromptSubmit) or payload.agent_id or payload.agent_type
            or not payload.prompt.startswith(TASK_NOTIFICATION_TAG)):
        return "unknown"
    line = feedback_candidate(hook)
    scope = hook.capability.scope
    with read_transaction(db_uri=scope.db_uri) as db:
        tab = feedback_tab(db, hook)
        if tab is None:
            return "unknown"
        wake = line is not None and not settled_feedback(db, hook) and outstanding_feedback(db, hook, line)
        config_dir = tab.claude_config_dir
    origin = mail_prompt_origin(path=feedback_transcript(payload), conversation=payload.session_id, prompt_id=payload.prompt_id,
                                prompt=payload.prompt, config_dir=config_dir)
    return origin if wake or origin == "human" else "unknown"


def outstanding_feedback(db: Session, hook: ReceivedHook, line: str) -> bool:
    return (_mail_feedback(db=db, hook=hook, line=line) is not None
            or pending_wake_line(session=db, scope=hook.capability.scope, session_id=hook.capability.session_id, line=line)
            or ambiguous_wake_line(session=db, scope=hook.capability.scope, session_id=hook.capability.session_id, line=line))


def _mail_feedback(*, db: Session, hook: ReceivedHook, line: str) -> events.MailWakeObserved | None:
    session_id = hook.capability.session_id
    opener = db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > hook.capability.scope.launch_seq,
        FactoryEventRow.harness_session_id == hook.payload.session_id, FactoryEventRow.kind == "turn.started",
        FactoryEventRow.source == "sidecar", col(FactoryEventRow.data)["opened_by"].as_string() == "mail",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if opener is None:
        return None
    index = opener.data["turn_index"]
    if opener.source_event_id != issued_wake_id(turn_index=index, line=line):
        return None
    receipt_id = f"mail-feedback:{opener.seq}"
    receipt = db.exec(select(FactoryEventRow.prompt_id).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.source == "hook", FactoryEventRow.source_event_id == receipt_id,
    )).first()
    if (receipt is not None and receipt != hook.payload.prompt_id) or (
        receipt is None and _turn_end_recorded(db=db, session_id=session_id, turn_index=index)
    ):
        return None
    return events.MailWakeObserved(**{**hook_envelope(hook=hook), "source_event_id": receipt_id},
                                   data=events.MailWakeObservedData(turn_index=index))


def store_hook(hook: ReceivedHook) -> bool:
    accepted, _ = store_hook_with_permissions(hook)
    return accepted


def store_hook_with_permissions(
    hook: ReceivedHook, *, permissions: ClaudePermissions | None = None,
) -> tuple[bool, HookReply | None]:
    """Commit the observation, its receipt and its asks together, then wake live waiters."""
    scope = hook.capability.scope
    if scope is None or scope.harness != "claude_code" or scope.launch_seq is None:
        _dropped(hook=hook, reason="no_claude_launch_scope")
        return False, None
    origin = hook.feedback_origin or feedback_origin(hook)
    line = feedback_candidate(hook)
    changes = PermissionChanges()
    # The receiver supplies this before queuing. Direct adapter callers also check before taking the writer.
    hook = hook.check_draft()
    hook = replace(hook, auto_mode_asks=switch_asks(hook=hook))
    with writer_lock(db_uri=scope.db_uri):
        with write_transaction(db_uri=scope.db_uri) as db:
            if line is not None:
                if settled_feedback(db, hook):
                    return False, None
                admission = admitted_feedback(db, hook) if hook.feedback_admitted else None
                if hook.feedback_admitted and admission is None:
                    return False, None
                bound = feedback_tab(db, hook) is not None
                unmatched = origin == "unknown" and (hook.feedback_admitted or (bound and outstanding_feedback(db, hook, line)))
                if origin == "native":
                    if not bound or ambiguous_wake_line(session=db, scope=scope, session_id=hook.capability.session_id, line=line):
                        unmatched = True
                    elif pending_wake_line(session=db, scope=scope, session_id=hook.capability.session_id, line=line):
                        unmatched = not observe_wake_delivery(session=db, scope=scope, session_id=hook.capability.session_id, line=line)
                    else:
                        unmatched = _mail_feedback(db=db, hook=hook, line=line) is None
                if unmatched:
                    retain_unmatched_feedback(db, hook)
                    return False, None
                if admission is not None:
                    db.delete(admission)
            current, stored = _store_in_transaction(
                db, hook, permissions, changes, wake_line=line if origin == "native" else None, origin=origin,
            )
        changes.after_commit(scope.db_uri, observed=stored)
    return current, changes.wait or changes.settled


def _dropped(*, hook: ReceivedHook, reason: str) -> None:
    """Log a dialog's hook the sidecar stores nothing for, which opens no ask, so only the Terminal shows the dialog.
    Any other hook it drops, such as one that comes after its process exits, stays silent."""
    if opens_dialog(hook.payload):
        logger.warning("A Claude Code dialog opened no ask", extra={
            "event": "claude_dialog_dropped", "session_id": hook.capability.session_id,
            "hook_event_name": hook.payload.hook_event_name, "reason": reason,
        })


def _store_in_transaction(
    db: Session, hook: ReceivedHook, permissions: ClaudePermissions | None, changes: PermissionChanges, *,
    wake_line: str | None = None, origin: Literal["native", "human", "unknown"] = "unknown",
) -> tuple[bool, bool]:
    scope = hook.capability.scope
    session_id = hook.capability.session_id
    latest = last_launch_state_in_transaction(session=db, session_id=session_id)
    if latest is None:
        _dropped(hook=hook, reason="no_launch")
        return False, False
    launch = latest[0]
    if (launch.seq, launch.user_id, launch.project_id, launch.work_item_id, launch.harness) != (
        scope.launch_seq, scope.user_id, scope.project_id, scope.work_item_id, scope.harness,
    ):
        _dropped(hook=hook, reason="not_latest_launch")
        return False, False
    state = _receipt(db, hook, scope.launch_seq)
    tab = db.get(FactoryHostedTab, session_id)
    if tab is not None and tab.launch_seq != scope.launch_seq:
        tab = None
    exit_receipt = db.get(FactoryHostedExit, session_id)
    exited = exit_receipt is not None and exit_receipt.launch_seq == scope.launch_seq
    active = latest[1] and not exited

    payload = hook.payload
    # Taken once the writer lock is held, so the wait for it counts. The
    # transaction's own work and its commit follow this.
    answered = hook.answered_at()
    observed_at = answered if _answered_hook(hook=hook) else hook.received_at
    if (exit_receipt is not None and exited and exit_receipt.quitting and not exit_receipt.sequence_supplied and exit_receipt.pid is not None
            and hook.received_at >= exit_receipt.at and isinstance(payload, hook_inputs.SessionStart)
            and payload.source in ("startup", "resume", "fork") and re.fullmatch(SESSION_ID_PATTERN, payload.session_id)):
        # A late hook alone cannot revive a quit process. Keep only the bounded Start
        # metadata until an unsequenced spawn confirms a different PID and the same ID.
        start = _session_started(hook, None, legacy_restore=True)
        exit_receipt.pending_restore_start = {
            "harness_session_id": payload.session_id, "at": hook.received_at.isoformat(),
            "prompt_id": redact_text(payload.prompt_id)[:255] if payload.prompt_id else None,
            "data": bounded_data(event=start),
        }
    # Only an explicit conversation switch can replace the current harness ID.
    # Older hooks still refresh the receipt. Completed tools also keep their history.
    switching = isinstance(payload, hook_inputs.SessionStart) and payload.source in ("clear", "resume", "fork")
    awaiting_restore = state.expected_restore_id is not None and not (
        isinstance(payload, hook_inputs.SessionStart) and payload.source in ("startup", "resume", "fork")
        and payload.session_id == state.expected_restore_id
    )
    stale_conversation = awaiting_restore or (not switching and (
        state.conversation_ended or (state.harness_session_id is not None and payload.session_id != state.harness_session_id)
    ))
    current = active and not stale_conversation
    tool = isinstance(payload, (hook_inputs.PostToolUse, hook_inputs.PostToolUseFailure))
    if not current and not tool:
        _dropped(hook=hook, reason="launch_ended" if not active else "conversation_not_current")
        return False, False
    # A subagent's or a teammate's prompt and turn end name its agent and
    # carry the lead's prompt ID. They start and end no turn of the writer's,
    # as desktop main's trackTurn reads them, so they store no event. The
    # agent's own dialogs still close at its turn's end (``permissions``).
    agents_turn = payload.agent_id is not None and isinstance(payload, (
        hook_inputs.UserPromptSubmit, hook_inputs.Stop, hook_inputs.StopFailure, hook_inputs.Interrupt,
    ))
    turn_index = state.turn_index
    stale_turn = False
    failed_before = False
    if current and not agents_turn and isinstance(payload, hook_inputs.StopFailure) and payload.prompt_id is not None:
        # A StopFailure is stored even when it names no known turn, since it
        # may be the only sign of the failure. One that ends a turn before the
        # running one leaves the writer working on its drained queue.
        failed_turn, failed_before = _ended_turn(db=db, hook=hook, state=state, launch=latest[0], at=observed_at)
        failed_before = failed_turn is not None and failed_before
    if current and (tool or (
        not agents_turn and isinstance(payload, (hook_inputs.Stop, hook_inputs.Interrupt)) and payload.prompt_id is not None
    )):
        matched = state.turn_index
        if payload.prompt_id is not None and not tool:
            matched, stale_turn = _ended_turn(db=db, hook=hook, state=state, launch=latest[0], at=observed_at)
        elif payload.prompt_id is not None:
            matched, stale_turn = _prompt_turn(db=db, hook=hook, state=state)
            if matched is None:
                # A drained turn's tool steps carry its prompt ID, which no prompt carried.
                matched = LaunchTurns(session=db, launch=latest[0]).drained_turn(
                    place=Place(at=hook.received_at, seq=UNSTORED_SEQ),
                )
                stale_turn = matched is None
        if matched is None and not tool:
            # A missed UserPromptSubmit leaves this Stop outside the adapter's
            # turn history. Its explicit ID can still release its own open asks.
            if permissions is not None:
                permissions.observe(db, hook, latest[0], changes, exact_prompt_only=True)
            return False, False
        stale_turn = stale_turn or (tool and _turn_end_recorded(
            db=db, session_id=session_id, turn_index=_own_turn(db=db, state=state),
        ))
        if matched is not None:
            turn_index = matched
        current = not stale_turn
    if current and tab is not None and payload.agent_id is None and payload.permission_mode is not None:
        # Claude Code 2.1.337's SessionStart carries no mode, so the first hook that reports one says how it started,
        # also when the tab already holds that mode.
        tab.start_permission_mode = tab.start_permission_mode or payload.permission_mode
        if tab.permission_mode != payload.permission_mode:
            from cowork.factory.mail_wake import notify_mail_permission_change

            tab.permission_mode = payload.permission_mode
            notify_mail_permission_change(db, session_id=session_id)
    if current and tab is not None:
        observe_stop_effort(db=db, tab=tab, payload=payload, launch_seq=scope.launch_seq, turn_index=turn_index)
    if current and not agents_turn and isinstance(payload, hook_inputs.Stop):
        prompts = [prompt for cron in payload.session_crons if isinstance(prompt := cron.get("prompt"), str)]
        remember_scheduled_prompts(
            db=db, launch_seq=scope.launch_seq, conversation=payload.session_id, prompts=prompts, at=hook.received_at,
        )
    observations: list[HookObservation]
    opened_by: events.TurnOpener = "user"
    if isinstance(payload, (hook_inputs.SessionStart, hook_inputs.SessionEnd)):
        pending = db.get(FactoryPromptSubmission, (scope.launch_seq, "next"))
        if pending is not None:
            db.delete(pending)
        observations = [HookObservation(event) for event in _lifecycle(hook, state, tab)]
    elif agents_turn:
        observations = []
    elif (wake_line is not None and feedback_tab(db, hook) is not None
          and (feedback := _mail_feedback(db=db, hook=hook, line=wake_line)) is not None):
        observations = [HookObservation(feedback)]
    else:
        if isinstance(payload, hook_inputs.UserPromptSubmit):
            opened_by = _opened_by(db=db, hook=hook, state=state, launch=latest[0], payload=payload, origin=origin)
            joined = _joined_turn(db=db, hook=hook, state=state, launch=latest[0]) if opened_by == "peer_message" else None
            if joined is None:
                state.turn_index += 1
                if opened_by in UNATTENDED_OPENERS:
                    move_receipt_past_turn(
                        db=db, launch_seq=scope.launch_seq, conversation=payload.session_id, turn_index=state.turn_index,
                    )
            turn_index = state.turn_index if joined is None else joined
        mapped = map_observation(hook, turn_index=turn_index, opened_by=opened_by)
        event = None if mapped is None else mapped.event
        if event is not None and _answered_hook(hook=hook):
            event = event.model_copy(update={"at": answered})
        if isinstance(event, events.TurnEnded) and _ended_by_agent_list(
            db=db, session_id=session_id, launch_seq=scope.launch_seq, turn_index=event.data.turn_index,
        ):
            # The agent list saw this turn end on an Esc. The late end keeps
            # only its receipt, unless the tray still needs it, which keeps
            # it historical, since the agent list's end settled the writer.
            if _kept_after_agent_list(db=db, launch=latest[0], ended=event):
                stale_turn = True
            else:
                event = None
        if isinstance(event, events.TurnEnded) and _ended_restored(
            db=db, session_id=session_id, launch_seq=scope.launch_seq, turn_index=event.data.turn_index,
        ):
            # The Interrupt of the Esc whose take-back already ended its turn
            # as restored: the writer settled at that end.
            stale_turn = True
        if isinstance(event, events.TurnStarted):
            # A prompt Claude Code submitted by itself leaves the receipt of what the user submits next, which moved on by
            # one turn if that prompt opened the turn it was bound to (``move_receipt_past_turn``).
            spans = [] if opened_by in UNATTENDED_OPENERS else consume_terminal_spans(db=db, launch_seq=latest[0].seq, event=event)
            if payload.agent_id or payload.agent_type:
                spans = []
            if opened_by == "start_line" and event.data.prompt:
                spans = start_line_spans(db=db, session_id=session_id, prompt=event.data.prompt)
            event = event.model_copy(update={"data": event.data.model_copy(update={
                "spans": spans, "hook_started_at": hook.relay_started_at(),
            })})
        if (isinstance(event, events.TurnEnded) and stale_turn) or (
            isinstance(event, (events.Failed, events.LimitReached)) and failed_before
        ):
            event = event.model_copy(update={"data": event.data.model_copy(update={"historical": True})})
        if isinstance(event, events.ToolUsed) and not current:
            data = event.data.model_copy(update={
                "after_process_exit": not active, "after_conversation_end": stale_conversation, "after_turn_end": stale_turn,
            })
            event = event.model_copy(update={"data": data})
        # The changes above leave the fields the mapping cut as they were.
        observations = [] if mapped is None or event is None else [HookObservation(event, mapped.cut_fields)]
    # An Esc that rejected a dialog closes its ask before the Interrupt ends
    # the turn, so the writer reads idle after it, not working.
    settled_first = current and isinstance(payload, hook_inputs.Interrupt)
    if settled_first and permissions is not None:
        permissions.observe(db, hook, latest[0], changes)
    # A prompt's relay ends when the sidecar answers its hook, so the stamp
    # is taken again here, after the work above.
    observations = observe_tray_turns(session=db, observations=observations, relayed_at=hook.answered_at())
    stored = False
    for observation in observations:
        if append_in_transaction(session=db, event=observation.event, cut_fields=observation.cut_fields).stored:
            stored = True
    accepted = current and (stored or not observations)
    if stored and isinstance(payload, hook_inputs.PostToolUse):
        record_send(db=db, scope=scope, session_id=session_id, payload=payload, at=hook.received_at)
    if stored and opened_by == "peer_message":
        apply_delivery_notice(db=db, scope=scope, session_id=session_id, prompt=payload.prompt)
    # Another session's message says nothing of the writer's open dialogs and answers none of its asks.
    if permissions is not None and not settled_first and opened_by != "peer_message":
        if accepted:
            permissions.observe(db, hook, latest[0], changes)
        elif active and not stale_conversation and stored and payload.prompt_id and (
            tool or isinstance(payload, (hook_inputs.Stop, hook_inputs.Interrupt))
        ):
            # Historical tool and Stop events may settle only an ask for their
            # explicit prompt in the same conversation.
            permissions.observe(db, hook, latest[0], changes, exact_prompt_only=True)
    if accepted:
        state.last_accepted_at = max(state.last_accepted_at or hook.received_at, hook.received_at)
        if finish_managed_hook_gap(session=db, session_id=session_id, until=hook.received_at, recovered=True):
            # Compact SessionStart can restore coverage without emitting a journal event.
            changes.enriched = True
    return accepted, stored
