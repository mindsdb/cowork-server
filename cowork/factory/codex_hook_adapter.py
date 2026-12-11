"""Map one authenticated Codex observation at a time into its launch's event journal."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlmodel import Session, col, select

from cowork.capability_tokens import CapabilityRecord
from cowork.coding.redaction import redact_text
from cowork.factory import codex_hook_inputs as inputs
from cowork.factory import events
from cowork.factory.claude_hook_mapping import tool_used_data
from cowork.factory.codex_rollout import reset_time
from cowork.factory.measurement_boundaries import last_turn_index
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.models import FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import last_launch_state_in_transaction, opened_the_trust_step
from cowork.factory.write_path import read_transaction, write_transaction

if TYPE_CHECKING:
    from cowork.factory.hooks import ReceivedHook


def _launch(*, db: Session, capability: CapabilityRecord) -> FactoryEventRow | None:
    scope = capability.scope
    if scope is None or scope.harness != "codex_tab" or scope.launch_seq is None:
        return None
    latest = last_launch_state_in_transaction(session=db, session_id=capability.session_id)
    if latest is None or not latest[1]:
        return None
    launch = latest[0]
    if ((launch.seq, launch.user_id, launch.project_id, launch.work_item_id, launch.harness)
            != (scope.launch_seq, scope.user_id, scope.project_id, scope.work_item_id, scope.harness)
            or opened_the_trust_step(launch=launch)):
        return None
    exited = db.get(FactoryHostedExit, capability.session_id)
    return None if exited is not None and exited.launch_seq == launch.seq else launch


def _receipt(*, db: Session, launch: FactoryEventRow, at: datetime) -> FactoryClaudeHookState:
    # This is the hosted tab receipt that record_spawned and _project_exit consume.
    # Its existing table name comes from the original Claude adapter.
    state = db.get(FactoryClaudeHookState, launch.session_id)
    if state is None or state.launch_seq != launch.seq:
        state = db.merge(FactoryClaudeHookState(
            session_id=launch.session_id, launch_seq=launch.seq, last_received_at=at,
            turn_index=last_turn_index(db=db, session_id=launch.session_id) or 0,
        ))
        state.harness_session_id = None
        state.last_accepted_at = None
        state.pending_end_reason = None
        state.expected_restore_id = None
    state.last_received_at = max(state.last_received_at, at)
    return state


def _remember(*, db: Session, state: FactoryClaudeHookState, conversation: str) -> None:
    state.harness_session_id = conversation
    tab = db.get(FactoryHostedTab, state.session_id)
    if tab is not None and tab.launch_seq == state.launch_seq:
        tab.harness_session_id = conversation


def _scope(*, launch: FactoryEventRow, conversation: str | None, at: datetime) -> dict:
    return {
        "session_id": launch.session_id, "user_id": launch.user_id, "project_id": launch.project_id,
        "work_item_id": launch.work_item_id, "harness": "codex_tab", "harness_session_id": conversation, "at": at,
    }


def store_conversation_start(*, capability: CapabilityRecord, conversation: str) -> None:
    """Only the first telemetry ID can name the tab. A late batch cannot unwind a hook's /new."""
    if capability.purpose != "telemetry" or capability.scope is None:
        return
    db_uri = capability.scope.db_uri
    with write_transaction(db_uri=db_uri) as db:
        launch = _launch(db=db, capability=capability)
        if launch is None or launch.data.get("telemetry") == "user_exporter":
            return
        now = datetime.now(UTC)
        state = _receipt(db=db, launch=launch, at=now)
        if state.harness_session_id is not None:
            return
        _remember(db=db, state=state, conversation=conversation)
        event = events.SessionStarted(**_scope(launch=launch, conversation=conversation, at=now), source="otel",
                                      source_event_id=f"codex:telemetry:{launch.seq}",
                                      data=events.SessionStartedData(cwd=""))
        append_in_transaction(session=db, event=event)
    notifier_for(db_uri=db_uri).publish()


def _current_turn(*, db: Session, state: FactoryClaudeHookState, payload: inputs.CodexHook) -> int:
    if payload.turn_id:
        index = db.exec(select(col(FactoryEventRow.data)["turn_index"].as_integer()).where(
            FactoryEventRow.session_id == state.session_id, FactoryEventRow.seq > state.launch_seq,
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == payload.turn_id,
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        if index is not None:
            return index
    return state.turn_index


def _usage_limit(payload: inputs.CodexHook) -> bool:
    return (isinstance(payload, inputs.AfterRequest) and payload.status == "failed"
            and payload.thread_id == payload.session_id and (payload.error or "").startswith("You’ve hit your usage limit"))


def _request_events(*, payload: inputs.ModelRequest, envelope: dict, key: str, reset: datetime | None) -> list[events.FactoryEvent]:
    phase = payload.status if isinstance(payload, inputs.AfterRequest) else "started"
    if phase not in {"started", "completed", "failed"}:
        return []
    observed = events.ModelRequestObserved(**envelope, source_event_id=key, data=events.ModelRequestObservedData(
        phase=phase, request_id=payload.request_id, attempt_number=payload.attempt_number, model=payload.model,
        kind=payload.kind, thread_id=payload.thread_id,
    ))
    result = [observed]
    if phase != "failed" or not isinstance(payload, inputs.AfterRequest) or payload.thread_id != payload.session_id:
        return result
    error = payload.error or ""
    if _usage_limit(payload):
        result.append(events.LimitReached(**envelope, source_event_id=f"{key}:limit", data=events.LimitReachedData(
            resets_at=reset,
        )))
    elif error.startswith(("You hit your spend cap set ", "Your workspace is out of credits.")):
        reason = "spend_cap" if error.startswith("You hit your spend cap set ") else "out_of_credit"
        result.append(events.Failed(**envelope, source_event_id=f"{key}:failed", data=events.FailedData(reason=reason)))
    return result


def _rollout_reset(*, capability: CapabilityRecord, payload: inputs.CodexHook) -> tuple[datetime | None, int | None]:
    """Authorize this read and identify an earlier missing reset, then release the store before file I/O."""
    if not payload.transcript_path or not payload.turn_id:
        return None, None
    with read_transaction(db_uri=capability.scope.db_uri) as db:
        previous = db.exec(select(FactoryEventRow.seq, col(FactoryEventRow.data)["resets_at"].as_string()).where(
            FactoryEventRow.session_id == capability.session_id, FactoryEventRow.seq > capability.scope.launch_seq,
            FactoryEventRow.kind == "limit.reached", FactoryEventRow.prompt_id == payload.turn_id,
            FactoryEventRow.harness_session_id == payload.session_id,
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        missing_seq = previous[0] if previous and previous[1] is None else None
        if missing_seq is None and not _usage_limit(payload):
            return None, None
        launch = _launch(db=db, capability=capability)
        state = db.get(FactoryClaudeHookState, capability.session_id)
        if (launch is None or state is None or state.launch_seq != launch.seq
                or state.harness_session_id != payload.session_id):
            return None, None
    return reset_time(transcript_path=payload.transcript_path, conversation=payload.session_id), missing_seq


def _map(*, db: Session, state: FactoryClaudeHookState, payload: inputs.CodexHook, envelope: dict,
         key: str, reset: datetime | None) -> list[events.FactoryEvent]:
    previous = state.harness_session_id
    first_hook = state.last_accepted_at is None
    if isinstance(payload, inputs.SessionStart):
        if payload.source == "compact" and previous is not None:
            state.pending_end_reason = None
            return []
        pending_end = state.pending_end_reason
        state.pending_end_reason = None
        if previous is not None and (previous != payload.session_id or not first_hook):
            result: list[events.FactoryEvent] = []
            if pending_end is not None:
                result.append(events.ConversationEnded(**{**envelope, "harness_session_id": previous},
                    source_event_id=f"{key}:previous", data=events.ReasonData(reason=pending_end)))
            opened_by = payload.source if payload.source in {"resume", "fork", "clear"} else "startup"
            result.append(events.ConversationStarted(**envelope, source_event_id=key,
                data=events.ConversationStartedData(opened_by=opened_by, previous_harness_session_id=previous)))
        else:
            result = [events.SessionStarted(**envelope, source_event_id=key, data=events.SessionStartedData(
                cwd=payload.cwd or "", model=payload.model, permission_mode=payload.permission_mode,
            ))]
        _remember(db=db, state=state, conversation=payload.session_id)
        return result
    match payload:
        case inputs.SessionEnd():
            # The next noncompact start or the PTY exit determines what ended.
            state.pending_end_reason = redact_text(payload.reason)[:256]
            return []
        case inputs.Prompt():
            state.turn_index += 1
            event = events.TurnStarted(**envelope, source_event_id=key, data=events.TurnStartedData(
                turn_index=state.turn_index, opened_by="user", prompt=payload.prompt,
            ))
        case inputs.Stop() | inputs.Interrupt():
            stop = isinstance(payload, inputs.Stop)
            event = events.TurnEnded(**envelope, source_event_id=key, data=events.TurnEndedData(
                turn_index=_current_turn(db=db, state=state, payload=payload),
                reason="stop" if stop else "interrupt", reply=payload.last_assistant_message if stop else None,
            ))
        case inputs.AfterTool():
            success = not (isinstance(payload.tool_response, dict) and payload.tool_response.get("isError") is True)
            event = events.ToolUsed(**envelope, source_event_id=key, data=tool_used_data(
                tool_name=payload.tool_name, tool_use_id=payload.tool_use_id, tool_input=payload.tool_input,
                response=payload.tool_response, success=success, from_agent=payload.agent_id is not None,
                command_field="cmd" if payload.tool_name == "exec_command" else "command",
            ))
        case inputs.BeforeTool():
            event = events.ToolRequested(**envelope, source_event_id=key, data=events.ToolRequestedData(
                tool_name=payload.tool_name, tool_use_id=payload.tool_use_id,
            ))
        case inputs.ModelRequest():
            return _request_events(payload=payload, envelope=envelope, key=key, reset=reset)
        case inputs.Compact():
            event = events.Compacted(**envelope, source_event_id=key, data=events.CompactedData(trigger=payload.trigger))
        case inputs.Subagent():
            event = events.SubagentStarted(**envelope, source_event_id=key, data=events.SubagentStartedData(
                agent_id=payload.agent_id, agent_type=payload.agent_type,
            ))
    return [event]


def store_hook(*, hook: ReceivedHook) -> bool:
    payload = hook.payload
    capability = hook.capability
    if (not isinstance(payload, inputs.CodexHookInput) or capability.scope is None
            or capability.scope.harness != "codex_tab" or capability.scope.launch_seq is None or capability.purpose != "hooks"):
        return False
    db_uri = capability.scope.db_uri
    reset, missing_seq = _rollout_reset(capability=capability, payload=payload)
    with write_transaction(db_uri=db_uri) as db:
        launch = _launch(db=db, capability=capability)
        if launch is None:
            return False
        key = inputs.hook_key(payload=payload, launch_seq=launch.seq)
        seen = db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == launch.session_id, FactoryEventRow.source == "hook",
            FactoryEventRow.source_event_id == key,
        ).limit(1)).first()
        state = _receipt(db=db, launch=launch, at=hook.received_at)
        if (state.harness_session_id is not None and payload.session_id != state.harness_session_id
                and not isinstance(payload, inputs.SessionStart)):
            return False
        envelope = _scope(launch=launch, conversation=payload.session_id, at=hook.received_at)
        envelope.update(source="hook", prompt_id=payload.turn_id)
        observations = [] if seen is not None else _map(db=db, state=state, payload=payload, envelope=envelope, key=key, reset=reset)
        if not observations:
            row = db.get(FactorySessionRow, launch.session_id)
            if row is not None and row.projection.get("watch_level") != "full":
                # A first compact/end, or a callback retried just after a sidecar gap,
                # can establish hook coverage without opening a new conversation.
                observations.append(events.SessionStarted(
                    **{**envelope, "harness_session_id": state.harness_session_id},
                    data=events.SessionStartedData(cwd=payload.cwd or ""),
                ))
        if reset is not None and missing_seq is not None and not any(event.kind == "limit.reached" for event in observations):
            observations.insert(0, events.LimitReached(
                **envelope, source_event_id=f"codex:limit_reset:{missing_seq}", data=events.LimitReachedData(resets_at=reset),
            ))
        state.last_accepted_at = hook.received_at
        for observation in observations:
            append_in_transaction(session=db, event=observation)
    if observations:
        notifier_for(db_uri=db_uri).publish()
    return seen is None
