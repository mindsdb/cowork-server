"""Map one authenticated Codex observation at a time into its launch's event journal."""

from __future__ import annotations

import json
import os
from datetime import datetime
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, assert_never

from sqlmodel import Session, and_, col, or_, select

from cowork.capability_tokens import CapabilityRecord
from cowork.coding.engines.codex_history import text_to_send
from cowork.coding.redaction import redact_text
from cowork.common.paths import read_bounded
from cowork.factory import codex_hook_inputs as inputs
from cowork.factory import events
from cowork.factory.ask_broker import (
    finish_in_transaction, get_ask_broker, open_session_asks, record_opening_in_transaction,
)
from cowork.factory.ask_records import Ask, HookMatch
from cowork.factory.claude_hook_mapping import HookEnvelope, HookObservation, tool_used_data
from cowork.factory.claude_permission_asks import id_digest
from cowork.factory.codex_rollout import held_developer_texts, reset_time
from cowork.factory.contract import WRAP_UP_TEXT
from cowork.factory.dialect import json_seq
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.handoffs import withdraw_hosted_plan_on_conversation_change
from cowork.factory.measurement_boundaries import last_turn_index
from cowork.factory.models import (
    AskRow, FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactorySessionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.prompt_origins import opens_with_start_line, start_line_spans
from cowork.factory.reply_waits import last_question
from cowork.factory.session_launches import after_launch, last_launch_state_in_transaction, runs_the_trust_step
from cowork.factory.session_state import SessionProjection
from cowork.factory.session_wrap_up import text_typed
from cowork.factory.tray_joins import observe_tray_turns
from cowork.factory.watched_files import open_named_file
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

if TYPE_CHECKING:
    from cowork.factory.hooks import ReceivedHook

#: What a failed request's ``error`` says about the row: a usage limit it may
#: wait out, or a spend cap or credit balance only the user can change.
RequestFailure = Literal["limit", "spend_cap", "out_of_credit"]

#: The starts of Codex's own failed-request texts that say why, as the 0.175.0
#: binary writes them. Codex writes the apostrophe as U+2019, which
#: ``request_failure`` reads as the ASCII one here. Codex may retry any other
#: failed request, so its row stays Working.
_FAILURE_PREFIXES: tuple[tuple[str, RequestFailure], ...] = (
    ("You've hit your usage limit", "limit"),
    ("You hit your spend cap set ", "spend_cap"),
    ("Your API key has reached its spend limit.", "spend_cap"),
    ("Your API project has reached its spend limit.", "spend_cap"),
    ("Your API organization has reached its spend limit.", "spend_cap"),
    ("Your workspace is out of credits.", "out_of_credit"),
)


class _RolloutReset(NamedTuple):
    """A reset time read from the conversation's rollout, and the stored
    ``limit.reached`` it fills when that limit went out with no time."""

    resets_at: datetime | None = None
    missing_seq: int | None = None


def tab_launch(*, db: Session, capability: CapabilityRecord) -> FactoryEventRow | None:
    """The Codex tab launch that ``capability`` acts for, or None when it is no longer the session's open launch,
    runs Codex's trust step, or its tab exited. A hosted token that End agent or the tab's exit revoked still
    resolves for a few seconds (``capability_tokens.HOSTED_REVOKE_GRACE_SECONDS``), so a hook or a
    ``permission_request`` call in that window finds no launch here."""
    scope = capability.scope
    if scope is None or scope.harness != "codex_tab" or scope.launch_seq is None:
        return None
    latest = last_launch_state_in_transaction(session=db, session_id=capability.session_id)
    if latest is None or not latest[1]:
        return None
    launch = latest[0]
    if ((launch.seq, launch.user_id, launch.project_id, launch.work_item_id, launch.harness)
            != (scope.launch_seq, scope.user_id, scope.project_id, scope.work_item_id, scope.harness)
            or runs_the_trust_step(launch=launch, tab=db.get(FactoryHostedTab, capability.session_id))):
        return None
    exited = db.get(FactoryHostedExit, capability.session_id)
    return None if exited is not None and exited.launch_seq == launch.seq else launch


def session_start_memory(*, hook: ReceivedHook, account_home: Path, limit: int) -> str:
    """The authenticated launch's snapshot, including for a retry whose event is already in the journal. Codex keeps
    each answer in the conversation, so one that already holds the snapshot gets nothing, and one that may hold an
    older snapshot is told that this one replaces it."""
    capability = hook.capability
    if capability.scope is None or capability.purpose != "hooks" or not isinstance(hook.payload, inputs.SessionStart):
        return ""
    db_uri = capability.scope.db_uri
    # A relaunch reuses the folder. Keep its launch write ordered with this check and file read, even when
    # the previous token is still inside the revocation grace period.
    with writer_lock(db_uri=db_uri):
        with read_transaction(db_uri=db_uri) as db:
            launch = tab_launch(db=db, capability=capability)
            if launch is None:
                return ""
            state = db.get(FactoryClaudeHookState, capability.session_id)
            if state is None or state.harness_session_id != hook.payload.session_id:
                return ""
            codex_home = _codex_home(tab=db.get(FactoryHostedTab, capability.session_id), launch=launch)
        parts = ("factory", "sessions", capability.session_id, "memory.md")
        try:
            with open_named_file(base=account_home, parts=parts) as fd:
                info = os.fstat(fd)
                if info.st_nlink != 1 or info.st_size > limit:
                    return ""
                if os.name != "nt" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
                    return ""
                memory = b"".join(read_bounded(fd, info.st_size)).decode("utf-8")
        except (OSError, ValueError):
            return ""
    # A long conversation's rollout takes a while to read, so nothing waits on the lock for it.
    return _unsent_memory(payload=hook.payload, memory=memory, codex_home=codex_home)


def _unsent_memory(*, payload: inputs.SessionStart, memory: str, codex_home: str | None) -> str:
    if not memory or payload.source in {"startup", "clear"}:
        return memory  # A new conversation holds no copy.
    held = held_developer_texts(
        transcript_path=payload.transcript_path, conversation=payload.session_id, codex_home=codex_home,
    )
    return memory if held == [] else text_to_send(text=memory, held=held)


def _codex_home(*, tab: FactoryHostedTab | None, launch: FactoryEventRow) -> str | None:
    """The Codex home the launch's tab reported, or None before it reports one."""
    return tab.codex_home if tab is not None and tab.launch_seq == launch.seq else None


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


def _scope(*, launch: FactoryEventRow, conversation: str, at: datetime, source: Literal["hook", "otel"],
           prompt_id: str | None = None) -> HookEnvelope:
    return HookEnvelope(
        session_id=launch.session_id, user_id=launch.user_id, project_id=launch.project_id,
        work_item_id=launch.work_item_id, harness="codex_tab", harness_session_id=conversation, at=at,
        source=source, prompt_id=prompt_id,
    )


def _projection(*, db: Session, session_id: str) -> SessionProjection | None:
    stored = db.get(FactorySessionRow, session_id)
    return SessionProjection.model_validate(stored.projection) if stored is not None else None


def accept_conversation_start(*, db: Session, launch: FactoryEventRow, conversation: str, now: datetime) -> None:
    """Only the first telemetry ID can name the tab. A late batch cannot unwind a hook's /new."""
    state = _receipt(db=db, launch=launch, at=now)
    if state.harness_session_id is not None:
        return
    _remember(db=db, state=state, conversation=conversation)
    event = events.SessionStarted(**_scope(launch=launch, conversation=conversation, at=now, source="otel"),
                                  source_event_id=f"codex:telemetry:{launch.seq}", data=events.SessionStartedData(cwd=""))
    append_in_transaction(session=db, event=event)


def _started_turn(*, db: Session, state: FactoryClaudeHookState, turn_id: str | None) -> int | None:
    """The index of the launch's turn whose prompt carried Codex's ``turn_id``; None when no prompt did."""
    if not turn_id:
        return None
    return db.exec(select(FactoryEventRow.turn_index).where(
        FactoryEventRow.session_id == state.session_id, FactoryEventRow.seq > state.launch_seq,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == turn_id,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _current_turn(*, db: Session, state: FactoryClaudeHookState, payload: inputs.CodexHook) -> int:
    index = _started_turn(db=db, state=state, turn_id=payload.turn_id)
    return state.turn_index if index is None else index


def request_failure(error: str | None) -> RequestFailure | None:
    """What a failed request's ``error`` says, read from its start; None for any
    other failure. Codex writes the apostrophe as U+2019, and an ASCII one reads the same."""
    text = (error or "").replace("’", "'")
    return next((failure for prefix, failure in _FAILURE_PREFIXES if text.startswith(prefix)), None)


def _main_failure(payload: inputs.CodexHook) -> RequestFailure | None:
    """``request_failure`` of a failed request on the conversation's own thread.
    A subagent's failed request leaves the writer's row alone."""
    if not isinstance(payload, inputs.AfterRequest) or payload.status != "failed" or payload.thread_id != payload.session_id:
        return None
    return request_failure(payload.error)


def _request_events(*, payload: inputs.ModelRequest, envelope: HookEnvelope, key: str,
                    reset: datetime | None) -> list[events.FactoryEvent]:
    phase = payload.status if isinstance(payload, inputs.AfterRequest) else "started"
    if phase not in ("started", "completed", "failed"):
        return []
    result: list[events.FactoryEvent] = [events.ModelRequestObserved(
        **envelope, source_event_id=key, data=events.ModelRequestObservedData(
            phase=phase, request_id=payload.request_id, attempt_number=payload.attempt_number, model=payload.model,
            kind=payload.kind, thread_id=payload.thread_id,
        ),
    )]
    match _main_failure(payload):
        case "limit":
            result.append(events.LimitReached(**envelope, source_event_id=f"{key}:limit", data=events.LimitReachedData(
                resets_at=reset,
            )))
        case "spend_cap" | "out_of_credit" as reason:
            result.append(events.Failed(**envelope, source_event_id=f"{key}:failed", data=events.FailedData(reason=reason)))
        case None:
            pass
    return result


def _waiting_on_reset(*, projection: SessionProjection | None, conversation: str) -> bool:
    """Whether the row waits on a usage limit of ``conversation`` whose reset time it doesn't know yet."""
    return (projection is not None and projection.state == "limit_reached" and projection.line_args.until is None
            and projection.harness_session_id == conversation)


def _rollout_reset(*, capability: CapabilityRecord, payload: inputs.CodexHook) -> _RolloutReset:
    """Authorize a read of the conversation's rollout and name the limit a late reset fills, then release the
    store before the file I/O. A usage-limit request reads it. Codex runs no Stop after a failed turn, so any
    later hook of the conversation reads it again while its row reads LimitReached with no time.

    The rollout sits under the Codex home the tab's process runs with, which its spawn record names
    (``FactoryHostedTab.codex_home``). A tab registered without one reads under the sidecar's own home."""
    if not payload.transcript_path:
        return _RolloutReset()
    limit = _main_failure(payload) == "limit"
    with read_transaction(db_uri=capability.scope.db_uri) as db:
        projection = _projection(db=db, session_id=capability.session_id)
        waiting = _waiting_on_reset(projection=projection, conversation=payload.session_id)
        if not limit and not waiting:
            return _RolloutReset()
        launch = tab_launch(db=db, capability=capability)
        state = db.get(FactoryClaudeHookState, capability.session_id)
        if (launch is None or state is None or state.launch_seq != launch.seq
                or state.harness_session_id not in (None, payload.session_id)):
            return _RolloutReset()
        codex_home = _codex_home(tab=db.get(FactoryHostedTab, capability.session_id), launch=launch)
        missing_seq = db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == capability.session_id, FactoryEventRow.source == "hook",
            FactoryEventRow.kind == "limit.reached", FactoryEventRow.harness_session_id == payload.session_id,
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first() if waiting else None
    resets_at = reset_time(transcript_path=payload.transcript_path, conversation=payload.session_id, codex_home=codex_home)
    return _RolloutReset(resets_at=resets_at, missing_seq=missing_seq)


def _known_conversation(*, db: Session, launch: FactoryEventRow, conversation: str) -> bool:
    """Whether this launch already stored an event of ``conversation``, which every conversation the tab took has:
    its start, a hook's own event, or the coverage start."""
    return db.exec(after_launch(launch=launch).where(
        FactoryEventRow.harness_session_id == conversation,
    ).limit(1)).first() is not None


def _conversation_change(*, db: Session, state: FactoryClaudeHookState, envelope: HookEnvelope, key: str,
                         opened_by: events.ConversationOpener) -> list[events.FactoryEvent]:
    """Move the tab to the envelope's conversation: end the earlier one when its SessionEnd came, open this one, and
    withdraw the open plan another conversation reported."""
    previous = state.harness_session_id
    conversation = envelope["harness_session_id"]
    pending_end = state.pending_end_reason
    state.pending_end_reason = None
    result: list[events.FactoryEvent] = []
    if pending_end is not None:
        result.append(events.ConversationEnded(**{**envelope, "harness_session_id": previous},
            source_event_id=f"{key}:previous", data=events.ReasonData(reason=pending_end)))
    result.append(events.ConversationStarted(**envelope, source_event_id=key,
        data=events.ConversationStartedData(opened_by=opened_by, previous_harness_session_id=previous)))
    if previous != conversation:
        # The Inbox approves a plan only in the conversation that reported it, so an earlier one's open plan
        # could never be approved and would hold the agent's hand-off.
        withdraw_hosted_plan_on_conversation_change(session=db, session_id=state.session_id, conversation=conversation)
    _remember(db=db, state=state, conversation=conversation)
    return result


def _session_start(*, db: Session, state: FactoryClaudeHookState, payload: inputs.SessionStart, envelope: HookEnvelope,
                   key: str) -> list[events.FactoryEvent]:
    previous = state.harness_session_id
    first_hook = state.last_accepted_at is None
    if payload.source == "compact" and previous == payload.session_id:
        # Compaction keeps the conversation.
        state.pending_end_reason = None
        return []
    if previous is not None and (previous != payload.session_id or not first_hook):
        opened_by = payload.source if payload.source in {"resume", "fork", "clear"} else "startup"
        return _conversation_change(db=db, state=state, envelope=envelope, key=key, opened_by=opened_by)
    state.pending_end_reason = None
    _remember(db=db, state=state, conversation=payload.session_id)
    return [events.SessionStarted(**envelope, source_event_id=key, data=events.SessionStartedData(
        cwd=payload.cwd or "", model=payload.model, permission_mode=payload.permission_mode,
    ))]


def _map(*, db: Session, state: FactoryClaudeHookState, payload: inputs.CodexHook, envelope: HookEnvelope,
         key: str, reset: datetime | None) -> list[HookObservation]:
    if state.harness_session_id is None and not isinstance(payload, inputs.SessionStart):
        # A Codex tab takes the first id that reaches Cowork (Agents §3.4), from
        # whichever hook brings it. When the user trusts the hooks mid-session in
        # /hooks, or a sidecar gap loses the SessionStart, another hook comes first.
        _remember(db=db, state=state, conversation=payload.session_id)
    match payload:
        case inputs.SessionStart():
            return [HookObservation(event) for event in _session_start(
                db=db, state=state, payload=payload, envelope=envelope, key=key,
            )]
        case inputs.SessionEnd():
            # The next noncompact start or the PTY exit determines what ended.
            state.pending_end_reason = redact_text(payload.reason)[:256]
            return []
        case inputs.Prompt():
            if payload.agent_id is not None:
                # A subagent's prompt starts no turn of the writer's.
                return []
            # Codex runs a message entered while a turn runs in that turn, under the turn's id, so its prompt
            # keeps the running turn's index and opens no turn of its own. Its turn.started still confirms the
            # typed send it holds (``tray_joins``).
            turn_index = _started_turn(db=db, state=state, turn_id=payload.turn_id)
            opened_by: events.TurnOpener = "user"
            if turn_index is None:
                # The session's first turn opens with the go's start line, as in a Claude Code tab.
                if opens_with_start_line(db=db, session_id=state.session_id, prompt=payload.prompt):
                    opened_by = "start_line"
                state.turn_index += 1
                turn_index = state.turn_index
            # The text desktop main types for a Stop opens the wrap-up's turn, as in a Claude Code tab.
            if payload.prompt == WRAP_UP_TEXT and text_typed(db=db, session_id=state.session_id):
                opened_by = "wrap_up"
            event = events.TurnStarted(**envelope, source_event_id=key, data=events.TurnStartedData(
                turn_index=turn_index, opened_by=opened_by, prompt=payload.prompt,
                spans=(start_line_spans(db=db, session_id=state.session_id, prompt=payload.prompt)
                       if opened_by == "start_line" and payload.prompt else []),
            ))
        case inputs.Stop() | inputs.Interrupt():
            stop = isinstance(payload, inputs.Stop)
            event = events.TurnEnded(**envelope, source_event_id=key, data=events.TurnEndedData(
                turn_index=_current_turn(db=db, state=state, payload=payload),
                reason="stop" if stop else "interrupt", reply=payload.last_assistant_message if stop else None,
                question=last_question(payload.last_assistant_message) if stop else None,
            ))
        case inputs.AfterTool():
            success = not (isinstance(payload.tool_response, dict) and payload.tool_response.get("isError") is True)
            tool = tool_used_data(
                tool_name=payload.tool_name, tool_use_id=payload.tool_use_id, tool_input=payload.tool_input,
                response=payload.tool_response, success=success, from_agent=payload.agent_id is not None,
            )
            return [HookObservation(events.ToolUsed(**envelope, source_event_id=key, data=tool.data), tool.cut_fields)]
        case inputs.BeforeTool():
            event = events.ToolRequested(**envelope, source_event_id=key, data=events.ToolRequestedData(
                tool_name=payload.tool_name, tool_use_id=payload.tool_use_id,
            ))
        case inputs.BeforeRequest() | inputs.AfterRequest():
            return [HookObservation(event) for event in _request_events(
                payload=payload, envelope=envelope, key=key, reset=reset,
            )]
        case inputs.Compact():
            if payload.agent_id is not None:
                # A subagent's compaction leaves the writer's conversation as it was.
                return []
            event = events.Compacted(**envelope, source_event_id=key, data=events.CompactedData(trigger=payload.trigger))
        case inputs.Subagent():
            event = events.SubagentStarted(**envelope, source_event_id=key, data=events.SubagentStartedData(
                agent_id=payload.agent_id, agent_type=payload.agent_type,
            ))
        case _:
            assert_never(payload)
    return [HookObservation(event)]


def _main_model(payload: inputs.CodexHook) -> str | None:
    """The model a hook says the conversation's own thread runs on. A subagent
    can run another model, and only a sampling request names the turn's model."""
    if payload.agent_id is not None:
        return None
    if isinstance(payload, inputs.ModelRequest) and (payload.thread_id != payload.session_id or payload.kind != "sampling"):
        return None
    return payload.model


def _last_reported_model(*, db: Session, launch: FactoryEventRow) -> str | None:
    """The newest model this launch's hooks stored for the conversation's own thread: a SessionStart's, or a
    sampling request's."""
    model = col(FactoryEventRow.data)["model"].as_string()
    return db.exec(select(model).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.source == "hook", model.is_not(None),
        or_(FactoryEventRow.kind == "session.started", and_(
            FactoryEventRow.kind == "model_request.observed",
            col(FactoryEventRow.data)["kind"].as_string() == "sampling",
            col(FactoryEventRow.data)["thread_id"].as_string() == FactoryEventRow.harness_session_id,
        )),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _model_change(*, db: Session, launch: FactoryEventRow, projection: SessionProjection | None,
                  payload: inputs.CodexHook, envelope: HookEnvelope, key: str) -> events.ModelChanged | None:
    """``model.changed`` for a hook whose model differs from both the row's pick, which the go set and each
    ``model.changed`` moves, and the newest model the hooks reported, as after ``/model`` in the tab. After a go
    that left the model to Codex, the first model the hooks report is no change. Codex hooks name no source of a
    change.

    Codex 0.173.0 also switches the model by itself: "Automatically switched to <model> due to usage limits", and
    back "because ordinary usage is available again". A hook that arrives while the row reads LimitReached, as
    Codex's own retry on the fallback model does, is no change of the user's. Its model becomes the newest one the
    hooks reported, so its later hooks are no change either, and the switch back lands on the pick."""
    model = _main_model(payload)
    if model is None or (projection is not None and projection.state == "limit_reached"):
        return None
    picked = projection.pick.model if projection is not None else None
    reported = _last_reported_model(db=db, launch=launch)
    last = picked or reported
    if last is None or model in (picked, reported):
        return None
    return events.ModelChanged(**envelope, source_event_id=f"{key}:model", data=events.ModelChangedData(
        from_model=last, to_model=model, by="tab",
    ))


def _open_question(*, db: Session, launch: FactoryEventRow, payload: inputs.BeforeTool, at: datetime) -> None:
    """Open the card of a Plan mode question, which Codex shows in its tab and only the tab answers. The card names
    the tool, never the model's question or its options."""
    ask = Ask(
        ask_id=inputs.question_ask_id(payload=payload, launch_seq=launch.seq), kind="question",
        summary=payload.tool_name, session_id=launch.session_id, work_item_id=launch.work_item_id,
        harness="codex_tab", answerable_in=["tab"], opened_at=at,
    )
    mark = HookMatch(launch=launch.seq, origin=payload.hook_event_name, tool=payload.tool_name)
    record_opening_in_transaction(
        db=db, ask=ask, user_id=launch.user_id, project_id=launch.project_id, source="hook",
        tool_name=payload.tool_name, tool_use_id=payload.tool_use_id, launch_seq=launch.seq,
        hook_match=mark.model_dump(mode="json"),
    )


def _waits_from_before(*, row: AskRow, began: datetime) -> bool:
    """Whether the tab still answers ``row`` and it opened before the hook began. A sent answer waits for the bridge's
    receipt of its delivery instead. A sandboxed first try's PostToolUse fires before Codex asks to run the same
    command outside the sandbox, and it can land after that ask opened."""
    return row.sent_at is None and row.opened_at < began


def _tab_waits_from_before(*, row: AskRow, began: datetime) -> bool:
    """``_waits_from_before`` for a card only the tab answers. While Codex holds a card's ``permission_request`` call
    for the Inbox, it shows no prompt and can't run the call, so the call's own PostToolUse, its thread's next
    sampling request and the writer's next turn all come after the hold ended."""
    return "inbox" not in row.answerable_in and _waits_from_before(row=row, began=began)


def _sent_from_before(*, row: AskRow, began: datetime) -> bool:
    """Whether ``row``'s sent answer waits on the bridge's receipt, and it opened before the hook began."""
    return row.sent_at is not None and row.opened_at < began


def _unreported_runs(*, db: Session, launch: FactoryEventRow, began: datetime) -> list[AskRow]:
    """The launch's shell cards that opened before the hook began and that their thread's next sampling request
    closed before the PostToolUse of the command's run came (``HookMatch.run_unreported``)."""
    mark = col(AskRow.hook_match)
    return list(db.exec(select(AskRow).where(
        AskRow.user_id == launch.user_id, AskRow.project_id == launch.project_id,
        AskRow.session_id == launch.session_id, AskRow.harness == "codex_tab", AskRow.state == "answered_in_tab",
        json_seq(mark["launch"]) == launch.seq, mark["run_unreported"].as_boolean().is_(True),
        AskRow.opened_at < began,
    )).all())


def _mark(row: AskRow, **update: bool) -> None:
    """Keep ``update`` on ``row``'s hook mark."""
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(update=update).model_dump(mode="json")


def _starts_new_turn(*, db: Session, launch: FactoryEventRow, payload: inputs.Prompt, key: str) -> bool:
    """Whether the writer's prompt starts a turn other than the newest one the launch stored before this hook, whose
    own ``turn.started`` has ``key``. A subagent's prompt starts no turn of the writer's."""
    if payload.agent_id is not None:
        return False
    newest = db.exec(select(FactoryEventRow.prompt_id).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.source_event_id != key,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    return newest != payload.turn_id


def _close_tab_asks(*, db: Session, launch: FactoryEventRow, hook: ReceivedHook, key: str,
                    observations: list[events.FactoryEvent]) -> list[str]:
    """Close as answered in the tab the asks of the launch's hooks and ``permission_request`` calls that this hook
    shows the agent moved past, and name them.

    A PostToolUse closes its own Plan question with the answer's length, or else the oldest permission ask of the
    same agent for the same call (``inputs.permission_match_key``). A turn's end, a Stop or the Interrupt of an Esc,
    closes all the rest. Codex runs one turn at a time, so the writer's prompt of a new turn closes the cards only
    the tab answers, as a lost Stop would have. Codex also returns every call of a sampling request before its thread
    starts the next one, so that request closes the thread's permission cards that only the tab answers, as after a
    Cancel at Codex's own MCP tool prompt, which fires no PostToolUse. A shell command can outlast its call, and the
    PostToolUse of a later ``write_stdin`` poll reports its run, so such a request marks the shell cards it closes.
    The command's next PostToolUse of the same agent pairs with the oldest marked card and closes no newer one.

    A sent answer waits on the bridge's receipt instead. When the call's PostToolUse, a turn's end or the writer's
    prompt of a new turn shows that the agent moved past its card, the card's mark keeps that, so a lost receipt
    closes it (``ask_broker._lose_hold``)."""
    payload = hook.payload
    if isinstance(payload, inputs.BeforeRequest):
        if payload.kind != "sampling" or hook.relay_started_at() is None:
            # Without the relay's start, the request a card's own call came from can land after the card opened.
            return []
    elif isinstance(payload, inputs.Prompt):
        if not _starts_new_turn(db=db, launch=launch, payload=payload, key=key):
            return []
    elif not isinstance(payload, (inputs.AfterTool, inputs.Stop, inputs.Interrupt)):
        return []
    # A relaunch withdraws the open asks of the launch before it (``ask_broker.withdraw_for_session_event``).
    rows = [row for row in open_session_asks(
        session=db, user_id=launch.user_id, project_id=launch.project_id, session_id=launch.session_id,
        harness="codex_tab",
    ) if row.source == "hook"]
    # When the hook's shim started, which reads the sidecar's own clock.
    began = hook.relay_started_at() or hook.received_at
    answer_chars = None
    passed: list[AskRow] = []
    reported: list[AskRow] = []
    if isinstance(payload, inputs.AfterTool) and payload.tool_name == "request_user_input":
        ask_id = inputs.question_ask_id(payload=payload, launch_seq=launch.seq)
        closing = [row for row in rows if row.ask_id == ask_id]
        # The lengths the call's own tool.used keeps as JSON (tool_used_data), never the answer's text.
        used, = [event.data for event in observations if isinstance(event, events.ToolUsed)]
        assert used.output is not None
        lengths = json.loads(used.output)["answer_chars"]
        answer_chars = sum(lengths) if lengths else None
    elif isinstance(payload, inputs.AfterTool):
        call = inputs.permission_match_key(payload.tool_name, payload.tool_input)
        # None for the writer's own call. A subagent's run of the same command belongs to none of the writer's cards.
        agent = id_digest(payload.agent_id)
        candidates = sorted([*_unreported_runs(db=db, launch=launch, began=began), *rows],
                            key=attrgetter("opened_at", "opened_seq", "ask_id"))
        # A denied call never runs, and a card already moved past has had its run.
        matched = [row for row in candidates if (mark := HookMatch.model_validate(row.hook_match)).input == call
                   and mark.agent_id == agent and (
                       mark.run_unreported or _tab_waits_from_before(row=row, began=began)
                       or (_sent_from_before(row=row, began=began) and row.decision != "deny" and not mark.moved_past)
                   )][:1]
        reported = [row for row in matched if row.state != "open"]
        closing = [row for row in matched if row.state == "open" and row.sent_at is None]
        passed = [row for row in matched if row.state == "open" and row.sent_at is not None]
    elif isinstance(payload, inputs.BeforeRequest):
        thread = id_digest(payload.thread_id)
        closing = [row for row in rows if _tab_waits_from_before(row=row, began=began)
                   and (mark := HookMatch.model_validate(row.hook_match)).origin == "PermissionRequest"
                   and mark.thread == thread]
    elif isinstance(payload, inputs.Prompt):
        closing = [row for row in rows if _tab_waits_from_before(row=row, began=began)]
        passed = [row for row in rows if _sent_from_before(row=row, began=began)]
    else:
        closing = [row for row in rows if _waits_from_before(row=row, began=began)]
        passed = [row for row in rows if _sent_from_before(row=row, began=began)]
    for row in passed:
        _mark(row, moved_past=True)
    for row in reported:
        _mark(row, run_unreported=False)
    for row in closing:
        if isinstance(payload, inputs.Interrupt):
            # The user's Esc stopped the turn, so no key in the tab answered it (``tray_turns.asked_since_prompt``).
            _mark(row, interrupted=True)
        elif isinstance(payload, inputs.BeforeRequest) and HookMatch.model_validate(row.hook_match).tool == "Bash":
            _mark(row, run_unreported=True)
        finish_in_transaction(session=db, row=row, state="answered_in_tab", source="hook", at=hook.received_at,
                              answer_chars_in_tab=answer_chars)
    return [row.ask_id for row in closing]


def store_hook(*, hook: ReceivedHook) -> bool:
    payload = hook.payload
    capability = hook.capability
    if (not isinstance(payload, inputs.CodexHookInput) or capability.scope is None
            or capability.scope.harness != "codex_tab" or capability.scope.launch_seq is None or capability.purpose != "hooks"):
        return False
    db_uri = capability.scope.db_uri
    rollout = _rollout_reset(capability=capability, payload=payload)
    with write_transaction(db_uri=db_uri) as db:
        launch = tab_launch(db=db, capability=capability)
        if launch is None:
            return False
        key = inputs.hook_key(payload=payload, launch_seq=launch.seq)
        seen = db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == launch.session_id, FactoryEventRow.source == "hook",
            FactoryEventRow.source_event_id == key,
        ).limit(1)).first()
        state = _receipt(db=db, launch=launch, at=hook.received_at)
        new_conversation = (state.harness_session_id is not None and payload.session_id != state.harness_session_id
                            and not isinstance(payload, inputs.SessionStart))
        if new_conversation and _known_conversation(db=db, launch=launch, conversation=payload.session_id):
            # A late hook of a conversation the tab has left belongs to no row any more.
            return False
        projection = _projection(db=db, session_id=launch.session_id)
        envelope = _scope(launch=launch, conversation=payload.session_id, at=hook.received_at, source="hook",
                          prompt_id=payload.turn_id)
        observations: list[HookObservation] = []
        if seen is None:
            if payload.agent_id is None and payload.permission_mode is not None:
                tab = db.get(FactoryHostedTab, launch.session_id)
                if tab is not None and tab.launch_seq == launch.seq and tab.permission_mode != payload.permission_mode:
                    from cowork.factory.mail_wake import notify_mail_permission_change

                    tab.permission_mode = payload.permission_mode
                    notify_mail_permission_change(db, session_id=launch.session_id)
            if new_conversation:
                # A conversation this launch never saw, whose SessionStart never reached Cowork, as after a /new in
                # a sidecar gap. Compaction keeps the conversation's id.
                observations = [HookObservation(event) for event in _conversation_change(
                    db=db, state=state, envelope=envelope, key=f"{key}:conversation", opened_by="startup",
                )]
            observations += _map(db=db, state=state, payload=payload, envelope=envelope, key=key, reset=rollout.resets_at)
            # After the hook's own events, so a /new's conversation.started moves the row first.
            change = _model_change(db=db, launch=launch, projection=projection, payload=payload, envelope=envelope, key=key)
            if change is not None:
                observations.append(HookObservation(change))
        if not observations and projection is not None and projection.watch_level != "full":
            # A first compact/end, or a callback retried just after a sidecar gap,
            # can establish hook coverage without opening a new conversation. It
            # names the hook's own conversation, which the guard above matched.
            observations.append(HookObservation(events.SessionStarted(
                **envelope, source_event_id=f"{key}:coverage", data=events.SessionStartedData(cwd=payload.cwd or ""),
            )))
        # Checked again under the writer lock: a completed request or limit.resumed may have moved the row on
        # since the read, and a late limit.reached would put a working row back at LimitReached.
        if (rollout.resets_at is not None and rollout.missing_seq is not None
                and _waiting_on_reset(projection=projection, conversation=payload.session_id)
                and not any(observation.event.kind == "limit.reached" for observation in observations)):
            observations.insert(0, HookObservation(events.LimitReached(
                **envelope, source_event_id=f"codex:limit_reset:{rollout.missing_seq}",
                data=events.LimitReachedData(resets_at=rollout.resets_at),
            )))
        state.last_accepted_at = hook.received_at
        observations = observe_tray_turns(session=db, observations=observations, relayed_at=hook.answered_at())
        for observation in observations:
            append_in_transaction(session=db, event=observation.event, cut_fields=observation.cut_fields)
        if seen is None and (
            isinstance(payload, (inputs.AfterRequest, inputs.Subagent, inputs.Prompt))
            or isinstance(payload, inputs.BeforeRequest) and payload.kind == "foreground_compaction"
        ):
            from cowork.factory.codex_measurements import measure_hook

            measure_hook(session=db, launch=launch, payload=payload, at=hook.received_at)
        closed: list[str] = []
        if seen is None:
            # After the hook's own events: a question's tool.requested comes before its card, and a call's tool.used
            # or a turn's end before the close it brings.
            if isinstance(payload, inputs.BeforeTool):
                _open_question(db=db, launch=launch, payload=payload, at=hook.received_at)
            closed = _close_tab_asks(db=db, launch=launch, hook=hook, key=key,
                                     observations=[observation.event for observation in observations])
    if closed:
        # A held permission_request call of a closed ask returns with no decision, so no Allow outlives its wait.
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=closed)
    if observations:
        notifier_for(db_uri=db_uri).publish()
    return seen is None
