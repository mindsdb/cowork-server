"""Project Code's structured state observations into Factory's event vocabulary."""

from collections.abc import Iterator
from typing import Literal, TypedDict

from pydantic import AwareDatetime, BaseModel, Field

from cowork.coding.contracts import (
    STOPPING_TASK, CodingEvent, CodingSession, EventType, PermissionMode, ReasoningEffort, SessionStatus,
)
from cowork.factory import events
from cowork.factory.engine_capture import SHELL_COMMAND_FIELD
from cowork.factory.models import EngineAdapterCursor, FactoryEventRow
from cowork.factory.reply_waits import ReplyQuestion
from cowork.factory.shell_commands import shown_command


class EngineData(BaseModel):
    """Only these fields of the engine's open-ended item payload carry state."""

    status: str | None = None
    type: str | None = None
    name: str | None = None
    tool: str | None = None
    exit_code: int | None = Field(default=None, alias="exitCode")
    #: On the "Agent started" of a turn Code ran for a /compact.
    command: Literal["compact"] | None = None
    #: A finished command item's shell text (``engine_capture.SHELL_COMMAND_FIELD``).
    shell_command: str | None = Field(default=None, alias=SHELL_COMMAND_FIELD)
    #: The folder a command item ran in, which capture keeps beside its shell text.
    cwd: str | None = None
    #: On the contextCompaction item of a /compact's turn. Codex's own compaction has none.
    trigger: Literal["manual", "auto"] | None = None
    #: On the "Agent started" of a turn Code ran on a Stop's wrap-up text (``cowork.factory.engine_wrap_up``).
    wrap_up_attempt: str | None = Field(default=None, alias="factory_wrap_up_attempt")
    initial_mode: PermissionMode | None = Field(default=None, alias="factory_initial_mode")
    initial_model: str | None = Field(default=None, alias="factory_initial_model")
    tray_reply: str | None = Field(default=None, alias="factory_tray_reply")
    question: ReplyQuestion | None = Field(default=None, alias="factory_question")
    terminal_status: SessionStatus | None = Field(default=None, alias="factory_terminal_status")


class EngineSettings(BaseModel):
    model: str
    effort: ReasoningEffort | None
    permission_mode: PermissionMode

    @classmethod
    def of(cls, *, task: CodingSession) -> "EngineSettings":
        return cls(model=task.model, effort=task.reasoning_effort, permission_mode=task.permission_mode)


class SettingsChange(BaseModel):
    before: EngineSettings
    after: EngineSettings


class ConfirmedSteer(BaseModel):
    turn_id: str = Field(alias="factory_steer_turn_id", min_length=1)
    sent_at: AwareDatetime = Field(alias="factory_steer_sent_at")


class Envelope(TypedDict):
    source: Literal["engine", "window"]
    source_event_id: str
    session_id: str
    harness: Literal["codex_engine"]
    work_item_id: str | None
    user_id: str
    project_id: str


def settings_event(*, task: CodingSession, values: dict) -> CodingEvent | None:
    before = EngineSettings.of(task=task)
    after = EngineSettings.of(task=task.model_copy(update=values))
    if before == after:
        return None
    return CodingEvent(type=EventType.session, title="Task settings changed", phase="completed",
                       data=SettingsChange(before=before, after=after).model_dump(mode="json"))


def _settings(*, raw: CodingEvent, envelope: Envelope) -> Iterator[events.FactoryEvent]:
    change = SettingsChange.model_validate(raw.data)
    before, after = change.before, change.after
    # One settings save can change all three picks. Window picks have separate
    # keys so replay of that single save counts each intervention exactly once.
    window: Envelope = {**envelope, "source": "window"}
    if before.model != after.model:
        yield events.ModelChanged(**{**window, "source_event_id": envelope["source_event_id"] + ":model"}, at=raw.timestamp,
                                  data=events.ModelChangedData(from_model=before.model, to_model=after.model, by="window"))
    if before.effort != after.effort:
        yield events.EffortChanged(**{**window, "source_event_id": envelope["source_event_id"] + ":effort"}, at=raw.timestamp,
                                   data=events.EffortChangedData(from_effort=before.effort, to_effort=after.effort))
    if before.permission_mode != after.permission_mode:
        yield events.PermissionModeChanged(**envelope, at=raw.timestamp, data=events.PermissionModeChangedData(
            from_permission_mode=before.permission_mode.value, to_permission_mode=after.permission_mode.value,
        ))


def _from_an_ended_turn(*, raw: CodingEvent, cursor: EngineAdapterCursor) -> bool:
    """Whether ``raw`` names a turn other than the open one, once Factory has observed a turn boundary. A trimmed
    legacy log may hold an event but no start to match it to."""
    return bool(raw.turn_id) and cursor.turn_index > 0 and (not cursor.turn_open or raw.turn_id != cursor.turn_id)


def project_engine_event(
    *, task: CodingSession, launch: FactoryEventRow, cursor: EngineAdapterCursor, raw: CodingEvent, gap: bool,
) -> Iterator[events.FactoryEvent]:
    """Update turn bookkeeping alongside the emitted events in the cursor transaction."""
    key = f"{task.id}:{raw.seq}"
    envelope: Envelope = dict(user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
                              session_id=task.id, harness="codex_engine", source="engine", source_event_id=key)
    if not cursor.last_seq:
        first = EngineData.model_validate({k: v for k, v in raw.data.items() if k in {"factory_initial_mode", "factory_initial_model"}})
        yield events.SessionStarted(**{**envelope, "source_event_id": f"{task.id}:1"}, at=raw.timestamp,
                                   data=events.SessionStartedData(cwd=task.workspace_path or task.source_path,
                                                                  model=first.initial_model or task.model,
                                                                  permission_mode=first.initial_mode or task.permission_mode))
        if raw.seq == 1:
            envelope["source_event_id"] += ":activity"
    if gap and raw.seq > cursor.last_seq + 1:
        yield events.AdapterDegraded(**{**envelope, "source_event_id": f"{task.id}:gap:{raw.seq}"},
                                     at=raw.timestamp, data=events.AdapterDegradedData(
                                         reason="engine_log_trimmed", gap=tuple(sorted((cursor.last_at, raw.timestamp))),
                                     ))
    if raw.type == EventType.session and raw.title == "Task settings changed":
        yield from _settings(raw=raw, envelope=envelope)
        return
    if raw.type == EventType.error:
        if raw.title == "Follow-up not delivered" or raw.data.get("willRetry") is True:
            return
        # A tagged error can be stale once Factory has observed a turn boundary.
        if _from_an_ended_turn(raw=raw, cursor=cursor):
            return
        yield events.Failed(**envelope, at=raw.timestamp, data=events.FailedData(reason="engine_error"))
        if raw.title == "Coding agent failed" and cursor.turn_open:
            cursor.turn_open = False
            yield events.TurnEnded(**{**envelope, "source_event_id": key + ":end"}, at=raw.timestamp,
                                   data=events.TurnEndedData(turn_index=cursor.turn_index, reason="failed"))
        return
    if raw.type in {EventType.command, EventType.tool} and raw.phase in {"completed", "failed"}:
        data = EngineData.model_validate(raw.data)
        # These Codex item types share Code's catch-all "tool" presentation.
        if data.type == "contextCompaction":
            # Codex compacts on its own when a running turn's context fills, and
            # its item has no trigger. Code marks the item of a /compact's turn manual.
            if raw.phase == "completed" and cursor.turn_open:
                yield events.Compacted(**envelope, at=raw.timestamp,
                                       data=events.CompactedData(trigger=data.trigger or "auto"))
            return
        if data.type in {"userMessage", "enteredReviewMode", "exitedReviewMode"}:
            return
        name = "command" if raw.type == EventType.command else (data.tool or data.name or data.type or "tool")
        success = raw.phase == "completed" and data.exit_code in {0, None} and data.status not in {"failed", "error", "declined"}
        shown = {"command": shown_command(data.shell_command)} if data.shell_command is not None else None
        # An item that finishes after its turn ended is late, as a hook's call after its turn's end is
        # (``events.ran_late``), so a fact can't cite it.
        yield events.ToolUsed(**envelope, at=raw.timestamp, data=events.ToolUsedData(
            tool_name=name, tool_use_id=raw.item_id, success=success, input=shown, exit_code=data.exit_code,
            cwd=data.cwd, after_turn_end=_from_an_ended_turn(raw=raw, cursor=cursor),
        ))
        return
    if raw.type == EventType.child_work:
        data = raw.data
        if raw.phase in {"started", "completed"}:
            children = []
            if data.get("type") == "subAgentActivity" and data.get("kind") == "started":
                children = [data.get("agentThreadId")]
            elif (data.get("type") == "collabAgentToolCall" and data.get("tool") == "spawnAgent"
                  and data.get("status") in {"inProgress", "completed"} and isinstance(data.get("receiverThreadIds"), list)):
                children = data["receiverThreadIds"]
            ids = dict.fromkeys(child for child in children if isinstance(child, str) and child)
            for index, child in enumerate(ids):
                child_envelope = envelope if index == 0 else {**envelope, "source_event_id": f"{key}:child:{index}"}
                yield events.SubagentStarted(**child_envelope, at=raw.timestamp, data=events.SubagentStartedData(agent_id=child))
        return
    if ((raw.type == EventType.user_message and raw.title == "You")
            or (raw.type == EventType.session and raw.title == "Starting agent")):
        if not cursor.turn_open:
            cursor.turn_index += 1
            cursor.turn_open = True
            cursor.turn_id = None
            cursor.cancel_requested = False
        return
    if raw.type != EventType.session:
        return
    if raw.phase == "started" and raw.turn_id:
        if cursor.turn_open and cursor.turn_id == raw.turn_id:
            return
        started = EngineData.model_validate({k: v for k, v in raw.data.items() if k in {"command", "factory_wrap_up_attempt"}})
        if not cursor.turn_open or cursor.turn_id is not None:
            cursor.turn_index += 1
            cursor.cancel_requested = False
        cursor.turn_open = True
        cursor.turn_id = raw.turn_id
        opened_by = "wrap_up" if started.wrap_up_attempt else ("start_line" if cursor.turn_index == 1 else "user")
        yield events.TurnStarted(**envelope, at=raw.timestamp, data=events.TurnStartedData(
            turn_index=cursor.turn_index, opened_by=opened_by, engine_turn_id=raw.turn_id, command=started.command,
        ))
        return
    if raw.title == STOPPING_TASK:
        cursor.cancel_requested = True
        return
    if "questionId" in raw.data:
        # A question's record carries the question's own status, such as its
        # timer's "expired", never the turn's.
        return
    terminal_fields = {"status", "factory_terminal_status", "factory_tray_reply", "factory_question"}
    data = EngineData.model_validate({k: v for k, v in raw.data.items() if k in terminal_fields})
    if raw.turn_id and raw.turn_id != cursor.turn_id:
        return
    if not cursor.turn_open:
        # Existing cursors can already be past the initial prompt, from before
        # we tracked the interval between accepting input and getting a turn ID.
        if cursor.turn_index or raw.turn_id or raw.title not in {"Task interrupted", "Task stopped"}:
            return
        cursor.turn_index = 1
    status = data.terminal_status or data.status
    if raw.title == "Task interrupted" and not data.status:
        reason = "interrupted"
    elif raw.title == "Task stopped" or status == "cancelled" or (status and cursor.cancel_requested):
        reason = "interrupt"
    else:
        reason = {"completed": "stop", "failed": "failed", "interrupted": "interrupted"}.get(status)
    if reason:
        cursor.turn_open = False
        cursor.cancel_requested = False
        yield events.TurnEnded(**envelope, at=raw.timestamp, data=events.TurnEndedData(
            turn_index=cursor.turn_index, reason=reason, reply=data.tray_reply,
            question=data.question if reason == "stop" else None,
        ))
