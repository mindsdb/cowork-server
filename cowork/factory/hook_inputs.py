"""Claude Code's command-hook input, before the adapter maps it to events.

Only the fields used by Factory cross into the adapter. A harness upgrade can
add fields to any event without changing its interpretation here.
"""

import hashlib
import json
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, ValidatorFunctionWrapHandler,
    field_validator,
)


class HookInput(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    # This is the harness conversation ID. The hooks token supplies Cowork's
    # session identity even when /clear or /resume changes this field.
    session_id: str
    #: Where Claude Code keeps this conversation (cowork.factory.claude_transcript).
    transcript_path: str | None = None
    cwd: str | None = None
    permission_mode: str | None = None
    prompt_id: str | None = None
    agent_id: str | None = None
    agent_type: str | None = None
    #: When the hook's shim process started, on desktop main's clock, which
    #: is the sidecar's machine clock: the native relay client's own start,
    #: which it passes to the warm relay and the cold fallback alike. Claude
    #: Code sends no such field: the relay adds it to every hook it posts.
    #: Claude Code runs a prompt's UserPromptSubmit at its Enter, so this
    #: places the prompt before a take-back key or a restore whose report
    #: lands first (``tray_joins``).
    started_at: AwareDatetime | None = None

    @field_validator("started_at", mode="before")
    @classmethod
    def _started_at_or_none(cls, value: object) -> datetime | None:
        """An ISO 8601 time with its offset, as the relay sends it. Any other
        value reads as unknown, so a relay's bad value never costs the
        sidecar the hook itself."""
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                return None
        return value if isinstance(value, datetime) and value.tzinfo is not None else None


class SessionStart(HookInput):
    hook_event_name: Literal["SessionStart"]
    source: str
    model: str | None = None
    session_title: str | None = None


class UserPromptSubmit(HookInput):
    """Claude Code 2.1.337 sends no field that tells a prompt the user typed
    from a queued prompt, a task notification or a ``/loop`` fire: the
    payload carries the same keys for each. A prompt submitted while a turn
    runs carries that running turn's ``prompt_id``."""

    hook_event_name: Literal["UserPromptSubmit"]
    prompt: str


class ToolHook(HookInput):
    tool_name: str
    tool_input: dict[str, JsonValue]


class PermissionRequest(ToolHook):
    tool_use_id: str | None = None
    hook_event_name: Literal["PermissionRequest"]
    #: Absent for AskUserQuestion, ExitPlanMode and an ask plan mode forced, and empty for an MCP tool whose
    #: server marks it ``requiresUserInteraction`` (Claude Code 2.1.337).
    permission_suggestions: list[dict[str, JsonValue]] | None = None
    #: The agent's model, such as ``claude-opus-5-5``. Claude Code 2.1.348 offers auto mode only to some models.
    model: str | None = None


class PostToolUse(ToolHook):
    hook_event_name: Literal["PostToolUse"]
    tool_use_id: str
    tool_response: JsonValue = None


class PostToolUseFailure(ToolHook):
    hook_event_name: Literal["PostToolUseFailure"]
    tool_use_id: str
    error: str
    is_interrupt: bool = False


class Notification(HookInput):
    hook_event_name: Literal["Notification"]
    message: str
    notification_type: str
    elicitation_id: str | None = None
    title: str | None = None


class StopInput(HookInput):
    stop_hook_active: bool = False
    last_assistant_message: str | None = None
    background_tasks: list[dict[str, JsonValue]] = Field(default_factory=list)
    session_crons: list[dict[str, JsonValue]] = Field(default_factory=list)


class HookEffort(BaseModel):
    """Claude Code's ``effort`` input field: the level in force when the hook
    ran, a skill's or a one-turn ``ultrathink`` level included."""

    model_config = ConfigDict(extra="ignore", strict=True)

    level: str


class Stop(StopInput):
    hook_event_name: Literal["Stop"]
    #: Present on models with effort. A SubagentStop's level is its subagent's, so only Stop reads it.
    effort: HookEffort | None = None

    @field_validator("effort", mode="wrap")
    @classmethod
    def _an_unknown_effort_shape_reads_as_none(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> HookEffort | None:
        # The Stop's turn end matters more than its effort, so another shape never refuses the hook.
        try:
            return handler(value)
        except ValidationError:
            return None


class StopFailure(HookInput):
    hook_event_name: Literal["StopFailure"]
    error: str
    error_details: str | None = None
    last_assistant_message: str | None = None


class Interrupt(HookInput):
    """Claude Code's report that an aborted turn ended, which fires no Stop.
    ``prompt_id`` is the stopped turn's. ``reason`` is ``stop`` for a
    running turn, ``permission_denied`` for an Esc that rejected a dialog's
    tool, ``rewind`` or ``other``."""

    hook_event_name: Literal["Interrupt"]
    reason: str | None = None
    #: Who Claude Code 2.1.337 pins the abort on: ``user`` for the user's Esc
    #: or Ctrl+C, a dialog's Esc, a rewind and a client's stop, and
    #: ``session`` or ``system`` for an abort it pins on neither.
    source: str | None = None
    #: ``terminal`` or ``client`` in 2.1.337, or missing.
    via: str | None = None


class SubagentStart(HookInput):
    hook_event_name: Literal["SubagentStart"]
    agent_id: str
    agent_type: str


class SubagentStop(StopInput):
    hook_event_name: Literal["SubagentStop"]
    agent_id: str
    agent_type: str


class PreCompact(HookInput):
    hook_event_name: Literal["PreCompact"]
    trigger: str
    custom_instructions: str | None = None


class PostCompact(HookInput):
    hook_event_name: Literal["PostCompact"]
    trigger: str
    compact_summary: str | None = None


class SessionEnd(HookInput):
    hook_event_name: Literal["SessionEnd"]
    reason: str


class Elicitation(HookInput):
    hook_event_name: Literal["Elicitation"]
    mcp_server_name: str
    message: str
    mode: str | None = None
    url: str | None = None
    elicitation_id: str | None = None
    requested_schema: dict[str, JsonValue] | None = None


class PostModelSwitch(HookInput):
    hook_event_name: Literal["PostModelSwitch"]
    from_model: str
    to_model: str
    requested_model: str | None = None
    source: str


ClaudeHook = Annotated[
    SessionStart | UserPromptSubmit | PermissionRequest | PostToolUse | PostToolUseFailure
    | Notification | Stop | StopFailure | Interrupt | SubagentStart | SubagentStop | PreCompact
    | PostCompact | SessionEnd | Elicitation | PostModelSwitch,
    Field(discriminator="hook_event_name"),
]

HOOK_INPUT = TypeAdapter(ClaudeHook)


def source_event_id(payload: ClaudeHook) -> str | None:
    if isinstance(payload, (PostToolUse, PostToolUseFailure)):
        return payload.tool_use_id
    if isinstance(payload, PreCompact) and payload.started_at is not None:
        # The relay stamps each invocation before transport retries. A retry after Cancel still belongs to the old card.
        return f"compact:{payload.started_at.isoformat()}"
    if isinstance(payload, Elicitation):
        return payload.elicitation_id
    return None


def tool_key(name: str, fields: dict[str, JsonValue]) -> str:
    """The digest that binds a tool's permission ask to the hook that reports the same call: Claude Code's
    (``cowork.factory.claude_permission_asks``) and a Codex tab's (``codex_hook_inputs.permission_match_key``)."""
    # The native question dialog adds answers and other fields after the
    # opening. Its original questions survive every observation, and the
    # user's answer stays private. ExitPlanMode's hook input carries the plan,
    # which its transcript call leaves out, so its name alone keys it.
    if name == "AskUserQuestion":
        fields = {"questions": fields.get("questions")}
    elif name == "ExitPlanMode":
        fields = {}
    canonical = json.dumps([name, fields], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()
