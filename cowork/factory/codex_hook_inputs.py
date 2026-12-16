"""Wire shapes of the observational command hooks of a hosted Codex CLI."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, field_validator

from cowork.factory.contract import CodexConversationIdText
from cowork.factory.hook_inputs import HookInput, tool_key
from cowork.factory.measurement_contracts import Count, Tokens


class CodexHookInput(HookInput):
    session_id: CodexConversationIdText
    model: str | None = None
    turn_id: str | None = Field(default=None, max_length=255)


class SessionStart(CodexHookInput):
    hook_event_name: Literal["SessionStart"]
    source: str


class Prompt(CodexHookInput):
    hook_event_name: Literal["UserPromptSubmit"]
    prompt: str
    turn_id: str = Field(min_length=1, max_length=255)


class Tool(CodexHookInput):
    tool_name: str
    tool_use_id: str = Field(min_length=1, max_length=512)


class BeforeTool(Tool):
    hook_event_name: Literal["PreToolUse"]
    # Only this observational matcher belongs here. Permission decisions use MCP. Mirrored in cowork's
    # src/shared/factory-contract.ts (``CODEX_QUESTION_TOOL``), the tab's one PreToolUse matcher. The sidecar opens
    # the Plan question with this name as its summary (``codex_hook_adapter._open_question``), which the desktop reads.
    tool_name: Literal["request_user_input"]


class AfterTool(Tool):
    hook_event_name: Literal["PostToolUse"]
    tool_input: dict[str, JsonValue]
    tool_response: JsonValue = None

    @field_validator("tool_input", mode="before")
    @classmethod
    def _object_input(cls, value: JsonValue) -> JsonValue:
        """Codex's schema lets a tool's input be any JSON value. Every recorded
        0.173.0 tool sent an object; any other value is kept under ``input``,
        so an unexpected shape never costs the hook its event."""
        return value if isinstance(value, dict) else {"input": value}


class ModelRequest(CodexHookInput):
    request_id: str = Field(min_length=1, max_length=255)
    attempt_number: int = Field(ge=0)
    thread_id: CodexConversationIdText
    kind: str = Field(max_length=128)


class BeforeRequest(ModelRequest):
    hook_event_name: Literal["PreModelRequest"]


class CodexUsage(BaseModel):
    """Codex's reported input and output each include their component counts."""

    model_config = ConfigDict(strict=True, frozen=True)

    input_tokens: Count
    cached_input_tokens: Count = 0
    cache_write_input_tokens: Count = 0
    output_tokens: Count
    reasoning_output_tokens: Count = 0

    def tokens(self) -> Tokens:
        return Tokens(
            input_uncached=max(0, self.input_tokens - self.cached_input_tokens - self.cache_write_input_tokens),
            cache_read=self.cached_input_tokens, cache_write_unsplit=self.cache_write_input_tokens,
            output=self.output_tokens, reasoning_output=self.reasoning_output_tokens,
        )

    def matching_key(self) -> str:
        # Keep the original input for matching even if the cache counts exhaust it.
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class AfterRequest(ModelRequest):
    hook_event_name: Literal["PostModelRequest"]
    #: ``completed``, ``failed`` or ``cancelled`` on 0.173.0. The adapter maps
    #: only the first two, so a status it doesn't know stores no event.
    status: str
    error: str | None = None
    token_usage: CodexUsage | None = None

    @field_validator("token_usage", mode="before")
    @classmethod
    def _usage(cls, value: object) -> CodexUsage | None:
        if value is None:
            return None
        try:
            usage = CodexUsage.model_validate(value)
            usage.tokens()
            return usage
        except ValidationError:
            # Malformed usage does not suppress the hook's existing state observation.
            return None


class Compact(CodexHookInput):
    hook_event_name: Literal["PreCompact"]
    trigger: str


class Subagent(CodexHookInput):
    hook_event_name: Literal["SubagentStart"]
    agent_id: str
    agent_type: str | None = None


class Stop(CodexHookInput):
    hook_event_name: Literal["Stop"]
    last_assistant_message: str | None = None
    #: Whether a Stop hook that blocked already continued this turn.
    stop_hook_active: bool | None = None


class Interrupt(CodexHookInput):
    hook_event_name: Literal["Interrupt"]


class SessionEnd(CodexHookInput):
    hook_event_name: Literal["SessionEnd"]
    reason: str


CodexHook = Annotated[
    SessionStart | Prompt | BeforeTool | AfterTool | BeforeRequest | AfterRequest | Compact | Subagent
    | Stop | Interrupt | SessionEnd,
    Field(discriminator="hook_event_name"),
]
CODEX_HOOK_INPUT = TypeAdapter(CodexHook)


def _key(identity: Sequence[str | bool | None]) -> str:
    return "codex:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def permission_match_key(tool_name: str, tool_input: Mapping[str, JsonValue]) -> str:
    """The digest that binds a Codex tab's permission ask to the PostToolUse of the call it asked about, kept as the
    ask's ``HookMatch.input``. Codex 0.173.0's PermissionRequest for a shell call adds the model's ``description``,
    which the call's PostToolUse lacks, so ``Bash`` keys on its command alone. Every other tool, an MCP tool
    included, sends both hooks the same input, so it keys on the whole input."""
    return tool_key(tool_name, {"command": tool_input.get("command")} if tool_name == "Bash" else dict(tool_input))


def question_ask_id(*, payload: Tool, launch_seq: int) -> str:
    """The id of the ask a ``request_user_input`` call opens. The call's PreToolUse and its PostToolUse carry the same
    ``tool_use_id``, so either hook, and a retry of either, names the same ask. It is a plain id, as the permission
    asks' ``codex-permission-<sha256>`` is, so the desktop sends it in a URL as it is."""
    identity = [str(launch_seq), payload.session_id, payload.tool_use_id]
    return "codex-question-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def hook_key(*, payload: CodexHook, launch_seq: int, request_start: bool = False) -> str:
    """Stable across HTTP retries. Only protocol identifiers participate, never the prompt or an answer."""
    name = "PreModelRequest" if request_start else payload.hook_event_name
    identity = [str(launch_seq), payload.session_id, name, payload.turn_id, payload.agent_id]
    if isinstance(payload, Tool):
        identity.append(payload.tool_use_id)
    elif isinstance(payload, ModelRequest):
        identity.extend((payload.thread_id, payload.request_id, str(payload.attempt_number)))
        if isinstance(payload, AfterRequest) and not request_start:
            identity.append(payload.status)
    elif isinstance(payload, Stop):
        # A user's own Stop hook can block, and Codex then continues the same turn
        # under the same turn_id, so the continuation's Stop needs its own key. A
        # body without the relay's mark still tells the two Stops apart.
        identity.append(payload.started_at.isoformat() if payload.started_at else payload.stop_hook_active)
    elif isinstance(payload, (SessionStart, Compact, SessionEnd, Prompt)):
        # These can repeat under the same ids: a conversation's starts, compactions and ends, and
        # a turn's prompts, since Codex runs a message entered while a turn runs in that turn and
        # fires its UserPromptSubmit under the turn's id. The relay marks each invocation once,
        # before either the warm or cold transport posts it.
        identity.append(payload.started_at.isoformat() if payload.started_at else None)
        match payload:
            case SessionStart():
                identity.append(payload.source)
            case Compact():
                identity.append(payload.trigger)
            case SessionEnd():
                identity.append(payload.reason)
    return _key(identity)
