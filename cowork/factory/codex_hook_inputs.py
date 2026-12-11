"""Wire shapes of the observational command hooks of a hosted Codex CLI."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import Field, JsonValue, TypeAdapter

from cowork.factory.contract import CodexConversationIdText
from cowork.factory.hook_inputs import HookInput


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
    # Only this observational matcher belongs here. Permission decisions use MCP.
    tool_name: Literal["request_user_input"]


class AfterTool(Tool):
    hook_event_name: Literal["PostToolUse"]
    tool_input: dict[str, JsonValue]
    tool_response: JsonValue = None


class ModelRequest(CodexHookInput):
    request_id: str = Field(min_length=1, max_length=255)
    attempt_number: int = Field(ge=0)
    thread_id: CodexConversationIdText
    kind: str = Field(max_length=128)


class BeforeRequest(ModelRequest):
    hook_event_name: Literal["PreModelRequest"]


class AfterRequest(ModelRequest):
    hook_event_name: Literal["PostModelRequest"]
    status: Literal["completed", "failed", "cancelled", "canceled", "aborted"]
    error: str | None = None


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


def hook_key(*, payload: CodexHook, launch_seq: int) -> str:
    """Stable across HTTP retries. Only protocol identifiers participate, never the prompt or an answer."""
    identity = [str(launch_seq), payload.session_id, payload.hook_event_name, payload.turn_id, payload.agent_id]
    if isinstance(payload, Tool):
        identity.append(payload.tool_use_id)
    elif isinstance(payload, ModelRequest):
        identity.extend((payload.thread_id, payload.request_id, str(payload.attempt_number)))
        if isinstance(payload, AfterRequest):
            identity.append(payload.status)
    elif isinstance(payload, (SessionStart, Compact, SessionEnd)):
        # These can repeat within the same conversation. The relay marks each invocation
        # once, before either the warm or cold transport posts it.
        identity.append(payload.started_at.isoformat() if payload.started_at else None)
        match payload:
            case SessionStart():
                identity.append(payload.source)
            case Compact():
                identity.append(payload.trigger)
            case SessionEnd():
                identity.append(payload.reason)
    return "codex:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
