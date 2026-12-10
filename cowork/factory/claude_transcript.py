"""Read which answer Claude Code applied to a permission dialog from its session transcript.

Claude Code settles a dialog once: the first of its terminal and the PermissionRequest hooks
wins, and the loser's answer is dropped. Only a winning hook decision writes a
``hook_permission_decision`` attachment, and the tool's result line records the decision's
source. Hook inputs carry neither fact, so the transcript is the only witness. Its shape is
Claude Code's own; a line that doesn't parse here is skipped, so a changed shape reads as no
evidence rather than as either answer.
"""

from __future__ import annotations

import errno
import json
import os
import stat
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePath
from typing import Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, JsonValue, ValidationError

from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, open_fd, read_bounded

#: The decision lands with the tool's result, near the end of the file. A longer tail only
#: costs time inside the hook's transaction.
TAIL_BYTES = 16 * 1024 * 1024
_ABSENT = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}


class TranscriptUnreadable(Exception):
    """The transcript exists but could not be read now, so a later hook may try again."""

    def __init__(self, error: OSError):
        super().__init__(error)
        #: The failure without the path, which holds the user's working directory.
        self.reason = os.strerror(error.errno) if error.errno else type(error).__name__


class _Line(BaseModel):
    model_config = ConfigDict(extra="ignore")
    timestamp: AwareDatetime
    isSidechain: bool = False


class _HookDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["hook_permission_decision"]
    decision: Literal["allow", "deny"]
    toolUseID: str
    hookEvent: Literal["PermissionRequest"]


class _AttachmentLine(_Line):
    type: Literal["attachment"]
    attachment: _HookDecision


class PermissionDecisionRecord(BaseModel):
    """The result line's ``permissionDecision``: ``source`` is ``hook`` when a hook's decision won,
    and starts with ``user_`` when the person answered Claude Code's own dialog."""

    model_config = ConfigDict(extra="ignore")
    decision: str
    source: str


class _ToolResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["tool_result"]
    tool_use_id: str | None = None


class _OtherPart(BaseModel):
    """Any other content part: text, an image, thinking. Its body is never kept."""

    model_config = ConfigDict(extra="ignore")
    type: str


class _ResultMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: list[_ToolResult | _OtherPart] | str


class _ResultLine(_Line):
    type: Literal["user"]
    promptId: str | None = None
    permissionDecision: PermissionDecisionRecord | None = None
    toolDenialKind: str | None = None
    message: _ResultMessage


class _ToolUse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, JsonValue]


class _AssistantMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: list[_ToolUse | _OtherPart] | str


class _AssistantLine(_Line):
    type: Literal["assistant"]
    message: _AssistantMessage


@dataclass(frozen=True)
class ToolUse:
    name: str
    input: dict[str, JsonValue]
    #: When the model's call was written, before Claude Code asked about it.
    at: datetime


@dataclass(frozen=True)
class ToolResult:
    prompt_id: str | None
    permission: PermissionDecisionRecord | None
    #: ``user-rejected`` when the person chose No in Claude Code's own dialog.
    denial_kind: str | None
    #: When the call settled, after its dialog was answered.
    at: datetime


@dataclass(frozen=True)
class HookDecision:
    decision: Literal["allow", "deny"]
    at: datetime


@dataclass
class TranscriptCalls:
    """The main thread's tool calls in the transcript's tail, keyed by Claude Code's tool_use id."""

    uses: dict[str, ToolUse] = field(default_factory=dict)
    results: dict[str, ToolResult] = field(default_factory=dict)
    hook_decisions: dict[str, HookDecision] = field(default_factory=dict)


def transcript_conversation(path: str | None) -> str | None:
    """The conversation a transcript path names, or None for a path Claude Code doesn't write.

    Claude Code keeps each conversation in ``<config>/projects/<folder>/<session id>.jsonl``.
    The path arrives in a hook's input, so nothing else is opened."""
    if not path or "\x00" in path:
        return None
    pure = PurePath(path)
    if not pure.is_absolute() or pure.suffix != ".jsonl" or len(pure.parts) < 3 or pure.parent.parent.name != "projects":
        return None
    return pure.stem or None


def read_transcript_calls(path: str) -> TranscriptCalls | None:
    """Parse the transcript's tail. None means there is no transcript to read.

    Raises ``TranscriptUnreadable`` for any other failure to open or read it."""
    try:
        fd = open_fd(path, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError as error:
        if error.errno in _ABSENT:
            return None
        raise TranscriptUnreadable(error) from error
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None
        start = max(0, info.st_size - TAIL_BYTES)
        os.lseek(fd, start, os.SEEK_SET)
        data = b"".join(read_bounded(fd, info.st_size - start, chunk_size=1 << 20))
    except OSError as error:
        raise TranscriptUnreadable(error) from error
    finally:
        os.close(fd)
    # A tail that starts inside a line leaves a fragment no model accepts, and _parse skips it.
    return _parse(data.split(b"\n"))


def _parse(lines: list[bytes]) -> TranscriptCalls:
    calls = TranscriptCalls()
    for line in lines:
        # Most lines hold no tool call, so a substring test skips them before validating. A line can
        # quote another kind's marker in its text, so each kind is tried on its own. A line that
        # fails is a partial last line, one the tail cut, or a shape this release doesn't write.
        if b'"hook_permission_decision"' in line:
            _add_decision(calls, line)
        if b'"tool_result"' in line:
            _add_results(calls, line)
        if b'"tool_use"' in line:
            _add_uses(calls, line)
    return calls


_Model = TypeVar("_Model", bound=BaseModel)


def _validate(model: type[_Model], line: bytes) -> _Model | None:
    try:
        return model.model_validate_json(line)
    except ValidationError as error:
        # Node writes a string cut inside an emoji as a lone surrogate escape ("\\ud83d"), which
        # pydantic's JSON parser refuses and Python's accepts. Any other failure is no evidence.
        if not any(item["type"] == "json_invalid" for item in error.errors()):
            return None
    try:
        return model.model_validate(json.loads(line))
    except (ValueError, RecursionError):
        return None


def _add_decision(calls: TranscriptCalls, line: bytes) -> None:
    attachment = _validate(_AttachmentLine, line)
    if attachment is not None and not attachment.isSidechain:
        decided = attachment.attachment
        calls.hook_decisions[decided.toolUseID] = HookDecision(decision=decided.decision, at=attachment.timestamp)


def _add_results(calls: TranscriptCalls, line: bytes) -> None:
    result = _validate(_ResultLine, line)
    if result is None or result.isSidechain or isinstance(result.message.content, str):
        return
    for part in result.message.content:
        if isinstance(part, _ToolResult) and part.tool_use_id:
            calls.results[part.tool_use_id] = ToolResult(
                prompt_id=result.promptId, permission=result.permissionDecision, denial_kind=result.toolDenialKind,
                at=result.timestamp,
            )


def _add_uses(calls: TranscriptCalls, line: bytes) -> None:
    assistant = _validate(_AssistantLine, line)
    if assistant is None or assistant.isSidechain or isinstance(assistant.message.content, str):
        return
    for part in assistant.message.content:
        if isinstance(part, _ToolUse):
            calls.uses[part.id] = ToolUse(name=part.name, input=part.input, at=assistant.timestamp)
