"""Read permission outcomes and native task-notification origins from Claude Code's session transcript.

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
import re
import stat
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePath
from typing import Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, JsonValue, StrictBool, ValidationError

from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, dir_open, open_fd, opened_subdir_nofollow, read_bounded
from cowork.factory.project_extra_folders import CLAUDE_CONFIG_NAME, CLAUDE_CONFIG_VARIABLE

#: The decision lands with the tool's result, near the end of the file. A longer tail only
#: costs time inside the hook's transaction.
TAIL_BYTES = 16 * 1024 * 1024
# Claude has just appended the notification when it submits its prompt.
_MAIL_TAIL_BYTES = 256 * 1024
_ABSENT = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}
#: A subagent's id, which names its file.
_AGENT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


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


class _TaskOrigin(BaseModel):
    kind: Literal["task-notification"]
    producer: Literal["session-task"]


class _PromptMessage(BaseModel):
    role: Literal["user"]
    content: str


class _PromptRecord(BaseModel):
    type: Literal["user"]
    isSidechain: StrictBool
    sessionId: str
    promptId: str
    message: _PromptMessage


class _TaskNotification(_PromptRecord):
    promptSource: Literal["system"]
    turnOrigin: Literal["task_notification"]
    origin: _TaskOrigin


class _HumanOrigin(BaseModel):
    kind: Literal["human"]
    producer: None = None


class _HumanPrompt(_PromptRecord):
    promptSource: Literal["typed"]
    turnOrigin: Literal["human"]
    origin: _HumanOrigin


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
    """The main thread's tool calls in the transcript's tail, or a subagent's in its own file, keyed by Claude Code's
    tool_use id."""

    #: Whether the calls are a subagent's, whose lines are all side chains.
    subagent: bool = False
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


def mail_prompt_origin(
    *, path: str | None, conversation: str, prompt_id: str | None, prompt: str, config_dir: str | None = None,
) -> Literal["native", "human", "unknown"]:
    """Classify an issued mail notice only when the corresponding primary transcript entry proves its source."""
    if not prompt.startswith("<task-notification>") or not path or not conversation or not prompt_id or not O_NOFOLLOW:
        return "unknown"
    if transcript_conversation(path) != conversation:
        return "unknown"
    transcript = Path(path)
    project_folder = transcript.parent.name
    if project_folder == "..":
        return "unknown"
    try:
        # Only desktop main supplies a launch directory. Older records fall back to the sidecar's own configuration.
        config = (Path(config_dir) if config_dir is not None else
                  Path(os.environ.get(CLAUDE_CONFIG_VARIABLE) or Path.home() / CLAUDE_CONFIG_NAME).expanduser())
        if not config.is_absolute():
            return "unknown"
        trusted = config.resolve()
        if transcript.parent.parent not in (config / "projects", trusted / "projects"):
            return "unknown"
        with opened_subdir_nofollow(trusted, "projects", project_folder) as folder:
            fd = dir_open(folder, transcript.name, os.O_RDONLY | O_NONBLOCK | O_NOFOLLOW)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                    return "unknown"
                start = max(0, info.st_size - _MAIL_TAIL_BYTES)
                # Include one byte before the window to recognize a record starting exactly at its edge.
                offset = max(0, start - 1)
                os.lseek(fd, offset, os.SEEK_SET)
                data = b"".join(read_bounded(fd, info.st_size - offset))
            finally:
                os.close(fd)
    except (OSError, RuntimeError, ValueError):
        return "unknown"
    # Skip an incomplete first line when the window begins within a record.
    lines = data.split(b"\n")
    for line in reversed(lines[1:] if start else lines):
        if b'"promptSource"' not in line:
            continue
        record = _validate(_TaskNotification, line) or _validate(_HumanPrompt, line)
        if (record is not None and not record.isSidechain and record.sessionId == conversation
                and record.promptId == prompt_id and record.message.content == prompt):
            return "native" if isinstance(record, _TaskNotification) else "human"
    return "unknown"


def subagent_transcript(path: str, agent_id: str) -> str | None:
    """The file of one subagent's own calls beside the conversation's transcript at ``path``, which Claude Code keeps
    in ``<config>/projects/<folder>/<session id>/subagents/agent-<agent id>.jsonl``, or None for an id that isn't a
    plain name."""
    if transcript_conversation(path) is None or not _AGENT_ID.fullmatch(agent_id):
        return None
    return str(PurePath(path).with_suffix("") / "subagents" / f"agent-{agent_id}.jsonl")


def read_transcript_calls(path: str, *, subagent: bool = False) -> TranscriptCalls | None:
    """Parse the transcript's tail. None means there is no transcript to read. A subagent's own file
    (``subagent_transcript``) holds only its calls, each marked as a side chain.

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
    return _parse(data.split(b"\n"), subagent=subagent)


def _parse(lines: list[bytes], *, subagent: bool = False) -> TranscriptCalls:
    calls = TranscriptCalls(subagent=subagent)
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
    if attachment is not None and attachment.isSidechain == calls.subagent:
        decided = attachment.attachment
        calls.hook_decisions[decided.toolUseID] = HookDecision(decision=decided.decision, at=attachment.timestamp)


def _add_results(calls: TranscriptCalls, line: bytes) -> None:
    result = _validate(_ResultLine, line)
    if result is None or result.isSidechain != calls.subagent or isinstance(result.message.content, str):
        return
    for part in result.message.content:
        if isinstance(part, _ToolResult) and part.tool_use_id:
            calls.results[part.tool_use_id] = ToolResult(
                prompt_id=result.promptId, permission=result.permissionDecision, denial_kind=result.toolDenialKind,
                at=result.timestamp,
            )


def _add_uses(calls: TranscriptCalls, line: bytes) -> None:
    assistant = _validate(_AssistantLine, line)
    if assistant is None or assistant.isSidechain != calls.subagent or isinstance(assistant.message.content, str):
        return
    for part in assistant.message.content:
        if isinstance(part, _ToolUse):
            calls.uses[part.id] = ToolUse(name=part.name, input=part.input, at=assistant.timestamp)
