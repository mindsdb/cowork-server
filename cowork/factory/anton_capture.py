"""The parts of an Anton turn's stream frames that Factory records.

``capture_frame`` turns one frame the turn's buffer wrote into one of these
models, or None for a frame Factory has no use for. The models keep only what
an agent row, an ask or a tool count needs. A typed answer's text never
leaves the frame: ``AntonAskAnswered`` keeps its length alone, and a tool's
result keeps only whether it worked.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from cowork.factory.reply_waits import ReplyQuestion, last_question
from cowork.schemas.responses import AskUserQuestion, Role

#: The thought roles that start a tool call, by the tool family they name.
TOOL_START_ROLES = frozenset({"thought.scratchpad.start", "thought.memorize.start", "thought.recall.start"})
#: The thought roles that end a tool call's input.
TOOL_END_ROLES = frozenset({"thought.scratchpad.end", "thought.memorize.end", "thought.recall.end"})
#: The thought role of a generic tool's start and its end alike.
GENERIC_TOOL_ROLE = "thought.progress"
COMPACTED_ROLE = "thought.context_compacted"
#: A scratchpad call's result, which carries the cell's status.
SCRATCHPAD_RESULT_ROLE = Role.thought_scratchpad_result.value
#: The end of a tool call that streamed progress lines, which carries the tool's ``ok``.
TOOL_CALL_END_ROLE = Role.thought_tool_call_end.value
#: Anton's phase that ends a tool call its turn loop ran, with the tool's
#: ``ok``. For a call that streamed no progress the formatter sends it as a
#: plain progress line under this phase (``format_responses_stream``).
TOOL_DONE_PHASE = "tool_done"
#: The stream event types ``capture_frame`` reads; the turn's other frames never reach it.
CAPTURED_FRAME_TYPES = frozenset({
    "response.created", "response.in_progress", "response.ask_user", "response.ask_user_answered",
    "response.completed", "response.failed",
})
#: Anton's tool that asks the person a question in the chat.
ASK_USER_TOOL = "ask_user"
#: The tool Anton's turn loop runs in its interactive branch for every call,
#: and the tool and action it runs there for a call that asks for that action
#: (``ChatSession.turn_stream``). That branch ends a call with no ``tool_done``.
_INTERACTIVE_TOOL = "connect_new_datasource"
_INTERACTIVE_ACTION_TOOL, _INTERACTIVE_ACTION = "publish_or_preview", "publish"
#: The longest tool name a frame's ``content`` gives that Factory keeps.
_TOOL_NAME_CHARS = 200


class _Frame(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class AntonCreated(_Frame):
    """``response.created``, with the harness label the responses handler adds to it."""

    harness: str | None = None


class AntonThought(_Frame):
    """A ``response.in_progress`` frame that starts or ends a tool call's input.

    ``label`` is the frame's ``content`` cut to a tool name's length: the
    start's tool name, or the first characters of the end's input, which
    Factory never stores. ``content`` is a generic tool's whole frame
    content, held in memory only so the writer can read which question an
    ``ask_user`` call asked (``ask_user_input``) and whether Anton runs the
    call in its interactive branch (``ends_without_tool_done``); no dump or
    repr shows it.
    """

    role: str
    tool_use_id: str = Field(min_length=1)
    label: str = ""
    content: str = Field(default="", repr=False, exclude=True)


class AntonToolOutcome(_Frame):
    """How a tool call went: a scratchpad call's result, from its status, or
    a tool's ``tool_done``, from its ``ok``. The result's content is not kept."""

    tool_use_id: str = Field(min_length=1)
    success: bool


class AntonCompacted(_Frame):
    """Anton compacted the conversation's context."""


class AskUserInput(_Frame):
    """What pairs an ``ask_user`` call with the question it published: the
    question and its options' values, stripped as Anton strips them when it
    builds the question (``build_ask_request``)."""

    question: str
    values: tuple[str, ...]


def ask_user_input(*, content: str) -> AskUserInput | None:
    """The question and option values of an ``ask_user`` call's JSON input,
    or None for an input no question can come from: cut, malformed, or of
    another shape."""
    try:
        raw = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    question, options = raw.get("question"), raw.get("options")
    if not isinstance(question, str) or not isinstance(options, list):
        return None
    values = [option.get("value") if isinstance(option, dict) else None for option in options]
    if not all(isinstance(value, str) for value in values):
        return None
    return AskUserInput(question=question.strip(), values=tuple(value.strip() for value in values))


def ends_without_tool_done(*, name: str, content: str) -> bool:
    """Whether Anton's turn loop runs a call of tool ``name`` with JSON input
    ``content`` in its interactive branch, which ends the call with no
    ``tool_done``: every ``connect_new_datasource`` call, and a
    ``publish_or_preview`` call whose action is ``publish``. Every other call
    the loop dispatches or refuses sends a scratchpad result or a
    ``tool_done`` when it finishes."""
    if name == _INTERACTIVE_TOOL:
        return True
    if name != _INTERACTIVE_ACTION_TOOL:
        return False
    try:
        raw = json.loads(content)
    except (ValueError, RecursionError):
        # Anton refuses a call whose input doesn't parse, with a failing tool_done.
        return False
    return isinstance(raw, dict) and raw.get("action") == _INTERACTIVE_ACTION


class AntonAskUser(AskUserQuestion):
    """``response.ask_user``: a question the turn waits on, read through the
    model the stream formatter writes it from."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    @field_validator("question_id")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value:
            raise ValueError("a question has an id")
        return value

    @field_validator("timeout_s")
    @classmethod
    def _positive(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("a question's timeout is positive")
        return value

    def asked(self) -> AskUserInput:
        """The ``ask_user`` input this question comes from, when the model asked it."""
        return AskUserInput(question=self.prompt, values=tuple(option.value for option in self.options))


class AntonAskAnswered(_Frame):
    """``response.ask_user_answered``: how the question closed.

    The frame's typed ``text`` becomes ``answer_chars``, its length, before
    the model is built, so no instance ever holds the answer's text.
    """

    question_id: str = Field(min_length=1)
    status: str
    values: list[str] = Field(default_factory=list)
    answer_chars: int | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _keep_only_the_length(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        kept = {key: item for key, item in value.items() if key not in {"text", "answer_chars"}}
        text = value.get("text")
        kept["answer_chars"] = len(text) if isinstance(text, str) and text else None
        return kept


class AntonEnded(_Frame):
    """``response.completed`` or ``response.failed``; a failure names its code."""

    failed: bool
    code: str | None = None
    reply: str | None = None
    question: ReplyQuestion | None = None


AntonCapture = (AntonCreated | AntonThought | AntonToolOutcome | AntonCompacted | AntonAskUser | AntonAskAnswered
                | AntonEnded)


def _thought(*, data: dict[str, Any]) -> AntonThought | AntonToolOutcome | AntonCompacted | None:
    role = data.get("thought_role")
    if role == COMPACTED_ROLE:
        return AntonCompacted()
    if role == SCRATCHPAD_RESULT_ROLE:
        return AntonToolOutcome(tool_use_id=data.get("tool_use_id"), success=data.get("cell_status") == "ok")
    if role == TOOL_CALL_END_ROLE or (role == GENERIC_TOOL_ROLE and data.get("phase") == TOOL_DONE_PHASE):
        # A handler that gave no verdict reads as a success, as the chat shows it.
        return AntonToolOutcome(tool_use_id=data.get("tool_use_id"), success=data.get("ok") is not False)
    tool_role = role in TOOL_START_ROLES or role in TOOL_END_ROLES
    # A generic tool's start and end carry no phase and no subtype, which
    # tells them from Anton's progress lines and its reasoning text.
    generic = role == GENERIC_TOOL_ROLE and "phase" not in data and "subtype" not in data
    if not (tool_role or generic):
        return None
    content = data.get("content") if isinstance(data.get("content"), str) else ""
    return AntonThought(role=role, tool_use_id=data.get("tool_use_id"), label=content[:_TOOL_NAME_CHARS],
                        content=content if generic else "")


def capture_frame(*, event_type: str, data: dict[str, Any], tray_input: bool = False) -> AntonCapture | None:
    """The model of one frame, or None for a frame Factory ignores or cannot read."""
    try:
        if event_type == "response.created":
            return AntonCreated.model_validate(data)
        if event_type == "response.in_progress":
            return _thought(data=data)
        if event_type == "response.ask_user":
            return AntonAskUser.model_validate(data)
        if event_type == "response.ask_user_answered":
            return AntonAskAnswered.model_validate(data)
        if event_type == "response.completed":
            reply = question = None
            if data.get("response"):
                from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS, redact_text
                from cowork.schemas.responses import Response

                response = Response.model_validate(data["response"])
                text = "".join(part.text for item in response.output if item.role == "assistant"
                               for part in item.content if part.type == "output_text")
                question = last_question(text)
                if tray_input:
                    reply = redact_text(text)[:MAX_SANITIZED_STRING_CHARS] or None
            return AntonEnded(failed=False, reply=reply, question=question)
        if event_type == "response.failed":
            code = data.get("code")
            return AntonEnded(failed=True, code=code if isinstance(code, str) and code else None)
    except ValidationError:
        return None
    return None
