import time
from typing import Annotated, Any, Literal
import uuid
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator, model_serializer, model_validator

from cowork.schemas.connectors import DisabledConnection
from cowork.schemas.figure_sources import FigureSources


class Role(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"
    # Thought events (tool activity visible to client).
    # These are specific to the Anton harness at the moment.
    thought_scratchpad_start = "thought.scratchpad.start"
    thought_scratchpad_progress = "thought.scratchpad.progress"
    thought_scratchpad_result = "thought.scratchpad.result"
    thought_scratchpad_end = "thought.scratchpad.end"
    thought_memorize_start = "thought.memorize.start"
    thought_memorize_end = "thought.memorize.end"
    thought_recall_start = "thought.recall.start"
    thought_recall_end = "thought.recall.end"
    thought_progress = "thought.progress"
    thought_context_compacted = "thought.context_compacted"
    # General tool call events (relevant to other harnesses).
    thought_tool_call_start = "thought.tool_call.start"
    thought_tool_call_progress = "thought.tool_call.progress"
    thought_tool_call_end = "thought.tool_call.end"
    # A tool's message to the user, rendered as an agent message between steps.
    thought_tool_call_message = "thought.tool_call.message"
    # A tool's result the UI renders itself: generate_image's, shown inline.
    thought_tool_call_result = "thought.tool_call.result"


class AskUserOption(BaseModel):
    """One option of a ``response.ask_user`` question."""

    model_config = ConfigDict(frozen=True)

    value: str
    label: str
    detail: str | None = None


class AskUserQuestion(BaseModel):
    """The question a ``response.ask_user`` event carries, which the turn waits
    on. The Anton stream formatter writes the event from it, and Factory's
    capture reads the event through it (``cowork.factory.anton_capture.AntonAskUser``)."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    prompt: str
    #: An approval card's change in one line, which a scheduled run's record
    #: names when nobody approved it. Left out when empty.
    summary: str = Field(default="", exclude_if=lambda value: not value)
    select: str = "one"
    allow_custom: bool = True
    timeout_s: int | None = None
    options: list[AskUserOption] = Field(default_factory=list)


class ContentType(str, Enum):
    text = "input_text"
    file = "input_file"


class Content(BaseModel):
    type: ContentType
    text: str | None = None
    file_id: str | None = None


class Message(BaseModel):
    role: Role
    # `list[dict]` carries raw tool_use / tool_result blocks verbatim into
    # LLM history (their id/name/input would be lost if coerced into Content).
    content: dict | BaseModel | str | list[Content] | list[dict] | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @model_serializer
    def _serialize(self) -> dict[str, Any]:
        """Omit None tool fields from serialization."""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        return data


class ResponseOutputContent(BaseModel):
    # TODO: There are some other types that have not been included here. Are they needed?
    type: str = "output_text"
    text: str


class ResponseStatus(str, Enum):
    # TODO: Are there other statuses that we are interested in?
    created = "created"
    in_progress = "in_progress"
    completed = "completed"
    # Answered, but the turn stopped early (a limit or another hand-back).
    incomplete = "incomplete"


class IncompleteDetails(BaseModel):
    # A str, not a Literal: a new hand-back in anton must not break the final frame.
    reason: str = Field(
        description=(
            "Why the turn stopped before it finished (anton's `ended_by`): "
            "`spend_ceiling` (the token budget), `round_cap` (the step limit), "
            "`handback_budget` (automatic continuations ran out), "
            "`handback_verifier_failure` (the completion check returned no verdict), "
            "`handback_stuck` (the completion check judged the task stuck), "
            "`time_limit` (the task's time limit, after Stop here or no answer), "
            "`retry_exhausted` (repeated errors), `content_filter` (the model "
            "provider's content filter blocked a reply), `task_refused` (the task was declined), "
            "`partial_refusal` (part of the task was delivered and the rest declined) or `question_unanswered` "
            "(a question was left unanswered). Treat any other "
            "value as a stop for an unlisted reason."
        ),
    )


class ResponseOutput(BaseModel):
    type: str = "message"
    id: str  # The ID here should be the same as the Message stored in the database.
    status: ResponseStatus
    role: str = Role.assistant.value
    content: list[ResponseOutputContent]
    # The figures in the answer and the steps they came from, on a
    # non-streaming response. A stream carries them as its
    # response.figure_sources event instead. Left out when None.
    figure_sources: FigureSources | None = Field(default=None, exclude_if=lambda value: value is None)


class Response(BaseModel):
    # TODO: Should we look at storing the response ID in the database?
    # This is to allow previous_response_id chains.
    id: str = Field(default_factory=lambda: f"resp-{uuid.uuid4()}")
    object: str = "response"
    created_at: int = Field(default_factory=lambda: int(time.time()))
    status: ResponseStatus
    error: str | None = None
    # Always present, null unless status is incomplete — as in OpenAI's schema.
    incomplete_details: IncompleteDetails | None = None
    model: str | None = None  # The model can be set to None here because of the reasons mentioned in the request schema.
    output: list[ResponseOutput] = Field(default_factory=list)
    # TODO: There are some other that have not been included here. Are they needed?


class StreamingResponseEvent(str, Enum):
    created = "response.created"
    in_progress = "response.in_progress"
    output_text_delta = "response.output_text.delta"
    completed = "response.completed"


class ResponseDelta(BaseModel):
    item_id: str
    type: str = StreamingResponseEvent.output_text_delta.value
    delta: str


class StreamingResponse(BaseModel):
    type: StreamingResponseEvent
    sequence_number: int
    response: Response | ResponseDelta


# A per-conversation pick a turn can save or reset (ResponsesRequest.reset_picks).
TurnPick = Literal["model", "reasoning_effort"]


class DocViewSelection(BaseModel):
    blockIds: list[Annotated[str, StringConstraints(max_length=40)]] = Field(default_factory=list, max_length=200)
    quote: str | None = Field(default=None, max_length=4000)


class DocViewContext(BaseModel):
    """The doc beside the chat. Data about the view, never instructions."""

    artifactId: str = Field(max_length=64)
    projectId: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=300)
    tab: str | None = Field(default=None, max_length=64)
    tabTitle: str | None = Field(default=None, max_length=300)
    rev: int | None = None
    mode: Literal["view", "edit"] | None = None
    selection: DocViewSelection | None = None
    # Words the person asked the agent to act on from the doc ("Edit with agent").
    request: str | None = Field(default=None, max_length=4000)


class ResponsesRequest(BaseModel):
    input: str | list[Message] | None = Field(
        default=None, description="Input for the responses request, either a string or a list of messages"
    )
    # TODO: The OpenAI API also supports a conversation object?
    conversation: str | None = Field(
        default=None,
        description="Conversation ID for the responses request, if not provided, a new conversation will be created",
    )
    project: str | None = Field(
        default=None,
        description="Project name for a new conversation",
    )
    project_id: UUID | None = Field(
        default=None,
        description="Project ID for a new conversation",
    )
    # In OpenAI's Responses API, the model is required; here it is optional.
    # When set (the composer's per-conversation model pick), it overrides the
    # account-wide planning/coding/router model settings for this turn only
    # (see AntonHarness._apply_model_override). The turn also saves it as the
    # conversation's Conversation.model (ConversationService.record_turn_picks),
    # so a reopened task comes back on the latest pick. When omitted, the
    # account-wide user settings govern as before, and the saved pick stays
    # unless `reset_picks` names it.
    model: str | None = Field(
        default=None,
        description="Model name for the chat completion request"
    )
    # The composer's per-task reasoning-effort pick — mirrors `model` above.
    # Overrides the account-wide planning/coding reasoning-effort settings for
    # THIS turn only (see providers.build_llm_client's effort_override param).
    # When set, the turn saves it as Conversation.reasoning_effort, and when
    # omitted the saved pick stays unless `reset_picks` names it, same as
    # `model`. Not validated against the model's advertised effort
    # levels here — the client only offers levels the picked model supports
    # (settings.modelEfforts), and an invalid pair is rejected reactively by
    # the provider/gateway, same as an invalid model name.
    reasoning_effort: str | None = Field(
        default=None,
        description="Reasoning effort level for the chat completion request",
    )
    # The picks this turn sends back to the default: "model" for Model Router
    # or the operator's default model, "reasoning_effort" for the default
    # effort. An omitted pick keeps the conversation's saved one, since Cowork
    # also sends no model for a pinned model its picker no longer offers, such
    # as one the wallet locks, and that pin must come back after a top-up. A
    # reset clears the saved pick instead (record_turn_picks), so a reopened
    # task comes back on the default the user went back to. A model or effort
    # the turn sends wins over its own reset, since the turn runs on it.
    reset_picks: list[TurnPick] = Field(
        default_factory=list,
        description="Picks this turn returns to the default, clearing the conversation's saved model or reasoning effort",
    )
    # The composer's per-task harness pick (Coding Mode). Overrides the
    # account-wide `harness` setting for THIS conversation only — mirrors
    # `model` above. Silently ignored (falls back to the account default) if
    # it doesn't name a harness this account currently has registered/
    # available (see ResponsesHandler.handle); an invalid transient value
    # (e.g. a stale client cache after a harness is removed) must never
    # fail the turn. Persisted onto the new conversation's Conversation.harness
    # so a reopened task remembers the pick, same as `model`.
    harness: str | None = Field(
        default=None,
        description="Harness name for this conversation, overriding the account default",
    )
    stream: bool | None = Field(
        default=False,
        description="Whether the chat completion request is streaming or not",
    )
    cancel_on_disconnect: StrictBool = Field(
        default=False,
        description="Cancel this streaming turn if its originating HTTP client disconnects. Reconnected tails do not own the turn.",
    )

    # A scripted caller's opt-out, such as a scored evaluation run: "off" runs
    # this question as MEMORY_ENABLED=false runs every turn, so it reads no
    # learned memory and learns nothing, while other questions keep memory.
    # ResponsesHandler.handle refuses it where memory off still reads stored
    # memory.
    memory: Literal["on", "off"] = Field(
        default="on",
        description=(
            '"off" keeps this question from reading learned memory or learning any; '
            "the operator's managed rules still apply. "
            '"on", the default, follows the deployment\'s memory setting and never turns memory on.'
        ),
    )

    # One task's opt-out of the agent's browser: the composer's Browser
    # switch. "off" runs this turn as browser_enabled=false does: no browser
    # tool, and on the web no scope call that would start the browser.
    browser: Literal["on", "off"] = Field(
        default="on",
        description=(
            '"off" runs this turn without the shared browser. '
            '"on", the default, follows the user\'s browser setting and never turns the browser on.'
        ),
    )

    # Talk to your Mac (ENG-5748): the floating widget's turns say true. Only
    # such a turn may get the agent's `computer` tool, and only while the
    # person's computer_control_enabled is on, the desktop app registered its
    # bridge and the account is not under zero data retention
    # (cowork.services.computer). False, the default, runs the turn as
    # computer_control_enabled=false does, whatever the setting says.
    computer: StrictBool = Field(
        default=False,
        description=(
            "true lets this turn control the user's computer through the desktop app's bridge, "
            "where the user turned computer control on. false, the default, never does."
        ),
    )

    @model_validator(mode="after")
    def disconnect_requires_streaming(self) -> "ResponsesRequest":
        if self.cancel_on_disconnect and self.stream is not True:
            raise ValueError("cancel_on_disconnect requires stream=true")
        return self

    # TODO(migration): Per MIGRATION.md, attachment_ids should be removed.
    # The client should instead send input_file content blocks in the input
    # field (the handler already supports this path). This field is a compat
    # bridge for the current client which uploads via /v1/attachments/.
    attachment_ids: list[str] | None = Field(
        default=None,
        description="IDs of uploaded attachments (images, files) to include with this message",
    )
    disabled_connections: list[DisabledConnection] | None = Field(
        default=None,
        description="Connections to exclude from this turn (client sends on every request)",
    )
    # What the person has open beside the chat when they send: the doc, its tab,
    # and the blocks or words they selected. Handed to the agent as a
    # <doc-view-context> block ahead of their message, so "this" and "here"
    # resolve; never persisted as part of what they typed.
    doc_context: DocViewContext | None = Field(
        default=None,
        description="The doc open beside the chat, and the person's selection in it",
    )
    # Off unless the client says so: an app whose renderer predates docs would
    # get docs from the agent it has no way to show. doc_context and
    # output="doc" come only from a client that shows them, so they imply it.
    docs: bool = Field(
        default=False,
        description="The client shows docs, so the agent may write them",
    )
    # Where the message came from, when not typed (ENG-5766): "voice" for a
    # request a voice call handed to the agent. Stored on the user message and
    # returned with it (``origin``), so the chat can leave it out. Any other
    # value is dropped, as if none were sent.
    origin: Literal["voice"] | None = Field(
        default=None,
        description='"voice": a request a voice call handed to the agent. Anything else is ignored.',
    )

    @field_validator("origin", mode="before")
    @classmethod
    def _known_origin_only(cls, value: Any) -> str | None:
        return value if value == "voice" else None

    # What this client can show beyond the stream every client reads, so the
    # server sends it only to clients that do. "web_sources": the client shows
    # the turn's search results (`response.web_sources`) and the answer's [n]
    # citations; without it the server strips those markers and sends no such
    # event (cowork.handlers.fast_search). Unknown entries are ignored, so a
    # newer client never fails on an older server or the other way round.
    client_features: list[str] = Field(
        default_factory=list,
        max_length=32,
        description='Features this client shows, such as "web_sources". Unknown ones are ignored.',
    )

    # The composer's Output choice: "doc" asks for the answer as a doc.
    output: Literal["doc"] | None = Field(
        default=None,
        description='"doc": answer this message by writing a doc rather than in chat',
    )
    # Generic observability pass-through. Whatever a caller puts here is
    # forwarded verbatim to the harness → LLM router → Langfuse trace, so new
    # eval / telemetry use-cases can attach data without changing this server or
    # the harness. `trace_tags` become Langfuse trace tags (indexed, filterable
    # — e.g. an eval run id); `trace_metadata` becomes free-form trace metadata.
    # Both are optional and ignored by harnesses that don't emit traces.
    trace_tags: list[str] | None = Field(
        default=None,
        description="Tags to attach to this turn's LLM trace (e.g. an eval run id).",
    )
    trace_metadata: dict[str, str] | None = Field(
        default=None,
        description="Arbitrary key/value metadata to attach to this turn's LLM trace.",
    )
