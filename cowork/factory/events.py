"""The factory's event: one typed envelope around each kind's own data.

A producer builds one of the models in ``FactoryEvent``, a union discriminated
on ``kind``, and hands it to ``cowork.factory.event_stream.append_event``. The
writer adds ``seq``, ``event_id`` and ``received_at``, stores the event as one
``factory_events`` row, and every view reads that row in ``seq`` order.

Each kind's ``data`` is its own ``BaseModel``. A kind's model changes only by
adding optional fields, and a breaking change takes a new ``schema_version``
with the old model kept to read old rows, since nothing compacts the stream.
Data models ignore fields they don't declare, so a row a newer model wrote
still reads.

The writer records a session's entry into ``failed`` or ``interrupted`` in
``data.session_state_transition``. On failure-related receipts, null means the
session did not enter either state. Older receipts have no such field.

The append runs ``sanitize`` on ``data``, which replaces the value of a key
whose name holds a secret word (``secret``, ``token``, ``password`` and the
like). It keeps a boolean or a null there, which can't carry a credential, so
a data model may name a flag ``secret``. Any other field must not have such a
name: its value, a number, object or list included, is stored as
``[redacted]``, except a count under a name ending in ``tokens`` or
``token_count``, which ``sanitize`` keeps.

The request record supplies the data for its own event kind.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, NonNegativeInt, RootModel, StringConstraints, TypeAdapter,
    model_validator,
)

from cowork.factory.ask_records import AskKind, AskOpenedData, Harness
from cowork.factory.contract import LaunchMode as LaunchMode
from cowork.factory.contract import (
    CLAUDE_MODEL_ALIASES, ClaudeTrustWaitFolder, RelaunchIntent, StopHow, claude_model_version,
)
from cowork.factory.library_contracts import PageActorKind, PageId
from cowork.factory.measurement_contracts import Effort, EventSource, RequestRecord, TurnOpener
from cowork.factory.reply_waits import ReplyQuestion
from cowork.factory.send_record_contracts import SendBox, SendRecordReason, SendRecordState
from cowork.factory.stage_steps import StageStep
from cowork.factory.tray_contracts import TrayReason, TraySendState
from cowork.factory.work_item_contracts import (
    FlowAgent, PullRequestCI, PullRequestLink, PullRequestState, SubSessionLink, TitleFrom, WorkItem, WorkItemMode,
    WorkKind,
)

#: The kinds whose event may have no session: a work item's own changes, and
#: asks no session raised, and an attempted approval with no session credential.
SESSIONLESS_KINDS = frozenset(
    {"work_item.created", "work_item.changed", "work_item.deleted", "work_item.comment_added", "ask.opened", "ask.updated",
     "ask.answered", "ask.withdrawn", "security.denied", "library.watcher_stopped"}
)


class EventData(BaseModel):
    """Base for every kind's ``data``."""

    model_config = ConfigDict(frozen=True)


class NoData(EventData):
    """The ``data`` of a kind that has nothing to add: an empty object."""


MemoryLevel = Literal["normal", "warning", "critical"]

#: Who proposed the start that launched an agent: the user, from the Start box
#: or the coordinator's start card; any other next-agent ask of the flow; a
#: coordinator's ``session_propose``, which the user's Start answered; or the
#: user, to update one Library page, from the Start box or with a hand-off's run
#: again of that agent (``cowork.factory.library_update``); or the user, from an
#: agent's page or a selection in its work (``cowork.factory.sub_sessions``).
#: A launch whose producer doesn't fill it yet writes no session record.
StartedBy = Literal["user", "flow_step", "proposal", "library_update", "sub_session"]

#: Where a start's prefilled pick came from. ``recommended`` is the harness's recommended model and effort
#: (``cowork.factory.kind_of_work.RECOMMENDED_PICKS``), below the saved default pick and above the harness's own.
#: ``previous_launch`` is the last agent’s pick when the kind has no row on that harness.
#: ``sent_back_attempt`` is the pick the attempt a Send back sent back launched on, which the next-agent ask of its
#: new attempt opens on (``cowork.factory.handoffs``). Mirrored in cowork's PREFILL_SOURCES
#: (src/shared/factory-contract.ts).
PrefillSource = Literal[
    "kind_of_work_table", "project_default", "user_default", "recommended", "harness_default", "sent_back_attempt", "previous_launch",
]

#: What opened a conversation: the session's start, or a ``/clear``, ``/resume`` or fork.
ConversationOpener = Literal["startup", "clear", "resume", "fork"]

#: What a memory proposal rests on: a quote the user typed, a lesson Anton
#: learned, or, for a repository fact, a command the agent ran.
MemoryOrigin = Literal["quoted", "learned_by_anton", "command"]

#: A harness's permission mode name, such as Claude Code's ``acceptEdits`` or
#: Code mode's ``read_only``: a letter, then up to 39 more letters, underscores
#: or hyphens. The Agents row's reducer (``cowork.factory.session_state.reduce_session``)
#: takes a mode only when the whole value matches, so a redacted or cut value
#: never becomes the row's mode.
PERMISSION_MODE_PATTERN = r"^[A-Za-z][A-Za-z_-]{0,39}$"
PermissionModeName = Annotated[str, StringConstraints(pattern=PERMISSION_MODE_PATTERN)]


class ModelEffort(EventData):
    model: str
    effort: Effort | None = None


class SuggestedModelEffort(EventData):
    """The model and effort a start's proposal suggested for its agent. A suggestion may name an effort alone."""

    #: None when the suggestion keeps the harness's own model.
    model: str | None = None
    effort: Effort | None = None


class HarnessPick(EventData):
    """One complete pick of harness, model, effort and mode."""

    harness: Harness
    #: None when the user kept the harness's own default.
    model: str | None = None
    #: Claude Code only: which Claude path runs.
    launch_mode: LaunchMode | None = None
    #: Claude Code only.
    ultracode: bool = False
    #: The work item's mode at the start. A coordinator holds no work item, so on Claude Code this is the mode its
    #: launch read (``launches.coordinator_go_pick``).
    mode: WorkItemMode
    effort: Effort | None = None

    def with_reported_model(self, *, model: str | None) -> "HarnessPick":
        """A personal Claude launch names a family. Its SessionStart can tell us which release it started."""
        if self.harness == "claude_code" and self.launch_mode == "own_login" and self.model in CLAUDE_MODEL_ALIASES:
            version = claude_model_version(model=model)
            if version is not None and version.family == self.model:
                return self.model_copy(update={"model": model})
        return self


class LaunchPick(EventData):
    """What the start offered and what it launched, written once at the start."""

    #: What the Start box or the next-agent ask opened on.
    prefill: HarnessPick
    prefill_source: PrefillSource
    #: The proposer's recommendation; None when it suggests none.
    recommended: SuggestedModelEffort | None = None
    recommended_ultracode: bool | None = None
    #: What launched, including the effective effort when the shell overrides it.
    launched: HarnessPick
    #: Which option the user or Auto accepted before launch.
    took: Literal["prefill", "recommendation", "own_pick", "auto_mode"]


class SessionLaunchingData(EventData):
    name: str
    flow_agent: FlowAgent
    stage_steps: list[StageStep] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Claude Code only: "Claude · your sign-in" or "Claude · MindsHub".
    launch_mode: LaunchMode | None = None
    model: str | None = None
    effort: Effort | None = None
    ultracode: bool = False
    mode: WorkItemMode
    #: The start's picks. A launch without them, or without ``started_by``,
    #: writes no session record and logs one warning.
    launch: LaunchPick | None = None
    started_by: StartedBy | None = None
    #: The Library page a ``library_update`` start lets this agent update. It is
    #: set exactly when ``started_by`` is ``library_update``.
    update_page_id: PageId | None = Field(default=None, exclude_if=lambda value: value is None)
    #: ``claude --version`` or ``codex --version`` at launch.
    harness_version: str | None = None
    #: 1 for a step's first run, one more for each run of the step again.
    attempt: int = Field(default=1, ge=1)
    #: The earlier session this one runs again.
    redo_of: str | None = None
    #: The session this one continues from its resume card.
    continues: str | None = None
    #: Set exactly when ``flow_agent`` is ``sub_session``: the agent the user started it from.
    sub_session: SubSessionLink | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The previous coordinator's immutable session ID on a user-approved replacement launch.
    replaces: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Hosted tabs only: whether the launcher wrote Cowork's telemetry block
    #: (``cowork``) or left it out because the user already exports telemetry
    #: (``user_exporter``). The choice only, never a variable's value or an
    #: endpoint. ``None`` from a launcher that records no choice.
    telemetry: Literal["cowork", "user_exporter"] | None = None
    #: Set on a launch that starts an agent's process again on its recorded
    #: conversation (``cowork.factory.relaunch``), which opens with no start
    #: line, so its first ``session.started`` leaves the agent idle, or at a
    #: usage limit that has not reset yet. ``start_again`` is the exception:
    #: it starts a Codex tab's agent after its trust step with its go's start
    #: line.
    relaunch: RelaunchIntent | None = Field(default=None, exclude_if=lambda value: value is None)
    # Only this send can replay an unregistered reopen whose answer was lost.
    reopen_send_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Codex tab only: the launch opened Codex's trust step, with Cowork's
    #: hook definitions and no start line. Left out of the stored data when
    #: False, so every other launch stores the keys it always did.
    trust_step: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Hosted Claude Code only: desktop main found Claude Code's first-run setup
    #: unfinished in the config folder this launch uses, so a process kept off
    #: the agent list shows that setup (``SessionTrustPendingData.prompt``).
    #: Left out of the stored data when False, as ``trust_step`` is.
    first_run_setup: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Hosted Claude Code only: the user confirmed this ``resume``, and desktop main types its prompt once the
    #: process is ready, so a Stopped agent stays Stopped until a turn starts (``session_state._launch``). Left out
    #: of the stored data when False, as ``trust_step`` is.
    prompt_follows: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The window ended the agent's process to start it again on the picks it saved (``RelaunchRequest.for_picks``).
    for_picks: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _only_a_library_update_names_its_page(self) -> SessionLaunchingData:
        if (self.started_by == "library_update") != (self.update_page_id is not None):
            raise ValueError("a library_update launch names its page, and no other launch names one")
        return self

    @model_validator(mode="after")
    def _only_a_sub_session_names_its_parent(self) -> SessionLaunchingData:
        if (self.flow_agent == "sub_session") != (self.sub_session is not None):
            raise ValueError("a sub-session's launch names its parent, and no other launch names one")
        return self


class SessionStartedData(EventData):
    cwd: str
    model: str | None = None
    #: The harness's permission mode at the start, such as Claude Code's
    #: ``default`` or Code mode's ``read_only``.
    permission_mode: str | None = None
    #: Older desktops could report a replacement process without a new session.launching event.
    legacy_restore: bool = Field(default=False, exclude_if=lambda value: not value)


class SessionTrustPendingData(EventData):
    #: Reported by the adapter after the no-hook timeout. Only settings
    #: delivered by the server can present a managed-settings approval prompt.
    #: ``first_run_setup``: the launch said Claude Code's first-run setup was
    #: unfinished (``SessionLaunchingData.first_run_setup``), which shows before
    #: the folder-trust prompt.
    prompt: Literal["workspace_trust", "server_managed_settings", "first_run_setup"] = "workspace_trust"
    #: With ``workspace_trust``, the first folder the launch's Claude Code process asks to trust, as its spawn record
    #: named it (``HostedTabSpawned.trust_folders``) and the Project's trust question showed it when the wait was
    #: stored (``claude_trust.named_wait_folders``). None when the spawn named none, as from an older desktop.
    trust_folder: ClaudeTrustWaitFolder | None = Field(default=None, exclude_if=lambda value: value is None)
    #: How many more folders that process asks to trust after ``trust_folder``.
    more_folders: NonNegativeInt = Field(default=0, exclude_if=lambda value: value == 0)
    #: Whether the Project's trust question can answer any folder that process asks to trust, as it stood when the
    #: wait was stored (``ClaudeTrustWaitFolder.answerable``), the first or a later one. Left out when false.
    answerable_any: bool = Field(default=False, exclude_if=lambda value: not value)


class ConversationStartedData(EventData):
    opened_by: ConversationOpener
    previous_harness_session_id: str | None = None


class ReasonData(EventData):
    """The ``data`` of ``conversation.ended`` and ``session.ended``."""

    reason: str


#: The ``session.ended`` reason of End agent. ``cowork.factory.session_end.end_session``
#: stores it with source ``launcher`` after the user's confirm. A hook can send
#: any reason, so every reader that counts this reason as the user's click also
#: requires ``source == "launcher"``.
END_AGENT_REASON = "end_agent"
#: The ``session.ended`` reason of the end a work item's close carries out once
#: the agent's note is in, or its wait is over (``work_item_close_ends``).
#: ``cowork.factory.session_end.end_session`` stores it with source ``launcher``
#: when desktop main ends the agent's process for the close.
CLOSE_END_REASON = "work_item_closed"
#: The launcher ends that the user's own action asked for: End agent's confirm,
#: and a work item's close. Each ends the launch for good, as End agent does.
#: Only End agent's is a click on the agent itself, which Records counts.
USER_END_REASONS = frozenset({END_AGENT_REASON, CLOSE_END_REASON})
#: The ``session.ended`` reason of a hosted process that exited.
PROCESS_EXIT_REASON = "process_exit"
#: The ``session.ended`` reason of a Codex tab's relaunch whose process exited
#: with an error before the agent came back
#: (``session_launches.never_came_back``), stored with source ``launcher``.
NOT_BACK_REASON = "not_back"
#: The ``session.ended`` reason the Anton adapter stores, with source
#: ``anton_stream``, when an Anton agent's chat was deleted
#: (``cowork.factory.anton_event_map.chat_deleted``).
CHAT_DELETED_REASON = "deleted"


class PromptSpan(EventData):
    """A character range of a prompt and where its text came from. Offsets
    count Unicode code points, as a Python ``str`` does, so a producer that
    counts UTF-16 units, as JavaScript does, converts them first."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    origin: Literal["typed", "pasted", "tray_fence", "start_line", "mail", "subagent"]


class TurnStartedData(EventData):
    turn_index: int = Field(ge=0)
    opened_by: TurnOpener
    #: The native Code engine turn. Older events and other harnesses omit it.
    engine_turn_id: str | None = Field(default=None, min_length=1)
    #: Marks a turn Code ran for a /compact. A prompt's turn omits it.
    command: Literal["compact"] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: None when the turn was seen without its prompt, as in Claude Code's agent view.
    prompt: str | None = None
    #: The Library tray's ``prompt_digest`` of the whole prompt, which the
    #: hook stores when the stream will store ``prompt`` changed by something
    #: other than redaction, as by the 8,192-character cut
    #: (``tray_joins.observe_tray_turns``). Omitted otherwise.
    prompt_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None)
    #: When the shim of the prompt's UserPromptSubmit hook started, which
    #: Claude Code runs at the prompt's Enter, before the hook reaches
    #: the sidecar (``HookInput.started_at``). The Library tray places a
    #: take-back key against the prompt by it (``tray_joins``). Omitted when
    #: the relay sent no start.
    hook_started_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    #: As stored, each span covers only characters still as the user sent them:
    #: redaction or the 8,192-character cut ends it at its first changed
    #: character, so a span never names characters of another origin.
    spans: list[PromptSpan] = Field(default_factory=list)


class BackgroundTasks(EventData):
    count: int = Field(ge=0)
    types: list[str] = Field(default_factory=list)
    #: The first task's command, or its description when it names no command, for the line that says what still runs.
    name: str | None = Field(default=None, exclude_if=lambda value: value is None)


class SessionCrons(EventData):
    count: int = Field(ge=0)
    recurring: bool


# Both stop the engine turn's outstanding asks. Only "interrupt" represents
# a user cancellation; "interrupted" records a shutdown or crash.
ENGINE_INTERRUPTION_REASONS = ("interrupt", "interrupted")

#: The harnesses whose own stream reports their turns, by that stream's event
#: source. Their turn ends name a Stop, a failure and an interruption apart.
STREAM_SOURCES: Mapping[str, EventSource] = MappingProxyType({"codex_engine": "engine", "anton": "anton_stream"})
#: The source of the events each harness that proposes memory writes for its
#: own turns and tool calls: Claude Code's hooks and the Codex engine's stream.
NATIVE_SOURCES: Mapping[str, EventSource] = MappingProxyType({"claude_code": "hook", "codex_engine": "engine"})


class TurnEndedData(EventData):
    turn_index: int = Field(ge=0)
    #: A delayed Stop closes its original turn's record without settling the current session state.
    historical: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Engine cancellation is an interrupt. Host loss and failure are
    #: distinct terminal outcomes for the engine turn.
    reason: Literal["stop", "interrupt", "unknown", "interrupted", "failed"]
    #: A Claude Code Interrupt that the user's own Esc or Ctrl+C fired in the
    #: terminal on a running turn (source ``user``, ``via`` not ``client``,
    #: reason ``stop``), not on a dialog.
    user_stop: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Whether a Claude Code Interrupt names the user as its source: the
    #: user's Esc or Ctrl+C, the Esc that rejects a dialog, a rewind and a
    #: client's stop. False for an Interrupt whose source isn't ``user``, a
    #: missing source included, as an abort Claude Code pins on the system
    #: or the session, which books no intervention of the user's
    #: (``records``). None for an end that isn't a Claude Code Interrupt: a
    #: Stop's, and the engine's and the agent list's interrupts, which book
    #: the user's intervention.
    by_user: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: When the shim of a Claude Code Interrupt's hook started, as a
    #: prompt's ``TurnStartedData.hook_started_at``. The tray measures a
    #: refired prompt's ``REFIRE_WINDOW`` from it (``tray_turns``). Omitted
    #: when the relay sent no start.
    hook_started_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The sidecar's end of a drained turn or orphan that no hook of the
    #: writer's confirmed, at a send whose screen read idle (``tray_phantoms``).
    phantom: bool = Field(default=False, exclude_if=lambda value: not value)
    #: With ``phantom``, the StopFailure's event that drained the phantom's
    #: queue, stored ``historical`` while the phantom ran, which shows now.
    hidden: Literal["failed", "limit.reached"] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The sidecar's end of a turn whose prompt the user's key put back in
    #: Claude Code's input before the turn showed anything, at a take-back
    #: whose screen showed nothing of the turn (``tray_phantoms``).
    restored: bool = Field(default=False, exclude_if=lambda value: not value)
    reply: str | None = None
    #: The question the whole reply ends on, read before the event's bounds cut the reply (``reply_waits.last_question``).
    question: ReplyQuestion | None = Field(default=None, exclude_if=lambda value: value is None)
    #: From a Claude Code Stop only.
    background_tasks: BackgroundTasks | None = None
    session_crons: SessionCrons | None = None
    #: The effort level a main-thread Claude Code Stop reported
    #: (``cowork.factory.resume_effort.stop_effort_level``).
    effort: Effort | None = Field(default=None, exclude_if=lambda value: value is None)
    #: An Anton turn that the idle watchdog or a stalled view cut while Cowork
    #: stayed open, as opposed to one a quit or restart interrupted. Both
    #: carry reason ``interrupted``.
    cut: bool = Field(default=False, exclude_if=lambda value: not value)


class ModelRequestObservedData(EventData):
    """One sampling attempt observed by the hosted Codex hooks."""

    phase: Literal["started", "completed", "failed"]
    request_id: str | None = None
    attempt_number: int | None = Field(default=None, ge=0)
    model: str | None = None
    kind: str | None = None
    thread_id: str | None = None


class ToolRequestedData(EventData):
    tool_name: Literal["request_user_input"]
    tool_use_id: str | None = None


class ToolUsedData(EventData):
    tool_name: str
    tool_use_id: str | None = None
    #: The turn identified by the receiver before a batched tool observation arrived.
    turn_index: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    #: A delayed hook is tool history; the completed process can no longer become working.
    after_process_exit: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The hook reported a tool from an earlier conversation after a clear, resume, or fork.
    after_conversation_end: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The reported prompt no longer owns the current turn, or a Codex engine
    #: item finished after the turn it names ended.
    after_turn_end: bool = Field(default=False, exclude_if=lambda value: not value)
    #: A subagent's or a teammate's tool step, whose hook names its agent. It
    #: folds no queued prompt into the writer's turn (``tray_turns``).
    from_agent: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The ``agent_type`` a subagent's or a teammate's hook names, as ``general-purpose`` or a teammate's name such as
    #: ``worker3``, which Claude Code 2.1.355 draws in the header of that agent's permission dialog
    #: (``claude_agent_view.moved_past_dialog``); None for the writer's own step and for a hook that names none.
    agent_type: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Adapter-selected counter source when Claude Code cannot correlate both observations.
    measurement_source: Literal["hook", "otel"] | None = None
    success: bool
    input: Any = None
    #: The tool's output; the append keeps its first 8 KiB.
    output: str | None = None
    #: A Codex engine command's exit code, when the engine reported one.
    exit_code: int | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The folder the call ran in, as the harness reports it: the Codex
    #: engine command's ``cwd``, or the ``cwd`` of Claude Code's hook input.
    cwd: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A Claude Code Bash call that went on in the background: run that way, or
    #: moved there while it ran. Its output is not the finished command's.
    background: bool = Field(default=False, exclude_if=lambda value: not value)
    #: A Claude Code Bash call whose response says it was interrupted before it finished.
    interrupted: bool = Field(default=False, exclude_if=lambda value: not value)
    #: A Claude Code Bash call that exited 1 where Claude Code reads exit 1 as
    #: no error, as for test, [, grep, diff and git diff: it reports the call
    #: as a success whose response carries ``returnCodeInterpretation``.
    nonzero_exit: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The name Claude Code gave the teammate a Claude Code Agent call started. It can differ from the name in
    #: ``input``: a second ``helper`` becomes ``helper-2``.
    agent_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: An Anton ``ask_user`` call the person answered by typing: the typed
    #: answer's length in characters. The answer's text is never stored.
    answer_chars: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)


def ran_late(data: ToolUsedData) -> bool:
    """Whether a hook reported the call after its process exited, its conversation ended or its turn ended, or a
    Codex engine command finished after its turn ended.

    The Agents row (``session_state.reduce_session``), the measurement clock (``measurement_timing.observe_event``)
    and a fact's cited run (``repository_facts``) each ask this helper, so a new late flag belongs here alone.
    """
    return data.after_process_exit or data.after_conversation_end or data.after_turn_end


class AskUpdatedData(EventData):
    """A newer slot revision on the same open card. The window reloads its own snapshot."""
    ask_id: str
    opened_seq: int = Field(gt=0)
    external_version_id: str


class AskClosedData(EventData):
    ask_id: str
    opened_seq: int | None = Field(default=None, gt=0)
    # A detailed hook can replace a generic notice without another opening event.
    display_kind: AskKind | None = Field(default=None, exclude_if=lambda value: value is None)
    display_summary: str | None = Field(default=None, exclude_if=lambda value: value is None)


class AskAnsweredData(AskClosedData):
    decision: str | None
    answered_in: Literal["inbox", "tab", "auto"]
    waited_seconds: float | None = None
    answer_chars: int | None = Field(default=None, ge=0)
    #: A Next agent ask only: the memory pressure the ask showed when the user answered.
    memory_level: MemoryLevel | None = None
    #: The final pick, on an answer that starts an agent.
    pick: HarnessPick | None = None
    #: First Start only. The opening stays separate from the user's final pick.
    work_kind: WorkKind | None = Field(default=None, exclude_if=lambda value: value is None)
    prefill: HarnessPick | None = Field(default=None, exclude_if=lambda value: value is None)
    prefill_source: PrefillSource | None = Field(default=None, exclude_if=lambda value: value is None)
    #: An Anton approval card only: whether the answer approved its change
    #: (``cowork.factory.anton_asks.close_anton_ask``). None for every other ask.
    approved: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A sign-off answered Sign off, or a Codex tab writer's plan answered Approve plan or Keep planning, whose
    #: hand-off the answer marked ``Handoff.continue_line`` (``cowork.factory.handoff_answers._decide``): the agent's
    #: own work, such as a writer's draft PR or its build, goes on after it once its line reaches the agent's tab. A
    #: work item's page reads a draft PR due from it, as ``handoffs.hand_off_due_after_sign_off`` does, and Continue
    #: a line that never went (``cowork.factory.plan_line``).
    continue_line: bool = Field(default=False, exclude_if=lambda value: not value)
    linear_ticket_due: bool = Field(default=False, exclude_if=lambda value: not value)


class AskWithdrawnData(AskClosedData):
    reason: str


class AskExpiredData(AskClosedData):
    pass


class AskSentData(EventData):
    """An Inbox answer that reached the harness. The ask stays open until the harness's own record shows which
    answer won, but the agent no longer waits on it."""

    ask_id: str
    opened_seq: int | None = Field(default=None, gt=0)
    decision: str | None


class AskReturnedData(EventData):
    """A sent answer the agent hasn't applied, such as a Claude Code allow that another hook still holds, or a Codex
    tab answer whose hold the sidecar lost: its Terminal still shows the prompt, so the agent waits again. A part's hook
    or call that waits on the sub-issues' card, which Cowork opened ahead of it (``linear_writes._part_ask``), says so
    the same way."""

    ask_id: str
    opened_seq: int | None = Field(default=None, gt=0)
    tool_name: str | None = None


class LimitReachedData(EventData):
    #: The time the limit resets, from the harness's own rate-limit report;
    #: None when it gives none.
    resets_at: AwareDatetime | None = None
    #: A StopFailure that ended a turn before the running one (``FailedData.historical``).
    historical: bool = Field(default=False, exclude_if=lambda value: not value)


class LimitResumeNeededData(EventData):
    notification_type: str


class WaitingUserData(EventData):
    #: The producer marked this wait New because the user was looking elsewhere.
    marked_new: bool = Field(default=False, strict=True)


class WaitingOutsideData(EventData):
    reason: str
    until: AwareDatetime | None = None


class WaitingClearedData(EventData):
    by: Literal["session", "task", "schedule", "user", "deadline"]


class InterruptedData(EventData):
    exit_code: int | None = None


class FailedData(EventData):
    reason: str
    status_code: int | None = None
    exit_code: int | None = None
    #: A StopFailure that ended a turn before the running one. Claude Code
    #: runs a failed turn's queued prompts as a new turn, and the writer
    #: works on, so the failure leaves the session state alone.
    historical: bool = Field(default=False, exclude_if=lambda value: not value)


class CompactedData(EventData):
    trigger: str


class SubagentStartedData(EventData):
    agent_id: str
    agent_type: str | None = None


class ModelChangedData(EventData):
    from_model: str | None = None
    #: None when the user went back to the harness's own pick, such as Anton's Model Router.
    to_model: str | None
    by: Literal["window", "tab"]


class EffortChangedData(EventData):
    #: The pick before the change.
    from_effort: Effort | None = None
    #: None restores the model's own default.
    to_effort: Effort | None
    #: Claude Code only: the composer's Ultracode pick, which rides on the
    #: effort. None, as every other producer leaves it, keeps the agent's
    #: Ultracode as it is.
    ultracode: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Claude Code's composer pick only (``cowork.factory.session_picks``):
    #: the level the agent's process runs at (``resume_effort.running_level``),
    #: which its Stops go on reporting until the agent resumes at the pick.
    #: None when no record says that level, and on every other producer's event.
    running_effort: Effort | None = Field(default=None, exclude_if=lambda value: value is None)


class PermissionModeChangedData(EventData):
    """The user changed the agent's permission mode in its harness mid-task."""

    from_permission_mode: PermissionModeName | None = None
    to_permission_mode: PermissionModeName


class ReportWrittenData(EventData):
    # cowork's Library reads page_id, version, concurrent_with,
    # concurrent_actor and actor_name under these names (WrittenVersion in
    # src/renderer/cowork/factory/library/pages.ts).
    page_id: str
    report_kind: str
    #: The version this save made; None on rows written before the field.
    version: int | None = None
    #: The head this save raced, which stays one version back; None when it
    #: started from the head.
    concurrent_with: int | None = None
    #: Who saved ``concurrent_with``: ``external`` when it is an edit made to
    #: the page's file outside Cowork, which this save kept first. None when
    #: ``concurrent_with`` is None.
    concurrent_actor: PageActorKind | None = None
    #: The name of the agent that saved this version when it isn't the page's
    #: writer, an agent started to update the page; left out for the writer's
    #: own saves.
    actor_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The submitting stage's own change in the shared findings document.
    contribution_summary: str | None = Field(default=None, exclude_if=lambda value: value is None)


class TraySendChangedData(EventData):
    # A tray send's id, its page, its state, its reason and the count of the
    # notes it carries. The event's envelope names the send's recipient.
    send_id: str
    page_id: str
    state: TraySendState
    reason: TrayReason | None = None
    note_count: int = Field(ge=0)


class SendRecordChangedData(EventData):
    # A text send's record, its box, its state and its reason, written at
    # each move of a record that exists: desktop main's writes (source
    # ``window``), the sidecar's checks and joins, and the user's Resolve.
    # The event's envelope names the session the text went to.
    record_id: str
    box: SendBox
    state: SendRecordState
    reason: SendRecordReason | None = None


class MailSentData(EventData):
    mail_id: str
    #: The receiving session, or ``user`` for a message to the user.
    to_session_id: str


MailWakeReason = Literal["stopped", "loop_stopped", "permission_class", "no_wait"]


def mail_blocked_source_id(mail_id: str, reason: MailWakeReason) -> str:
    return f"mail-blocked:{mail_id}:{reason}"


class MailWakeBlockedData(MailSentData):
    reason: MailWakeReason


class MailReadData(EventData):
    mail_id: str


class MemoryProposedData(EventData):
    #: ``pending``, ``saved``, ``duplicate`` or the refusal's code.
    result: str
    quote_passed: bool
    origin: MemoryOrigin = "quoted"
    ask_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    slot: str
    scope: str
    quote_turn_id: str | None = None


class RuleDecisionData(EventData):
    ask_id: str
    index: int = Field(ge=0)
    origin: MemoryOrigin
    decision: Literal["save", "edit", "drop", "undo"]
    waited_seconds: float = Field(ge=0)


class SecurityDeniedData(EventData):
    route: str
    reason: str


#: The ``adapter.degraded`` reason that ``hosted_tabs.record_spawned`` stores,
#: with source ``launcher``, once per launch, when the process that registers
#: on a Codex tab's relaunch runs Codex's trust step in place of the process
#: the launch asked for (``HostedTabSpawned.trust_step``), as desktop main does
#: while Codex doesn't trust Cowork's hooks. The process carries no hook or
#: telemetry token and runs no agent. The agent's row takes ``trust_step``
#: from it (``session_state``), so the row ignores hooks and telemetry, and the
#: process's own exit leaves the agent Stopped for Start again. A quit stores
#: no end, so the next start's restore relaunches it.
TRUST_STEP_REASON = "trust_step"


class AdapterDegradedData(EventData):
    reason: str
    #: Claude's adapter knows whether the agent list still sees the process.
    #: A Codex tab has no agent list, so its sidecar restart writes ``none``.
    watch_level: Literal["agent_list", "none"] | None = None
    #: The time range ``[from, to]`` in which events may be missing, such as
    #: ``[last_received_at, now]`` after the sidecar restarts.
    gap: tuple[AwareDatetime, AwareDatetime] | None = None
    #: A final telemetry export can identify a gap after the hosted process exited.
    historical: bool = Field(default=False, exclude_if=lambda value: not value)


class _Envelope(BaseModel):
    """The fields every event carries, apart from the three the writer adds:
    ``seq``, ``event_id`` and ``received_at``."""

    model_config = ConfigDict(frozen=True)

    #: Each kind narrows this to its own literal, the union's discriminator.
    kind: str
    schema_version: int = Field(default=1, ge=1)
    #: When the source says it happened; the writer uses ``received_at`` when it's None.
    at: AwareDatetime | None = None
    user_id: str = Field(min_length=1)
    #: The Cowork project the session belongs to.
    project_id: str = Field(min_length=1)
    #: Cowork's own id for the session, never the harness's.
    session_id: str | None = None
    #: The harness's id for the conversation.
    harness_session_id: str | None = None
    work_item_id: str | None = None
    harness: Harness | None = None
    source: EventSource
    #: The dedupe key: an event with one is stored once per source and session.
    source_event_id: str | None = None
    #: Claude Code's prompt id, which joins hooks to OpenTelemetry.
    prompt_id: str | None = None

    @model_validator(mode="after")
    def _scope_names_its_session(self) -> _Envelope:
        if (self.harness is None) != (self.session_id is None):
            raise ValueError("an event names its harness exactly when it names its session")
        if self.session_id is None and self.kind not in SESSIONLESS_KINDS:
            raise ValueError(f"a {self.kind} event names its session")
        return self


#: The envelope's field names, which the writer stores as the row's columns.
ENVELOPE_FIELDS = frozenset(_Envelope.model_fields)


class WorkItemFieldChange(EventData):
    old: JsonValue
    new: JsonValue


_WORK_ITEM_FIELD_TYPES = {
    name: TypeAdapter(field.rebuild_annotation()) for name, field in WorkItem.model_fields.items()
}
#: Beside ``title`` when the title came from the work item's source, so no person changed it. It moves no Inbox entry.
_WORK_ITEM_FIELD_TYPES["title_from"] = TypeAdapter(TitleFrom)


class WorkItemChanges(RootModel[dict[str, WorkItemFieldChange]]):
    """Field names and both values follow the work item contract."""

    @model_validator(mode="after")
    def _valid_fields(self) -> WorkItemChanges:
        if not self.root:
            raise ValueError("a work item change names at least one field")
        for name, change in self.root.items():
            adapter = _WORK_ITEM_FIELD_TYPES.get(name)
            if adapter is None:
                raise ValueError(f"unknown work item field: {name}")
            adapter.validate_python(change.old)
            adapter.validate_python(change.new)
        return self


class LibraryWatcherStoppedData(EventData):
    project_id: str
    entries: int = Field(ge=0)
    #: The one stopped folder's path in the project's Library folder, such as
    #: ``findings``, ``reports/2026`` in a project's own folder, or ``.`` for
    #: the Library folder itself.
    largest_folder: str = Field(min_length=1)


class LibraryWatcherStopped(_Envelope):
    kind: Literal["library.watcher_stopped"] = "library.watcher_stopped"
    source: Literal["sidecar"] = "sidecar"
    data: LibraryWatcherStoppedData


class WorkItemCreated(_Envelope):
    kind: Literal["work_item.created"] = "work_item.created"
    source: Literal["sidecar"] = "sidecar"
    work_item_id: str = Field(min_length=1)
    data: WorkItem


class WorkItemChanged(_Envelope):
    kind: Literal["work_item.changed"] = "work_item.changed"
    source: Literal["sidecar"] = "sidecar"
    work_item_id: str = Field(min_length=1)
    data: WorkItemChanges


class WorkItemDeletedData(EventData):
    work_item_id: str = Field(min_length=1)


class WorkItemDeleted(_Envelope):
    """The person deleted a to-do that never started, which has no comments. Its row, the rows that belong to it,
    its note and its earlier events are gone."""

    kind: Literal["work_item.deleted"] = "work_item.deleted"
    source: Literal["sidecar"] = "sidecar"
    work_item_id: str = Field(min_length=1)
    data: WorkItemDeletedData


class WorkItemCommentAddedData(EventData):
    comment_id: str = Field(min_length=1)


class WorkItemCommentAdded(_Envelope):
    """The person added a comment to a to-do, so every window reads the work item's comments again."""

    kind: Literal["work_item.comment_added"] = "work_item.comment_added"
    source: Literal["sidecar"] = "sidecar"
    work_item_id: str = Field(min_length=1)
    data: WorkItemCommentAddedData


class SessionLaunching(_Envelope):
    kind: Literal["session.launching"] = "session.launching"
    data: SessionLaunchingData


class SessionStarted(_Envelope):
    kind: Literal["session.started"] = "session.started"
    data: SessionStartedData


class SessionTrustPending(_Envelope):
    kind: Literal["session.trust_pending"] = "session.trust_pending"
    data: SessionTrustPendingData = SessionTrustPendingData()


class ConversationEnded(_Envelope):
    kind: Literal["conversation.ended"] = "conversation.ended"
    data: ReasonData


class ConversationStarted(_Envelope):
    kind: Literal["conversation.started"] = "conversation.started"
    data: ConversationStartedData


class SessionEnded(_Envelope):
    kind: Literal["session.ended"] = "session.ended"
    data: ReasonData


class StopRequestedData(EventData):
    attempt_id: str = Field(min_length=1, max_length=128)
    how: StopHow = "now"
    interrupt_pending: bool = False
    #: The person who stopped another person's agent (``cowork.factory.cloud_stops``). The event's ``user_id`` stays the
    #: agent's author. Left out for the author's own Stop, and for one Cowork makes, whose source is the sidecar.
    stopped_by: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)


#: ``typed_not_sent`` is a Stop's wrap-up's alone: some of its text may sit in the agent's box without Enter.
StopReceiptOutcome = Literal[
    "authorized", "force_authorized", "dispatched", "forced", "no_row", "dialog",
    "unconfirmed", "awaiting_confirmation", "force_offered", "typed_not_sent",
]
#: ``process_settled``: desktop main is done with the process of a coordinator that already stopped
#: (``StoppedData.ends_process``). It ended the process, found none to end, or kept one for the user's unsent text.
StopObservationOutcome = Literal[StopReceiptOutcome, "stopped", "process_settled"]
#: Why desktop main typed none of a Stop's wrap-up: ``draft``, the agent's box holds the user's own input. Only an
#: ``unconfirmed`` receipt for a wrap-up carries it. Mirrored as STOP_OBSERVATION_REASONS in cowork's
#: src/shared/factory-contract.ts.
StopReceiptReason = Literal["draft"]


class StopUpdatedData(EventData):
    attempt_id: str = Field(min_length=1, max_length=128)
    outcome: Literal["claimed", "force_claimed", "idle_observed", "process_settled"] | StopReceiptOutcome
    reason: StopReceiptReason | None = None


class StoppedData(EventData):
    attempt_id: str = Field(min_length=1, max_length=128)
    how: Literal["now", "force", "wrap_up"]
    turn_index: int | None = Field(default=None, ge=0)
    #: A Stop's wrap-up turn called ``resume_card_write`` before it ended.
    wrote_note: bool = False
    #: A prompt Claude Code held, the user's, another session's message or its own notice of a finished background
    #: task, began a new turn as the key stopped the previous one.
    next_prompt: bool = False
    #: That prompt was a message from another Claude Code session.
    next_peer_message: bool = False
    #: That prompt was one Claude Code submitted by itself, as when a background task finished.
    next_task_notification: bool = Field(default=False, exclude_if=lambda value: not value)
    #: A late confirmation closes the recorded turn while a newer one is running.
    preserve_current_turn: bool = False
    #: Desktop main ends the agent's process next, and its row reads Stopped once that is done. The event writer sets
    #: it as it stores the event, for a Claude Code coordinator whose process still runs
    #: (``session_rows.project_session_event``).
    ends_process: bool = False
    #: No process runs the agent, so it stops with no key sent, whatever its state (``cowork.factory.cloud_stops``).
    no_process: bool = Field(default=False, exclude_if=lambda value: not value)
    #: As on ``StopRequestedData``.
    stopped_by: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)


class StopRequested(_Envelope):
    kind: Literal["stop.requested"] = "stop.requested"
    source: Literal["window", "sidecar"]
    data: StopRequestedData


class StopUpdated(_Envelope):
    kind: Literal["stop.updated"] = "stop.updated"
    source: Literal["window", "sidecar"]
    data: StopUpdatedData


class Stopped(_Envelope):
    kind: Literal["stopped"] = "stopped"
    source: Literal["window", "sidecar"]
    data: StoppedData


class ResumedData(EventData):
    launch_seq: int = Field(gt=0)
    turn_seq: int = Field(gt=0)
    turn_index: int = Field(ge=0)


class Resumed(_Envelope):
    kind: Literal["resumed"] = "resumed"
    source: Literal["window"] = "window"
    data: ResumedData


class TurnStarted(_Envelope):
    kind: Literal["turn.started"] = "turn.started"
    data: TurnStartedData


class TurnEnded(_Envelope):
    kind: Literal["turn.ended"] = "turn.ended"
    data: TurnEndedData


class ModelRequestObserved(_Envelope):
    kind: Literal["model_request.observed"] = "model_request.observed"
    source: Literal["hook"] = "hook"
    data: ModelRequestObservedData


class ToolRequested(_Envelope):
    kind: Literal["tool.requested"] = "tool.requested"
    source: Literal["hook"] = "hook"
    data: ToolRequestedData


class ToolUsed(_Envelope):
    kind: Literal["tool.used"] = "tool.used"
    data: ToolUsedData


class AskOpened(_Envelope):
    kind: Literal["ask.opened"] = "ask.opened"
    data: AskOpenedData


class AskSent(_Envelope):
    kind: Literal["ask.sent"] = "ask.sent"
    data: AskSentData


class AskReturned(_Envelope):
    kind: Literal["ask.returned"] = "ask.returned"
    data: AskReturnedData


class AskUpdated(_Envelope):
    kind: Literal["ask.updated"] = "ask.updated"
    data: AskUpdatedData


class AskAnswered(_Envelope):
    kind: Literal["ask.answered"] = "ask.answered"
    data: AskAnsweredData


class AskWithdrawn(_Envelope):
    kind: Literal["ask.withdrawn"] = "ask.withdrawn"
    data: AskWithdrawnData


class AskExpired(_Envelope):
    kind: Literal["ask.expired"] = "ask.expired"
    data: AskExpiredData


class LimitReached(_Envelope):
    kind: Literal["limit.reached"] = "limit.reached"
    data: LimitReachedData


class LimitResumed(_Envelope):
    kind: Literal["limit.resumed"] = "limit.resumed"
    data: NoData = NoData()


class LimitResumeNeeded(_Envelope):
    kind: Literal["limit.resume_needed"] = "limit.resume_needed"
    data: LimitResumeNeededData


class WaitingUser(_Envelope):
    kind: Literal["waiting.user"] = "waiting.user"
    data: WaitingUserData = WaitingUserData()


class WaitingOutside(_Envelope):
    kind: Literal["waiting.outside"] = "waiting.outside"
    data: WaitingOutsideData


class WaitingCleared(_Envelope):
    kind: Literal["waiting.cleared"] = "waiting.cleared"
    data: WaitingClearedData


class Interrupted(_Envelope):
    kind: Literal["interrupted"] = "interrupted"
    data: InterruptedData


class Failed(_Envelope):
    kind: Literal["failed"] = "failed"
    data: FailedData


class Compacted(_Envelope):
    kind: Literal["compacted"] = "compacted"
    data: CompactedData


class SubagentStarted(_Envelope):
    kind: Literal["subagent.started"] = "subagent.started"
    data: SubagentStartedData


class ModelChanged(_Envelope):
    kind: Literal["model.changed"] = "model.changed"
    data: ModelChangedData


class EffortChanged(_Envelope):
    kind: Literal["effort.changed"] = "effort.changed"
    data: EffortChangedData


class PermissionModeChanged(_Envelope):
    kind: Literal["permission_mode.changed"] = "permission_mode.changed"
    data: PermissionModeChangedData


class ReportWritten(_Envelope):
    kind: Literal["report.written"] = "report.written"
    data: ReportWrittenData


class TraySendChanged(_Envelope):
    """A send's state changed. ``session_id`` names the send's recipient, the
    page's writer, and ``work_item_id`` the page's work item."""

    kind: Literal["tray_send.changed"] = "tray_send.changed"
    data: TraySendChangedData


class SendRecordChanged(_Envelope):
    """A text send's record moved. ``session_id`` names the session the text
    went to."""

    kind: Literal["send_record.changed"] = "send_record.changed"
    data: SendRecordChangedData


class MailSent(_Envelope):
    kind: Literal["mail.sent"] = "mail.sent"
    data: MailSentData


class SubSessionReportAskedData(EventData):
    #: Where the report goes: the parent's Messages, or the sub-session's own section of the findings page once the
    #: parent no longer takes mail.
    to: Literal["parent", "findings"]
    #: The line that asks for the report, by which a hosted agent's turn that opens with it is known.
    line: str


class SubSessionReportAsked(_Envelope):
    """The person pressed "Report to {agent}" on a sub-session (``cowork.factory.sub_session_reports``)."""

    kind: Literal["sub_session.report_asked"] = "sub_session.report_asked"
    source: Literal["window"] = "window"
    data: SubSessionReportAskedData


class SubSessionReportLineData(EventData):
    #: ``given`` once the line went to the agent, and ``dropped`` when it never will.
    state: Literal["given", "dropped"]


class SubSessionReportLine(_Envelope):
    """What became of the line a press of "Report to {agent}" sends (``cowork.factory.sub_session_reports``)."""

    kind: Literal["sub_session.report_line"] = "sub_session.report_line"
    source: Literal["sidecar"] = "sidecar"
    data: SubSessionReportLineData


class MailWakeBlocked(_Envelope):
    kind: Literal["mail.wake_blocked"] = "mail.wake_blocked"
    data: MailWakeBlockedData


class MailWakeObservedData(EventData):
    turn_index: int = Field(ge=0)


class MailWakeObserved(_Envelope):
    """Claude's own Stop feedback supplies a native prompt ID for a sidecar-opened turn."""

    kind: Literal["mail.wake_observed"] = "mail.wake_observed"
    source: Literal["hook"] = "hook"
    prompt_id: str
    data: MailWakeObservedData


class MailRead(_Envelope):
    kind: Literal["mail.read"] = "mail.read"
    data: MailReadData


class MemoryProposed(_Envelope):
    kind: Literal["memory.proposed"] = "memory.proposed"
    data: MemoryProposedData


class MemoryDecision(_Envelope):
    kind: Literal["memory.decision"] = "memory.decision"
    data: RuleDecisionData


class ResumeCardWrittenData(EventData):
    #: The session's one ``resume`` page, which ``resume_card_write`` saved.
    page_id: str
    version: int = Field(ge=1)


class ResumeCardWritten(_Envelope):
    """An agent saved its resume card through Cowork's MCP server. A Stop's wrap-up reads it as the note written."""
    kind: Literal["resume_card.written"] = "resume_card.written"
    source: Literal["mcp"] = "mcp"
    data: ResumeCardWrittenData


class SecurityDenied(_Envelope):
    kind: Literal["security.denied"] = "security.denied"
    data: SecurityDeniedData


class AdapterDegraded(_Envelope):
    kind: Literal["adapter.degraded"] = "adapter.degraded"
    data: AdapterDegradedData


class PRStateData(EventData):
    repo: str
    number: int
    branch: str
    linked_by: PullRequestLink
    state: PullRequestState
    ci: PullRequestCI


class CIStateData(EventData):
    repo: str
    number: int
    state: Literal["pending", "passing", "failing"]
    failing_checks: list[str]


class PRState(_Envelope):
    kind: Literal["pr.state"] = "pr.state"
    source: Literal["pr_worker", "window"] = "pr_worker"
    work_item_id: str
    data: PRStateData


class CIState(_Envelope):
    kind: Literal["ci.state"] = "ci.state"
    source: Literal["pr_worker"] = "pr_worker"
    work_item_id: str
    data: CIStateData


class PartStateData(EventData):
    #: The part's label on its work item, such as ``b``.
    label: str = Field(min_length=1)
    state: Literal["proposed", "running", "done", "failed", "merged", "dropped"]
    #: Why a failed part stopped, in one line such as "2 tests fail on a 503"; None for every other state.
    failure: str | None = None


class PartState(_Envelope):
    """A part of a split work item changed state; the event names the part's work item."""
    kind: Literal["part.state"] = "part.state"
    source: Literal["sidecar"] = "sidecar"
    work_item_id: str = Field(min_length=1)
    data: PartStateData


class UsageRequest(_Envelope):
    kind: Literal["usage.request"] = "usage.request"
    data: RequestRecord

    @model_validator(mode="after")
    def _same_session(self) -> UsageRequest:
        if self.session_id != self.data.session_id:
            raise ValueError("usage and event must name the same session")
        return self


FactoryEvent = Annotated[
    WorkItemCreated
    | LibraryWatcherStopped
    | WorkItemChanged
    | WorkItemDeleted
    | WorkItemCommentAdded
    | SessionLaunching
    | SessionStarted
    | SessionTrustPending
    | ConversationEnded
    | ConversationStarted
    | SessionEnded
    | StopRequested
    | StopUpdated
    | Stopped
    | Resumed
    | TurnStarted
    | TurnEnded
    | ModelRequestObserved
    | ToolRequested
    | ToolUsed
    | AskOpened
    | AskSent
    | AskReturned
    | AskUpdated
    | AskAnswered
    | AskWithdrawn
    | AskExpired
    | LimitReached
    | LimitResumed
    | LimitResumeNeeded
    | WaitingUser
    | WaitingOutside
    | WaitingCleared
    | Interrupted
    | Failed
    | Compacted
    | SubagentStarted
    | ModelChanged
    | EffortChanged
    | PermissionModeChanged
    | ReportWritten
    | TraySendChanged
    | SendRecordChanged
    | MailSent
    | MailRead
    | MailWakeBlocked
    | SubSessionReportAsked
    | SubSessionReportLine
    | MailWakeObserved
    | MemoryProposed
    | MemoryDecision
    | ResumeCardWritten
    | SecurityDenied
    | AdapterDegraded
    | PRState
    | CIState
    | PartState
    | UsageRequest,
    Field(discriminator="kind"),
]
