"""The Agents row, reduced in stream order from the stored, redacted Factory events.

A launcher event establishes an agent's identity. Later events can describe that
agent even when its work item is absent (for example a project's coordinator).
Hook and engine payload text is never an input to a state transition.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Literal, get_args

from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, NonNegativeInt, ValidationError, computed_field, model_validator,
)

from cowork.factory.ask_records import opened_ahead
from cowork.factory.contract import (
    HOSTED_HARNESSES, ClaudeTrustWaitFolder, LaunchFailedReason, SessionState, StopHow, WrapUpCause,
)
from cowork.factory.events import (
    CHAT_DELETED_REASON,
    ENGINE_INTERRUPTION_REASONS,
    NOT_BACK_REASON,
    PERMISSION_MODE_PATTERN,
    STREAM_SOURCES,
    TRUST_STEP_REASON,
    USER_END_REASONS,
    HarnessPick,
    MailWakeReason,
    SessionLaunchingData,
    SessionTrustPendingData,
    ToolUsedData,
    ran_late,
)
from cowork.factory.models import FactoryEventRow
from cowork.factory.pr_attribution import KeptBranchOwner
from cowork.factory.reply_waits import ReplyQuestion
from cowork.factory.session_stops import StopAttempt, apply_stop
from cowork.factory.stage_steps import StageStep
from cowork.factory.work_item_contracts import FlowAgent, SubSessionLink

_PERMISSION_MODE = re.compile(r"[A-Za-z][A-Za-z_-]{0,39}")

StateGroup = Literal["needs_you", "working", "idle", "stopped", "ended"]
#: The harnesses a launch makes an agent row for: ``_launch`` refuses the rest,
#: so the Agents list's harness filter covers every row.
AgentHarness = Literal["claude_code", "codex_tab", "codex_engine", "anton"]
WatchLevel = Literal["full", "agent_list", "telemetry", "none"]
WatchCause = Literal[
    "trust_declined", "sidecar_restarted", "managed_hooks_only", "all_hooks_off", "agent_view_disabled", "no_hooks",
]
MANAGED_HOOK_CAUSES = ("managed_hooks_only", "all_hooks_off")
#: Why an agent runs without Cowork's skills and MCP server. ``sideload_flags``: its launch, under the user's
#: ``disableSideloadFlags``, could pass neither ``--plugin-dir`` nor ``--mcp-config`` and had no worktree to
#: hold them instead. The launcher's ``adapter.degraded`` names it (``hosted_tabs.record_spawned``).
ToolsCause = Literal["sideload_flags"]
WatchCode = Literal["asks_in_terminal", "chat_unavailable", "cost_unavailable"]
ActionCode = Literal["open_terminal", "resume", "stop_now", "force_stop"]
LineCode = Literal[
    "starting", "waiting_on_trust", "waiting_on_setup", "waiting_on_approval", "working", "needs_you",
    "waiting_outside", "stopping_now", "stop_no_row", "stop_dialog", "stop_force_offered", "stop_unconfirmed",
    "stop_pending_ask", "stop_pending_limit", "stopped_then_sent", "stop_codex_unconfirmed",
    # The agent stopped, and then took a message from another Claude Code session.
    "stopped_then_peer_message",
    "background_tasks", "recurring_crons", "wait_ended", "limit_reached", "idle", "stopped", "interrupted",
    "failed", "failed_exit", "not_back", "trust_not_accepted", "managed_settings_rejected", "done", "task_deleted", "archived",
    "chat_deleted", "turn_cut", "model_request_failed", "ended_by_user", "interrupted_step", "transcript_missing",
    # A Stop's wrap-up: the agent writes its resume card, then stops (cowork.factory.session_wrap_up). Mirrored in
    # LINE_CODES in cowork's src/renderer/cowork/factory/inbox/inboxModel.ts, and each one that starts with "stop"
    # in the stop.lines of its factory.json catalogs.
    "stopping_wrap_up", "stop_wrap_up_waits_ask", "stop_wrap_up_waits_limit", "stop_wrap_up_unfinished",
    "stopped_wrote_note", "stopped_no_note", "stop_wrap_up_waits_draft", "stop_wrap_up_typed_not_sent",
    "stop_wrap_up_waits_outside",
]

_GROUPS: dict[SessionState, StateGroup] = {
    "starting": "working", "working": "working", "stopping": "working", "limit_reached": "working",
    "needs_you": "needs_you", "waiting_on_trust": "needs_you", "waiting_on_approval": "needs_you",
    "waiting_on_setup": "needs_you",
    "idle": "idle", "waiting_outside": "idle",
    "stopped": "stopped", "failed": "stopped", "interrupted": "stopped", "done": "ended",
}
STARTING_SESSION_STATES = frozenset({"starting", "waiting_on_trust", "waiting_on_approval", "waiting_on_setup"})
INACTIVE_SESSION_STATES = frozenset({"stopped", "failed", "interrupted", "done"})
#: The states in which the agent is inside a turn: running it, stopping it, or
#: waiting mid-turn on an ask or a usage limit.
_TURN_STATES = frozenset({"working", "stopping", "needs_you", "limit_reached"})
#: The openers whose turn puts a stopped, failed or interrupted agent, or one at its usage limit, back to work. Claude
#: Code runs a message from another Claude Code session at an idle agent as it runs the user's prompt, and a finished
#: background task's notice too. A limit that still holds refuses that turn's request, and its ``limit.reached`` puts
#: the row back. A background task's turn leaves an agent at its limit waiting (``_turn``).
_REVIVING_OPENERS = frozenset({"user", "resume", "peer_message", "task_notification"})
_ENGINE_TASK_END_LINES: dict[str, LineCode] = {"archived": "archived", "deleted": "task_deleted", "task_deleted": "task_deleted"}
#: The ask kinds that hold their agent until answered, so the Agents row shows it needs you. The sub-issues' card,
#: which opens before Build waits on it, holds nothing (``ask_records.opened_ahead``) until a part's hook or call waits
#: on it, which its ``ask.returned`` says (``linear_writes._part_ask``).
WAITING_ASK_KINDS = frozenset({"permission", "question", "plan_review", "sign_off", "skill_stop", "reaches_people", "repository_add"})
#: A harness's permission mode name, such as ``acceptEdits`` or ``read_only``.
#: Anything else, a redacted or cut value included, leaves the row's mode as it was.
_PERMISSION_MODE = re.compile(PERMISSION_MODE_PATTERN)
# Launcher setup ends the reserved launch and makes its go available again.
# The process may never have started, so this event carries no exit code.
_LAUNCH_FAILURE_REASONS = frozenset(get_args(LaunchFailedReason))
# Only these events demonstrate a working hook. In particular an idle reminder,
# an ask's prose, or a model writing tool output cannot identify a wait.
_HOOK_ACTIVITY = {
    "session.started", "turn.started", "turn.ended", "tool.used", "compacted", "subagent.started",
    "model.changed", "limit.reached", "limit.resumed", "limit.resume_needed", "failed", "waiting.user", "ask.opened",
    "ask.answered", "ask.withdrawn", "conversation.started", "conversation.ended", "waiting.cleared",
}


def state_group(*, state: SessionState) -> StateGroup:
    """The group the Agents list and search use for this state."""
    return _GROUPS[state]


class LineArguments(BaseModel):
    exit_code: int | None = None
    background_tasks: int = 0
    recurring_crons: int = 0
    reason: str | None = None
    until: AwareDatetime | None = None
    #: Only with ``stop_wrap_up_unfinished``.
    cause: WrapUpCause | None = None
    #: Only with a Claude Code row's ``waiting_on_trust``: the first folder its process asks to trust
    #: (``events.SessionTrustPendingData.trust_folder``). Left out when the spawn named none.
    trust_folder: ClaudeTrustWaitFolder | None = Field(default=None, exclude_if=lambda value: value is None)
    #: With ``trust_folder``: how many more folders the process asks to trust after it. Left out when none.
    more_folders: NonNegativeInt = Field(default=0, exclude_if=lambda value: value == 0)
    #: With ``trust_folder``: whether the Project's trust question can answer any folder the process asks to trust
    #: (``events.SessionTrustPendingData.answerable_any``), so the window offers Answer. Left out when false.
    answerable_any: bool = Field(default=False, exclude_if=lambda value: not value)


WakeSenderFallback = Literal["agent", "claude_session"]


def held_mail_ids(held: dict[str, MailWakeReason]) -> list[str]:
    return sorted(mail_id for mail_id, reason in held.items() if reason in ("permission_class", "loop_stopped"))


def held_batch_id(held: dict[str, MailWakeReason]) -> str | None:
    ids = held_mail_ids(held)
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest() if ids else None


class MailWakeOffer(BaseModel):
    receipt: str
    registration: str
    registration_id: str
    previous_turn: int | None
    conversation: str | None
    mail_ids: list[str]
    line: str
    sender_name: str | None
    sender_fallback: WakeSenderFallback | None
    others: NonNegativeInt


class SubSessionReport(BaseModel):
    """What a sub-session reported, and what the person last asked it to. Mirrored in cowork's ``InboxAgent``
    (src/renderer/cowork/factory/inbox/inboxModel.ts)."""

    #: The latest press of "Report to {agent}"; None when it only reported by itself.
    asked_at: AwareDatetime | None = None
    #: Where the asked report goes (``events.SubSessionReportAskedData.to``).
    to: Literal["parent", "findings"] = "parent"
    #: When its latest report arrived. A press clears it, so "Report, then end" waits for the report it asked for.
    arrived_at: AwareDatetime | None = None


class ReportAsk(BaseModel):
    """Where the latest press of "Report to {agent}" stands, from the press to the one message it asks for. That message
    may wake a parent in Bypass permissions, so only the turn that the press's line opened can send it."""

    line: str
    #: ``waiting`` until the line goes to the agent, ``given`` until its turn starts, ``open`` while that turn runs, and
    #: ``over`` once it ended with no report.
    stage: Literal["waiting", "given", "open", "over"] = "waiting"
    #: The turn the line opened, or the running one it was typed into.
    turn_index: int | None = None
    #: The report as it stood before the press, which a line that never goes brings back.
    before: SubSessionReport | None = None


class SessionRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _earlier_mail_fields(cls, data):
        if not isinstance(data, dict):
            return data
        if "mail_batch_id" not in data and data.get("mail_holds"):
            data = {**data, "mail_batch_id": held_batch_id(data["mail_holds"])}
        if "woken_by_others" not in data and isinstance(label := data.get("woken_by"), str):
            match = re.fullmatch(r"(.*?) and ([1-9][0-9]{0,4}) other agents?", label)
            name = match[1] if match else label
            fallback = {"another agent": "agent", "another Claude Code session": "claude_session"}.get(name)
            data = {**data, "woken_by": None if fallback else name, "woken_by_fallback": fallback,
                    "woken_by_others": int(match[2]) if match else 0}
        return data

    session_id: str
    project_id: str
    work_item_id: str | None
    name: str
    harness: AgentHarness
    flow_agent: FlowAgent
    #: The agent a sub-session was started from. None for every other agent.
    sub_session: SubSessionLink | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Left out until the sub-session reported or was asked to.
    sub_session_report: SubSessionReport | None = Field(default=None, exclude_if=lambda value: value is None)
    stage_steps: list[StageStep] | None = Field(default=None, exclude_if=lambda value: value is None)
    pick: HarnessPick
    harness_session_id: str | None = None
    conversation_count: int = 0
    unread_mail: NonNegativeInt = 0
    held_mail: NonNegativeInt = 0
    mail_badge: MailWakeReason | None = None
    mail_batch_id: str | None = None
    woken_by: str | None = None
    woken_by_fallback: WakeSenderFallback | None = None
    woken_by_others: NonNegativeInt = 0
    #: The harness's current permission mode, from its start and its later changes.
    permission_mode: str | None = None
    #: Number of running tasks reported by the latest Claude Stop hook.
    background_tasks: int = 0
    #: Number of recurring session crons reported by the latest Claude Stop hook.
    recurring_crons: int = 0
    #: Number of session crons, one-shot or recurring, reported by the latest
    #: Claude Stop hook: the wakeups still pending when the agent ends.
    pending_wakeups: NonNegativeInt = 0
    #: The harness's current permission mode, from its start and its later changes.
    permission_mode: str | None = None
    #: When the latest launch began: the Agents list shows how long a coordinator has been open.
    launched_at: AwareDatetime | None = None
    #: Claude Code only: the picks the agent's process still runs on while ``pick`` holds one that the window saved
    #: since its launch (``session_picks``), which the process takes when it next starts. A ``/model`` or ``/effort``
    #: typed in the Terminal moves both. Left out when the process runs on ``pick``.
    #: Mirrored in cowork's ``InboxAgent`` (src/renderer/cowork/factory/inbox/inboxModel.ts).
    runs_on: HarnessPick | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The seq of the latest launch, which a relaunch names in
    #: ``X-Cowork-Launch-Seq`` when desktop main holds no tab of the agent,
    #: as after a restart.
    launch_seq: int | None = None
    #: The latest launch's process runs a Codex tab's trust step: the launch
    #: opened it, or desktop main opened it in place of the process the launch
    #: asked for, which the launcher's ``adapter.degraded`` with reason
    #: ``events.TRUST_STEP_REASON`` says. The row ignores the process's hooks
    #: and telemetry, and its own exit leaves the agent Stopped for the user's
    #: Start again, never Failed or Done; a quit leaves the row as it was, for
    #: the next start's restore. After a launch that opened the trust step, or
    #: a Start again whose process ran it in place, that Start again sends the
    #: go's start line on ``launch_seq``, and the snapshot's
    #: ``schemas.SnapshotSessionRow.owes_start_line`` says so, as it does for a
    #: Start again that no process registered on. After one in place of a
    #: restore's, Resume's or Reopen's ``codex resume``, ``owes_start_line`` is
    #: false, and Start again resumes the agent's conversation with intent
    #: ``resume`` on ``launch_seq``.
    trust_step: bool = False
    state: SessionState
    state_since: AwareDatetime
    last_signal_at: AwareDatetime
    watch_level: WatchLevel
    watch_cause: WatchCause | None = None
    #: Hooks still report for such an agent, so this leaves ``watch_level`` and ``watch_cause`` as they set them,
    #: and no hook clears it. The agent's next launch clears it, and that launch's spawn names it again when it
    #: too starts without Cowork's tools.
    tools_cause: ToolsCause | None = None
    line_code: LineCode
    line_args: LineArguments = Field(default_factory=LineArguments)
    action_code: ActionCode | None = None
    stop_pending: StopHow | None = None
    #: The user deleted this agent's records (``cowork.factory.records_delete``).
    #: Its next launch, or a turn that the user or another Claude Code session's message opens, clears it.
    records_deleted: bool = False
    #: The summary line of the agent's newest findings page
    #: (``library_contracts.summary_line``), read with the row and never stored
    #: in its projection; None when it saved none.
    last_finding: str | None = None

    @computed_field
    @property
    def group(self) -> StateGroup:
        return state_group(state=self.state)

    @computed_field
    @property
    def watch_codes(self) -> list[WatchCode]:
        if self.harness in HOSTED_HARNESSES and self.watch_level != "full":
            codes: list[WatchCode] = ["asks_in_terminal", "chat_unavailable"]
            if self.watch_level in {"none", "telemetry"}:
                codes.append("cost_unavailable")
            return codes
        return []

    @computed_field
    @property
    def watch_action_code(self) -> Literal["open_terminal"] | None:
        return "open_terminal" if self.state != "done" and self.watch_codes else None


class BlockingAsk(BaseModel):
    ask_id: str
    from_agent_list: bool
    kind: str | None = None
    source: str | None = None
    tool_name: str | None = None
    tool_use_id: str | None = None

    def yields_to_stop(self, *, how: StopHow) -> bool:
        """A sign-off holds no tool. Stop can also interrupt ask_user, but Pause waits for its answer.
        Native dialogs, permissions and unidentified waits keep their hold."""
        return (self.kind == "sign_off" and self.source in {"window", "sidecar", "mcp"}
                or how == "now" and self.kind == "question" and self.source == "mcp")


class HeldStop(BaseModel):
    """What a Stopped row reads again once the start prompt its confirmed Resume met is past."""

    since: AwareDatetime
    line_code: LineCode
    line_args: LineArguments


class EndingProcess(BaseModel):
    """The stop after which desktop main ends a coordinator's process (``stop_commands.StoppedCoordinator``)."""

    attempt_id: str
    #: When the sidecar stored the stop, which can be long after the stop's own time: desktop main sends a receipt again
    #: until the sidecar takes it.
    since: AwareDatetime


class SessionProjection(SessionRow):
    """Internal bookkeeping persisted with the public row for subsequent events."""

    # A new message gets its own blocked event even when the displayed reason stays the same.
    mail_holds: dict[str, MailWakeReason] = Field(default_factory=dict)
    mail_delivered_through: AwareDatetime | None = None
    mail_wake_offers: list[MailWakeOffer] = Field(default_factory=list)
    #: The latest press for a sub-session's report, until the report it asked for arrives or its line is dropped.
    report_ask: ReportAsk | None = None
    #: The messages that presses asked for, which may wake a parent in Bypass permissions (``mail_wake._asked_report``).
    asked_reports: list[str] = Field(default_factory=list)

    # Sequence survives lossy redaction and truncation of an ask's ID.
    blocking_asks: dict[int, BlockingAsk] = Field(default_factory=dict)
    #: Stop can release a tab without closing the card. Track its original opening until settlement so a refused
    #: interrupt restores the wait and a later Pause after Resume can still recognize an open sign-off.
    released_asks: dict[int, BlockingAsk] = Field(default_factory=dict)
    turn_index: int | None = None
    stop_attempt: StopAttempt | None = None
    engine_turn_id: str | None = None
    # A delivery receipt or engine interrupt can arrive after a newer turn has started.
    past_stops: dict[str, StopAttempt] = Field(default_factory=dict)
    # A hook for a held prompt can arrive just after the agent-list confirmation.
    last_stop_sent_at: AwareDatetime | None = None
    #: An interrupted session restored by the launcher opens without a new turn.
    restoring: bool = False
    #: The restore found an open turn. Its first hook proves readiness, but only another turn consumes the offer.
    interrupted_step_at: AwareDatetime | None = None
    #: A user confirmed Resume for a particular prompt after this event. Its delivered turn consumes the receipt.
    resume_after_seq: int | None = None
    resume_confirmed_at: AwareDatetime | None = None
    resume_input_digest: str | None = None
    #: A user-supplied start line and exact target reviewed for a continuation without a saved note.
    continuation_line_digest: str | None = None
    #: The usage limit a relaunch's first start shows again: the agent was at
    #: its limit when its process ended, and the limit had not reset by the relaunch.
    restoring_limit: LineArguments | None = None
    #: A first hook establishes full coverage; agent-list polling is the fallback.
    seen_hook: bool = False
    #: Whether a hook of this launch reached a sidecar before the restart that cleared ``seen_hook``.
    hook_before_restart: bool = False
    #: The start of a confirmed managed hook gap, kept across sidecar restarts until observation resumes.
    managed_hook_gap_since: AwareDatetime | None = None
    #: A delayed poll can refine historical turns but cannot undo a newer coverage decision.
    watch_checked_at: AwareDatetime | None = None
    #: Required here: every stored projection has its launch time.
    launched_at: AwareDatetime
    relaunched: bool = False
    awaiting_relaunch_start: bool = False
    #: The user's confirmed Resume launched this process, and the row keeps the agent's Stopped state until a turn
    #: starts (``SessionLaunchingData.prompt_follows``).
    prompt_follows: bool = False
    #: The row waits on a start prompt of a confirmed Resume, such as folder trust, and this is the stop it goes
    #: back to once the prompt is past or Cowork quits. Any other state change drops it.
    held_stop: HeldStop | None = None
    #: The coordinator stopped, and desktop main hasn't said yet that it is done with its process. ``state`` is
    #: ``stopped`` meanwhile, so a restore, a send and a second Stop read a Stopped agent, while the row the window
    #: reads says that the agent is still ending (``session_rows._public_row``). Any other state clears it.
    ending_process: EndingProcess | None = None
    conversation_had_turn: bool = False
    #: When a turn of the agent was last cut: interrupted, stopped or failed. A turn that the user opens clears it, and
    #: one that Claude Code or another agent opens doesn't, so a Start queued before the cut still waits for the user
    #: (``queued_starts``).
    cut_at: AwareDatetime | None = None
    #: What the latest Claude Stop hook's first background task runs (``events.BackgroundTasks.name``).
    background_task: str | None = None
    #: The question the agent's latest turn ended on (``reply_waits``), until another turn starts.
    reply_question: ReplyQuestion | None = None
    #: When the agent had sat Idle on ``reply_question`` long enough to wait on the person.
    reply_waits_since: AwareDatetime | None = None
    #: No turn runs while an ask holds the row in Needs you: the turn ended under the ask, as a sign-off's does,
    #: or the ask opened between turns. The ask's answer then leaves the row idle, not working.
    idle_under_ask: bool = False
    #: Claude's StopFailure ends a turn but leaves its process available for /exit.
    failed_in_hook: bool = False
    #: A records delete removed this Codex · MindsHub agent's records, and its
    #: Code task folder and Codex rollout aren't removed yet: they wait while
    #: the agent runs, and go at End agent, or at the next start after a Stop
    #: or a removal that failed
    #: (``cowork.factory.records_delete.remove_pending_engine_files``).
    engine_files_pending: bool = False
    #: The branch facts of each session record a records delete removed
    #: from this agent, oldest first, so a pull request it opened before a
    #: delete still finds it (``cowork.factory.pr_records.branch_owners``),
    #: also once a reseeded record or a new launch's record starts later.
    #: Every launch keeps them.
    kept_branch_owners: list[KeptBranchOwner] = Field(default_factory=list)
    #: The ``seq`` of the open launch whose empty session record and run
    #: rollup a records delete seeded again. A later delete that finds nothing
    #: recorded since leaves them alone
    #: (``cowork.factory.records_delete.delete_session_records``). The
    #: launch's exit counts the seeded record for the start and turn events
    #: the delete removed (``hosted_tabs._project_exit``). A new launch starts
    #: without it.
    reseeded_launch_seq: int | None = None
    #: The index of the turn this row was in when a records delete removed
    #: that turn's start from its open launch, while the agent may still run
    #: it (``without_deleted_turns``). A Stop binds its key to it
    #: (``stop_turn_index``), and a Stop of the idle row the delete left sends
    #: the agent its key, as for a Working row
    #: (``cowork.factory.stop_commands.claim_stop``). The row's next turn, its
    #: next conversation and its stop or end clear it
    #: (``_past_the_deleted_turn``), and so does the removal of an engine
    #: agent's Code task (``cowork.factory.records_delete``).
    deleted_turn_index: int | None = None
    #: Whether the turn ``deleted_turn_index`` names may run at an effort
    #: level of its own, as its start said before the delete removed it. A
    #: Stop of that turn reads it here, since the start is gone, so a Stop at
    #: the user's ``/effort`` level still clears the tab's resume effort
    #: (``cowork.factory.resume_effort``).
    deleted_turn_at_own_level: bool = True

    @model_validator(mode="before")
    @classmethod
    def _restore_older_stop(cls, value):
        if isinstance(value, dict) and value.get("unconfirmed_stop") and not value.get("stop_attempt"):
            attempt = {**value["unconfirmed_stop"], "phase": "awaiting_confirmation"}
            return {**value, "stop_attempt": attempt}
        return value

    def stop_by_id(self, attempt_id: str) -> StopAttempt | None:
        if self.stop_attempt is not None and self.stop_attempt.id == attempt_id:
            return self.stop_attempt
        return self.past_stops.get(attempt_id)

    @property
    def starting(self) -> bool:
        """The row is in a start state: its launch starting, or Claude Code on its trust or approval prompt.
        Its launch hasn't reached the harness yet, since the first sign that it did moves the row on."""
        return self.state in STARTING_SESSION_STATES

    @property
    def hooks_can_confirm(self) -> bool:
        """Whether a hook of the tab can confirm a prompt: at full watch, and below it while no cause is known or
        a sidecar restart is the only one, since the tab's next hook then reaches the sidecar. Any other cause
        means the tab's hooks don't reach the sidecar, so no UserPromptSubmit ever names a message typed there."""
        return self.watch_level == "full" or self.watch_cause in (None, "sidecar_restarted")

    @property
    def hooks_reach_sidecar(self) -> bool:
        """Whether the tab's hooks are known to reach the sidecar: one of this launch's did, or did before a sidecar
        restart (``hook_before_restart``). A Claude Code row below full watch with no cause has seen no hook of its
        launch, as in the seconds before the sidecar names why, and a restart in those seconds shows none either.
        Claude Code runs SessionStart before its first turn, so a turn that runs there says the tab's hooks don't
        run."""
        return self.watch_level == "full" or (self.watch_cause == "sidecar_restarted" and self.hook_before_restart)

    @property
    def engine_thread_deleted(self) -> bool:
        """A Codex · MindsHub agent whose records were deleted, so nothing continues its thread: Code refuses
        its turns (``cowork.factory.records_delete.refuse_deleted_engine_thread``), and it takes no branch back
        (``cowork.factory.branch_worktrees.reacquire``)."""
        return self.harness == "codex_engine" and self.records_deleted

    @property
    def awaiting_engine_cancel(self) -> bool:
        return (self.harness in STREAM_SOURCES and self.stop_attempt is not None
                and self.stop_attempt.phase == "awaiting_confirmation")

    def for_stop(self, *, how: StopHow, at: datetime) -> "SessionProjection":
        """Release only the tab's waits. The Inbox owns the asks and their answers independently."""
        if self.harness not in HOSTED_HARNESSES or not self.blocking_asks:
            return self
        held = {seq: ask for seq, ask in self.blocking_asks.items() if not ask.yields_to_stop(how=how)}
        if held == self.blocking_asks:
            return self
        released = {seq: ask for seq, ask in self.blocking_asks.items() if seq not in held}
        row = self.model_copy(update={"blocking_asks": held, "released_asks": {**self.released_asks, **released}})
        if held or self.state != "needs_you":
            return row
        if self.idle_under_ask:
            return _between_turns(row.model_copy(update={"idle_under_ask": False}), at)
        return _transition(row, "working", "working", at)

    @property
    def shown_state(self) -> SessionState:
        """The state the window and other agents read. A stopped coordinator reads ``stopping`` while its process
        still ends."""
        return "stopping" if self.ending_process is not None else self.state

    @property
    def stop_turn_index(self) -> int | None:
        """The turn a Stop binds its key to: the row's own, or else the turn whose start a records delete
        removed while the agent may still run it (``deleted_turn_index``). The agent list's answer carries
        the same index (``claude_agent_view._current_turn``), so desktop main's Stop sends its key."""
        return self.turn_index if self.turn_index is not None else self.deleted_turn_index

    @property
    def interrupted_on_restore(self) -> bool:
        """A restore must keep an offer for work cut by quit or crash until the user's next turn."""
        if self.interrupted_step_at is not None or self.state == "interrupted":
            return True
        # A usage limit already suspended the turn before the process closed.
        return self.state != "limit_reached" and (
            self.deleted_turn_index is not None
            or (self.state in _TURN_STATES and self.turn_index is not None and not self.idle_under_ask)
        )

    @property
    def awaits_continue(self) -> bool:
        """A restored agent whose quit or crash cut a step: Idle at its prompt, offering Continue until the user's
        next turn. Only the user starts that turn, with Continue or a message, so mail never wakes it."""
        return self.state == "idle" and self.interrupted_step_at is not None

    def in_a_deleted_turn(self, *, launch_seq: int) -> bool:
        """Whether the agent may still run the turn whose start a records delete removed from the open launch
        ``launch_seq``, with no turn started since (``without_deleted_turns``): the row was in that turn at the
        delete (``deleted_turn_index``), or it is Working again after the delete. No stored start shows that
        turn open, so its readers take the row's word."""
        return self.turn_index is None and (
            self.deleted_turn_index is not None
            or (self.state == "working" and self.reseeded_launch_seq == launch_seq)
        )


def _launch(previous: SessionProjection | None, event: FactoryEventRow) -> SessionProjection | None:
    if not event.session_id or event.harness not in get_args(AgentHarness):
        return previous
    if previous and event.at < previous.launched_at:
        return previous
    reports = without_waiting_report(previous) if previous else None
    # A crash can leave the row on the start prompt of a confirmed Resume. The restore after it keeps the agent
    # Stopped for the Resume that typed nothing.
    held = previous.held_stop if previous else None
    if previous is not None and held is not None:
        previous = _stopped_again(previous, held, event.at)
    # The optional nested launch/metrics snapshot may be truncated in old
    # events. The launcher's stable identity and picks precede that payload.
    fields = ("name", "flow_agent", "sub_session", "stage_steps", "mode", "launch_mode", "model", "effort", "ultracode", "relaunch", "reopen_send_id", "trust_step",
              "prompt_follows", "for_picks")
    launch_fields = {key: event.data[key] for key in fields if key in event.data}
    if isinstance(launch_fields.get("name"), str) and not launch_fields["name"].strip():
        launch_fields["name"] = event.session_id
    try:
        launch = SessionLaunchingData.model_validate(launch_fields)
    except ValidationError:
        return previous
    pick = HarnessPick(
        harness=event.harness, mode=launch.mode, launch_mode=launch.launch_mode,
        model=launch.model, effort=launch.effort, ultracode=launch.ultracode,
    )
    # Start again after a Codex tab's trust step opens the agent with its
    # start line, as a first launch does, and a relaunch of the trust step
    # opens the trust step again, so neither carries the earlier state.
    fresh = launch.relaunch == "start_again" or launch.trust_step
    # A trust step's exit leaves the row Stopped, though no agent ran in its
    # process, so the relaunch after it brings the agent back as a restore does.
    # A refusal leaves the agent Stopped for another try. Reopen after that refusal, like an approved Library
    # follow-up, brings the agent back at its prompt. An actual Stop still carries over on an ordinary Reopen.
    # A Resume brings the agent back at its prompt too, unless the user confirmed one whose prompt desktop main types
    # next. That agent stays Stopped, with its line, stop time and Resume, until the prompt's turn starts, so the
    # reads before the prompt answer what the user reviewed (``session_resume``), a queued message keeps waiting
    # behind it, and a Resume that typed nothing is still offered.
    reopen_at_prompt = launch.relaunch == "reopen" and (
        launch.reopen_send_id is not None or (previous is not None and previous.line_code == "not_back")
    )
    stopped = (previous is not None and previous.state == "stopped" and not previous.trust_step and not fresh
               and (launch.relaunch != "resume" or launch.prompt_follows) and not reopen_at_prompt)
    prompt_follows = stopped and (launch.prompt_follows or held is not None)
    # A relaunch on the recorded conversation sends no start line, so its
    # first session.started leaves the agent at its prompt, as an
    # interrupted agent's restore does.
    resumed = previous is not None and not stopped and not fresh and launch.relaunch is not None
    interrupted_step_at = None
    offers_continue = False
    if previous is not None and launch.relaunch in {"restore", "resume"} and not fresh:
        interrupted_step_at = previous.interrupted_step_at
        if launch.relaunch == "restore" and previous.interrupted_on_restore:
            interrupted_step_at = interrupted_step_at or (previous.state_since if previous.state == "interrupted" else event.at)
        elif launch.prompt_follows and previous.state == "interrupted":
            # The confirmed Resume of an Interrupted agent keeps offering Continue until its prompt's turn starts.
            interrupted_step_at = interrupted_step_at or previous.state_since
            offers_continue = True
        elif launch.for_picks and previous.interrupted_on_restore:
            # Restart now cut the turn, and types nothing, so the agent comes back offering Continue.
            interrupted_step_at = interrupted_step_at or event.at
    # The new process waits on the same usage limit until its reset, so the
    # relaunch keeps the limit and its reset time unless that time has passed.
    limit = previous.line_args if resumed and previous is not None and previous.state == "limit_reached" else None
    if limit is not None and limit.until is not None and limit.until <= event.at:
        limit = None
    # A relaunch names the agent as its row did, or a fresh name when another
    # open agent took that one (``cowork.factory.relaunch``); any other later
    # launch keeps the row's stable name.
    line: LineCode = previous.line_code if previous is not None and stopped else (
        "interrupted_step" if offers_continue else "starting"
    )
    return SessionProjection(
        session_id=event.session_id, project_id=event.project_id, work_item_id=event.work_item_id,
        name=previous.name if previous is not None and launch.relaunch is None else launch.name,
        flow_agent=launch.flow_agent, sub_session=launch.sub_session, stage_steps=launch.stage_steps,
        sub_session_report=reports.sub_session_report if reports else None,
        asked_reports=reports.asked_reports if reports else [],
        harness=event.harness, pick=pick, state="stopped" if stopped else "starting",
        state_since=previous.state_since if stopped else event.at, last_signal_at=event.at,
        line_code=line, action_code="resume" if stopped or offers_continue else None,
        watch_level="none" if event.harness in HOSTED_HARNESSES else "full",
        conversation_count=previous.conversation_count if previous else 0,
        released_asks=previous.released_asks if previous and not fresh else {},
        harness_session_id=previous.harness_session_id if previous else None,
        turn_index=previous.turn_index if stopped else None,
        launched_at=event.at, launch_seq=event.seq,
        unread_mail=previous.unread_mail if previous else 0, held_mail=previous.held_mail if previous else 0,
        mail_badge=previous.mail_badge if previous else None, mail_holds=previous.mail_holds if previous else {},
        mail_batch_id=previous.mail_batch_id if previous else None,
        mail_delivered_through=previous.mail_delivered_through if previous else None,
        relaunched=previous is not None, awaiting_relaunch_start=previous is not None and not fresh,
        prompt_follows=prompt_follows,
        # The resume card of an agent whose records were deleted stays out of its prompt (``session_resume._note``).
        records_deleted=previous.records_deleted if previous and prompt_follows else False,
        conversation_had_turn=previous.conversation_had_turn if previous else False,
        restoring=resumed or (previous is not None and previous.state == "interrupted" and not fresh),
        interrupted_step_at=interrupted_step_at,
        resume_after_seq=previous.resume_after_seq if previous and launch.relaunch == "resume" and not fresh else None,
        resume_confirmed_at=previous.resume_confirmed_at if previous and launch.relaunch == "resume" and not fresh else None,
        resume_input_digest=previous.resume_input_digest if previous and launch.relaunch == "resume" and not fresh else None,
        restoring_limit=LineArguments(until=limit.until) if limit is not None else None,
        # A relaunch reuses the task folder, so the removal still waits for an end.
        engine_files_pending=previous.engine_files_pending if previous else False,
        # A pull request the agent opened before a records delete still finds it after a relaunch.
        kept_branch_owners=previous.kept_branch_owners if previous else [],
        trust_step=launch.trust_step,
    )


def _runs_on(row: SessionProjection, *, changes: dict[str, JsonValue], saved: bool) -> HarnessPick:
    """The picks the agent's process runs on after ``changes``. A pick the window ``saved`` for a Claude Code agent
    leaves them as they were, and every other change is one the process itself took."""
    running = row.runs_on or row.pick
    return running if saved else HarnessPick.model_validate({**running.model_dump(), **changes})


def without_deleted_turns(row: SessionProjection, *, at: datetime) -> SessionProjection:
    """The row once a records delete removed the start and turn events of its open launch.

    The turn index goes, so the next turn the hooks or the agent list number
    counts, whatever its index. The agent list numbers it from the turns it
    finds stored, which start again at 1. A row in a turn keeps that turn's
    index as ``deleted_turn_index``, since the agent may still run it. A
    Working row goes idle, as a turn's end leaves it, since its open turn's
    start is gone. The agent's next tool use or turn makes it Working again.
    """
    deleted = row.stop_turn_index if row.state in _TURN_STATES else row.deleted_turn_index
    row = without_waiting_report(row).model_copy(update={"turn_index": None, "deleted_turn_index": deleted,
                                 "resume_after_seq": None, "resume_input_digest": None, "resume_confirmed_at": None,
                                 "reply_question": None, "reply_waits_since": None})
    if row.state == "working":
        return _transition(row, "idle", "idle", at)
    return row


def _past_the_deleted_turn(*, current: SessionProjection, reduced: SessionProjection) -> SessionProjection:
    """Clear ``deleted_turn_index`` once the row numbers a turn, opens another conversation, or stops or ends."""
    if reduced.deleted_turn_index is None or (
        reduced.turn_index is None and reduced.state not in INACTIVE_SESSION_STATES
        and reduced.conversation_count == current.conversation_count
    ):
        return reduced
    return reduced.model_copy(update={"deleted_turn_index": None})


def _transition(row: SessionProjection, state: SessionState, line: LineCode, at: datetime, *,
                action: ActionCode | None = None, args: LineArguments | None = None) -> SessionProjection:
    return row.model_copy(update={
        "state": state, "state_since": at if state != row.state else row.state_since,
        "line_code": line, "line_args": args or LineArguments(), "action_code": action,
        "last_signal_at": max(row.last_signal_at, at), "held_stop": None,
    })


def _stopped_again(row: SessionProjection, held: HeldStop, at: datetime) -> SessionProjection:
    """The row back at the stop its confirmed Resume started from, whose time and line the user reviewed."""
    row = _transition(row, "stopped", held.line_code, at, action="resume", args=held.line_args)
    return row.model_copy(update={"state_since": held.since})


def _activity(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    return row.model_copy(update={"last_signal_at": max(event.at, row.last_signal_at)})


def _ask(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    data = event.data
    ask_id = data.get("ask_id")
    if not isinstance(ask_id, str) or not ask_id:
        return row
    settles = event.kind in {"ask.sent", "ask.answered", "ask.withdrawn", "ask.expired"}
    if row.state in INACTIVE_SESSION_STATES and not settles:
        return row
    outstanding = row.blocking_asks.copy()
    if event.kind == "ask.opened":
        if data.get("kind") not in WAITING_ASK_KINDS or data.get("page_id") or data.get("proposal"):
            return row
        if opened_ahead(kind=data.get("kind"), source=event.source):
            return row
        # Library questions are sidecar-owned. Their page metadata can have
        # fallen outside the stored preview after a particularly large card.
        if data.get("kind") == "question" and event.source == "sidecar" and "page_id" not in data:
            return row
        ask = BlockingAsk(
            ask_id=ask_id, from_agent_list=event.source == "agent_view", kind=data["kind"], source=event.source,
            tool_use_id=data.get("tool_use_id"), tool_name=data.get("tool_name"),
        )
        if row.harness in HOSTED_HARNESSES and row.stop_attempt and ask.yields_to_stop(how=row.stop_attempt.how):
            # The turn can open its sign-off after the click, including while writing the note.
            return row.model_copy(update={"released_asks": {**row.released_asks, event.seq: ask}})
        outstanding[event.seq] = ask
        between_turns = row.idle_under_ask or row.state in {"idle", "waiting_outside"}
        row = row.model_copy(update={"blocking_asks": outstanding, "idle_under_ask": between_turns})
        return _transition(row, "needs_you", "needs_you", event.at)
    if event.kind == "ask.returned":
        # The tab never applied the sent answer, so it still asks and the agent waits again, or a part's call waits on
        # the sub-issues' card that opened ahead of it.
        opened_seq = data.get("opened_seq")
        if not isinstance(opened_seq, int) or opened_seq in outstanding:
            return row
        outstanding[opened_seq] = BlockingAsk(ask_id=ask_id, from_agent_list=False, tool_name=data.get("tool_name"))
        row = row.model_copy(update={"blocking_asks": outstanding})
        return _transition(row, "needs_you", "needs_you", event.at)
    # A delivered answer ends the wait. The ask's own close, when the harness's record settles it, then finds
    # nothing left to release.
    if not settles:
        return row
    opened_seq = data.get("opened_seq")
    if opened_seq is None:
        matches = [seq for seq, ask in (outstanding | row.released_asks).items() if ask.ask_id == ask_id]
        if len(matches) != 1:
            return row
        opened_seq = matches[0]
    if opened_seq in row.released_asks and row.released_asks[opened_seq].ask_id == ask_id:
        remaining = row.released_asks.copy()
        del remaining[opened_seq]
        return row.model_copy(update={"released_asks": remaining})
    if opened_seq not in outstanding or outstanding[opened_seq].ask_id != ask_id:
        return row
    del outstanding[opened_seq]
    row = row.model_copy(update={"blocking_asks": outstanding})
    if row.state in INACTIVE_SESSION_STATES:
        # The agent stays stopped. Its next turn then waits on no ask that is already settled.
        return row
    if row.state == "needs_you" and not outstanding:
        if row.idle_under_ask:
            return _between_turns(row.model_copy(update={"idle_under_ask": False}), event.at)
        return _transition(row, "working", "working", event.at)
    return _activity(row, event)


def _between_turns(row: SessionProjection, at: datetime) -> SessionProjection:
    """The row once an answer leaves it with no turn running: waiting on the background tasks or crons its last
    turn's end counted, or idle."""
    args = LineArguments(background_tasks=row.background_tasks, recurring_crons=row.recurring_crons)
    if row.background_tasks:
        return _transition(row, "waiting_outside", "background_tasks", at, args=args)
    if row.recurring_crons:
        return _transition(row, "waiting_outside", "recurring_crons", at, args=args)
    return _transition(row, "idle", "idle", at)


def _degraded(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    level = event.data.get("watch_level")
    reason = event.data.get("reason")
    if reason in get_args(ToolsCause):
        # Only the launcher knows which tools its launch gave the agent. The watch stays as hooks set it.
        return row.model_copy(update={"tools_cause": reason}) if event.source == "launcher" else row
    if level is None:
        if reason == "agent_view_disabled":
            level = "none"
        elif reason in ("sidecar_restarted", "trust_declined", "no_hooks", *MANAGED_HOOK_CAUSES):
            level = "agent_list"
    if level not in ("agent_list", "none"):
        return row
    if reason == "sidecar_restarted" and row.watch_level != "full" and row.watch_cause not in (None, reason):
        # The row already reads less than every hook for another cause, such
        # as hooks that never reach the sidecar, which the restart doesn't end.
        return _activity(row, event)
    cause = reason if reason in get_args(WatchCause) else None
    gap_since = row.managed_hook_gap_since
    if cause == "no_hooks":
        gap_since = None
    elif cause in MANAGED_HOOK_CAUSES and event.data.get("gap"):
        gap_since = datetime.fromisoformat(event.data["gap"][0])
    row = row.model_copy(update={"watch_level": level, "watch_cause": cause, "seen_hook": False,
                                 "hook_before_restart": row.seen_hook or row.hook_before_restart,
                                 "managed_hook_gap_since": gap_since,
                                 # The agent list shows the process, so its later exit is no failed start.
                                 "prompt_follows": row.prompt_follows and event.source != "agent_view",
                                 "watch_checked_at": event.at if event.source == "agent_view" else row.watch_checked_at})
    if event.source == "agent_view" and row.held_stop is not None:
        return _stopped_again(row, row.held_stop, event.at)
    if event.source == "agent_view" and row.state in STARTING_SESSION_STATES:
        # Claude Code's agent list shows a process only once it is past its
        # start prompts. Its busy or waiting row follows as its own event.
        return _transition(row, "idle", "idle", event.at)
    return _activity(row, event)


def _in_its_start(row: SessionProjection) -> bool:
    """Whether the row's process hasn't come up yet: the row reads a start state, or it stays Stopped through a
    confirmed Resume (``prompt_follows``) with no first start, no turn and no place in the agent list yet."""
    return row.state in STARTING_SESSION_STATES or (
        row.state == "stopped" and row.prompt_follows and row.awaiting_relaunch_start
    )


def _failed(row: SessionProjection, event: FactoryEventRow, *, in_hook: bool | None = None) -> SessionProjection:
    """``in_hook`` says whether a hook reported the failure, by default when ``event`` is a hook's."""
    exit_code = event.data.get("exit_code")
    line: LineCode = "failed_exit" if type(exit_code) is int else "failed"
    if row.state == "waiting_on_setup" or (row.state == "waiting_on_trust" and row.harness != "codex_tab"):
        # Claude Code's first-run setup ends in its folder-trust prompt.
        line = "trust_not_accepted"
    elif row.state == "waiting_on_approval":
        line = "managed_settings_rejected"
    action: ActionCode | None = None
    if row.harness == "claude_code":
        action = "open_terminal" if _in_its_start(row) else "resume"
    elif row.harness == "codex_tab" and row.state in STARTING_SESSION_STATES:
        action = "open_terminal"
    args = LineArguments(exit_code=exit_code if type(exit_code) is int else None)
    in_hook = event.source == "hook" if in_hook is None else in_hook
    row = row.model_copy(update={"blocking_asks": {}, "failed_in_hook": in_hook})
    return _transition(row, "failed", line, event.at, action=action, args=args)


def _phantom(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """The sidecar's end of a drained turn no hook confirmed, or of a turn
    whose prompt the user's take-back key put back in the input
    (``tray_phantoms``). The StopFailure that drained a phantom's queue,
    which the drained turn kept historical, shows now, as the hook's own
    failure, so a clean exit after it still ends the row. A ``historical``
    restored end, of a queued prompt the box holds again while the turn it
    queued under runs on, settles nothing."""
    if row.state not in {"working", "idle"} or row.blocking_asks or event.data.get("historical") is True:
        return row
    hidden = event.data.get("hidden")
    if hidden == "failed" or (hidden == "limit.reached" and row.pick.launch_mode == "mindshub"):
        return _failed(row, event, in_hook=True)
    if hidden == "limit.reached" and row.pick.launch_mode == "own_login":
        return _transition(row, "limit_reached", "limit_reached", event.at)
    if row.state == "working":
        return _transition(row, "idle", "idle", event.at)
    return row


def _conversation(row: SessionProjection, event: FactoryEventRow, *, first: bool) -> SessionProjection:
    conversation = event.harness_session_id
    if first and row.conversation_count:
        if row.awaiting_relaunch_start:
            # A resumed conversation keeps its index. A fresh harness id
            # replaces an empty slot or opens the next conversation after work.
            fresh = conversation is not None and conversation != row.harness_session_id
            return _activity(row.model_copy(update={
                "awaiting_relaunch_start": False,
                "harness_session_id": conversation or row.harness_session_id,
                "conversation_count": row.conversation_count + int(fresh and row.conversation_had_turn),
                "conversation_had_turn": row.conversation_had_turn and not fresh,
                "turn_index": None if fresh else row.turn_index, "engine_turn_id": None if fresh else row.engine_turn_id,
            }), event)
        if row.harness_session_id is None and conversation is not None:
            return _activity(row.model_copy(update={"harness_session_id": conversation}), event)
        return row
    previous_id = event.data.get("previous_harness_session_id")
    if previous_id and row.harness_session_id and previous_id != row.harness_session_id:
        return row
    return _activity(row.model_copy(update={
        "conversation_count": row.conversation_count + 1, "harness_session_id": conversation, "turn_index": None, "engine_turn_id": None,
        "awaiting_relaunch_start": False, "conversation_had_turn": False,
    }), event)


def _session_started(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    row = _conversation(row, event, first=True)
    if row.held_stop is not None:
        return _stopped_again(row, row.held_stop, event.at)
    if row.restoring or row.state == "interrupted":
        limit = row.restoring_limit
        row = row.model_copy(update={"restoring": False, "restoring_limit": None})
        if limit is not None:
            return _transition(row, "limit_reached", "limit_reached", event.at, args=limit)
        if row.interrupted_step_at is not None:
            # The relaunch runs at its prompt and takes the user's messages. Its line offers Continue for the cut
            # step until the user's next turn, and nothing starts a turn there before it (``awaits_continue``).
            return _transition(row, "idle", "interrupted_step", event.at, action="resume")
        return _transition(row, "idle", "idle", event.at)
    if row.state in STARTING_SESSION_STATES:
        return _transition(row, "working", "working", event.at)
    return row


def _limit_resumed(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """A usage limit has passed: the agent goes on, or waits on an ask it opened before the limit."""
    if row.blocking_asks:
        return _transition(row, "needs_you", "needs_you", event.at)
    return _transition(row, "working", "working", event.at)


def _codex_model_request(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """A Codex tab's model request, as its Pre and PostModelRequest hooks observe it.

    Only the conversation's own thread speaks for the row; a subagent's
    requests run on a thread of their own. Only a ``sampling`` request opens
    work at Idle or in a start state, or ends a usage limit. A ``/compact``
    sends its compaction requests and no Stop after them, so a compaction
    leaves the row as it was, a restored tab's Starting included, where
    ``codex resume`` runs no hook before the user's first action. A
    completed sampling request at LimitReached shows that the limit has
    passed, as ``limit.resumed`` does. A failed request keeps a Working row
    Working with the line that Codex may retry, until a completed one.
    """
    data = event.data
    if data.get("thread_id") not in (None, event.harness_session_id):
        return row
    sampling = data.get("kind") == "sampling"
    if row.state == "limit_reached":
        return _limit_resumed(row, event) if sampling and data.get("phase") == "completed" else row
    if sampling and (row.state in STARTING_SESSION_STATES or row.state == "idle"):
        row = _transition(row, "working", "working", event.at)
    if row.state != "working":
        return row
    if data.get("phase") == "failed":
        return _transition(row, "working", "model_request_failed", event.at)
    if data.get("phase") == "completed" and row.line_code == "model_request_failed":
        return _transition(row, "working", "working", event.at)
    return row


def _turn(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    data = event.data
    index = data.get("turn_index")
    if type(index) is not int or (row.turn_index is not None and index < row.turn_index):
        return row
    if event.kind == "turn.started":
        if row.state == "stopped" and row.turn_index is not None and index <= row.turn_index:
            return row
        opened_by = data.get("opened_by")
        if opened_by == "peer_message" and index == row.turn_index and row.state not in {"idle", "waiting_outside"}:
            # The message joined the turn that runs, whose own opener and holds stay.
            return row
        engine_id = None
        if row.harness in STREAM_SOURCES:
            engine_id = (row.engine_turn_id if row.turn_index == index else None) or data.get("engine_turn_id")
        if opened_by != "mail":
            row = row.model_copy(update={"woken_by": None, "woken_by_fallback": None, "woken_by_others": 0,
                                         "mail_wake_offers": []})
        if not row.awaiting_relaunch_start:
            row = _conversation(row, event, first=True)
        row = row.model_copy(update={"turn_index": index, "engine_turn_id": engine_id, "conversation_had_turn": True,
                                     "idle_under_ask": False, "prompt_follows": False})
        if row.state == "needs_you" or row.blocking_asks:
            if event.source != "agent_view":
                return _transition(row, "needs_you", "needs_you", event.at)
            # The fallback adapter reconciles its observed waiting/busy pair.
            # A separate permission/question hold needs its own settlement.
            remaining = {seq: ask for seq, ask in row.blocking_asks.items() if not ask.from_agent_list}
            row = row.model_copy(update={"blocking_asks": remaining})
            if remaining:
                return _transition(row, "needs_you", "needs_you", event.at)
        if row.state in {"failed", "stopped", "interrupted", "limit_reached"} and opened_by not in _REVIVING_OPENERS:
            return row
        if row.state == "limit_reached" and opened_by == "task_notification":
            return row
        return _transition(row, "working", "working", event.at)
    if row.harness in STREAM_SOURCES and row.blocking_asks and row.turn_index is not None and index != row.turn_index:
        # A terminal for another turn cannot settle the current approval.
        return row
    row = row.model_copy(update={"turn_index": index, "conversation_had_turn": True})
    if row.harness in STREAM_SOURCES:
        reason = data.get("reason")
        if row.state in {"interrupted", "failed"}:
            return row
        if reason == "failed":
            return _failed(row, event)
        if reason in ENGINE_INTERRUPTION_REASONS:
            state = "stopped" if reason == "interrupt" else "interrupted"
            # A turn the watchdog or a stalled view cut while Cowork stayed open reads apart from a quit's.
            line: LineCode = "turn_cut" if state == "interrupted" and data.get("cut") is True else state
            row = row.model_copy(update={"blocking_asks": {}})
            return _transition(row, state, line, event.at, action="resume")
    elif data.get("reason") in {"failed", "interrupted"}:
        return row
    background = None
    if event.source == "hook" and data.get("reason") == "stop":
        tasks = data.get("background_tasks")
        crons = data.get("session_crons")
        count = tasks.get("count") if isinstance(tasks, dict) else 0
        wakeups = crons.get("count") if isinstance(crons, dict) else 0
        recurring = wakeups if isinstance(crons, dict) and crons.get("recurring") is True else 0
        background = LineArguments(
            background_tasks=count if type(count) is int and count > 0 else 0,
            recurring_crons=recurring if type(recurring) is int and recurring > 0 else 0,
        )
        row = row.model_copy(update={
            "background_tasks": background.background_tasks, "recurring_crons": background.recurring_crons,
            "background_task": name if isinstance(tasks, dict) and isinstance(name := tasks.get("name"), str) else None,
            "pending_wakeups": wakeups if type(wakeups) is int and wakeups > 0 else 0,
        })
    if row.state == "needs_you":
        return row.model_copy(update={"idle_under_ask": True})
    if row.state in INACTIVE_SESSION_STATES or row.state == "limit_reached":
        return row
    if row.state == "waiting_outside" and (background is None or row.line_args.reason is not None):
        return row
    if background is not None:
        if background.background_tasks:
            return _transition(row, "waiting_outside", "background_tasks", event.at, args=background)
        if background.recurring_crons:
            return _transition(row, "waiting_outside", "recurring_crons", event.at, args=background)
        if row.state == "waiting_outside":
            return _transition(row, "waiting_outside", "waiting_outside", event.at)
    return _transition(row, "idle", "idle", event.at)


def _ran_late(event: FactoryEventRow) -> bool:
    """``events.ran_late`` on a stored ``tool.used`` row.

    Every append stores a validated ``ToolUsedData`` whose late flags precede its bounded input
    (``event_stream._event_preview``), so every appended row validates again here. A row that fails to validate
    came from somewhere other than an append, and the reducer reads it as a step that ran in time.
    """
    try:
        data = ToolUsedData.model_validate(event.data)
    except ValidationError:
        return False
    return ran_late(data)


def _report_ask_after(row: SessionProjection, ask: ReportAsk, event: FactoryEventRow) -> ReportAsk:
    """``ask`` once ``event`` gave the agent its line, started a turn or ended one."""
    if event.kind == "sub_session.report_line" and event.data["state"] == "given":
        if row.harness not in HOSTED_HARNESSES:
            # Code queues the line and an Anton chat starts a turn on it, so the next turn is the line's.
            return ask.model_copy(update={"stage": "given"})
        if ask.stage == "waiting":
            # Typed into a running turn, the line reaches the agent at that turn's next step.
            running = row.state in _TURN_STATES
            return ask.model_copy(update={"stage": "open" if running else "given",
                                          "turn_index": row.turn_index if running else None})
    elif event.kind == "turn.started":
        # The hook of a turn can land before desktop main says that it typed the line, and a line typed as a turn ended
        # opens the next one. Both turns carry the line.
        if ask.stage == "given" or ask.line in (event.data.get("prompt") or ""):
            return ask.model_copy(update={"stage": "open", "turn_index": event.data["turn_index"]})
    if ask.stage == "open" and (row.state not in _TURN_STATES or row.turn_index != ask.turn_index):
        return ask.model_copy(update={"stage": "over"})
    return ask


def _reported(row: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """The sub-session's row after a press of "Report to {agent}", after its line went or was dropped, or after a report
    arrived. While the line still waits, what the agent sends is not the report the press asked for."""
    if row.sub_session is None:
        return row
    report, ask, data = row.sub_session_report or SubSessionReport(), row.report_ask, event.data
    if event.kind == "sub_session.report_asked" and event.source == "window":
        return row.model_copy(update={
            "sub_session_report": SubSessionReport(asked_at=event.at, to=data["to"]),
            "report_ask": ReportAsk(line=data["line"], before=row.sub_session_report),
        })
    if ask is not None and event.kind == "sub_session.report_line" and data["state"] == "dropped":
        return row.model_copy(update={"sub_session_report": ask.before, "report_ask": None})
    if event.kind == "mail.sent" and data.get("to_session_id") == row.sub_session.parent_session_id:
        if ask is not None and ask.stage in ("waiting", "given"):
            return row
        asked = ask is not None and ask.stage == "open"
        return row.model_copy(update={
            "sub_session_report": report.model_copy(update={"arrived_at": event.at, "to": "parent"}),
            "report_ask": None,
            "asked_reports": [*row.asked_reports, data["mail_id"]] if asked else row.asked_reports,
        })
    if event.kind == "report.written" and data.get("report_kind") == "findings":
        # The parent may end after the press, so the report the press sent there lands in the findings instead.
        if (report.asked_at is None or (ask is not None and ask.stage in ("waiting", "given"))
                or (report.to == "parent" and report.arrived_at is not None)):
            return row
        return row.model_copy(update={
            "sub_session_report": report.model_copy(update={"arrived_at": event.at, "to": "findings"}),
        })
    if event.kind == "turn.started" and data.get("opened_by") == "user" and report.arrived_at is not None:
        # The person gave it more to do, which no report covers yet, so it waits on them again.
        return row.model_copy(update={"sub_session_report": None, "report_ask": None})
    if ask is None or (after := _report_ask_after(row, ask, event)) == ask:
        return row
    return row.model_copy(update={"report_ask": after})


def without_waiting_report(row: SessionProjection) -> SessionProjection:
    """The row once its process ends or its records go: a press whose line never went is taken back."""
    ask = row.report_ask
    if ask is None:
        return row
    return row.model_copy(update={
        "report_ask": None,
        "sub_session_report": ask.before if ask.stage in ("waiting", "given") else row.sub_session_report,
    })


def reduce_session(current: SessionProjection | None, event: FactoryEventRow) -> SessionProjection | None:
    """Apply a bounded stored row. Irrelevant events return the original projection."""
    if event.kind == "session.launching" and event.source == "launcher":
        return _launch(current, event)
    if current is None:
        return current
    if event.data.get("historical") is True and (
        (event.kind in {"turn.ended", "failed", "limit.reached"} and event.source == "hook")
        or (event.kind == "adapter.degraded" and event.source == "otel")
    ):
        return current
    if event.kind == "tool.used" and event.source == "hook" and _ran_late(event):
        return current
    row = current
    kind, source, data = event.kind, event.source, event.data
    if kind == "session.started" and source == "hook" and data.get("legacy_restore") is True:
        interrupted_at = (row.interrupted_step_at or row.state_since) if row.interrupted_on_restore else None
        row = row.model_copy(update={"awaiting_relaunch_start": True, "restoring": row.state != "stopped",
                                     "interrupted_step_at": interrupted_at})
    if row.relaunched and event.at < row.launched_at:
        return row
    claude = row.harness == "claude_code"
    harness_source = STREAM_SOURCES.get(row.harness, "hook")
    fallback = claude and source == "agent_view"
    codex_telemetry = row.harness == "codex_tab" and source == "otel"
    if source in {"engine", "hook", "agent_view", "anton_stream"} and source != harness_source and not fallback:
        return row
    first_after_relaunch = row.awaiting_relaunch_start and kind == "session.started"
    if ((source in {harness_source, "agent_view"} or codex_telemetry)
            and kind != "conversation.started" and not first_after_relaunch
            and row.harness_session_id and event.harness_session_id
            and row.harness_session_id != event.harness_session_id):
        return row
    reduced = _reduce_signal(row=row, event=event, claude=claude, harness_source=harness_source, fallback=fallback)
    # The user's turn ends the offer to continue a cut step, and so does another session's message or a finished
    # background task's notice. So does any turn of a restored agent at its prompt, since the conversation then moved
    # past the cut step.
    if (row.interrupted_step_at is not None and kind == "turn.started" and reduced.state == "working"
            and source == harness_source and (data.get("opened_by") in _REVIVING_OPENERS or row.awaits_continue)):
        reduced = reduced.model_copy(update={"interrupted_step_at": None})
    if reduced.records_deleted and kind == "turn.started" and data.get("opened_by") in _REVIVING_OPENERS:
        reduced = reduced.model_copy(update={"records_deleted": False})
    if (claude and row.state == "stopped" and reduced.state == "working" and row.last_stop_sent_at
            and source == "hook" and kind == "turn.started" and data.get("opened_by") == "user"
            and row.last_stop_sent_at <= event.at <= row.state_since
            and (row.turn_index is None or reduced.turn_index is not None and reduced.turn_index > row.turn_index)):
        reduced = reduced.model_copy(update={"line_code": "stopped_then_sent", "last_stop_sent_at": None})
    elif row.stop_attempt is not None or row.past_stops or kind == "stop.requested":
        reduced = apply_stop(current=row, reduced=reduced, event=event)
    if reduced.released_asks and (reduced.conversation_count != row.conversation_count or reduced.state == "done"):
        reduced = reduced.model_copy(update={"released_asks": {}})
    reduced = _cut(current=row, reduced=_reported(reduced, event), event=event)
    reduced = _reply_question(current=row, reduced=reduced, event=event)
    return _ending_process(current=row, reduced=_past_the_deleted_turn(current=row, reduced=reduced), event=event)


#: A session in one of these had its last turn cut.
CUT_STATES: frozenset[SessionState] = frozenset({"stopped", "interrupted", "failed"})
#: The openers of a turn that the user asked for.
_USERS_OPENERS = frozenset({"user", "resume", "start_line"})


def _cut(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """Keep when the agent's turn was cut (``SessionProjection.cut_at``)."""
    data = event.data
    if event.kind == "turn.started":
        opened = reduced.turn_index != current.turn_index and data.get("opened_by") in _USERS_OPENERS
        return reduced.model_copy(update={"cut_at": None}) if opened and reduced.cut_at is not None else reduced
    interrupted = (event.kind == "turn.ended" and data.get("reason") == "interrupt"
                   and data.get("turn_index") == reduced.turn_index)
    # The confirmation of a stop can come after the turn that followed it, which the user's own prompt opened or not.
    stopped_before_next = (event.kind == "stopped" and data.get("next_prompt") is True
                           and (data.get("next_peer_message") is True or data.get("next_task_notification") is True))
    if interrupted or stopped_before_next or (reduced.state in CUT_STATES and current.state not in CUT_STATES):
        return reduced.model_copy(update={"cut_at": event.at})
    return reduced


def _reply_question(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """Keep the question a turn ended on until the agent's next turn or conversation, and note when the agent waits on
    it. An ask that holds the agent drops it, since its answer puts the agent back to work."""
    if event.kind == "turn.ended" and reduced.state == "idle" and event.data.get("reason") == "stop":
        asked = event.data.get("question")
        question = None if asked is None else ReplyQuestion.model_validate(asked)
        if question == reduced.reply_question and reduced.reply_waits_since is None:
            return reduced
        return reduced.model_copy(update={"reply_question": question, "reply_waits_since": None})
    if reduced.reply_question is None:
        return reduced
    if reduced.state in _TURN_STATES or reduced.conversation_count != current.conversation_count:
        return reduced.model_copy(update={"reply_question": None, "reply_waits_since": None})
    if event.kind == "waiting.user" and reduced.state == "idle" and reduced.reply_waits_since is None:
        return reduced.model_copy(update={"reply_waits_since": event.at})
    return reduced


def _ending_process(*, current: SessionProjection, reduced: SessionProjection, event: FactoryEventRow) -> SessionProjection:
    """Set ``ending_process`` at a stop whose process desktop main ends next, and clear it once desktop main is done
    with that process or the agent is no longer Stopped, as when the user's own prompt started a turn first."""
    data = event.data
    if event.kind == "stopped" and data.get("ends_process") is True and reduced.state == "stopped" != current.state:
        ending = EndingProcess(attempt_id=data["attempt_id"], since=event.received_at)
        return reduced.model_copy(update={"ending_process": ending})
    ending = reduced.ending_process
    if ending is not None and (reduced.state != "stopped" or (
        event.kind == "stop.updated" and event.source in {"window", "sidecar"}
        and data.get("outcome") == "process_settled" and data.get("attempt_id") == ending.attempt_id
    )):
        return reduced.model_copy(update={"ending_process": None})
    return reduced


def _reduce_signal(*, row: SessionProjection, event: FactoryEventRow, claude: bool,
                   harness_source: str, fallback: bool) -> SessionProjection:
    kind, source, data = event.kind, event.source, event.data
    codex_tab = row.harness == "codex_tab"
    if codex_tab and row.trust_step and source in {"hook", "otel"}:
        # The setup process carries no task. Only Start again launches the agent.
        return row
    if codex_tab and kind == "adapter.degraded" and source == "launcher" and data.get("reason") == TRUST_STEP_REASON:
        # Desktop main runs the trust step in place of this launch's ``codex resume``, as only its spawn says. The
        # row keeps its state until the trust watcher's ``session.trust_pending`` or the process's exit.
        return row.model_copy(update={"trust_step": True})
    if row.harness == "anton" and source == "anton_stream" and kind == "session.ended" and data.get("reason") == CHAT_DELETED_REASON:
        if row.line_code == "chat_deleted":
            return row
        # Deleting the agent's chat ends the agent, whatever state its last turn left.
        return _transition(row.model_copy(update={"blocking_asks": {}}), "done", "chat_deleted", event.at)
    if not claude and source == "engine" and kind == "session.ended":
        line = _ENGINE_TASK_END_LINES.get(data.get("reason"))
        if line is not None:
            if row.line_code in {line, "task_deleted"}:
                return row
            # Deleting or archiving the engine task can happen after its
            # agent ended. Keep its row and records, updating the end reason.
            return _transition(row.model_copy(update={"blocking_asks": {}}), "done", line, event.at)
    # The CLI can send its final hook before the desktop observes the process
    # result. That receipt still reports a failed exit or an interrupted turn.
    hosted_process_result = row.harness in HOSTED_HARNESSES and source == "launcher" and (
        kind == "interrupted" or (kind == "failed" and data.get("reason") == "process_exit")
    )
    if (kind == "session.ended" and claude and source == "launcher" and data.get("reason") == "transcript_missing"
            and row.state != "done"):
        return _transition(row.model_copy(update={"blocking_asks": {}, "interrupted_step_at": None}),
                           "done", "transcript_missing", event.at, action="resume")
    if (kind == "session.ended" and row.harness in HOSTED_HARNESSES and source == "launcher"
            and data.get("reason") == "transcript_missing"
            and row.state == "done" and row.line_code != "transcript_missing"):
        # The tray's Reopen of an ended Claude Code or Codex tab agent found its conversation file gone. The row
        # stays Ended, says why, and offers nothing, and Reopen turns off for each send then waiting on its reopen
        # (``session_resume.mark_missing_transcript_in_transaction``).
        return _transition(row, "done", "transcript_missing", event.at)
    if row.state == "done" and (row.line_code in {"ended_by_user", "transcript_missing"} or not hosted_process_result):
        return row
    if codex_tab and kind == "adapter.degraded" and source == "sidecar" and data.get("reason") == "sidecar_restarted":
        if row.watch_level == "telemetry":
            # Its hooks still don't reach Cowork, which the restart doesn't change, and Codex sends a
            # conversation's telemetry start only once, so nothing would bring back the row's telemetry level and
            # its /hooks direction. The event's gap is still recorded (``measurement_timing.observe_event``).
            return _activity(row, event)
        return _activity(row.model_copy(update={
            "watch_level": "none", "watch_cause": "sidecar_restarted", "seen_hook": False,
            "hook_before_restart": row.seen_hook or row.hook_before_restart,
        }), event)
    if (codex_tab and kind == "session.trust_pending" and source == "sidecar"
            and row.state == "starting" and row.watch_level == "none"):
        return _transition(row, "waiting_on_trust", "waiting_on_trust", event.at, action="open_terminal")
    if codex_tab and kind == "session.started" and source == "otel":
        if not event.harness_session_id or row.seen_hook or row.state in INACTIVE_SESSION_STATES:
            return row
        if not row.awaiting_relaunch_start:
            row = row.model_copy(update={"watch_level": "telemetry", "watch_cause": "no_hooks"})
        # A restore, Resume or Reopen runs ``codex resume``, which sends the conversation's telemetry start at once
        # and runs no hook, SessionStart included, until the user's first prompt. Desktop main resumes only while
        # Codex trusts Cowork's hooks, so the row takes the conversation as a resumed SessionStart would, a restored
        # row reads Idle, and the watch level stays ``none`` until the first hook moves it to ``full``.
        # SessionStart and telemetry share one conversation, in either arrival order.
        return _session_started(row, event)
    if codex_tab and source == "hook" and kind in {"model_request.observed", "tool.requested", "session.ended"}:
        row = _activity(row.model_copy(update={"watch_level": "full", "watch_cause": None, "seen_hook": True}), event)
        if kind == "model_request.observed":
            return _codex_model_request(row, event)
        if kind == "tool.requested":
            if row.state in STARTING_SESSION_STATES or row.state == "idle":
                return _transition(row, "working", "working", event.at)
            return row
    if kind == "adapter.degraded" and claude and source in {"agent_view", "sidecar", "launcher", "otel"}:
        return _degraded(row, event)
    if kind == "session.trust_pending" and fallback and _in_its_start(row) and not row.seen_hook:
        # The observer emits this signal after seeing the process with no hook
        # for the trust timeout. Startup silence by itself proves no wait.
        prompt = data.get("prompt")
        if prompt == "server_managed_settings" and row.pick.launch_mode == "own_login":
            state = "waiting_on_approval"
        elif prompt == "first_run_setup":
            # The launch said Claude Code's first-run setup was unfinished, which shows before the trust prompt.
            state = "waiting_on_setup"
        else:
            state = "waiting_on_trust"
        held = row.held_stop
        if row.state == "stopped":
            held = HeldStop(since=row.state_since, line_code=row.line_code, line_args=row.line_args)
        row = row.model_copy(update={"watch_level": "agent_list"})
        # The folder a folder-trust prompt asks about, so the row can offer the Project's trust question for it.
        waiting = SessionTrustPendingData.model_validate(data)
        args = LineArguments(trust_folder=waiting.trust_folder, more_folders=waiting.more_folders,
                             answerable_any=waiting.answerable_any)
        row = _transition(row, state, state, event.at, action="open_terminal", args=args)
        return row.model_copy(update={"held_stop": held})
    if kind.startswith("ask.") and source in {harness_source, "agent_view", "window", "mcp", "sidecar"}:
        changed = _ask(row, event)
        if claude and source == "hook" and row.state not in INACTIVE_SESSION_STATES:
            # The agent list may have observed the answer already. The later
            # settlement hook still proves hooks are arriving again.
            settlement = kind in {"ask.answered", "ask.withdrawn"} and bool(data.get("ask_id"))
            if changed is not row or (settlement and not row.seen_hook):
                changed = changed.model_copy(update={"watch_level": "full", "watch_cause": None, "seen_hook": True})
                if changed.state in STARTING_SESSION_STATES:
                    return _transition(changed, "working", "working", event.at)
                return _activity(changed, event)
        if codex_tab and source == "hook" and kind == "ask.opened" and changed is not row:
            # Only Codex's hooks open a tab's hook ask, its PermissionRequest hook's call included.
            return changed.model_copy(update={"watch_level": "full", "watch_cause": None, "seen_hook": True})
        if changed is not row and fallback and not row.seen_hook:
            return changed.model_copy(update={"watch_level": "agent_list"})
        return changed
    interrupt_source = "launcher" if row.harness in HOSTED_HARNESSES else harness_source
    if kind == "interrupted" and source == interrupt_source and row.state != "failed":
        row = row.model_copy(update={"blocking_asks": {}})
        if row.held_stop is not None:
            # Cowork quit at the start prompt of a confirmed Resume, which cut no work.
            return _stopped_again(row, row.held_stop, event.at)
        return _transition(row, "interrupted", "interrupted", event.at, action="resume")
    if kind == "failed" and source == "hook" and data.get("reason") == "rate_limit" and row.pick.launch_mode == "own_login":
        kind = "limit.reached"
    if kind == "failed" and source in {harness_source, "launcher"}:
        if source == "hook":
            row = row.model_copy(update={"watch_level": "full", "watch_cause": None, "seen_hook": True})
        return _failed(row, event)
    if kind == "session.ended" and source in {"launcher", harness_source}:
        reason = data.get("reason")
        if row.state == "stopped" and row.harness in HOSTED_HARNESSES and source == "hook" and reason != "end_agent":
            # The same hook arrives for /exit and for Cowork closing the PTY.
            # The launcher's exit receipt distinguishes them in either order.
            return row
        if reason in {"clear", "resume", "fork"}:
            return row
        if source == "launcher" and reason == NOT_BACK_REASON:
            return _transition(row.model_copy(update={"blocking_asks": {}}), "stopped", "not_back", event.at, action="resume")
        if row.trust_step and source == "launcher" and reason == "process_exit":
            return _transition(row.model_copy(update={"blocking_asks": {}}), "stopped", "stopped", event.at, action="resume")
        if _in_its_start(row) and source == "launcher" and reason in _LAUNCH_FAILURE_REASONS:
            return _failed(row, event)
        # A nonzero process exit first writes a launcher failure, clearing failed_in_hook.
        clean_exit_after_turn_failure = row.state == "failed" and row.failed_in_hook and (
            source == "hook" or (source == "launcher" and reason == "process_exit")
        )
        # The user's End agent, and the end a work item's close carries out, are launcher events
        # (``session_end.end_session``). A hook that copies either reason ends a Failed or
        # Interrupted row no more than any hook end.
        users_end = source == "launcher" and reason in USER_END_REASONS
        if row.state in {"failed", "interrupted"} and not users_end and not clean_exit_after_turn_failure:
            return row
        line: LineCode = "ended_by_user" if codex_tab and users_end else "done"
        return _transition(row.model_copy(update={"blocking_asks": {}}), "done", line, event.at)
    if kind == "waiting.outside" and claude and source == "mcp" and row.state == "working":
        args = LineArguments(reason=data.get("reason"), until=data.get("until"))
        return _transition(row, "waiting_outside", "waiting_outside", event.at, args=args)
    # The sidecar moves a Claude Code agent's effort pick to the level a Stop reported once the user's /effort
    # cleared a composer pick (``resume_effort.observe_stop_effort``).
    if kind in {"model.changed", "effort.changed"} and (
        source in {harness_source, "window"} or (claude and kind == "effort.changed" and source == "sidecar")
    ):
        field = "model" if kind == "model.changed" else "effort"
        value = data.get("to_" + field)
        # None restores the harness's own pick: the default effort, or Anton's Model Router.
        if isinstance(value, str) or ("to_" + field in data and value is None):
            changes = {field: value}
            # A Claude Code effort pick carries its Ultracode beside the effort (``EffortChangedData.ultracode``).
            if kind == "effort.changed" and isinstance(data.get("ultracode"), bool):
                changes["ultracode"] = data["ultracode"]
            try:
                pick = HarnessPick.model_validate({**row.pick.model_dump(), **changes})
                runs_on = _runs_on(row, changes=changes, saved=claude and source == "window")
            except ValidationError:
                return row
            row = _activity(row.model_copy(update={
                "pick": pick, "runs_on": None if runs_on == pick else runs_on,
            }), event)
    if kind == "permission_mode.changed" and source == harness_source:
        mode = data.get("to_permission_mode")
        if not isinstance(mode, str) or not _PERMISSION_MODE.fullmatch(mode):
            return row
        return _activity(row.model_copy(update={"permission_mode": mode}), event)
    if source == "hook" and kind in _HOOK_ACTIVITY:
        row = _activity(row.model_copy(update={"watch_level": "full", "watch_cause": None, "seen_hook": True}), event)
    if kind == "waiting.cleared" and claude and source in {"mcp", "hook", "sidecar"} and row.state == "waiting_outside":
        if data.get("by") == "deadline":
            if source != "sidecar" or row.line_code != "waiting_outside" or row.line_args.until is None or event.at < row.line_args.until:
                return row
            return _transition(row, "idle", "wait_ended", event.at, args=row.line_args)
        return _transition(row, "working", "working", event.at)
    if kind == "turn.ended" and claude and source == "sidecar" and (
        data.get("phantom") is True or data.get("restored") is True
    ):
        return _phantom(row, event)
    if claude and source == "sidecar" and kind == "turn.started" and data.get("opened_by") == "mail":
        return _turn(row, event) if row.state == "idle" else row
    if source != harness_source and not fallback:
        return row
    if fallback and row.seen_hook:
        # A user Esc has no Stop hook. Busy can also confirm an answer made
        # in the terminal before its answer hook reaches the sidecar.
        confirms_answer = kind == "turn.started" and row.state == "needs_you"
        confirms_escape = kind == "turn.ended" and data.get("reason") in {"unknown", "interrupt"}
        if not (confirms_answer or confirms_escape):
            return row
    if source in {"engine", "anton_stream"} and kind in {"tool.used", "subagent.started", "compacted"}:
        row = _activity(row, event)
    if fallback and not row.seen_hook and kind in {"turn.started", "turn.ended"}:
        row = row.model_copy(update={"watch_level": "agent_list"})
    if kind == "conversation.started" and source == harness_source:
        return _conversation(row, event, first=False)
    if kind == "session.started" and source == harness_source:
        if claude and isinstance(model := data.get("model"), str):
            running = row.runs_on or row.pick
            reported = running.with_reported_model(model=model)
            if reported != running:
                # A save while the process started may already name a different model for the next resume.
                pick = row.pick
                if pick.model == running.model:
                    pick = pick.model_copy(update={"model": reported.model})
                row = row.model_copy(update={"pick": pick, "runs_on": None if reported == pick else reported})
        mode = data.get("permission_mode")
        if isinstance(mode, str) and _PERMISSION_MODE.fullmatch(mode):
            row = row.model_copy(update={"permission_mode": mode})
        return _session_started(row, event)
    if kind in {"turn.started", "turn.ended"}:
        return _turn(row, event)
    if (kind == "limit.reached" and row.harness in HOSTED_HARNESSES and source == "hook"
            and row.state not in INACTIVE_SESSION_STATES):
        if row.pick.launch_mode == "mindshub":
            return _failed(row, event)
        # A Codex tab always runs on the user's own sign-in, so its limit is a wait like Claude's own login.
        own_sign_in = row.harness == "codex_tab" or row.pick.launch_mode == "own_login"
        if codex_tab and row.state == "limit_reached" and row.line_args.until is None and data.get("resets_at"):
            return row.model_copy(update={"line_args": LineArguments(until=data["resets_at"])})
        # A Stop's wrap-up keeps its row Stopping while a turn runs, and a limit pauses that turn too.
        can_wait = row.state in {"working", "stopping"} or (codex_tab and (row.state == "idle" or row.state in STARTING_SESSION_STATES))
        if own_sign_in and can_wait and not row.blocking_asks:
            args = LineArguments(until=data.get("resets_at"))
            return _transition(row, "limit_reached", "limit_reached", event.at, args=args)
    if kind == "limit.resumed" and source == "hook" and row.state == "limit_reached":
        return _limit_resumed(row, event)
    if (kind == "tool.used" and source == harness_source
            and (row.state == "idle" or row.state in STARTING_SESSION_STATES or row.line_code == "model_request_failed")):
        return _transition(row, "working", "working", event.at)
    # A Codex compaction opens no work: a /compact typed in a restored tab before any prompt sends no Stop after it.
    if row.state in STARTING_SESSION_STATES and source == "hook" and kind in _HOOK_ACTIVITY and not (codex_tab and kind == "compacted"):
        return _transition(row, "working", "working", event.at)
    return row
