from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, computed_field, field_validator, model_validator

from cowork.coding.redaction import redact_text, sanitize
from cowork.factory.input_contracts import EngineSubmission, SubmittedInput
from cowork.coding.command_approvals import CommandWarning, command_warning
from cowork.coding.questions import PendingQuestion
from cowork.coding.repository_setup_models import TaskRepositorySetup

SCHEMA_VERSION = 1


def utc_now() -> datetime:
    return datetime.now(UTC)


class SessionStatus(str, Enum):
    ready = "ready"
    running = "running"
    awaiting_approval = "awaiting_approval"
    completed = "completed"
    cancelled = "cancelled"
    interrupted = "interrupted"
    failed = "failed"


class WorkspaceKind(str, Enum):
    git_worktree = "git_worktree"
    local_copy = "local_copy"
    direct_folder = "direct_folder"


class WorkspaceMode(str, Enum):
    """How a task's workspace relates to the user's folder.

    The mode is the user's choice; ``WorkspaceKind`` is what preparation
    produced for it. ``in_place`` works in the user's own folder and maps to
    ``direct_folder``; ``worktree`` isolates the task in a ``git_worktree``
    and needs a Git repository with a commit. ``local_copy`` remains only for
    tasks created before folders stopped being copied.
    """

    in_place = "in_place"
    worktree = "worktree"


class WorkspaceReasonCode(str, Enum):
    """Why a workspace mode is refused, stable so a client can word it in its own language."""

    git_unavailable = "git_unavailable"
    windows_sandbox_setup = "windows_sandbox_setup"
    not_a_repository = "not_a_repository"
    no_commits = "no_commits"
    in_place_unsupported_platform = "in_place_unsupported_platform"
    in_place_other_computer = "in_place_other_computer"
    no_local_checkout = "no_local_checkout"
    shared_repository = "shared_repository"


class WorkspaceModeOptions(BaseModel):
    """The modes a new task could run in, and the one it gets if it asks for none."""

    supported: list[WorkspaceMode]
    # ``None`` when no mode is possible for the folder, for example a folder
    # without Git where working in place is not offered.
    default: WorkspaceMode | None
    # Why working in the original folder is not offered, when it is not.
    in_place_unavailable_reason: str | None = None
    # Why a worktree is not offered for the folder, when it is not.
    worktree_unavailable_reason: str | None = None
    # The reasons above as codes, with the project folder each names, if any.
    # The English text stays for clients that predate the codes.
    in_place_unavailable_code: WorkspaceReasonCode | None = None
    in_place_unavailable_folder: str | None = None
    worktree_unavailable_code: WorkspaceReasonCode | None = None
    worktree_unavailable_folder: str | None = None
    # The folder isn't a Git repository and could be made one here.
    can_initialize_git: bool = False
    windows_local_setup: bool = False
    windows_local_ready: bool = False


class InitializeGitRequest(BaseModel):
    path: str | None = Field(default=None, min_length=1, max_length=32_768)
    project_id: str | None = Field(default=None, min_length=1, max_length=200)


class PermissionMode(str, Enum):
    read_only = "read_only"
    supervised = "supervised"
    workspace = "workspace"
    full_access = "full_access"


# The names people see for each mode, matching the pickers in the app. Read
# only is no longer offered for new work, but saved projects and tasks keep it.
PERMISSION_LABELS: dict[PermissionMode, str] = {
    PermissionMode.read_only: "Read only",
    PermissionMode.supervised: "Ask for approval",
    PermissionMode.workspace: "Approve for me",
    PermissionMode.full_access: "Full access",
}


# A reasoning effort is the model gateway's word for a level, advertised per
# model by MindsHub's /v1/models (GPT 5.6 Sol: none … max; Claude: low … max;
# Gemini: low … high). The server passes it through, so this only pins the shape
# of a level; cowork.coding.reasoning checks it against the chosen model's list.
ReasoningEffort = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,31}$")]
ServiceTier = Literal["standard", "priority"]
Personality = Literal["none", "friendly", "pragmatic"]
TaskMode = Literal["build", "plan"]


def effective_permission_mode(mode: PermissionMode, task_mode: TaskMode, writes_allowed: bool) -> PermissionMode:
    """The permission actually granted to the agent and to task checks."""
    if task_mode == "plan" or (not writes_allowed and mode != PermissionMode.full_access):
        return PermissionMode.read_only
    return mode


class TaskCapability(str, Enum):
    """Versioned user-visible operations an execution computer actually supports."""

    files = "files"
    review = "review"
    terminal = "terminal"
    project_actions = "project_actions"
    slash_commands = "slash_commands"
    task_controls = "task_controls"
    extensions = "extensions"
    platform_settings = "platform_settings"
    fork = "fork"
    open_workspace = "open_workspace"


class TaskCapabilities(BaseModel):
    files: bool = True
    review: bool = True
    terminal: bool = True
    project_actions: bool = True
    slash_commands: bool = True
    task_controls: bool = True
    extensions: bool = True
    platform_settings: bool = True
    fork: bool = True
    open_workspace: bool = True


class TerminalShellPreference(str, Enum):
    auto = "auto"
    bash = "bash"
    zsh = "zsh"
    fish = "fish"
    system = "system"
    pwsh = "pwsh"
    powershell = "powershell"
    cmd = "cmd"


class EventType(str, Enum):
    session = "session"
    user_message = "user_message"
    agent_message = "agent_message"
    reasoning = "reasoning"
    plan = "plan"
    tool = "tool"
    command = "command"
    file_change = "file_change"
    diff = "diff"
    child_work = "child_work"
    approval = "approval"
    usage = "usage"
    error = "error"
    command_result = "command_result"


class ApprovalDecision(str, Enum):
    approve_once = "approve_once"
    approve_session = "approve_session"
    deny = "deny"


class EngineCommand(BaseModel):
    name: str
    label: str
    description: str
    argument_hint: str | None = None
    action: Literal["turn", "goal", "compact", "status", "client"] = "turn"
    client_action: Literal["controls", "skills", "mcp", "fork", "terminal"] | None = None

    @model_validator(mode="after")
    def require_client_action(self) -> EngineCommand:
        if self.action == "client" and self.client_action is None:
            raise ValueError("client commands require a registered client action")
        if self.action != "client" and self.client_action is not None:
            raise ValueError("only client commands may register a client action")
        return self


class EngineCapabilities(BaseModel):
    manifest_version: int = 2
    id: str
    label: str
    adapter_version: str
    available: bool
    reason: str | None = None
    supports_steering: bool = False
    supports_approvals: bool = False
    supports_reasoning: bool = False
    supports_diff_events: bool = False
    supports_models: bool = False
    supports_terminal: bool = False
    features: dict[str, Literal["supported", "unsupported"]] = Field(default_factory=dict)
    commands: list[EngineCommand] = Field(default_factory=list)


class ExtensionEntry(BaseModel):
    id: str
    label: str
    description: str = ""
    status: str = "available"
    detail: str = ""
    path: str | None = None
    supersedes: list[ExtensionEntry] = Field(default_factory=list)


class ExtensionInventory(BaseModel):
    skills: list[ExtensionEntry] = Field(default_factory=list)
    mcp_servers: list[ExtensionEntry] = Field(default_factory=list)
    hooks: list[ExtensionEntry] = Field(default_factory=list)
    apps: list[ExtensionEntry] = Field(default_factory=list)
    plugins: list[ExtensionEntry] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    config_path: str | None = None


class RuntimePlatformStatus(BaseModel):
    platform: str
    windows_sandbox: str | None = None
    setup_started: bool = False


class CodingEvent(BaseModel):
    schema_version: int = SCHEMA_VERSION
    seq: int = 0
    timestamp: datetime = Field(default_factory=utc_now)
    type: EventType
    title: str = ""
    text: str = ""
    phase: Literal["started", "progress", "completed", "failed", "pending"] | None = None
    item_id: str | None = None
    turn_id: str | None = None
    source_event_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def bound_title(cls, value: str) -> str:
        return redact_text(value)[:512]

    @field_validator("text")
    @classmethod
    def bound_text(cls, value: str) -> str:
        # Agent output is untrusted and may be unbounded. Keep a generous event
        # ceiling while preventing one notification from exhausting memory/disk.
        return redact_text(value)[:32_768]

    @field_validator("data")
    @classmethod
    def bound_data(cls, value: dict[str, Any]) -> dict[str, Any]:
        bounded = sanitize(value)
        return bounded if isinstance(bounded, dict) else {}


class GrantedPath(BaseModel):
    """A path an access request asks for, and the access it asks: a glob pattern when Codex sent one."""

    path: str
    access: Literal["read", "write", "deny"]


class ChangedFile(BaseModel):
    """A file a patch writes, and how. A move deletes its source and creates its destination."""

    path: str
    kind: Literal["add", "update", "delete"]


class ApprovalGrant(BaseModel):
    """What a click on the card grants, from the request's structured fields (``approval_grant``)."""

    #: The files a file change writes, from the patch's item, which Codex starts before it asks (``PATCH_FILES``).
    files: list[ChangedFile] = Field(default_factory=list)
    paths: list[GrantedPath] = Field(default_factory=list)
    network: bool = False
    #: The folder a file change asks to write under for the rest of the task (Codex's ``grantRoot``).
    write_root: str | None = None
    #: What the request grants that the card can't name field by field, as Codex sent it, so the card shows all of
    #: what a click grants.
    other: str | None = None


class PendingApproval(BaseModel):
    id: str
    method: str
    kind: str
    title: str
    detail: str
    cwd: str | None = None
    risk: str
    scope: str
    grant: ApprovalGrant | None = None
    allow_session: bool = False
    #: What Always allow keeps allowing for the rest of the task: commands that start with these words, run in
    #: ``cwd``, as ``command_rule`` remembers them, or on a ``site`` card the site. Set whenever ``allow_session`` is: a card shows what it keeps.
    session_rule: str | None = None
    #: Approving runs ``detail`` as written and nothing else (``runs_only_the_command``).
    command_only: bool = False
    created_at: datetime = Field(default_factory=utc_now)

    @computed_field
    @property
    def session_warning(self) -> CommandWarning | None:
        """Why Always allow keeps more than its words say, as the Factory's card warns of the same rule: its program
        runs any code it is handed, or scripts the agent can edit. A card asks a second click for it."""
        return command_warning(self.session_rule) if self.session_rule else None


#: The titles of Code's records that open and close an engine approval or
#: question, and of the marker a Stop writes before it cancels them. The
#: Factory's engine adapter reads them (cowork/factory/engine_capture.py).
ANSWER_NEEDED = "Answer needed"
YOUR_ANSWERS = "Your answers"
QUESTION_CANCELLED = "Question cancelled"
APPROVAL_RESOLVED = "Approval resolved"
STOPPING_TASK = "Stopping task"


class ApprovalRecordData(BaseModel):
    """The data of Code's records of one engine approval.

    The pending record describes the request. The closing record carries the
    decision, or the status of a close: "expired", "withdrawn" or "failed"
    when no one decided, and "cancelled" on Stop's own deny.
    """

    model_config = ConfigDict(populate_by_name=True)

    approval_id: str = Field(alias="approvalId")
    kind: str | None = None
    cwd: str | None = None
    risk: str | None = None
    scope: str | None = None
    allow_session: bool | None = Field(default=None, alias="allowSession")
    session_rule: str | None = Field(default=None, alias="sessionRule")
    command_only: bool | None = Field(default=None, alias="commandOnly")
    decision: str | None = None
    status: str | None = None

    def record(self) -> dict:
        """The record's data, with only the fields its writer set."""
        return self.model_dump(by_alias=True, exclude_unset=True)


class QuestionRecordData(BaseModel):
    """The data of Code's records of one engine question; ``status`` is "expired" when the broker's own timer canceled it."""

    model_config = ConfigDict(populate_by_name=True)

    question_id: str = Field(alias="questionId")
    status: str | None = None

    def record(self) -> dict:
        """The record's data, with only the fields its writer set."""
        return self.model_dump(by_alias=True, exclude_unset=True)


class InputReference(BaseModel):
    name: str = Field(min_length=1, max_length=512)
    path: str = Field(min_length=1, max_length=32_768)
    kind: Literal["mention", "local_image"] = "mention"
    resource_id: str | None = Field(default=None, min_length=1, max_length=128)
    relative_path: str | None = Field(default=None, min_length=1, max_length=32_768)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    content_hash: str | None = Field(default=None, min_length=64, max_length=64)

    @model_validator(mode="after")
    def validate_precise_reference(self) -> InputReference:
        if bool(self.resource_id) != bool(self.relative_path):
            raise ValueError("resource_id and relative_path must be provided together")
        if bool(self.line_start) != bool(self.line_end):
            raise ValueError("line_start and line_end must be provided together")
        if self.line_start and self.line_end and self.line_end < self.line_start:
            raise ValueError("line_end must not be before line_start")
        return self


class QueuedInstruction(BaseModel):
    factory_input: EngineSubmission | None = None
    id: str
    prompt: str = Field(min_length=1, max_length=200_000)
    attachments: list[InputReference] = Field(default_factory=list, max_length=20)
    created_at: datetime = Field(default_factory=utc_now)

    @property
    def wrap_up_attempt_id(self) -> str | None:
        """The Factory Stop attempt whose wrap-up text this is, which only Factory queues
        (``cowork.factory.engine_wrap_up``)."""
        return self.factory_input.wrap_up_attempt_id if self.factory_input is not None else None


class TaskWorkspace(BaseModel):
    folder_id: str
    folder_name: str
    source_path: str
    workspace_path: str
    workspace_kind: WorkspaceKind
    repository_root: str | None = None
    base_revision: str | None = None
    base_branch: str | None = None
    task_branch: str | None = None
    reused_task_branch: bool = Field(default=False, exclude_if=lambda reused: not reused)
    source_dirty: bool = False


class SourceComment(BaseModel):
    id: str = Field(default="", max_length=512)
    author: str = Field(default="", max_length=512)
    body: str = Field(default="", max_length=20_000)
    url: str = Field(default="", max_length=8_192)
    created_at: str = Field(default="", max_length=120)
    body_truncated: bool = Field(default=False, exclude=True)


class SourceAttachment(BaseModel):
    id: str = Field(default="", max_length=512)
    title: str = Field(default="", max_length=512)
    url: str = Field(min_length=1, max_length=8_192)


class LinearIssueContext(BaseModel):
    """The issue's last update and the other issue identifiers visible from this scoped read."""

    updated_at: str = Field(max_length=120)
    parent: str | None
    related: list[str]
    blocks: list[str]
    blocked_by: list[str]
    relations_truncated: bool = Field(exclude_if=lambda truncated: not truncated)

    @field_validator("updated_at")
    @classmethod
    def _with_timezone(cls, value: str) -> str:
        if datetime.fromisoformat(value).tzinfo is None:
            raise ValueError("Linear issue update time has no time zone")
        return value


class SourceContext(BaseModel):
    provider: Literal["github", "linear", "slack"]
    kind: Literal["issue", "pull_request", "conversation"]
    url: str = Field(min_length=1, max_length=8_192)
    title: str = Field(default="", max_length=512)
    external_id: str = Field(default="", max_length=512)
    connection_name: str | None = Field(default=None, max_length=512)
    body: str = Field(default="", max_length=100_000)
    state: str = Field(default="", max_length=120)
    author: str = Field(default="", max_length=512)
    comments: list[SourceComment] = Field(default_factory=list, max_length=100)
    attachments: list[SourceAttachment] = Field(default_factory=list, max_length=100)
    # Factory reports bounded provider reads and issue links. Keep Code's serialized response unchanged.
    linear_context: LinearIssueContext | None = Field(default=None, exclude=True)
    comments_truncated: bool = Field(default=False, exclude=True)
    body_truncated: bool = Field(default=False, exclude=True)


class DeliveryRecord(BaseModel):
    provider: Literal["github", "linear", "slack"]
    action: Literal["progress", "result", "draft_pull_request", "complete_source"]
    target_url: str
    status: Literal["pending", "published", "failed"] = "pending"
    external_url: str | None = None
    detail: str = ""
    folder_id: str | None = None
    folder_name: str | None = None
    base_branch: str | None = None
    task_branch: str | None = None
    connection_name: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class DeliveryAutomationPolicy(BaseModel):
    fix_failing_checks: bool = False
    mark_ready_when_passing: bool = False
    merge_when_approved: bool = False
    complete_source_after_merge: bool = False
    archive_after_merge: bool = False
    max_fix_attempts: int = Field(default=2, ge=1, le=5)


class DeliveryAutomationState(BaseModel):
    fix_attempts: dict[str, int] = Field(default_factory=dict, max_length=128)


class DeliveryAutomationClaimRequest(BaseModel):
    fingerprint: str = Field(min_length=1, max_length=512)


class DeliveryAutomationClaim(BaseModel):
    claimed: bool
    attempts: int
    limit: int


class ResolvedSkill(BaseModel):
    id: str
    kind: Literal["skill", "instructions", "workflow"]
    name: str
    description: str = ""
    origin: Literal["team", "personal", "built_in"]
    source_id: str | None = None
    source_name: str
    source_path: str
    version: str | None = None
    content_hash: str

    @property
    def factory_snapshot(self) -> bool:
        """A Factory bundle's winner, from whichever layer (``SkillRuntimeResolver._bundle_factory_skill``)."""
        return self.id == f"factory:{self.name}"


class TerminalTab(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=80)
    project_action_id: str | None = Field(default=None, min_length=1, max_length=160)
    project_resource_id: str | None = Field(default=None, min_length=1, max_length=120)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("label")
    @classmethod
    def clean_label(cls, value: str) -> str:
        label = value.strip()
        if not label:
            raise ValueError("terminal names cannot be empty")
        return label


def task_runs_only_here(task_mode: TaskMode, *, factory_owned: bool) -> bool:
    """Plan mode and a Factory agent work only in a workspace on this computer."""
    return task_mode == "plan" or factory_owned


def local_only_reason(task_mode: TaskMode) -> str:
    """Who a this-computer-only refusal names: Plan mode, or else the Factory agent."""
    return "Plan mode" if task_mode == "plan" else "A Factory agent"


class CodingSession(BaseModel):
    # Set only by the desktop Factory launcher. A stored task predating it is direct.
    factory_owned: bool = False
    # Set by the Factory launcher for an agent that writes no code: its Read only can't change.
    factory_reads_only: bool = False
    schema_version: int = SCHEMA_VERSION
    id: str
    title: str
    engine_id: str
    engine_adapter_version: str
    model: str
    permission_mode: PermissionMode = PermissionMode.supervised
    # Chosen while a turn was running, which keeps the mode it started with;
    # the next turn takes this one.
    next_permission_mode: PermissionMode | None = None
    # Set once the person picks a permission for the task, so the approval of a
    # Factory writer's plan keeps that pick (CodingPlanningOperations.submit_mode_turn).
    permission_picked: bool = False
    task_mode: TaskMode = "build"
    reasoning_effort: ReasoningEffort | None = None
    service_tier: ServiceTier = "standard"
    personality: Personality = "pragmatic"
    network_access: bool = False
    web_search: bool = False
    additional_dirs: list[str] = Field(default_factory=list)
    # A task working in a folder with no starting commit has no review and no
    # undo, so it starts with a read-only sandbox until the user allows writes.
    # Full access ignores it. Tasks saved before this field keep writing.
    writes_allowed: bool = True
    status: SessionStatus = SessionStatus.ready
    # Compatibility projection of the durable control-plane records. The
    # session remains the existing renderer/runtime contract while Task and
    # TaskRun become the canonical durable identities.
    task_id: str | None = None
    run_id: str | None = None
    computer_id: str | None = None
    run_status: Literal[
        "queued",
        "preparing",
        "ready",
        "running",
        "awaiting_approval",
        "completed",
        "cancelled",
        "interrupted",
        "failed",
        "recovering",
    ] | None = None
    computer_name: str | None = None
    computer_status: Literal["online", "offline", "draining"] | None = None
    computer_is_local: bool = True
    task_capabilities: TaskCapabilities = Field(default_factory=TaskCapabilities)
    # A full-project snapshot can contain more resources than an explicit selection.
    resource_ids: list[str] = Field(default_factory=list)
    scope_all_project_resources: bool = True
    runtime_epoch: int = Field(default=1, ge=1)
    project_id: str | None = None
    project_name: str | None = None
    source_path: str
    workspace_path: str
    workspace_kind: WorkspaceKind
    # ``None`` identifies tasks created before the mode was recorded; they
    # were all isolated, so treat them as ``worktree``.
    workspace_mode: WorkspaceMode | None = None
    windows_local_identity: tuple[int, int] | None = None
    workspaces: list[TaskWorkspace] = Field(default_factory=list)
    repository_root: str | None = None
    base_revision: str | None = None
    source_dirty: bool = False
    workspace_warning: str | None = None
    guidance_summary: str | None = None
    developer_instructions: str = ""
    resolved_skills: list[ResolvedSkill] = Field(default_factory=list)
    # ``None`` identifies legacy tasks created before task-scoped resolution.
    # An empty list is an intentional snapshot with no shared Code skills.
    skill_roots: list[str] | None = None
    skill_instructions: str = ""
    environment: dict[str, str] = Field(default_factory=dict)
    allocated_ports: dict[str, int] = Field(default_factory=dict)
    source_contexts: list[SourceContext] = Field(default_factory=list)
    deliveries: list[DeliveryRecord] = Field(default_factory=list)
    delivery_policy: DeliveryAutomationPolicy = Field(default_factory=DeliveryAutomationPolicy)
    delivery_automation: DeliveryAutomationState = Field(default_factory=DeliveryAutomationState)
    engine_session_id: str | None = None
    active_turn_id: str | None = None
    pending_approval: PendingApproval | None = None
    pending_question: PendingQuestion | None = None
    # Fingerprints only; raw command rules can contain secrets.
    command_approval_grants: list[str] = Field(default_factory=list, max_length=256)
    queued_instructions: list[QueuedInstruction] = Field(default_factory=list)
    terminal_tabs: list[TerminalTab] = Field(default_factory=list, max_length=12)
    pinned: bool = False
    archived: bool = False
    # Set while the task's workspace is removed to reclaim disk. Paths above
    # stay as they were; the workspace is rebuilt there when next needed.
    workspace_released_at: datetime | None = None
    # Why the last release kept the workspace, and why the last rebuild of a
    # released one failed; both clear when the next attempt succeeds.
    workspace_kept_reason: str | None = None
    workspace_restore_error: str | None = None
    last_error: str | None = None
    event_count: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    # When the task's last turn started. None before its first turn, and for a
    # task whose last turn an older build ran.
    turn_started_at: datetime | None = None

    @property
    def runs_only_here(self) -> bool:
        return task_runs_only_here(self.task_mode, factory_owned=self.factory_owned)

    @property
    def effective_permission_mode(self) -> PermissionMode:
        return effective_permission_mode(self.permission_mode, self.task_mode, self.writes_allowed)

    @property
    def picked_permission_mode(self) -> PermissionMode | None:
        """The permission the person picked for the task's next turn, or None when they picked none."""
        return (self.next_permission_mode or self.permission_mode) if self.permission_picked else None

    @property
    def effective_network_access(self) -> bool:
        """Whether the task's sandbox reaches the network now. A Factory agent's does only in a build in Full access,
        whatever ``network_access`` holds: a plan never does, since Codex can't ask while it plans."""
        if self.factory_owned:
            return self.task_mode == "build" and self.permission_mode == PermissionMode.full_access
        return self.network_access


class WorkspaceInspection(BaseModel):
    path: str
    exists: bool
    is_directory: bool
    is_git: bool
    repository_root: str | None = None
    branch: str | None = None
    revision: str | None = None
    dirty: bool = False
    warning: str | None = None


def patch_counts(patch: str) -> tuple[int, int]:
    additions = deletions = 0
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            additions += 1
        elif in_hunk and line.startswith("-"):
            deletions += 1
    return additions, deletions


class DiffFile(BaseModel):
    review_version: str | None = None
    folder_id: str | None = None
    folder_name: str | None = None
    path: str
    status: str
    additions: int = 0
    deletions: int = 0
    patch: str = ""
    binary: bool = False
    staged: bool = False
    unstaged: bool = False

    @field_validator("patch")
    @classmethod
    def bound_patch(cls, value: str) -> str:
        limit = 256 * 1024
        if len(value) <= limit:
            return value
        return value[:limit] + "\n… diff truncated by Cowork …\n"


class GitState(BaseModel):
    folder_id: str | None = None
    folder_name: str | None = None
    is_git: bool
    branch: str | None = None
    revision: str | None = None
    detached: bool = False
    dirty: bool = False
    status_lines: list[str] = Field(default_factory=list)
    # False when Git could not be asked, so ``dirty`` is unknown, not clean.
    status_checked: bool = True
    worktree_path: str
    source_path: str


class GitIdentity(BaseModel):
    """The author identity Git would use for commits on this computer."""

    name: str | None = None
    email: str | None = None

    @property
    def missing(self) -> list[str]:
        return [field for field, value in (("user.name", self.name), ("user.email", self.email)) if not value]


class GitIdentityRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=320)

    @field_validator("name", "email")
    @classmethod
    def strip_and_require(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name and email are required")
        return value

    @field_validator("email")
    @classmethod
    def looks_like_an_address(cls, value: str) -> str:
        local, at, domain = value.partition("@")
        if not at or not local or not domain or any(ch.isspace() for ch in value):
            raise ValueError("Enter an email address")
        return value


class SessionCreateRequest(BaseModel):
    path: str | None = Field(default=None, min_length=1, max_length=32_768)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    resource_ids: list[str] | None = Field(default=None, min_length=1, max_length=64)
    repository_setup: TaskRepositorySetup | None = None
    computer_id: str | None = Field(default=None, min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=200_000)
    engine_id: str | None = Field(default=None, min_length=1, max_length=128)
    model: str | None = Field(default=None, min_length=1, max_length=256)
    permission_mode: PermissionMode = PermissionMode.supervised
    task_mode: TaskMode = "build"
    reasoning_effort: ReasoningEffort | None = None
    service_tier: ServiceTier = "standard"
    personality: Personality = "pragmatic"
    network_access: bool = False
    # On for new tasks. A stored task without the field predates the default and stays off.
    web_search: bool = True
    additional_dirs: list[str] = Field(default_factory=list, max_length=16)
    attachments: list[InputReference] = Field(default_factory=list, max_length=20)
    # ``None`` lets the server choose from the project and the computer.
    workspace_mode: WorkspaceMode | None = None
    # True when the client filled ``workspace_mode`` from a default (the
    # project's, its remembered last choice or the server's) rather than a
    # choice made for this task. A default is a preference the server may
    # override, for example to isolate a task from one already working in
    # the folder; an explicit choice is honoured or refused.
    workspace_mode_is_default: bool = False
    # Ignored: folders are no longer copied. A folder without Git runs in
    # place, and Worktree needs a repository. Still accepted, also as
    # ``allow_direct_folder``, so older clients' requests validate.
    allow_folder_copy: bool = Field(
        default=False,
        validation_alias=AliasChoices("allow_folder_copy", "allow_direct_folder"),
    )
    source_contexts: list[SourceContext] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def require_workspace_source(self) -> SessionCreateRequest:
        if bool(self.path) == bool(self.project_id):
            raise ValueError("Choose exactly one Code Project or folder")
        if self.repository_setup is not None and not self.project_id:
            raise ValueError("Repository choices require a Code Project")
        return self

    @field_validator("resource_ids")
    @classmethod
    def unique_resources(cls, value: list[str] | None) -> list[str] | None:
        return list(dict.fromkeys(value)) if value is not None else None

    @property
    def explicit_workspace_mode(self) -> WorkspaceMode | None:
        """The mode chosen for this task, which must be honoured or refused."""
        return None if self.workspace_mode_is_default else self.workspace_mode


class SessionUpdateRequest(BaseModel):
    model: str | None = Field(default=None, min_length=1, max_length=256)
    permission_mode: PermissionMode | None = None
    reasoning_effort: ReasoningEffort | None = None
    service_tier: ServiceTier | None = None
    personality: Personality | None = None
    network_access: bool | None = None
    web_search: bool | None = None
    additional_dirs: list[str] | None = Field(default=None, max_length=16)
    writes_allowed: bool | None = None


class SessionRecoverRequest(BaseModel):
    computer_id: str | None = Field(default=None, min_length=1, max_length=128)
    allow_recreate: bool = False


class TurnRequest(BaseModel):
    factory_input: SubmittedInput | None = None
    prompt: str = Field(min_length=1, max_length=200_000)
    attachments: list[InputReference] = Field(default_factory=list, max_length=20)


class CancelTurnRequest(BaseModel):
    expected_turn_id: str = Field(min_length=1)


class ModeTurnRequest(TurnRequest):
    task_mode: TaskMode
    expected_event_count: int = Field(ge=0)


class QueueRunRequest(BaseModel):
    user_requested: bool = Field(default=False, strict=True)
    instruction_id: str | None = Field(default=None, min_length=1, max_length=128)


class ApprovalRequest(BaseModel):
    decision: ApprovalDecision


class BranchRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class CommitRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)


class RenameSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class WorkspaceCleanupStatus(BaseModel):
    failed: int = 0
    running: bool = False


class WorkspaceUsageItem(BaseModel):
    session_id: str
    bytes: int
    # Part of ``bytes`` kept to recover the task's work: snapshots, saved
    # copies and released-workspace state.
    recovery_bytes: int = 0


class WorkspaceUsagePage(BaseModel):
    """Approximate storage Cowork manages for each task.

    Counts the task's workspaces, comparison baselines and recovery data in
    Cowork's own folders. The user's original checkout and the repository
    object stores that worktrees share are not counted. Sizes are allocated
    blocks; on macOS a folder copy shares blocks with its source, so the space
    deleting a task frees can be much lower than shown. ``measured_at`` is
    ``None`` until the first measurement finishes.
    """

    items: list[WorkspaceUsageItem]
    # Storage still held for tasks that no longer exist, such as their recovery copies.
    removed_task_bytes: int = 0
    total_bytes: int
    measured_at: datetime | None = None
    measuring: bool = False


class SessionPage(BaseModel):
    items: list[CodingSession]


class EventPage(BaseModel):
    items: list[CodingEvent]
    next_seq: int


class TerminalStatus(str, Enum):
    stopped = "stopped"
    running = "running"
    exited = "exited"
    failed = "failed"


class TerminalChunk(BaseModel):
    seq: int
    data_base64: str
    stream: Literal["stdout", "stderr"] = "stdout"
    cap_reached: bool = False
    timestamp: datetime = Field(default_factory=utc_now)


class TerminalPage(BaseModel):
    process_id: str | None = None
    status: TerminalStatus = TerminalStatus.stopped
    items: list[TerminalChunk] = Field(default_factory=list)
    first_seq: int = 0
    next_seq: int = 0
    exit_code: int | None = None
    error: str | None = None


class TerminalTabState(TerminalTab):
    status: TerminalStatus = TerminalStatus.stopped
    exit_code: int | None = None
    error: str | None = None


class TerminalTabPage(BaseModel):
    items: list[TerminalTabState] = Field(default_factory=list)


class TerminalCreateRequest(BaseModel):
    label: str | None = Field(default=None, max_length=80)

    @field_validator("label")
    @classmethod
    def clean_optional_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        label = value.strip()
        if not label:
            raise ValueError("terminal names cannot be empty")
        return label


class TerminalRenameRequest(BaseModel):
    label: str = Field(min_length=1, max_length=80)

    @field_validator("label")
    @classmethod
    def clean_label(cls, value: str) -> str:
        label = value.strip()
        if not label:
            raise ValueError("terminal names cannot be empty")
        return label


class TerminalStartRequest(BaseModel):
    cols: int = Field(default=100, ge=1, le=1_000)
    rows: int = Field(default=30, ge=1, le=1_000)
    shell: TerminalShellPreference = TerminalShellPreference.auto


class TerminalShellOption(BaseModel):
    id: TerminalShellPreference
    label: str


class TerminalShellInventory(BaseModel):
    platform: str
    resolved: TerminalShellPreference
    items: list[TerminalShellOption]


class TerminalInputRequest(BaseModel):
    data_base64: str = Field(min_length=1, max_length=1_500_000)


class TerminalResizeRequest(BaseModel):
    cols: int = Field(ge=1, le=1_000)
    rows: int = Field(ge=1, le=1_000)
