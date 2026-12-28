from __future__ import annotations

from collections.abc import Collection
from datetime import datetime
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator

# DeliveryRecord and SourceContext remain available from this long-standing
# public model module for compatibility with existing callers.
from cowork.coding.contracts import (  # noqa: F401
    DeliveryRecord,
    PermissionMode,
    SourceContext,
    TerminalShellPreference,
    utc_now,
    ReasoningEffort,
    WorkspaceMode,
)
from cowork.coding.git_transport import validate_git_source
from cowork.coding.skill_models import ProjectSkillSource

# MindsHub Inference exposes GPT 5.6 Sol through the stable ``gpt`` catalogue
# id; older desktop settings and stored projects still carry the descriptive id.
LEGACY_MODEL_IDS = {"gpt-5.6-sol": "gpt"}


def canonical_model_id(model: str) -> str:
    return LEGACY_MODEL_IDS.get(model, model)


def refuse_router_model(model: str | None, routers: Collection[str]) -> None:
    """Raise ValueError for a router model (Auto), with or without ``latest:``: Code runs one fixed model."""
    bare = model.removeprefix("latest:") if model else model
    if bare and bare in routers:
        raise ValueError(
            f"{bare} picks a model per request, so Code can't run on it. "
            "Choose a fixed model for the task, its project or Code's model in Settings."
        )


def _valid_environment_name(name: str) -> bool:
    return bool(name) and name.replace("_", "a").isalnum() and name[0].isalpha()


class ProjectCommand(BaseModel):
    """A shell-free command executed inside one project folder."""

    id: str = Field(min_length=1, max_length=160)
    label: str = Field(min_length=1, max_length=120)
    argv: list[str] = Field(min_length=1, max_length=64)
    phase: Literal["setup", "validate", "run"]

    @field_validator("argv")
    @classmethod
    def validate_argv(cls, value: list[str]) -> list[str]:
        if any(not item or "\x00" in item for item in value):
            raise ValueError("command arguments cannot be empty or contain NUL bytes")
        return value


class ProjectActionRunRequest(BaseModel):
    resource_id: str = Field(min_length=1, max_length=120)
    command_id: str = Field(min_length=1, max_length=160)
    shell: TerminalShellPreference = TerminalShellPreference.auto
    cols: int = Field(default=120, ge=1, le=1_000)
    rows: int = Field(default=30, ge=1, le=1_000)


class ProjectActionRunResponse(BaseModel):
    terminal_id: str
    label: str
    preview_url: str | None = None
    # A run action is live but nothing answers on its port yet (still booting,
    # or already dead behind a shell that is still open).
    preview_pending: bool = False


class ProjectActionSummary(BaseModel):
    id: str
    resource_id: str
    label: str
    resource_name: str


class ProjectActionPage(BaseModel):
    items: list[ProjectActionSummary] = Field(default_factory=list)
    preview_url: str | None = None
    preview_pending: bool = False


class ProjectCommandRefresh(BaseModel):
    """What a task can run after adopting the project's current commands.

    Counts cover only the folders in the task's scope, since those are the
    only commands the task will ever be offered.
    """

    validate_count: int = Field(ge=0)
    run_count: int = Field(ge=0)


class ApplyReviewRequest(BaseModel):
    review_versions: dict[str, str]


class ReviewFileActionRequest(BaseModel):
    review_version: str | None = Field(default=None, min_length=64, max_length=64)
    folder_id: str | None = Field(default=None, min_length=1, max_length=120)
    path: str = Field(min_length=1, max_length=32_768)
    action: Literal["stage", "unstage", "discard"]


class ProjectFolder(BaseModel):
    id: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1, max_length=32_768)
    base_branch: str | None = Field(default=None, max_length=255)
    commands: list[ProjectCommand] = Field(default_factory=list, max_length=32)


class RepositoryResource(BaseModel):
    kind: Literal["repository"] = "repository"
    id: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=120)
    source_url: str | None = Field(default=None, max_length=8_192)
    provider: Literal["github", "gitlab", "bitbucket", "git"] = "git"
    repository: str | None = Field(default=None, max_length=512)
    connector_name: str | None = Field(default=None, max_length=512)
    # Older projects inferred connector_name for delivery. Only an explicit
    # picker choice opts into using it for clone/fetch; preserve legacy Git auth.
    use_connector_for_clone: bool = False
    local_path: str | None = Field(default=None, max_length=32_768)
    computer_id: str | None = Field(default=None, max_length=128)
    default_branch: str | None = Field(default=None, max_length=255)
    checkout_strategy: Literal["worktree", "clone"] = "worktree"
    commands: list[ProjectCommand] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def require_source(self) -> RepositoryResource:
        if self.use_connector_for_clone and not self.connector_name:
            raise ValueError("connector-based cloning requires a connection name")
        if not self.source_url and not self.local_path:
            raise ValueError("repository resources require a remote URL or local checkout")
        if not self.source_url and not self.computer_id:
            raise ValueError("a local-only repository must identify its computer")
        if self.source_url:
            self.source_url = validate_git_source(self.source_url)
        if self.source_url and not self.repository:
            provider, identity = repository_identity(self.source_url)
            self.provider = provider
            self.repository = identity
        return self


class LocalFolderResource(BaseModel):
    kind: Literal["local_folder"] = "local_folder"
    id: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1, max_length=32_768)
    computer_id: str = Field(min_length=1, max_length=128)
    commands: list[ProjectCommand] = Field(default_factory=list, max_length=32)


ProjectResource = Annotated[
    RepositoryResource | LocalFolderResource,
    Field(discriminator="kind"),
]

# The longest name a Code project takes. A project's display name can be
# longer, so a CodeProject built from a project cuts it to this.
CODE_PROJECT_NAME_MAX_LEN = 120

# The most repositories and folders one project holds, a Code project's and a
# project's own rows alike (cowork.services.project_repositories).
MAX_PROJECT_RESOURCES = 24


def repository_identity(source_url: str) -> tuple[Literal["github", "gitlab", "bitbucket", "git"], str]:
    """Return a stable provider and repository identity without credentials."""

    normalized = source_url.strip().removesuffix(".git").rstrip("/")
    if normalized.startswith("git@") and ":" in normalized:
        host, path = normalized[4:].split(":", 1)
    else:
        parsed = urlparse(normalized)
        host = parsed.hostname or ""
        path = parsed.path.lstrip("/")
    provider: Literal["github", "gitlab", "bitbucket", "git"] = "git"
    if host.casefold() in {"github.com", "www.github.com"}:
        provider = "github"
    elif host.casefold() in {"gitlab.com", "www.gitlab.com"}:
        provider = "gitlab"
    elif host.casefold() in {"bitbucket.org", "www.bitbucket.org"}:
        provider = "bitbucket"
    return provider, path or normalized


def resource_location(resource: ProjectResource) -> str:
    """Where a resource lives, as a project compares it: case-insensitively,
    once per project. A repository's remote URL wins over its local checkout."""
    if isinstance(resource, RepositoryResource):
        return (resource.source_url or resource.local_path or "").casefold()
    return resource.path.casefold()


def resource_folder(resource: ProjectResource) -> ProjectFolder:
    if isinstance(resource, RepositoryResource):
        return ProjectFolder(
            id=resource.id,
            name=resource.name,
            # Remote-only repositories deliberately have no durable machine
            # path.  The legacy projection still requires a non-empty display
            # value; execution code resolves a real checkout before using it.
            path=resource.local_path or resource.source_url or resource.name,
            base_branch=resource.default_branch,
            commands=resource.commands,
        )
    return ProjectFolder(
        id=resource.id,
        name=resource.name,
        path=resource.path,
        commands=resource.commands,
    )


class ProjectConnection(BaseModel):
    provider: Literal["github", "linear", "slack"]
    name: str = Field(min_length=1, max_length=512)
    label: str = Field(default="", max_length=512)


class PlaybookReference(BaseModel):
    repository: str = Field(min_length=1, max_length=32_768)
    branch: str = Field(default="main", min_length=1, max_length=255)
    applied_revision: str | None = None
    available_revision: str | None = None
    cache_path: str | None = None
    last_checked_at: datetime | None = None
    disabled_items: list[str] = Field(default_factory=list, max_length=250)


class ProjectEnvironment(BaseModel):
    variables: dict[str, str] = Field(default_factory=dict, max_length=128)
    port_names: list[str] = Field(default_factory=lambda: ["PORT"], max_length=16)

    @field_validator("variables")
    @classmethod
    def validate_variables(cls, value: dict[str, str]) -> dict[str, str]:
        for name, item in value.items():
            if not _valid_environment_name(name):
                raise ValueError(f"invalid environment variable name: {name}")
            if len(item) > 32_768:
                raise ValueError(f"environment variable {name} is too large")
        return value

    @field_validator("port_names")
    @classmethod
    def validate_port_names(cls, value: list[str]) -> list[str]:
        if len(value) != len({name.casefold() for name in value}):
            raise ValueError("development port names must be unique")
        for name in value:
            if not _valid_environment_name(name):
                raise ValueError(f"invalid development port name: {name}")
        return value

    @model_validator(mode="after")
    def reject_port_variable_collisions(self) -> ProjectEnvironment:
        variables_by_key = {name.casefold(): name for name in self.variables}
        ports_by_key = {name.casefold(): name for name in self.port_names}
        overlap = set(variables_by_key) & set(ports_by_key)
        if overlap:
            names = sorted(variables_by_key[key] for key in overlap)
            raise ValueError(f"development ports cannot overwrite project variables: {', '.join(names)}")
        return self


def refuse_repeated_settings(
    connections: list[ProjectConnection], skill_sources: list[ProjectSkillSource]
) -> None:
    """CodeProject's rule for its settings lists: a connection and a skill
    source each appear once. ProjectCodeSettings keeps the same rule."""
    pairs = [(item.provider, item.name) for item in connections]
    if len(pairs) != len(set(pairs)):
        raise ValueError("the same connection cannot be added twice")
    source_ids = [item.source_id for item in skill_sources]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("the same skill source cannot be added twice")


class ProjectCodeSettings(BaseModel):
    """Code mode's settings for a project, apart from its resources.

    The fields, types, defaults and rules are CodeProject's own, so a
    project's stored settings always build a CodeProject. The engine and model
    ids also stop at the 255 characters their project columns hold.
    tests/test_project_repositories.py pins each default against CodeProject's.
    """

    connections: list[ProjectConnection] = Field(default_factory=list, max_length=24)
    environment: ProjectEnvironment = Field(default_factory=ProjectEnvironment)
    skill_sources: list[ProjectSkillSource] = Field(default_factory=list, max_length=24)
    playbook: PlaybookReference | None = None
    default_engine_id: str = Field(default="codex", max_length=255)
    default_model: str = Field(default="gpt", max_length=255)
    default_reasoning_effort: ReasoningEffort | None = None
    permission_mode: PermissionMode = PermissionMode.supervised
    default_workspace_mode: WorkspaceMode | None = None

    @field_validator("default_model")
    @classmethod
    def canonicalize_default_model(cls, value: str) -> str:
        return canonical_model_id(value)

    @model_validator(mode="after")
    def validate_unique_settings(self) -> ProjectCodeSettings:
        refuse_repeated_settings(self.connections, self.skill_sources)
        return self


class CodeProject(BaseModel):
    schema_version: int = 2
    id: str
    name: str = Field(min_length=1, max_length=CODE_PROJECT_NAME_MAX_LEN)
    resources: list[ProjectResource] = Field(min_length=1, max_length=MAX_PROJECT_RESOURCES)
    # Compatibility projection used by the existing workspace/review layer.
    # New durable code must use ``resources`` as its source of truth.
    folders: list[ProjectFolder] = Field(default_factory=list, max_length=24)
    playbook: PlaybookReference | None = None
    skill_sources: list[ProjectSkillSource] = Field(default_factory=list, max_length=24)
    connections: list[ProjectConnection] = Field(default_factory=list, max_length=24)
    environment: ProjectEnvironment = Field(default_factory=ProjectEnvironment)
    default_engine_id: str = "codex"
    default_model: str = "gpt"
    # None means "use the model's own default"; tasks may still override it.
    default_reasoning_effort: ReasoningEffort | None = None
    permission_mode: PermissionMode = PermissionMode.supervised
    # None lets the server choose for the computer running each task.
    default_workspace_mode: WorkspaceMode | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("default_model")
    @classmethod
    def canonicalize_default_model(cls, value: str) -> str:
        return canonical_model_id(value)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_folders(cls, value):
        if not isinstance(value, dict) or value.get("resources") or not value.get("folders"):
            return value
        value = dict(value)
        computer_id = value.pop("_migration_computer_id", None) or "local"
        folders = [
            folder.model_dump(mode="python") if isinstance(folder, ProjectFolder) else folder
            for folder in value["folders"]
        ]
        # A legacy base branch is repository metadata. Preserve that signal in
        # the first typed representation instead of projecting every folder to
        # ``LocalFolderResource`` and irreversibly dropping it before the
        # service can inspect the checkout.
        value["resources"] = [
            {
                **(
                    {
                        "kind": "repository",
                        "local_path": folder["path"],
                        "default_branch": folder.get("base_branch"),
                    }
                    if folder.get("base_branch")
                    else {"kind": "local_folder", "path": folder["path"]}
                ),
                "id": folder["id"],
                "name": folder["name"],
                "computer_id": computer_id,
                "commands": folder.get("commands", []),
            }
            for folder in folders
        ]
        value["schema_version"] = 2
        return value

    @model_validator(mode="after")
    def validate_unique_resources(self) -> CodeProject:
        ids = [resource.id for resource in self.resources]
        locations = [resource_location(resource) for resource in self.resources]
        if len(ids) != len(set(ids)):
            raise ValueError("project resource ids must be unique")
        if len(locations) != len(set(locations)):
            raise ValueError("the same folder cannot be added twice")
        self.folders = [resource_folder(resource) for resource in self.resources]
        refuse_repeated_settings(self.connections, self.skill_sources)
        return self


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    resources: list[ProjectResource] | None = Field(default=None, min_length=1, max_length=MAX_PROJECT_RESOURCES)
    folders: list[ProjectFolder] | None = Field(default=None, min_length=1, max_length=24)
    connections: list[ProjectConnection] = Field(default_factory=list, max_length=24)
    environment: ProjectEnvironment = Field(default_factory=ProjectEnvironment)
    skill_sources: list[ProjectSkillSource] = Field(default_factory=list, max_length=24)
    default_engine_id: str = "codex"
    default_model: str = "gpt"
    # None means "use the model's own default"; tasks may still override it.
    default_reasoning_effort: ReasoningEffort | None = None
    permission_mode: PermissionMode = PermissionMode.supervised
    # None lets the server choose for the computer running each task.
    default_workspace_mode: WorkspaceMode | None = None

    @model_validator(mode="after")
    def require_resources(self) -> ProjectCreateRequest:
        if bool(self.resources) == bool(self.folders):
            raise ValueError("provide exactly one project resource list")
        return self


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    folders: list[ProjectFolder] | None = Field(default=None, min_length=1, max_length=24)
    resources: list[ProjectResource] | None = Field(default=None, min_length=1, max_length=MAX_PROJECT_RESOURCES)
    playbook: PlaybookReference | None = None
    connections: list[ProjectConnection] | None = Field(default=None, max_length=24)
    environment: ProjectEnvironment | None = None
    skill_sources: list[ProjectSkillSource] | None = Field(default=None, max_length=24)
    default_engine_id: str | None = None
    default_model: str | None = None
    default_reasoning_effort: ReasoningEffort | None = None
    permission_mode: PermissionMode | None = None
    default_workspace_mode: WorkspaceMode | None = None

    @model_validator(mode="after")
    def reject_duplicate_resource_inputs(self) -> ProjectUpdateRequest:
        if self.resources is not None and self.folders is not None:
            raise ValueError("update resources or legacy folders, not both")
        return self


class ProjectPage(BaseModel):
    items: list[CodeProject]


class PlaybookItem(BaseModel):
    kind: Literal["skill", "instructions", "workflow"]
    name: str
    path: str
    description: str = ""
    enabled: bool = True


class PlaybookStatus(BaseModel):
    configured: bool
    current_revision: str | None = None
    available_revision: str | None = None
    update_available: bool = False
    items: list[PlaybookItem] = Field(default_factory=list)
    diff: str = ""
    error: str | None = None


class PlaybookConfigureRequest(BaseModel):
    repository: str = Field(min_length=1, max_length=32_768)
    branch: str = Field(default="main", min_length=1, max_length=255)


class PlaybookItemsRequest(BaseModel):
    enabled_paths: list[str] = Field(default_factory=list, max_length=250)


class SourceContextRequest(BaseModel):
    provider: Literal["github", "linear", "slack"]
    kind: Literal["issue", "pull_request", "conversation"]
    url: str = Field(min_length=1, max_length=8_192)
    connection_name: str | None = Field(default=None, max_length=512)


class WorkItemSearchRequest(BaseModel):
    provider: Literal["github", "linear"]
    query: str = Field(default="", max_length=256)
    connection_name: str | None = Field(default=None, max_length=512)
    limit: int = Field(default=20, ge=1, le=50)


class WorkItemSummary(BaseModel):
    provider: Literal["github", "linear"]
    kind: Literal["issue", "pull_request"]
    url: str = Field(min_length=1, max_length=8_192)
    title: str = Field(default="", max_length=512)
    external_id: str = Field(default="", max_length=512)
    state: str = Field(default="", max_length=120)
    scope: str = Field(default="", max_length=512)
    assignee: str = Field(default="", max_length=512)
    updated_at: str = Field(default="", max_length=120)
    connection_name: str = Field(min_length=1, max_length=512)


class WorkItemPage(BaseModel):
    items: list[WorkItemSummary] = Field(default_factory=list, max_length=50)
    incomplete: bool = False


class PublishRequest(BaseModel):
    provider: Literal["github", "linear", "slack"]
    action: Literal["progress", "result"]
    target_url: str = Field(min_length=1, max_length=8_192)
    text: str = Field(min_length=1, max_length=100_000)
    connection_name: str | None = Field(default=None, max_length=512)
    confirmed: bool = False


class SourceActionRequest(BaseModel):
    provider: Literal["github", "linear"]
    action: Literal["complete"]
    target_url: str = Field(min_length=1, max_length=8_192)
    connection_name: str | None = Field(default=None, max_length=512)
    confirmed: bool = False


class DraftPullRequestSpec(BaseModel):
    folder_id: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=256)
    body: str = Field(default="", max_length=100_000)
    # What the person reviewed and confirmed. When given, publishing refuses a
    # folder whose commit or destination has moved since, so a later commit or
    # a changed remote never rides an earlier confirmation.
    head_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}([0-9a-f]{24})?$")
    base_branch: str | None = Field(default=None, max_length=512)
    task_branch: str | None = Field(default=None, max_length=512)
    remote_url: str | None = Field(default=None, max_length=8_192)


class DraftPullRequestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=256)
    body: str = Field(default="", max_length=100_000)
    drafts: list[DraftPullRequestSpec] = Field(default_factory=list, min_length=1, max_length=24)
    connection_name: str | None = Field(default=None, max_length=512)
    confirmed: bool = False

    @field_validator("drafts")
    @classmethod
    def validate_unique_drafts(cls, value: list[DraftPullRequestSpec]) -> list[DraftPullRequestSpec]:
        folder_ids = [draft.folder_id for draft in value]
        if len(folder_ids) != len(set(folder_ids)):
            raise ValueError("each folder can have only one pull request specification")
        return value


class PullRequestActionRequest(BaseModel):
    action: Literal["ready", "merge", "resolve_thread"]
    target_url: str = Field(min_length=1, max_length=8_192)
    connection_name: str | None = Field(default=None, max_length=512)
    thread_id: str | None = Field(default=None, max_length=512)
    confirmed: bool = False

    @model_validator(mode="after")
    def require_thread_identity(self) -> PullRequestActionRequest:
        if (self.action == "resolve_thread") != bool(self.thread_id):
            raise ValueError("resolve_thread actions require exactly one review thread identity")
        return self


class PullRequestAnnotation(BaseModel):
    path: str = Field(default="", max_length=4_096)
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    level: Literal["notice", "warning", "failure"] = "notice"
    title: str = Field(default="", max_length=512)
    message: str = Field(default="", max_length=20_000)


class PullRequestCheck(BaseModel):
    id: str = Field(default="", max_length=512)
    name: str = Field(max_length=512)
    state: Literal["passing", "failing", "pending", "neutral"]
    url: str = Field(default="", max_length=8_192)
    detail: str = Field(default="", max_length=20_000)
    annotations: list[PullRequestAnnotation] = Field(default_factory=list, max_length=50)


class PullRequestFeedback(BaseModel):
    id: str = Field(default="", max_length=512)
    author: str = Field(default="", max_length=512)
    state: str = Field(default="commented", max_length=120)
    body: str = Field(default="", max_length=20_000)
    url: str = Field(default="", max_length=8_192)
    path: str = Field(default="", max_length=4_096)
    line: int | None = Field(default=None, ge=1)
    created_at: str = Field(default="", max_length=120)
    thread_id: str = Field(default="", max_length=512)
    resolved: bool = False
    outdated: bool = False


class PullRequestStatus(BaseModel):
    state: Literal["draft", "open", "merged", "closed"]
    review_state: Literal["approved", "changes_requested", "pending", "none"]
    ci_state: Literal["passing", "failing", "pending", "none"]
    number: int | None = None
    title: str = Field(default="", max_length=512)
    url: str = Field(default="", max_length=8_192)
    updated_at: str = Field(default="", max_length=120)
    checks: list[PullRequestCheck] = Field(default_factory=list, max_length=200)
    feedback: list[PullRequestFeedback] = Field(default_factory=list, max_length=200)
    detail: str = ""


class DeliveryPlanItem(BaseModel):
    folder_id: str
    folder_name: str
    workspace_path: str
    remote_url: str | None = None
    base_branch: str | None = None
    task_branch: str | None = None
    head_revision: str | None = None
    status: Literal["ready", "needs_commit", "no_changes", "unavailable", "published"]
    detail: str = ""
    external_url: str | None = None
    connection_name: str | None = None
    pull_request_status: PullRequestStatus | None = None
    status_error: str | None = None


class IntegrationStatus(BaseModel):
    provider: Literal["github", "linear", "slack"]
    connection_name: str
    label: str
    status: Literal["connected", "reconnect", "missing"]
    detail: str = ""


class DeliveryPlan(BaseModel):
    items: list[DeliveryPlanItem] = Field(default_factory=list)
    integrations: list[IntegrationStatus] = Field(default_factory=list)
