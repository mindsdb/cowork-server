from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import timedelta
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BeforeValidator
from sqlmodel import Session

from cowork import capability_tokens
from cowork.api.v1.endpoints import coding_anthropic
from cowork.api.v1.endpoints.guards import refuse_code_mode_in_sandbox
from cowork.api.v1.permissions import (
    LoopbackDesktopOnly,
    SingleUserOnly,
    WindowProof,
    require,
)
from cowork.coding.connector_capabilities import (
    ConnectorCapability,
    ConnectorCapabilityIssueRequest,
)
from cowork.coding.contracts import (
    ApprovalRequest,
    BranchRequest,
    CancelTurnRequest,
    CodingSession,
    CommitRequest,
    DeliveryAutomationClaim,
    DeliveryAutomationClaimRequest,
    DeliveryAutomationPolicy,
    EventPage,
    GitIdentity,
    GitIdentityRequest,
    InitializeGitRequest,
    ModeTurnRequest,
    QueueRunRequest,
    RenameSessionRequest,
    SessionCreateRequest,
    SessionPage,
    SessionRecoverRequest,
    SessionUpdateRequest,
    TerminalCreateRequest,
    TerminalInputRequest,
    TerminalPage,
    TerminalRenameRequest,
    TerminalResizeRequest,
    TerminalShellInventory,
    TerminalStartRequest,
    TerminalStatus,
    TerminalTabPage,
    TerminalTabState,
    TurnRequest,
    WorkspaceCleanupStatus,
    WorkspaceModeOptions,
    WorkspaceReasonCode,
    WorkspaceUsagePage,
)
from cowork.coding.control_errors import (
    EngineRecordsDeleted,
    ModelDiscoveryAuthenticationError,
    ModelDiscoveryUnavailableError,
    StaleProjectSettings,
    StateConflict,
    UnconfirmedCancellation,
    WaitStopped,
)
from cowork.coding.control_models import TaskResourceScope
from cowork.coding.delivery_automation import DeliveryAutomationService
from cowork.coding.engines.base import EngineCredentials
from cowork.coding.inference_proxy import (
    inference_body as _inference_body,  # noqa: F401 - retained for endpoint-test compatibility.
)
from cowork.coding.inference_proxy import (
    inference_headers as _inference_headers,  # noqa: F401 - retained for endpoint-test compatibility.
)
from cowork.coding.inference_proxy import (
    inference_url as _inference_url,  # noqa: F401 - retained for endpoint-test compatibility.
)
from cowork.coding.inference_proxy import (
    proxy_inference,
)
from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import (
    CLONE_ID_MAX_LENGTH,
    CLONE_ID_PATTERN,
    ApplyReviewRequest,
    CloneStop,
    DraftPullRequestRequest,
    PlaybookConfigureRequest,
    PlaybookItemsRequest,
    ProjectActionPage,
    ProjectActionRunRequest,
    ProjectActionRunResponse,
    ProjectCommandRefresh,
    ProjectCreateRequest,
    ProjectFolder,
    ProjectPage,
    ProjectResource,
    ProjectUpdateRequest,
    PublishRequest,
    PullRequestActionRequest,
    RepositoryClone,
    RepositoryResource,
    ReviewFileActionRequest,
    SourceActionRequest,
    SourceContextRequest,
    WorkItemSearchRequest,
    canonical_model_id,
    refuse_router_model,
)
from cowork.coding.project_service import stop_clone
from cowork.coding.questions import QuestionResponse
from cowork.coding.reasoning import advertised_levels, check_reasoning_effort
from cowork.coding.redaction import redact_text
from cowork.coding.repository_discovery import GitHubRepositoryPage
from cowork.coding.repository_setup import RepositorySetupService
from cowork.coding.repository_setup_models import ProjectBranchPage
from cowork.coding.runtime_protocol import (
    ComputerUpdateRequest,
    RegistrationTokenResponse,
)
from cowork.coding.service import CodingService, get_coding_service
from cowork.coding.session_factory import FactoryTaskWorkspace
from cowork.coding.shells import shell_inventory
from cowork.coding.skill_folder import TeamSkillFolders
from cowork.coding.skill_folder_contract import SkillFolderRefused
from cowork.coding.skill_models import (
    SkillLibraryDocument,
    SkillLibraryPage,
    SkillLibrarySource,
    SkillSourceAssignmentsRequest,
    SkillSourceCreateRequest,
    SkillSourceFolderStatus,
    SkillSourceItemsRequest,
    TeamSkillFolderDocument,
    TeamSkillFolderWrite,
)
from cowork.coding.workspace import GitIdentityMissingError, WorkspaceError
from cowork.coding.workspace_models import (
    WorkspaceEntryPage,
    WorkspaceFileContent,
    WorkspaceResourcePage,
    WorkspaceSearchPage,
)
from cowork.common.private_project import PrivateFolderRefused
from cowork.common.settings.user_settings import (
    Provider,
    inference_api_key_str,
    mindshub_url_configured,
)
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.session import get_session
from cowork.factory.engine_mcp import with_factory_ownership
from cowork.factory.engine_plan_go import reconcile_writer_now
from cowork.factory.prompt_origins import allow_engine_input
from cowork.services.mindshub_zdr import self_hosted_auth_host_unchosen, zdr_org_id
from cowork.services.providers import cached_minds_models, router_model_ids
from cowork.services.settings import SettingService
from cowork.services.skills import CodeSkillService

# LoopbackDesktopOnly: loopback peer plus desktop-only tenancy, which is the
# whole credential this surface has. Declared on the router rather than per
# route because it REFUSES — the 106 routes below inherit a check, so a new
# one added here is closed until someone opens it, which is the opposite of
# what inheriting OpenByDesign did. Under the code sandbox the whole surface
# answers 403 (refuse_code_mode_in_sandbox).
#
# Every write route also declares WindowProof at the route, so agent code
# holding the bearer token can't start, steer or deliver a task for the
# person. Only the inference routes don't: Codex calls its inference proxy with
# its session's inference token, and a Claude tab calls the two Messages routes
# in coding_anthropic with the token minted for that tab.
# tests/test_window_proof_pin.py walks every Code mode write route and fails on
# one that neither declares WindowProof nor names its caller there.
router = APIRouter(
    dependencies=[
        Depends(require(LoopbackDesktopOnly)),
        Depends(refuse_code_mode_in_sandbox),
        Depends(require(SingleUserOnly)),
    ]
)
router.include_router(coding_anthropic.router, prefix="/anthropic")
logger = logging.getLogger(__name__)

# The longest a stream waits for new output before it sends a keep-alive.
STREAM_WAIT_SECONDS = 15.0
# Terminal stream waits block a thread each. They run on this pool, never on
# asyncio's default executor, which the chat handler and the Anton harness
# share; a stream past this many waits until one ends.
TERMINAL_WAIT_THREADS = 32
_terminal_waits = ThreadPoolExecutor(
    max_workers=TERMINAL_WAIT_THREADS,
    thread_name_prefix="coding-terminal-wait",
)


@router.get("/terminal-shells", response_model=TerminalShellInventory)
def terminal_shells():
    return shell_inventory()


SessionDep = Annotated[Session, Depends(get_session)]
ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]


def _service() -> CodingService:
    return get_coding_service()


def _settings(session: Session, scope: TenantScope):
    return SettingService(session, scope).load()


def _credentials(settings, scope: TenantScope) -> EngineCredentials:
    # A self-hosted server without MINDS_URL gives Code mode no MindsHub key or URL, as it does the agent.
    if not mindshub_url_configured(settings):
        return EngineCredentials(minds_url="", minds_api_key="")
    return EngineCredentials(
        minds_url=settings.minds_url,
        minds_api_key=inference_api_key_str(settings, Provider.MINDS_CLOUD),
        org_id=zdr_org_id(scope),
        user_id=scope.user_id or "",
        reads_zdr=not self_hosted_auth_host_unchosen(settings),
    )


def engine_credentials(settings, scope: TenantScope) -> EngineCredentials:
    """The credentials a Code turn runs with, for a turn the Factory starts itself."""
    return _credentials(settings, scope)


def _model_levels(settings):
    """The cached MindsHub listing, fetched with the key turns bill with."""
    return cached_minds_models(
        settings.minds_url, api_key=inference_api_key_str(settings, Provider.MINDS_CLOUD)
    )


def _routers(settings, scope: TenantScope | None) -> frozenset[str]:
    """The router ids (Auto) this caller can see; Code never runs on one."""
    return router_model_ids(
        settings, org_id=scope.org_id if scope else None, user_id=scope.user_id if scope else None
    )


def _integration_service(scope: ScopeDep):
    integrations = DeveloperIntegrationService(scope)
    try:
        yield integrations
    finally:
        integrations.close()


IntegrationsDep = Annotated[DeveloperIntegrationService, Depends(_integration_service)]


@router.get("/github/repositories", response_model=GitHubRepositoryPage)
def list_github_repositories(
    integrations: IntegrationsDep,
    connection_name: Annotated[str, Query(min_length=1, max_length=512)],
    page: Annotated[int, Query(ge=1, le=10_000)] = 1,
):
    return _call(integrations.repositories, connection_name, page)


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SkillFolderRefused):
        # A Git read's refusal carries what Git printed, which is redacted as a WorkspaceError's message is.
        return HTTPException(
            status_code=exc.status,
            detail=redact_text(str(exc))[:4_000],
            headers={"X-MindsHub-Error-Code": exc.refusal.value},
        )
    if isinstance(exc, UnconfirmedCancellation):
        return HTTPException(status_code=502, detail="The engine cancellation could not be confirmed")
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc).strip("'"))
    if isinstance(exc, ModelDiscoveryAuthenticationError):
        return HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"X-MindsHub-Error-Code": exc.code},
        )
    if isinstance(exc, ModelDiscoveryUnavailableError):
        return HTTPException(
            status_code=502,
            detail=str(exc),
            headers={"X-MindsHub-Error-Code": exc.code},
        )
    if isinstance(exc, (GitIdentityMissingError, EngineRecordsDeleted, StaleProjectSettings)):
        return HTTPException(
            status_code=409,
            detail=str(exc),
            headers={"X-MindsHub-Error-Code": exc.code},
        )
    if isinstance(exc, (StateConflict, WorkspaceError, RuntimeError)):
        return HTTPException(status_code=409, detail=redact_text(str(exc))[:4_000], headers=_reason_headers(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=redact_text(str(exc))[:4_000], headers=_reason_headers(exc))
    if isinstance(exc, PrivateFolderRefused):
        # A task's folder in the Cowork home that is a link or another
        # account's (CodingStore, the_users_folder). The message names the
        # folder from ~ and says what to do, as the app's own handler for
        # this refusal answers it.
        return HTTPException(status_code=409, detail=redact_text(str(exc))[:4_000])
    return HTTPException(status_code=500, detail="Coding operation failed")


def _reason_headers(exc: Exception) -> dict[str, str] | None:
    """Name a workspace-mode refusal so the client can word it in the person's language.

    The folder is percent-encoded because a header carries only Latin-1.
    """
    reason = getattr(exc, "reason", None)
    if not isinstance(reason, WorkspaceReasonCode):
        return None
    headers = {"X-MindsHub-Error-Code": reason.value}
    folder = getattr(exc, "folder", None)
    if folder:
        headers["X-MindsHub-Error-Folder"] = quote(folder, safe="")
    return headers


def _call[Result](operation: Callable[..., Result], *args, **kwargs) -> Result:
    """Translate the coding boundary's typed failures without endpoint boilerplate."""
    try:
        return operation(*args, **kwargs)
    except Exception as exc:
        if not isinstance(
            exc, (KeyError, ValueError, WorkspaceError, RuntimeError, SkillFolderRefused, PrivateFolderRefused)
        ):
            logger.exception(
                "Unexpected coding operation failure in %s",
                getattr(operation, "__qualname__", type(operation).__name__),
            )
        raise _http_error(exc) from exc


def _require_inference_client(request: Request) -> None:
    """Admit only a live Code mode engine session: the bearer must be an
    ``inference`` capability token (cowork.capability_tokens) that
    RuntimeManager.open_locked minted and has not revoked. For a Factory
    engine, the desktop middleware also binds the capability to this store."""
    scoped = getattr(request.state, "capability", None)
    if scoped is not None and scoped.purpose == "inference" and scoped.scope and scoped.scope.harness == "codex_engine":
        return
    scheme, _, credential = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or capability_tokens.verify(token=credential, purpose="inference") is None:
        raise HTTPException(status_code=401, detail="invalid inference client")


@router.get("/engines")
def engines():
    return _service().capabilities()


@router.get("/workspace-usage", response_model=WorkspaceUsagePage)
def workspace_usage(session_id: str | None = Query(default=None, min_length=1, max_length=128)):
    """Approximate storage Cowork manages for each task; measured in the background.

    Passing the task being looked at measures again if the last measurement predates it.
    """
    return _service().workspace_usage_page(session_id)


@router.get("/workspace-cleanup", response_model=WorkspaceCleanupStatus)
def workspace_cleanup():
    return _call(_service().workspaces.pending_removals.status)


@router.post(
    "/workspace-cleanup/retry",
    response_model=WorkspaceCleanupStatus,
    dependencies=[Depends(require(WindowProof))],
)
def retry_workspace_cleanup():
    return _call(_service().workspaces.pending_removals.retry)


@router.get("/workspace-modes", response_model=WorkspaceModeOptions)
def workspace_modes(
    project_id: str | None = Query(default=None, min_length=1, max_length=128),
    computer_id: str | None = Query(default=None, min_length=1, max_length=128),
    path: str | None = Query(default=None, min_length=1, max_length=32_768),
):
    """Which workspace modes the composer may offer for a new task, optionally for one folder."""
    return _call(_service().workspace_mode_options, project_id, computer_id, path)


@router.post("/workspace/windows-local", response_model=WorkspaceModeOptions, dependencies=[Depends(require(WindowProof))])
def setup_windows_local(body: InitializeGitRequest):
    """Explicit desktop action. Listing modes must never start elevated setup."""
    return _call(_service().setup_windows_local, body.path, body.project_id)


@router.post("/workspace/windows-sandbox", response_model=WorkspaceModeOptions, dependencies=[Depends(require(WindowProof))])
def setup_windows_worktrees(body: InitializeGitRequest):
    """Show Windows' administrator prompt once, because the person asked for it."""
    return _call(_service().setup_windows_worktrees, body.path, body.project_id)


@router.get("/models")
def models(session: SessionDep, scope: ScopeDep, engine_id: str = Query(default="codex", alias="engineId")):
    settings = _settings(session, scope)
    return {"items": _call(_service().discover_models, engine_id, _credentials(settings, scope))}


@router.post("/runtime/prepare-shutdown", dependencies=[Depends(require(WindowProof))])
def prepare_shutdown():
    """Persist resumable task state before the desktop stops the process tree."""
    return {"interrupted": _service().prepare_shutdown()}


@router.get("/computers")
def coding_computers():
    return _service().control.list_computers()


@router.patch("/computers/{computer_id}", dependencies=[Depends(require(WindowProof))])
def update_coding_computer(computer_id: str, body: ComputerUpdateRequest):
    return _call(_service().control.rename_computer, computer_id, body.name)


@router.delete("/computers/{computer_id}", status_code=204, dependencies=[Depends(require(WindowProof))])
def revoke_coding_computer(computer_id: str):
    _call(_service().control.revoke_computer, computer_id)


@router.post(
    "/runtime/registration-token",
    response_model=RegistrationTokenResponse,
    dependencies=[Depends(require(WindowProof))],
)
def runtime_registration_token():
    return RegistrationTokenResponse(registration_token=_service().control.issue_registration_token())


@router.post(
    "/runs/{run_id}/connector-capabilities",
    response_model=ConnectorCapability,
    dependencies=[Depends(require(WindowProof))],
)
def issue_connector_capability(run_id: str, body: ConnectorCapabilityIssueRequest):
    grant, token = _call(
        _service().control.issue_connector_grant,
        run_id,
        body.provider,
        body.connection_name,
        list(body.actions),
        body.resource_constraints,
        timedelta(seconds=body.expires_in_seconds),
    )
    return ConnectorCapability(
        id=grant.id,
        provider=grant.provider,
        token=token,
        actions=grant.actions,
        resource_constraints=grant.resource_constraints,
        expires_at=grant.expires_at,
    )


@router.api_route("/inference/{path:path}", methods=["GET", "POST"])
async def inference_proxy(path: str, request: Request, session: SessionDep, scope: ScopeDep):
    _require_inference_client(request)
    credentials = _credentials(_settings(session, scope), scope)
    return await proxy_inference(request, path, credentials)


@router.post(
    "/workspace/initialize-git",
    response_model=WorkspaceModeOptions,
    dependencies=[Depends(require(WindowProof))],
)
def initialize_git(body: InitializeGitRequest):
    """Make a folder, or a project's folders, on this computer ready for a worktree task."""
    return _call(_service().initialize_git, body.path, body.project_id)


@router.get("/workspace/inspect")
def inspect_workspace(path: str):
    return _call(_service().inspect_workspace, path)


@router.get("/skills/library", response_model=SkillLibraryPage)
def code_skill_library(
    scope: ScopeDep,
    project_id: str | None = Query(default=None, alias="projectId"),
):
    return _call(_service().skill_library.catalog, CodeSkillService(scope), project_id)


@router.get("/skills/library/content", response_model=SkillLibraryDocument)
def code_skill_document(
    scope: ScopeDep,
    item_id: str = Query(alias="itemId", min_length=1, max_length=2_000),
    path: str | None = Query(default=None, max_length=2_000),
):
    return _call(_service().skill_library.document, CodeSkillService(scope), item_id, path)


@router.get("/skills/library/folder", response_model=TeamSkillFolderDocument)
def code_team_skill_folder(
    item_id: str = Query(alias="itemId", min_length=1, max_length=2_000),
    path: str | None = Query(default=None, max_length=2_000),
):
    """One file of a team skill from a folder source, read from the source's own folder rather than its clone."""
    folders = TeamSkillFolders(_service().skill_library)
    # A closure, not a `path=` keyword: _call passes its keywords to every operation it is given, and the query's
    # path would then read as reaching the review actions' own `path` parameter.
    return _call(lambda: folders.read(item_id, path=path))


@router.put(
    "/skills/library/folder",
    response_model=TeamSkillFolderDocument,
    dependencies=[Depends(require(WindowProof))],
)
def write_code_team_skill_folder(body: TeamSkillFolderWrite):
    """Save one listed file of a team skill in its folder source's own folder. Agents keep the applied revision
    until the edit is committed on the source's branch and the source is refreshed and applied."""
    return _call(TeamSkillFolders(_service().skill_library).write, body)


@router.get("/skills/sources/{source_id}/folder", response_model=SkillSourceFolderStatus)
def code_skill_source_folder(source_id: str):
    """A folder source's own folder: its branch, uncommitted edits under its team skills, and unapplied commits."""
    return _call(TeamSkillFolders(_service().skill_library).status, source_id)


@router.post("/skills/sources", response_model=SkillLibrarySource, dependencies=[Depends(require(WindowProof))])
def add_code_skill_source(body: SkillSourceCreateRequest):
    return _call(_service().skill_library.add, body.repository, body.branch, body.name)


@router.post(
    "/skills/sources/{source_id}/refresh",
    response_model=SkillLibrarySource,
    dependencies=[Depends(require(WindowProof))],
)
def refresh_code_skill_source(source_id: str):
    return _call(_service().skill_library.refresh, source_id)


@router.post(
    "/skills/sources/{source_id}/apply",
    response_model=SkillLibrarySource,
    dependencies=[Depends(require(WindowProof))],
)
def apply_code_skill_source(source_id: str):
    return _call(_service().skill_library.apply_update, source_id)


@router.delete("/skills/sources/{source_id}", status_code=204, dependencies=[Depends(require(WindowProof))])
def remove_code_skill_source(source_id: str):
    _call(_service().skill_library.remove, source_id)


@router.put(
    "/projects/{project_id}/skills/{source_id}",
    response_model=SkillLibraryPage,
    dependencies=[Depends(require(WindowProof))],
)
def update_code_project_skill_source(
    project_id: str,
    source_id: str,
    body: SkillSourceItemsRequest,
):
    return _call(
        _service().skill_library.set_project_items,
        project_id,
        source_id,
        body.enabled_paths,
    )


@router.put(
    "/skills/sources/{source_id}/projects",
    response_model=SkillLibraryPage,
    dependencies=[Depends(require(WindowProof))],
)
def update_code_skill_source_projects(
    source_id: str,
    body: SkillSourceAssignmentsRequest,
):
    return _call(
        _service().skill_library.set_project_assignments,
        source_id,
        body.assignments,
    )


@router.get("/projects", response_model=ProjectPage)
def list_code_projects():
    return _service().projects.list()


@router.post("/projects", dependencies=[Depends(require(WindowProof))])
def create_code_project(body: ProjectCreateRequest, session: SessionDep, scope: ScopeDep):
    if body.default_model:
        _call(refuse_router_model, canonical_model_id(body.default_model), _routers(_settings(session, scope), scope))
    if body.default_reasoning_effort is not None:
        settings = _settings(session, scope)
        model = canonical_model_id(body.default_model or settings.coding_agent_model)
        _call(check_reasoning_effort, model, body.default_reasoning_effort, _model_levels(settings))
    return _call(_service().projects.create, body)


@router.get("/projects/{project_id}")
def get_code_project(project_id: str):
    return _call(_service().projects.get, project_id)


@router.get("/projects/legacy/{project_id}")
def resolve_legacy_code_project(project_id: str):
    return {"id": _call(_service().project_store.resolve_legacy_id, project_id)}


@router.post("/projects/import-notice/consume", dependencies=[Depends(require(WindowProof))])
def consume_code_project_import_notice():
    from cowork.coding.project_import import consume_import_notice

    return {"count": consume_import_notice()}


@router.patch("/projects/{project_id}", dependencies=[Depends(require(WindowProof))])
def update_code_project(project_id: str, body: ProjectUpdateRequest, session: SessionDep, scope: ScopeDep):
    if body.default_model:
        _call(refuse_router_model, canonical_model_id(body.default_model), _routers(_settings(session, scope), scope))
    if body.default_reasoning_effort is not None:
        current = _call(_service().projects.get, project_id)
        model = canonical_model_id(body.default_model) if body.default_model else current.default_model
        _call(check_reasoning_effort, model, body.default_reasoning_effort, _model_levels(_settings(session, scope)))
    return _call(_service().projects.update, project_id, body)


@router.delete("/projects/{project_id}", status_code=204, dependencies=[Depends(require(WindowProof))])
def delete_code_project(project_id: str):
    _call(_service().delete_project, project_id)


@router.get("/projects/{project_id}/folders")
def inspect_code_project_folders(project_id: str):
    return {"items": _call(_service().projects.inspect_folders, project_id)}


@router.post("/project-resources/inspect", dependencies=[Depends(require(WindowProof))])
def inspect_local_project_resource(body: ProjectFolder):
    return _call(_service().projects.resolve_local_resource, body)


@router.post(
    "/project-resources/branches",
    response_model=ProjectBranchPage,
    dependencies=[Depends(require(WindowProof))],
)
def list_project_resource_branches(body: RepositoryResource, integrations: IntegrationsDep):
    """The branches a repository's row can take as its base branch. The row
    comes as project settings hold it, so one that isn't saved yet lists too.
    A row that clones through a GitHub account lists through that account
    when it has no checkout on this computer."""
    def clone_credentials():
        if not body.use_connector_for_clone:
            return None
        return integrations.git_clone_credentials(
            repository_url=body.source_url, connection_name=body.connector_name,
        )

    service = _service()
    setup = RepositorySetupService(service.workspaces, service.control.local_computer.id)
    return ProjectBranchPage(items=_call(setup.base_branches, body, clone_credentials=clone_credentials))


@router.post(
    "/project-resources/clone",
    response_model=ProjectResource,
    dependencies=[Depends(require(WindowProof))],
)
def clone_project_resource(body: RepositoryClone, integrations: IntegrationsDep):
    """Clone a repository the user named into a new folder inside the one they
    picked, and answer the checkout's row. A repository picked from a GitHub
    account clones through that account, whether or not a Project holds it.
    For a typed URL, Git uses the person's own sign-in. When the new folder is
    already a checkout of the same repository, the route answers its row, and
    ``update_existing`` first fast-forwards its default branch from
    ``origin`` (CodeProjectService._update_checkout)."""
    credentials = None
    if body.connector_name:
        credentials = _call(
            integrations.git_clone_credentials, repository_url=body.source_url, connection_name=body.connector_name,
        )
    return _call(_service().projects.clone_repository, request=body, credentials=credentials)


@router.post(
    "/project-resources/clone/{clone_id}/stop",
    response_model=CloneStop,
    dependencies=[Depends(require(WindowProof))],
)
def stop_project_resource_clone(
    clone_id: Annotated[str, PathParam(min_length=1, max_length=CLONE_ID_MAX_LENGTH, pattern=CLONE_ID_PATTERN)],
):
    """Stop a clone the window started. ``stopped`` says whether one with that
    id was running. A stopped clone's own request answers 409 with
    ``Stopped cloning <name>.`` and leaves no folder."""
    return CloneStop(stopped=stop_clone(clone_id=clone_id))


@router.get("/projects/{project_id}/repository-status")
def code_project_repository_status(project_id: str):
    service = _service()
    project = _call(service.projects.get, project_id)
    return {"items": _call(RepositorySetupService(service.workspaces, service.control.local_computer.id).status, project)}


@router.get("/projects/{project_id}/repositories/{resource_id}/diff")
def code_project_repository_diff(project_id: str, resource_id: str):
    service = _service()
    project = _call(service.projects.get, project_id)
    return {"files": _call(RepositorySetupService(service.workspaces, service.control.local_computer.id).diff, project, resource_id)}


@router.get("/projects/{project_id}/repositories/{resource_id}/branches")
def code_project_repository_branches(project_id: str, resource_id: str):
    service = _service()
    project = _call(service.projects.get, project_id)
    return {"items": _call(RepositorySetupService(service.workspaces, service.control.local_computer.id).branches, project, resource_id)}


@router.get("/projects/{project_id}/resources")
def code_project_resources(project_id: str):
    project = _call(_service().projects.get, project_id)
    availability = _service().control.resource_availability(project)
    states = {item.resource_id: item for item in availability.items}
    return {
        "items": [
            {"resource": resource, "availability": states[resource.id]}
            for resource in project.resources
        ]
    }


@router.get("/projects/{project_id}/computers")
def eligible_code_project_computers(
    project_id: str,
    resource_ids: list[str] | None = Query(default=None, alias="resourceId"),
    engine_id: str | None = Query(default=None, alias="engineId"),
):
    project = _call(_service().projects.get, project_id)
    scope = TaskResourceScope(
        all_project_resources=resource_ids is None,
        resource_ids=resource_ids or [],
    )
    return {"items": _call(_service().control.eligible_computers, project, scope, engine_id)}


@router.post("/projects/{project_id}/playbook", dependencies=[Depends(require(WindowProof))])
def configure_code_project_playbook(project_id: str, body: PlaybookConfigureRequest):
    return _call(_service().playbooks.configure, project_id, body.repository, body.branch)


@router.get("/projects/{project_id}/playbook")
def code_project_playbook(project_id: str):
    return _call(_service().playbooks.status, project_id)


@router.delete("/projects/{project_id}/playbook", status_code=204, dependencies=[Depends(require(WindowProof))])
def remove_code_project_playbook(project_id: str):
    _call(_service().playbooks.remove, project_id)


@router.post("/projects/{project_id}/playbook/refresh", dependencies=[Depends(require(WindowProof))])
def refresh_code_project_playbook(project_id: str):
    return _call(_service().playbooks.refresh, project_id)


@router.post("/projects/{project_id}/playbook/apply", dependencies=[Depends(require(WindowProof))])
def apply_code_project_playbook(project_id: str):
    return _call(_service().playbooks.apply_update, project_id)


@router.post("/projects/{project_id}/playbook/items", dependencies=[Depends(require(WindowProof))])
def update_code_project_playbook_items(project_id: str, body: PlaybookItemsRequest):
    return _call(_service().playbooks.set_enabled, project_id, body.enabled_paths)


@router.get("/projects/{project_id}/integrations")
def code_project_integrations(project_id: str, integrations: IntegrationsDep):
    project = _call(_service().projects.get, project_id)
    return {"items": _call(integrations.statuses, project)}


@router.post("/projects/{project_id}/source-context", dependencies=[Depends(require(WindowProof))])
def read_code_project_source(project_id: str, body: SourceContextRequest, integrations: IntegrationsDep):
    project = _call(_service().projects.get, project_id)
    return _call(integrations.read, project, body)


@router.post("/source-context", dependencies=[Depends(require(WindowProof))])
def read_code_source(body: SourceContextRequest, integrations: IntegrationsDep):
    return _call(integrations.read, None, body)


@router.post("/work-items/search", dependencies=[Depends(require(WindowProof))])
def search_code_work(body: WorkItemSearchRequest, integrations: IntegrationsDep):
    return _call(integrations.search, None, body)


@router.post("/projects/{project_id}/work-items/search", dependencies=[Depends(require(WindowProof))])
def search_code_project_work(project_id: str, body: WorkItemSearchRequest, integrations: IntegrationsDep):
    project = _call(_service().projects.get, project_id)
    return _call(integrations.search, project, body)


@router.get("/sessions", response_model=SessionPage)
def list_sessions(include_archived: bool = Query(default=False, alias="includeArchived")):
    service = _service()
    page = service.list_sessions(include_archived)
    return SessionPage(items=with_factory_ownership(db_uri=service.factory_db_uri, tasks=page.items))


def _inherit_null_code_picks(value: object) -> object:
    """Existing Code clients send null and omission interchangeably for Project defaults."""
    if isinstance(value, dict):
        return {key: field for key, field in value.items() if field is not None or key not in ("model", "reasoning_effort")}
    return value


@router.post("/sessions", dependencies=[Depends(require(WindowProof))])
def create_session(
    body: Annotated[SessionCreateRequest, BeforeValidator(_inherit_null_code_picks)], session: SessionDep, scope: ScopeDep,
):
    return _call(create_coding_task, body=body, settings=_settings(session, scope), scope=scope, service=_service())


def create_coding_task(*, body: SessionCreateRequest, settings, scope: TenantScope, service: CodingService,
                       factory_workspace: FactoryTaskWorkspace | None = None) -> CodingSession:
    return service.create_session(
        body,
        _credentials(settings, scope),
        default_engine=settings.coding_agent_engine,
        default_model=settings.coding_agent_model,
        code_skills=CodeSkillService(scope),
        model_levels=_model_levels(settings),
        **({"factory_workspace": factory_workspace} if factory_workspace is not None else {}),
        routers=_routers(settings, scope),
    )


@router.get("/sessions/{session_id}")
def get_session(session_id: str):
    service = _service()
    task = _call(service.get_session, session_id)
    return with_factory_ownership(db_uri=service.factory_db_uri, tasks=[task])[0]


@router.get("/sessions/{session_id}/workspace/files")
def workspace_files(
    session_id: str,
    query: str = Query(default="", max_length=512),
    limit: int = Query(default=40, ge=1, le=100),
):
    return {"items": _call(_service().workspace_files, session_id, query, limit)}


@router.get(
    "/sessions/{session_id}/workspace/resources",
    response_model=WorkspaceResourcePage,
)
def workspace_resources(session_id: str):
    return _call(_service().workspace_resources, session_id)


@router.get(
    "/sessions/{session_id}/workspace/entries",
    response_model=WorkspaceEntryPage,
)
def workspace_entries(
    session_id: str,
    resource_id: str = Query(alias="resourceId", min_length=1, max_length=128),
    path: str = Query(default="", max_length=32_768),
):
    return _call(_service().workspace_entries, session_id, resource_id, path)


@router.get(
    "/sessions/{session_id}/workspace/file",
    response_model=WorkspaceFileContent,
)
def workspace_file(
    session_id: str,
    resource_id: str = Query(alias="resourceId", min_length=1, max_length=128),
    path: str = Query(min_length=1, max_length=32_768),
    line_start: int | None = Query(default=None, alias="lineStart", ge=1),
    line_end: int | None = Query(default=None, alias="lineEnd", ge=1),
):
    return _call(
        _service().workspace_file,
        session_id,
        resource_id,
        path,
        line_start,
        line_end,
    )


@router.get(
    "/sessions/{session_id}/workspace/search",
    response_model=WorkspaceSearchPage,
)
def workspace_search(
    session_id: str,
    query: str = Query(min_length=1, max_length=512),
    resource_id: str | None = Query(default=None, alias="resourceId", max_length=128),
    limit: int = Query(default=60, ge=1, le=100),
):
    return _call(_service().workspace_search, session_id, query, resource_id, limit)


@router.get("/sessions/{session_id}/extensions")
def extensions(session_id: str, session: SessionDep, scope: ScopeDep):
    return _call(
        _service().extension_inventory,
        session_id,
        _credentials(_settings(session, scope), scope),
    )


@router.get("/sessions/{session_id}/platform")
def platform_status(session_id: str, session: SessionDep, scope: ScopeDep):
    return _call(
        _service().platform_status,
        session_id,
        _credentials(_settings(session, scope), scope),
    )


@router.post("/sessions/{session_id}/windows-sandbox/setup", dependencies=[Depends(require(WindowProof))])
def setup_windows_sandbox(session_id: str, session: SessionDep, scope: ScopeDep):
    return _call(
        _service().setup_windows_sandbox,
        session_id,
        _credentials(_settings(session, scope), scope),
    )


@router.patch("/sessions/{session_id}", dependencies=[Depends(require(WindowProof))])
def update_session(session_id: str, body: SessionUpdateRequest, session: SessionDep, scope: ScopeDep):
    if body.model:
        _call(refuse_router_model, canonical_model_id(body.model), _routers(_settings(session, scope), scope))
    if body.model or body.reasoning_effort is not None:
        current = _call(_service().get_session, session_id)
        model = canonical_model_id(body.model) if body.model else current.model
        levels = _model_levels(_settings(session, scope))
        _call(check_reasoning_effort, model, body.reasoning_effort, levels)
        if body.reasoning_effort is None and current.reasoning_effort:
            offered = advertised_levels(model, levels)
            if offered is not None and current.reasoning_effort not in offered:
                # The previous model's level would reach Codex on the next turn and fail it there.
                body = body.model_copy(update={"reasoning_effort": None})
    return _call(_service().update_session_config, session_id, body)


@router.put("/sessions/{session_id}/delivery-policy", dependencies=[Depends(require(WindowProof))])
def update_delivery_policy(session_id: str, body: DeliveryAutomationPolicy):
    return _call(DeliveryAutomationService(_service().store).update_policy, session_id, body)


@router.post(
    "/sessions/{session_id}/delivery-automation/claim",
    response_model=DeliveryAutomationClaim,
    dependencies=[Depends(require(WindowProof))],
)
def claim_delivery_automation(session_id: str, body: DeliveryAutomationClaimRequest):
    return _call(DeliveryAutomationService(_service().store).claim_fix, session_id, body)


@router.post("/sessions/{session_id}/rename", dependencies=[Depends(require(WindowProof))])
def rename_session(session_id: str, body: RenameSessionRequest):
    return _call(_service().rename_session, session_id, body.title)


@router.post("/sessions/{session_id}/archive", dependencies=[Depends(require(WindowProof))])
def archive_session(session_id: str):
    return _call(_service().set_archived, session_id, True)


@router.post("/sessions/{session_id}/unarchive", dependencies=[Depends(require(WindowProof))])
def unarchive_session(session_id: str):
    return _call(_service().set_archived, session_id, False)


@router.post("/sessions/{session_id}/pin", dependencies=[Depends(require(WindowProof))])
def pin_session(session_id: str):
    return _call(_service().set_pinned, session_id, True)


@router.post("/sessions/{session_id}/unpin", dependencies=[Depends(require(WindowProof))])
def unpin_session(session_id: str):
    return _call(_service().set_pinned, session_id, False)


@router.post("/sessions/{session_id}/fork", dependencies=[Depends(require(WindowProof))])
def fork_session(session_id: str, session: SessionDep, scope: ScopeDep):
    return _call(
        _service().fork_session,
        session_id,
        _credentials(_settings(session, scope), scope),
    )


@router.delete("/sessions/{session_id}", status_code=204, dependencies=[Depends(require(WindowProof))])
def delete_session(session_id: str):
    _call(_service().delete_session, session_id)


@router.get("/sessions/{session_id}/events", response_model=EventPage)
def events(session_id: str, after: int = Query(default=0, ge=0)):
    return _call(_service().events, session_id, after)


@router.get("/sessions/{session_id}/stream")
async def stream_events(request: Request, session_id: str, after: int = Query(default=0, ge=0)):
    service = _service()
    _call(service.get_session, session_id)

    async def generate():
        cursor = after
        loop = asyncio.get_running_loop()
        changed = asyncio.Event()

        def wake() -> None:
            # An append after the event loop closed has no stream left to wake.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(changed.set)

        # Watch before the first read, so an event appended after that read
        # still wakes the wait below. No thread is held while waiting.
        unwatch = service.watch_events(session_id=session_id, callback=wake)
        try:
            yield "retry: 1000\n\n"
            while not await request.is_disconnected():
                changed.clear()
                try:
                    page = await asyncio.to_thread(service.events, session_id, cursor)
                except KeyError:
                    # The task was deleted; the stream ends without an error.
                    return
                if not page.items:
                    try:
                        await asyncio.wait_for(changed.wait(), timeout=STREAM_WAIT_SECONDS)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                    continue
                for event in page.items:
                    cursor = event.seq
                    payload = event.model_dump(mode="json")
                    yield f"id: {event.seq}\nevent: coding-event\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            unwatch()

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _submitted_input(*, body: TurnRequest, request: Request, session_id: str) -> dict:
    if body.factory_input is None:
        return {}
    return {"factory_input": allow_engine_input(request=request, session_id=session_id, prompt=body.prompt,
                                                 spans=body.factory_input.spans)}


@router.post("/sessions/{session_id}/turns", dependencies=[Depends(require(WindowProof))])
def submit_turn(session_id: str, body: TurnRequest, session: SessionDep, scope: ScopeDep, request: Request):
    return _call(
        _service().submit_turn,
        session_id,
        body.prompt,
        _credentials(_settings(session, scope), scope),
        body.attachments,
        **_submitted_input(body=body, request=request, session_id=session_id),
    )


@router.post("/sessions/{session_id}/steer", dependencies=[Depends(require(WindowProof))])
def steer(session_id: str, body: TurnRequest, request: Request):
    return _call(_service().steer, session_id, body.prompt, body.attachments,
                 **_submitted_input(body=body, request=request, session_id=session_id))


@router.post("/sessions/{session_id}/mode-turns", dependencies=[Depends(require(WindowProof))])
def submit_mode_turn(session_id: str, body: ModeTurnRequest, session: SessionDep, scope: ScopeDep):
    return _call(_service().submit_mode_turn, session_id, body, _credentials(_settings(session, scope), scope))


@router.post("/sessions/{session_id}/queue", dependencies=[Depends(require(WindowProof))])
def queue_turn(session_id: str, body: TurnRequest, request: Request):
    return _call(_service().queue_turn, session_id, body.prompt, body.attachments,
                 **_submitted_input(body=body, request=request, session_id=session_id))


@router.delete("/sessions/{session_id}/queue/{instruction_id}", dependencies=[Depends(require(WindowProof))])
def remove_queued_turn(session_id: str, instruction_id: str):
    return _call(_service().remove_queued_turn, session_id, instruction_id)


@router.post("/sessions/{session_id}/queue/{instruction_id}/steer", dependencies=[Depends(require(WindowProof))])
def steer_queued_turn(session_id: str, instruction_id: str):
    return _call(_service().steer_queued_turn, session_id, instruction_id)


@router.post("/sessions/{session_id}/queue/run", dependencies=[Depends(require(WindowProof))])
def run_next_queued(
    session_id: str,
    session: SessionDep,
    scope: ScopeDep,
    body: QueueRunRequest | None = None,
):
    return _call(
        _service().run_next_queued,
        session_id,
        _credentials(_settings(session, scope), scope),
        instruction_id=body.instruction_id if body is not None else None,
        user_requested=body.user_requested if body is not None else False,
    )


@router.post("/sessions/{session_id}/cancel", dependencies=[Depends(require(WindowProof))])
def cancel(session_id: str, background: BackgroundTasks, body: CancelTurnRequest | None = None):
    service = _service()
    if body is None:
        return _call(service.cancel, session_id).session
    try:
        stopped = _call(service.cancel, session_id, expected_turn_id=body.expected_turn_id)
    except HTTPException as refused:
        unconfirmed = refused.__cause__
        if not isinstance(unconfirmed, UnconfirmedCancellation):
            raise
        _reconcile_writer_after_stop(background, service, session_id,
                                     turn_ended_under_stop=unconfirmed.turn_ended_under_stop)
        # FastAPI runs no background task for a raised HTTPException, so the 502 goes out as a response that runs it,
        # with the body FastAPI's handler gives that exception.
        return JSONResponse(status_code=refused.status_code, content={"detail": refused.detail})
    _reconcile_writer_after_stop(background, service, session_id, turn_ended_under_stop=stopped.turn_ended_under_stop)
    return stopped.session


def _reconcile_writer_after_stop(
    background: BackgroundTasks, service: CodingService, session_id: str, *, turn_ended_under_stop: bool,
) -> None:
    """Reconcile a Factory writer after a Stop's response, whether the engine confirmed the Stop or not."""
    if turn_ended_under_stop and service.factory_db_uri is not None:
        # The Stop's reservation refused the mode change a Factory writer's turn end makes. Hold its revised plan, or
        # send the build turn its go made due, after the response, since that closes and reopens the engine.
        background.add_task(reconcile_writer_now, db_uri=service.factory_db_uri, session_id=session_id)


@router.post("/sessions/{session_id}/questions/{question_id}", dependencies=[Depends(require(WindowProof))])
def answer_question(session_id: str, question_id: str, body: QuestionResponse):
    return _call(_service().answer_question, session_id, question_id, body)


@router.post("/sessions/{session_id}/recover", dependencies=[Depends(require(WindowProof))])
def recover(session_id: str, body: SessionRecoverRequest, scope: ScopeDep):
    return _call(
        _service().recover,
        session_id,
        body.computer_id,
        allow_recreate=body.allow_recreate,
        code_skills=CodeSkillService(scope),
    )


@router.get("/sessions/{session_id}/recovery-options")
def recovery_options(session_id: str):
    return _call(_service().recovery_plan, session_id)


@router.get("/sessions/{session_id}/terminals", response_model=TerminalTabPage)
def terminals(session_id: str):
    return _call(_service().terminals, session_id)


@router.post(
    "/sessions/{session_id}/project-actions/run",
    response_model=ProjectActionRunResponse,
    dependencies=[Depends(require(WindowProof))],
)
def run_project_action(
    session_id: str,
    body: ProjectActionRunRequest,
    session: SessionDep,
    scope: ScopeDep,
):
    return _call(
        _service().run_project_action,
        session_id,
        body,
        _credentials(_settings(session, scope), scope),
    )


@router.get("/sessions/{session_id}/project-actions", response_model=ProjectActionPage)
def project_actions(session_id: str):
    return _call(_service().project_action_page, session_id)


@router.post(
    "/sessions/{session_id}/project-commands/refresh",
    response_model=ProjectCommandRefresh,
    dependencies=[Depends(require(WindowProof))],
)
def refresh_project_commands(session_id: str):
    return _call(_service().refresh_project_commands, session_id)


@router.post(
    "/sessions/{session_id}/terminals",
    response_model=TerminalTabState,
    dependencies=[Depends(require(WindowProof))],
)
def create_terminal(session_id: str, body: TerminalCreateRequest):
    return _call(_service().create_terminal_tab, session_id, body.label)


@router.patch(
    "/sessions/{session_id}/terminals/{terminal_id}",
    response_model=TerminalTabState,
    dependencies=[Depends(require(WindowProof))],
)
def rename_terminal(session_id: str, terminal_id: str, body: TerminalRenameRequest):
    return _call(_service().rename_terminal_tab, session_id, terminal_id, body.label)


@router.delete(
    "/sessions/{session_id}/terminals/{terminal_id}",
    status_code=204,
    dependencies=[Depends(require(WindowProof))],
)
def delete_terminal(session_id: str, terminal_id: str):
    _call(_service().delete_terminal_tab, session_id, terminal_id)


@router.get("/sessions/{session_id}/terminals/{terminal_id}")
def terminal_tab(session_id: str, terminal_id: str, after: int = Query(default=0, ge=0)):
    return _call(_service().terminal_tab, session_id, terminal_id, after)


@router.post("/sessions/{session_id}/terminals/{terminal_id}/start", dependencies=[Depends(require(WindowProof))])
def start_terminal_tab(
    session_id: str,
    terminal_id: str,
    body: TerminalStartRequest,
    session: SessionDep,
    scope: ScopeDep,
):
    return _call(
        _service().start_terminal_tab,
        session_id,
        terminal_id,
        _credentials(_settings(session, scope), scope),
        body.cols,
        body.rows,
        body.shell,
    )


@router.post("/sessions/{session_id}/terminals/{terminal_id}/input", dependencies=[Depends(require(WindowProof))])
def terminal_tab_input(session_id: str, terminal_id: str, body: TerminalInputRequest):
    return _call(_service().write_terminal_tab, session_id, terminal_id, body.data_base64)


@router.post("/sessions/{session_id}/terminals/{terminal_id}/resize", dependencies=[Depends(require(WindowProof))])
def terminal_tab_resize(session_id: str, terminal_id: str, body: TerminalResizeRequest):
    return _call(_service().resize_terminal_tab, session_id, terminal_id, body.cols, body.rows)


@router.post("/sessions/{session_id}/terminals/{terminal_id}/stop", dependencies=[Depends(require(WindowProof))])
def terminal_tab_stop(session_id: str, terminal_id: str):
    return _call(_service().stop_terminal_tab, session_id, terminal_id)


@router.get("/sessions/{session_id}/terminals/{terminal_id}/stream")
async def stream_terminal_tab(
    request: Request,
    session_id: str,
    terminal_id: str,
    after: int = Query(default=0, ge=0),
):
    service = _service()
    _call(service.terminal_tab, session_id, terminal_id)
    return _terminal_stream_response(
        request=request,
        after=after,
        wait_for_page=lambda cursor, timeout, stop: service.wait_for_terminal_tab(
            session_id,
            terminal_id,
            cursor,
            timeout,
            stop=stop,
        ),
    )


@router.get("/sessions/{session_id}/terminal")
def terminal(session_id: str, after: int = Query(default=0, ge=0)):
    return _call(_service().terminal, session_id, after)


@router.post("/sessions/{session_id}/terminal/start", dependencies=[Depends(require(WindowProof))])
def start_terminal(
    session_id: str,
    body: TerminalStartRequest,
    session: SessionDep,
    scope: ScopeDep,
):
    return _call(
        _service().start_terminal,
        session_id,
        _credentials(_settings(session, scope), scope),
        body.cols,
        body.rows,
        body.shell,
    )


@router.post("/sessions/{session_id}/terminal/input", dependencies=[Depends(require(WindowProof))])
def terminal_input(session_id: str, body: TerminalInputRequest):
    return _call(_service().write_terminal, session_id, body.data_base64)


@router.post("/sessions/{session_id}/terminal/resize", dependencies=[Depends(require(WindowProof))])
def terminal_resize(session_id: str, body: TerminalResizeRequest):
    return _call(_service().resize_terminal, session_id, body.cols, body.rows)


@router.post("/sessions/{session_id}/terminal/stop", dependencies=[Depends(require(WindowProof))])
def terminal_stop(session_id: str):
    return _call(_service().stop_terminal, session_id)


@router.get("/sessions/{session_id}/terminal/stream")
async def stream_terminal(request: Request, session_id: str, after: int = Query(default=0, ge=0)):
    service = _service()
    _call(service.get_session, session_id)
    return _terminal_stream_response(
        request=request,
        after=after,
        wait_for_page=lambda cursor, timeout, stop: service.wait_for_terminal(session_id, cursor, timeout, stop=stop),
    )


def _terminal_stream_response(
    *,
    request: Request,
    after: int,
    wait_for_page: Callable[[int, float, threading.Event], TerminalPage],
) -> StreamingResponse:
    """Stream a terminal's output; ``wait_for_page`` returns early once its event is set."""

    async def generate():
        cursor = after
        loop = asyncio.get_running_loop()
        stop = threading.Event()
        try:
            yield "retry: 1000\n\n"
            while not await request.is_disconnected():
                try:
                    page = await loop.run_in_executor(
                        _terminal_waits, wait_for_page, cursor, STREAM_WAIT_SECONDS, stop,
                    )
                except WaitStopped:
                    return
                for chunk in page.items:
                    cursor = chunk.seq
                    payload = chunk.model_dump(mode="json")
                    yield f"id: {chunk.seq}\nevent: terminal-output\ndata: {json.dumps(payload)}\n\n"
                if page.status != TerminalStatus.running:
                    payload = page.model_dump(mode="json", exclude={"items"})
                    # Keep terminal-state frames compatible with the TerminalPage
                    # contract without replaying the buffered output a second time.
                    payload["items"] = []
                    yield f"event: terminal-state\ndata: {json.dumps(payload)}\n\n"
                    return
                if not page.items:
                    yield ": keep-alive\n\n"
        finally:
            # A client that leaves mid-wait frees the waiting thread.
            stop.set()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/sessions/{session_id}/approvals/{approval_id}", dependencies=[Depends(require(WindowProof))])
def approval(session_id: str, approval_id: str, body: ApprovalRequest):
    return _call(_service().resolve_approval, session_id, approval_id, body.decision)


@router.get("/sessions/{session_id}/git")
def git_state(session_id: str):
    return _call(_service().git_state, session_id)


@router.get("/sessions/{session_id}/git/all")
def git_states(session_id: str):
    return {"items": _call(_service().git_states, session_id)}


@router.get("/sessions/{session_id}/diff")
def diff(session_id: str):
    return {"files": _call(_service().diff, session_id)}


@router.post("/sessions/{session_id}/review/file", dependencies=[Depends(require(WindowProof))])
def review_file(session_id: str, body: ReviewFileActionRequest):
    return {
        "files": _call(
            _service().review_file_action,
            session_id,
            body.folder_id,
            body.path,
            body.action,
            body.review_version,
        )
    }


@router.post("/sessions/{session_id}/branch", dependencies=[Depends(require(WindowProof))])
def create_branch(session_id: str, body: BranchRequest):
    return _call(_service().create_branch, session_id, body.name)


@router.post("/sessions/{session_id}/commit", dependencies=[Depends(require(WindowProof))])
def commit(session_id: str, body: CommitRequest):
    return _call(_service().commit, session_id, body.message)


@router.get("/git/identity", response_model=GitIdentity)
def git_identity():
    """The author identity Git would use for commits on this computer."""
    return _call(_service().workspaces.git_identity)


@router.put("/git/identity", response_model=GitIdentity, dependencies=[Depends(require(WindowProof))])
def set_git_identity(body: GitIdentityRequest):
    """Fill in whichever of user.name / user.email is unset; configured values are kept."""
    return _call(_service().workspaces.set_git_identity, body.name, body.email)


@router.post("/sessions/{session_id}/apply", dependencies=[Depends(require(WindowProof))])
def apply_to_source(session_id: str, body: ApplyReviewRequest | None = None):
    return _call(_service().apply_to_source, session_id, body.review_versions if body else None)


@router.post("/sessions/{session_id}/validate", dependencies=[Depends(require(WindowProof))])
def validate_project(session_id: str):
    return {"items": _call(_service().validate_project, session_id)}


@router.get("/sessions/{session_id}/delivery")
def delivery_plan(session_id: str, integrations: IntegrationsDep):
    return _call(_service().delivery_plan, session_id, integrations)


@router.post("/sessions/{session_id}/draft-pull-requests", dependencies=[Depends(require(WindowProof))])
def create_draft_pull_requests(session_id: str, body: DraftPullRequestRequest, integrations: IntegrationsDep):
    return {
        "items": _call(
            _service().create_draft_pull_requests,
            session_id,
            body,
            integrations,
        )
    }


@router.post("/sessions/{session_id}/pull-request-action", dependencies=[Depends(require(WindowProof))])
def pull_request_action(session_id: str, body: PullRequestActionRequest, integrations: IntegrationsDep):
    return _call(_service().pull_request_action, session_id, body, integrations)


@router.post("/sessions/{session_id}/publish", dependencies=[Depends(require(WindowProof))])
def publish_task_update(session_id: str, body: PublishRequest, integrations: IntegrationsDep):
    return _call(_service().publish_task_update, session_id, body, integrations)


@router.post("/sessions/{session_id}/source-action", dependencies=[Depends(require(WindowProof))])
def source_action(session_id: str, body: SourceActionRequest, integrations: IntegrationsDep):
    return _call(_service().complete_task_source, session_id, body, integrations)
