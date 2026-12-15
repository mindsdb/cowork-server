"""Desktop main's routes for a hosted launch, Claude Code's or a Codex tab's: the
checks before it, the go check, a failed launch, the tab's row, an agent's end,
and the restorable list and relaunch that bring an agent's process back.

Only desktop main calls these, from its own fetches. Each takes the loopback
desktop guard, the single-user guard, the bearer token, which
``FactoryBearerTokenMiddleware`` checks even on a server started without
authentication, and the launch's app secret, which the sidecar holds only
after the launch hand-off. None takes the window's proof, so the window's
own requests, which carry the bearer token and the proof but never the app
secret, get 403.
"""

import hmac
import time
from collections.abc import Callable, Coroutine
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import ValidationError

from cowork import app_secret
from cowork.coding.skill_layers import BUNDLE_FILE, EXHAUSTED_ERRNOS, pinned_manifest, verified_plugin_page
from cowork.agent_warmup import request_agent_warmup
from cowork.api.v1.endpoints.guards import refuse_code_mode_in_sandbox, require_single_user
from cowork.api.v1.permissions import LoopbackDesktopOnly, WindowProof, require
from cowork.factory.contract import (
    EXTRA_FOLDER_UNAVAILABLE,
    GO_CHECK_BUDGET_SECONDS,
    GO_CHECK_PATH,
    HOSTED_TAB_EXIT_PATH,
    HOSTED_TAB_PATH,
    HOSTED_TAB_RELAUNCH_PATH,
    HOSTED_TAB_VISIBILITY_PATH,
    HOSTED_TABS_RESTORABLE_PATH,
    PROJECT_SKILLS_OFF_HEADER,
    KNOWN_EXIT_HEADER,
    NEWEST_LAUNCH_SEQ_HEADER,
    REPLACED_SESSION_HEADER,
    REPAIR_MCP_SHIM_PATH,
    LAUNCH_FAILED_PATH,
    PLUGIN_SKILLS_MAX,
    SESSION_END_PATH,
    SIDELOAD_PATH,
    GoCheckAnswer,
    GoCheckRequest,
    HostedTabExit,
    HostedTabSpawned,
    HostedTabVisibility,
    LaunchFailedRequest,
    RelaunchAnswer,
    RelaunchRequest,
    RestorableTabs,
    SessionEndRequest,
    SessionIdText,
    SideloadAnswer,
)
from cowork.factory.contract import STOP_ALL_NOW_PATH, STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.skill_layer_contract import FACTORY_SESSION_SKILL_FILES_PATH, FactorySkillFilesPage
from cowork.factory.write_path import read_transaction
from cowork.factory.stop_commands import (
    InvalidObservation, NoSuchAgent, StaleObservation, StopAllRequest, StopBatch, StopObservation, StopRequest,
    observe_stop, request_stops,
)
from cowork.factory.engine_launch import EngineTaskCreator, launch_engine
from cowork.factory.hosted_tabs import (
    HostedTabNotFound, LaunchEnded, SessionIdMissing, record_exit, record_spawned, set_visibility,
)
from cowork.factory.project_extra_folders import ExtraFolderUnavailable, refusal_headers
from cowork.factory.hosted_tabs import HostedTabNotFound, LaunchEnded, record_exit, record_spawned, set_visibility
from cowork.factory.launches import (
    hosted_skill_runtime,
    CheckoutChanged, GoRefused, LaunchNotFound, PermissionChanged, fail_launch, read_sideload, refresh_changed_checkout,
    reinstall_mcp_shim_if_missing, reopen_changed_permission, use_go,
)
from cowork.factory.relaunch import RelaunchRefused, StaleRelaunch, relaunch, restorable_tabs
from cowork.factory.session_end import CloseCheckChanged, SessionNotFound, end_session
from cowork.factory.session_launches import LaunchSequenceError
from cowork.factory.token_routes import LaunchSequence, RegistrationStore
from cowork.factory.work_items import WorkItemNotFound

#: Where ``cowork.api.v1.router`` mounts the factory's router.
FACTORY_PREFIX = "/api/v1/factory"

#: The refusal's ``detail`` and ``X-Cowork-Reason``.
APP_SECRET_REFUSAL = "app_secret_required"


def factory_route(path: str) -> str:
    """A contract path relative to ``FACTORY_PREFIX``, the form a route on the factory's router declares."""
    if not path.startswith(FACTORY_PREFIX + "/"):
        raise ValueError(f"{path} is not under {FACTORY_PREFIX}")
    return path.removeprefix(FACTORY_PREFIX)


def require_launch_app_secret(request: Request) -> None:
    """Refuse unless the sidecar holds the launch hand-off and the caller sends
    its app secret. Unlike ``require_app_secret``, which lets every caller
    through on a server that holds no secret, this refuses there too."""
    handoff = app_secret.held_handoff()
    given = request.headers.get(app_secret.HEADER)
    if handoff is None or not given or not hmac.compare_digest(given.encode(), handoff.app_secret.encode()):
        request.state._request_log_reason = APP_SECRET_REFUSAL
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=APP_SECRET_REFUSAL,
            headers={"X-Cowork-Reason": APP_SECRET_REFUSAL},
        )


class LaunchRoute(APIRoute):
    """FastAPI normally repeats rejected input in a 422; a start line or a path can be private."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def launch(request: Request) -> Response:
            try:
                return await handler(request)
            except LaunchSequenceError as error:
                raise HTTPException(status_code=error.status_code, detail=str(error)) from None
            except RequestValidationError:
                raise HTTPException(status_code=422, detail="invalid launch request") from None

        return launch


router = APIRouter(route_class=LaunchRoute, dependencies=[
    Depends(require(LoopbackDesktopOnly)), Depends(require_single_user), Depends(require_launch_app_secret),
])


def engine_task_creator(*, db_uri: str) -> EngineTaskCreator:
    from functools import partial

    from cowork.api.v1.endpoints.coding import create_coding_task
    from cowork.coding.service import get_coding_service
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.scoped import LOCAL_SCOPE

    service = get_coding_service()
    if service.factory_db_uri != db_uri:
        raise GoRefused(status_code=409, detail="engine_start_failed")
    return partial(create_coding_task, service=service, scope=LOCAL_SCOPE, settings=get_user_settings(LOCAL_SCOPE))


@router.post(factory_route(GO_CHECK_PATH), response_model=GoCheckAnswer, responses={
    404: {"description": "go_not_found: no such ask, or no go recorded on it"},
    409: {"description": (
        "go_used, go_auto_own_login, go_auto_skips_asks, go_unsupported, "
        "extra_folder_unavailable with the folder in X-MindsHub-Error-Folder, skill_unavailable with the skill in "
        "X-MindsHub-Error-Skill, its layer in X-MindsHub-Error-Skill-Layer and a team skill's source in "
        "X-MindsHub-Error-Skill-Source, or team_sources_unreadable"
    )},
    503: {"description": "go_check_late: the check ran past its budget and wrote nothing"},
})
def check_go(body: GoCheckRequest, db_uri: RegistrationStore, background: BackgroundTasks) -> GoCheckAnswer:
    """Claim the user's click for this launch. A hosted hand-off advances at spawn."""
    try:
        if body.harness == "codex_engine":
            deadline = time.monotonic() + GO_CHECK_BUDGET_SECONDS
            refuse_code_mode_in_sandbox()
            return launch_engine(db_uri=db_uri, request=body, create_task=engine_task_creator(db_uri=db_uri), deadline=deadline)
        return use_go(db_uri=db_uri, request=body, after_response=background.add_task)
    except CheckoutChanged as refusal:
        refresh_changed_checkout(db_uri=db_uri, ask_id=body.ask_id, opened_seq=refusal.opened_seq)
        raise HTTPException(status_code=refusal.status_code, detail=refusal.detail) from None
    except PermissionChanged as refusal:
        reopen_changed_permission(db_uri=db_uri, ask_id=body.ask_id, opened_seq=refusal.opened_seq)
        raise HTTPException(status_code=refusal.status_code, detail=refusal.detail) from None
    except GoRefused as refusal:
        raise HTTPException(status_code=refusal.status_code, detail=refusal.detail, headers=refusal.headers) from None
    except ExtraFolderUnavailable as unavailable:
        raise _extra_folder_unavailable(unavailable) from None


def _extra_folder_unavailable(unavailable: ExtraFolderUnavailable) -> HTTPException:
    """The go check's and the relaunch's 409 for a listed folder that failed its check, with no write made."""
    return HTTPException(
        status_code=409, detail=EXTRA_FOLDER_UNAVAILABLE,
        headers=refusal_headers(code=EXTRA_FOLDER_UNAVAILABLE, folder=unavailable.folder),
    )


@router.post(factory_route(LAUNCH_FAILED_PATH), status_code=204)
def launch_failed(session_id: SessionIdText, body: LaunchFailedRequest, db_uri: RegistrationStore) -> Response:
    """End the open launch a go check made for the session, and reopen the ask for a new go."""
    try:
        fail_launch(db_uri=db_uri, session_id=session_id, reason=body.reason, ask_id=body.ask_id,
                    expected_opened_seq=body.expected_opened_seq)
    except LaunchNotFound:
        raise HTTPException(status_code=404, detail="launch_not_found") from None
    return Response(status_code=204)


@router.put(factory_route(HOSTED_TAB_PATH), status_code=204, responses={
    404: {"description": (
        "launch_ended: the session ended or its replacement can no longer take ownership; "
        "launch_not_found: the session has no hosted launch to record the tab against"
    )},
    422: {"description": "harness_session_id_required: a Claude Code spawn named no v4 session id"},
})
def put_hosted_tab(session_id: SessionIdText, body: HostedTabSpawned, db_uri: RegistrationStore,
                   launch_seq: LaunchSequence = None,
                   skills_off: Annotated[Literal["1"] | None, Header(alias=PROJECT_SKILLS_OFF_HEADER)] = None,
                   known_exit: Annotated[str | None, Header(alias=KNOWN_EXIT_HEADER, max_length=256)] = None) -> Response:
    """Record the spawned tab and any exit the desktop already observed for that same process."""
    try:
        exited = HostedTabExit.model_validate_json(known_exit, strict=True) if known_exit is not None else None
    except ValidationError:
        raise HTTPException(status_code=422, detail="invalid launch request") from None
    try:
        replaced = record_spawned(db_uri=db_uri, session_id=session_id, spawned=body, expected_seq=launch_seq,
                                  known_exit=exited, project_skills_off=skills_off is not None)
    except LaunchEnded:
        # A subclass of HostedTabNotFound, so it is caught first.
        raise HTTPException(status_code=404, detail="launch_ended") from None
    except HostedTabNotFound:
        raise HTTPException(status_code=404, detail="launch_not_found") from None
    except SessionIdMissing:
        raise HTTPException(status_code=422, detail="harness_session_id_required") from None
    return Response(status_code=204, headers={REPLACED_SESSION_HEADER: replaced} if replaced else None)


@router.post(factory_route(HOSTED_TAB_EXIT_PATH), status_code=204)
def hosted_tab_exited(session_id: SessionIdText, body: HostedTabExit, db_uri: RegistrationStore,
                      launch_seq: LaunchSequence = None) -> Response:
    """The tab's process exited: clear its pid, and close the row unless Cowork quits."""
    try:
        record_exit(db_uri=db_uri, session_id=session_id, exited=body, expected_seq=launch_seq)
    except HostedTabNotFound:
        raise HTTPException(status_code=404, detail="hosted_tab_not_found") from None
    return Response(status_code=204)


@router.put(factory_route(HOSTED_TAB_VISIBILITY_PATH), status_code=204)
def hosted_tab_visibility(session_id: SessionIdText, body: HostedTabVisibility, db_uri: RegistrationStore,
                          launch_seq: LaunchSequence = None) -> Response:
    """A view close or reopen changes visibility independently of the hosted process."""
    try:
        set_visibility(db_uri=db_uri, session_id=session_id, tab_open=body.tab_open, expected_seq=launch_seq)
    except HostedTabNotFound:
        raise HTTPException(status_code=404, detail="hosted_tab_not_found") from None
    return Response(status_code=204)


@router.post(factory_route(REPAIR_MCP_SHIM_PATH), status_code=204)
def repair_mcp_shim(db_uri: RegistrationStore, helper: Literal["cowork-mcp", "cowork-mail"] | None = None) -> Response:
    """Preflight can report the result of the same repair used at the go."""
    try:
        reinstall_mcp_shim_if_missing(helper=helper)
    except OSError:
        raise HTTPException(status_code=503, detail="mcp_shim_unavailable") from None
    return Response(status_code=204)


@router.post(factory_route(SESSION_END_PATH), status_code=204, responses={
    404: {"description": "session_not_found: no agent with this session id"},
    409: {"description": (
        "close_check_changed: the asks the end would withdraw differ from the body's ask_ids; nothing was written"
    )},
})
def end_agent(session_id: SessionIdText, db_uri: RegistrationStore, body: SessionEndRequest | None = None) -> Response:
    """End the agent after the user's confirm. Desktop main then stops a hosted agent's process.

    The body's ``ask_ids`` name the asks the confirm showed. An agent already
    ended answers 204 and writes nothing, whatever they name. ``end_session``
    appends ``session.ended``, and ``cowork.factory.event_stream._append``
    marks a MindsHub-served agent's total due when the session enters ``done``."""
    try:
        end_session(db_uri=db_uri, session_id=session_id, ask_ids=body.ask_ids if body is not None else None)
    except SessionNotFound:
        raise HTTPException(status_code=404, detail="session_not_found") from None
    except CloseCheckChanged:
        raise HTTPException(status_code=409, detail="close_check_changed") from None
    return Response(status_code=204)


def _owner() -> str:
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


@router.get(factory_route(FACTORY_SESSION_SKILL_FILES_PATH))
def session_skill_files(session_id: SessionIdText, db_uri: RegistrationStore, offset: int = Query(ge=0),
                        namespace_requires: bool = False) -> FactorySkillFilesPage:
    """Read a bounded page of the session's launch files without consuming another go or re-reading the library."""
    owner = _owner()
    with read_transaction(db_uri=db_uri) as session:
        launch = last_launch_state_in_transaction(session=session, session_id=session_id)
        if launch is None or launch[0].user_id != owner or launch[0].harness not in ("claude_code", "codex_tab"):
            raise HTTPException(status_code=404, detail="session_not_found")
        expected = launch[0].skill_bundle_digest
        if expected == "":
            return FactorySkillFilesPage(skills=[], next=None)
        snapshot = hosted_skill_runtime().snapshots / session_id
        try:
            manifest, _ = pinned_manifest(snapshot, expected)
            skills = verified_plugin_page(snapshot=snapshot, bundle=manifest, offset=offset, limit=PLUGIN_SKILLS_MAX,
                                         namespace_requires=namespace_requires)
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
                raise
            if isinstance(error, FileNotFoundError) and expected is None and not (snapshot / BUNDLE_FILE).exists():
                return FactorySkillFilesPage(skills=[], next=None)
            raise HTTPException(status_code=409, detail="skill_unavailable") from error
    end = offset + len(skills)
    return FactorySkillFilesPage(skills=skills, next=end if end < len(manifest.skills) else None)


@router.get(factory_route(SIDELOAD_PATH), response_model=SideloadAnswer, responses={
    401: {"description": "signed_in_account_required: no account is signed in"},
    404: {"description": "project_not_found: project_id names no Project in this store"},
})
def sideload(db_uri: RegistrationStore, project_id: str | None = None) -> SideloadAnswer:
    """What desktop main checks before a hosted launch: the signed-in user's ``disableSideloadFlags``, and whether
    an agent started for the Project works in the Project's own folder."""
    try:
        return read_sideload(db_uri=db_uri, user_id=_owner(), project_id=project_id)
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="project_not_found") from None


@router.get(factory_route(HOSTED_TABS_RESTORABLE_PATH), response_model=RestorableTabs)
def list_restorable_tabs(db_uri: RegistrationStore, include_stopped: bool = False) -> RestorableTabs:
    """The account's hosted agents to restore, optionally including retained Claude transcripts to check."""
    return restorable_tabs(db_uri=db_uri, owner=_owner(), include_stopped=include_stopped)


@router.post(factory_route(HOSTED_TAB_RELAUNCH_PATH), response_model=RelaunchAnswer, responses={
    404: {"description": (
        "session_not_found: no launcher launch and no agent row for the session in the signed-in account"
    )},
    409: {"description": (
        "relaunch_unsupported, launch_cancelled, not_restorable, not_resumable, not_reopenable, not_startable_again, "
        "branch_not_held, conversation_unknown, extra_folder_unavailable with the folder in X-MindsHub-Error-Folder, "
        "skill_unavailable with the go check's skill headers, or "
        "team_sources_unreadable; nothing was written"
    )},
    412: {"description": f"the request named an older launch; {NEWEST_LAUNCH_SEQ_HEADER} names the newest"},
    503: {"description": (
        "relaunch_late: the relaunch ran past its budget, or mcp_shim_unavailable: the shim could not be "
        "repaired; nothing was written"
    )},
})
def relaunch_hosted_tab(session_id: SessionIdText, body: RelaunchRequest, request: Request, db_uri: RegistrationStore,
                        background: BackgroundTasks, launch_seq: LaunchSequence = None) -> RelaunchAnswer:
    """Record a new launch of the agent on its recorded conversation, or with its go's start line after a Codex
    tab's trust step, and answer how to start its process."""
    if body.launch_mode is not None and not app_secret.window_proof_matches(given=request.headers.get(app_secret.WINDOW_PROOF_HEADER)):
        raise WindowProof.refusal(request=request)
    try:
        return relaunch(db_uri=db_uri, owner=_owner(), session_id=session_id, request=body, expected_seq=launch_seq,
                        after_response=background.add_task)
    except RelaunchRefused as refusal:
        raise HTTPException(status_code=refusal.status_code, detail=refusal.detail, headers=refusal.headers) from None
    except StaleRelaunch as stale:
        raise HTTPException(
            status_code=stale.status_code, detail=str(stale), headers={NEWEST_LAUNCH_SEQ_HEADER: str(stale.newest_seq)},
        ) from None
    except ExtraFolderUnavailable as unavailable:
        raise _extra_folder_unavailable(unavailable) from None


@router.post(factory_route(STOP_NOW_PATH))
def stop_agent(body: StopRequest, request: Request, db_uri: RegistrationStore,
               launch_seq: LaunchSequence = None) -> StopBatch:
    try:
        return request_stops(db_uri=db_uri, owner=_owner(), request=body, expected_seq=launch_seq,
                             agent_warmup=request_agent_warmup(request=request))
    except LaunchSequenceError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from None
    except NoSuchAgent:
        raise HTTPException(status_code=404, detail="unknown_agent") from None


@router.post(factory_route(STOP_ALL_NOW_PATH))
def stop_all_agents(request: Request, db_uri: RegistrationStore, body: StopAllRequest | None = None) -> StopBatch:
    """Stop all. An empty body is Stop now's stop-everyone-now call; ``{"how": "wrap_up"}`` is the dialog's main
    button, which has every listed agent write its note, then stop."""
    return request_stops(db_uri=db_uri, owner=_owner(), how=body.how if body is not None else "now",
                         agent_warmup=request_agent_warmup(request=request))


@router.post(factory_route(STOP_READY_PATH))
def ready_stops(request: Request, db_uri: RegistrationStore) -> StopBatch:
    return request_stops(db_uri=db_uri, owner=_owner(), ready_only=True,
                         agent_warmup=request_agent_warmup(request=request))


@router.post(factory_route(STOP_OBSERVATION_PATH), status_code=204)
def agent_stop_observed(body: StopObservation, db_uri: RegistrationStore) -> Response:
    try:
        observe_stop(db_uri=db_uri, owner=_owner(), observation=body)
    except NoSuchAgent:
        raise HTTPException(status_code=404, detail="unknown_agent") from None
    except StaleObservation:
        raise HTTPException(status_code=409, detail="stop_attempt_changed") from None
    except InvalidObservation:
        raise HTTPException(status_code=422, detail="invalid_argument") from None
    return Response(status_code=204)
