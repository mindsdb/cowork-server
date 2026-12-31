"""The factory's API router, mounted at ``/api/v1/factory``.

The router declares ``FactoryCaller`` once, and every route added here inherits
it: only this computer reaches a route on the desktop, and org mode answers 404
unless ``cowork.factory.cloud`` opens the route. A loopback caller can be agent
code on the same machine that holds the bearer token, so a route that approves,
starts or changes what an agent may do also declares ``WindowProof`` (cowork.api.v1.permissions).
``BearerTokenMiddleware`` (cowork/auth_middleware.py) still checks the token,
since neither ``_EXEMPT_PATHS`` nor the paths ``create_app`` exempts name a
factory path.
"""

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from cowork import app_secret
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.coding.control_errors import EngineRecordsDeleted
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.agent_view_routes import router as agent_view_router
from cowork.factory.agents_preferences import router as agents_preferences_router
from cowork.factory.ask_routes import router as ask_router
from cowork.factory.branch_routes import router as branch_router
from cowork.factory.checkout import read_checkout_revision
from cowork.factory.access import Whose
from cowork.factory.caller import in_org_mode
from cowork.factory.cloud import FactoryCaller, learn_callers_teams, run_factory_read, run_factory_write
from cowork.factory.cloud_stop_routes import router as cloud_stop_router
from cowork.factory.contract import (
    CLAUDE_TRUST_SESSION_UNKNOWN,
    CONTINUE_NOT_DUE,
    CONTINUE_ON_ITS_WAY,
    CONTINUE_UNAVAILABLE,
    ERROR_CODE_HEADER,
    FACTORY_PROJECT_CLAUDE_TRUST_PATH,
    FACTORY_PROJECT_EXTRA_FOLDERS_PATH,
    FACTORY_SIGNED_IN_HEADER,
    SESSION_CONTINUE_PATH,
    SESSION_EVENTS_DEFAULT_LIMIT,
    SESSION_EVENTS_MAX_LIMIT,
    SESSION_EVENTS_PATH,
    SESSION_PICKS_EFFORT_REQUIRED,
    SESSION_PICKS_LOCKED,
    SESSION_PICKS_PATH,
    SIGNED_IN_ACCOUNT_REQUIRED,
    ClaudeTrustAnswers,
    ClaudeTrustWrite,
    ExtraFolders,
    ExtraFoldersWrite,
    SessionContinue,
    SessionContinueSent,
    SessionIdText,
)
from cowork.factory.coverage_routes import router as coverage_router
from cowork.factory.environment import (
    factory_desktop_owner, factory_owner_user_id, require_factory_owner, require_signed_in_owner,
)
from cowork.factory.event_stream import (
    SessionEventsPage,
    UnknownSession,
    event_frames,
    parse_after,
    parse_event_id,
    read_session_events,
    stream_position,
)
from cowork.factory.handoffs import GateRequest, HandoffError, open_manual_gate
from cowork.factory.inbox_routes import router as inbox_router
from cowork.factory.kind_of_work_routes import router as kind_of_work_router
from cowork.factory.kind_stage_routes import router as kind_stage_router
from cowork.factory.launch_routes import factory_route, router as launch_router
from cowork.factory.library_folder_routes import router as library_folder_router
from cowork.factory.library_preferences import router as library_preferences_router
from cowork.factory.library_routes import router as library_router
from cowork.factory.library_thread_routes import router as library_thread_router
from cowork.factory.message_sessions_routes import router as message_sessions_router
from cowork.factory.mail_history import MailHistory, read_history
from cowork.factory.measurement_contracts import SQLITE_MAX
from cowork.factory.notifier_cursor import router as notifier_cursor_router
from cowork.factory.note_continuation import router as note_continuation_router
from cowork.factory.otlp import router as otlp_router
from cowork.factory.project_connections import (
    ProjectConnections,
    ProjectConnectionsChanged,
    ProjectConnectionsPatch,
    get_connections,
    update_connections,
)
from cowork.factory.claude_trust import (
    ClaudeTrustSessionUnknown, ClaudeTrustTargetUnknown, get_claude_trust, save_claude_trust,
)
from cowork.factory.project_extra_folders import (
    ExtraFolderRefused,
    get_extra_folders,
    refusal_headers,
    save_extra_folders,
)
from cowork.factory.library_linear_routes import router as library_linear_router
from cowork.factory.findings_sync_routes import router as findings_sync_router
from cowork.factory.lifecycle_routes import router as lifecycle_router
from cowork.factory.next_agent_routes import router as next_agent_router
from cowork.factory.prompt_origins import router as prompt_router
from cowork.factory.records_delete_routes import router as records_delete_router
from cowork.factory.redirects import router as redirect_router
from cowork.factory.repository_import_routes import router as repository_import_router
from cowork.factory.repository_memory_routes import router as repository_memory_router
from cowork.factory.schemas import (
    FactoryState, FactoryStateInclude, FactoryVersion, SessionPicks, SessionPicksWrite, StreamRefusal,
)
from cowork.factory.session_end_routes import router as session_end_router
from cowork.factory.session_picks import EffortRequired, PicksLocked, save_session_picks
from cowork.factory.session_resume_routes import router as session_resume_router
from cowork.factory.shared_context_routes import router as shared_context_router
from cowork.factory.sign_off_line import (
    ContinueNotDue,
    ContinueOnItsWay,
    ContinueUnavailable,
    continue_due,
    send_continue_line,
)
from cowork.factory.skill_layer_routes import router as skill_layer_router
from cowork.factory.snapshot import read_factory_state
from cowork.factory.standards_routes import router as standards_router
from cowork.factory.start_routes import router as start_router, start_owner
from cowork.factory.todo_routes import router as todo_router
from cowork.factory.token_routes import router as token_router
from cowork.factory.tray_routes import router as tray_router
from cowork.factory.usage_summary_routes import router as usage_summary_router
from cowork.factory.work_item_contracts import WorkItem, WorkItemPatch
from cowork.factory.work_item_event_routes import router as work_item_event_router
from cowork.factory.work_item_ticket import router as work_item_ticket_router
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, WorkItemRepositoryError, refusal_detail
from cowork.factory.work_items import (
    PrFixNeedsStart, RepositoriesFixed, WorkItemNotFound, WorkKindFixed, patch_work_item,
)
from cowork.factory.work_settings_routes import router as work_settings_router
from cowork.factory.worktree_file_routes import router as worktree_file_router
from cowork.factory.worktree_folder_routes import router as worktree_folder_router
from cowork.factory.worktree_routes import router as worktree_router
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require(FactoryCaller))])
router.include_router(ask_router)
router.include_router(start_router)
router.include_router(lifecycle_router)
router.include_router(findings_sync_router)
router.include_router(library_linear_router)
router.include_router(todo_router)
router.include_router(inbox_router)
router.include_router(kind_of_work_router)
router.include_router(kind_stage_router)
router.include_router(skill_layer_router)
router.include_router(standards_router)
router.include_router(library_router)
router.include_router(library_thread_router)
router.include_router(library_preferences_router)
router.include_router(library_folder_router)
router.include_router(shared_context_router)
router.include_router(message_sessions_router)
router.include_router(agents_preferences_router)
router.include_router(notifier_cursor_router)
router.include_router(note_continuation_router)
router.include_router(tray_router)
router.include_router(token_router)
router.include_router(otlp_router)
router.include_router(redirect_router)
router.include_router(prompt_router)
router.include_router(worktree_folder_router)
router.include_router(worktree_router)
router.include_router(launch_router)
router.include_router(branch_router)
router.include_router(work_settings_router)
router.include_router(session_end_router)
router.include_router(cloud_stop_router)
router.include_router(session_resume_router)
router.include_router(agent_view_router)
router.include_router(records_delete_router)
router.include_router(worktree_file_router)
router.include_router(work_item_event_router)
router.include_router(work_item_ticket_router)
router.include_router(next_agent_router)
router.include_router(repository_import_router)
router.include_router(repository_memory_router)
router.include_router(coverage_router)
router.include_router(usage_summary_router)

def _db_uri() -> str:
    return get_app_settings().database.uri


@router.get("/sessions/{session_id}/messages", dependencies=[Depends(require_single_user)])
def agent_messages(
    session_id: str, owner: str = Depends(require_factory_owner),
    before: str | None = Query(default=None, min_length=1, max_length=64),
    revision: str | None = Query(default=None, min_length=1, max_length=64),
) -> MailHistory:
    history = read_history(db_uri=_db_uri(), owner=owner, session_id=session_id, before=before, revision=revision)
    if history is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    return history


@router.post("/work-items/{work_item_id}/gate", dependencies=[Depends(require(WindowProof))], status_code=201)
def open_gate(work_item_id: str, request: Request, body: GateRequest | None = None) -> dict[str, str]:
    try:
        ask = open_manual_gate(db_uri=_db_uri(), owner=start_owner(request=request), work_item_id=work_item_id,
                               request=body or GateRequest())
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    except HandoffError as error:
        raise HTTPException(status_code=422 if str(error) == "invalid_argument" else 409, detail=str(error)) from None
    return {"gate_ask_id": ask.ask_id}


@router.get(
    "/projects/{project_id}/connections",
    dependencies=[Depends(require_single_user)],
    response_model=ProjectConnections,
)
def project_connections(*, project_id: UUID) -> ProjectConnections:
    try:
        return get_connections(db_uri=_db_uri(), project_id=project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None


@router.patch(
    "/projects/{project_id}/connections",
    dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=ProjectConnections,
)
def edit_project_connections(
    *, project_id: UUID, patch: ProjectConnectionsPatch, request: Request,
    signed_in: str | None = Header(default=None, alias=FACTORY_SIGNED_IN_HEADER),
) -> ProjectConnections:
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    require_signed_in_owner(request=request, signed_in=signed_in)
    try:
        return update_connections(db_uri=_db_uri(), project_id=project_id, patch=patch)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except ProjectConnectionsChanged as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


_EXTRA_FOLDERS_ROUTE = factory_route(FACTORY_PROJECT_EXTRA_FOLDERS_PATH)


@router.get(_EXTRA_FOLDERS_ROUTE, dependencies=[Depends(require_single_user)], response_model=ExtraFolders)
def project_extra_folders(*, project_id: UUID) -> ExtraFolders:
    try:
        return get_extra_folders(db_uri=_db_uri(), project_id=project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None


@router.put(
    _EXTRA_FOLDERS_ROUTE,
    dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=ExtraFolders,
    responses={422: {"description": "ExtraFolderRefusalDetail: the first folder a check refused; nothing changed"}},
)
def edit_project_extra_folders(
    *, project_id: UUID, write: ExtraFoldersWrite, request: Request,
    signed_in: str | None = Header(default=None, alias=FACTORY_SIGNED_IN_HEADER),
) -> ExtraFolders:
    """Replace the Project's extra folders, which every agent of the Project may read and write."""
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    require_signed_in_owner(request=request, signed_in=signed_in)
    try:
        return save_extra_folders(db_uri=_db_uri(), project_id=project_id, write=write)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except ExtraFolderRefused as refused:
        raise HTTPException(
            status_code=422, detail=refused.detail.model_dump(mode="json"),
            headers=refusal_headers(code=refused.detail.code, folder=refused.detail.folder),
        ) from None


_CLAUDE_TRUST_ROUTE = factory_route(FACTORY_PROJECT_CLAUDE_TRUST_PATH)


@router.get(
    _CLAUDE_TRUST_ROUTE,
    dependencies=[Depends(require_single_user)],
    response_model=ClaudeTrustAnswers,
    responses={404: {"description": "project_not_found, or CLAUDE_TRUST_SESSION_UNKNOWN for a session_id the read "
                                    "can't use"}},
)
def project_claude_trust(*, project_id: UUID, session_id: SessionIdText | None = None) -> ClaudeTrustAnswers:
    """The Project's folders and answers. With ``session_id``, the folders are only those that agent waits to trust
    and the question answers, as the wait form of Answer lists them."""
    try:
        return get_claude_trust(db_uri=_db_uri(), project_id=project_id, session_id=session_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except ClaudeTrustSessionUnknown:
        raise HTTPException(status_code=404, detail=CLAUDE_TRUST_SESSION_UNKNOWN) from None


@router.put(
    _CLAUDE_TRUST_ROUTE,
    dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=ClaudeTrustAnswers,
    responses={422: {"description": "ClaudeTrustRefusalDetail: a target the Project doesn't hold; nothing changed"}},
)
def edit_project_claude_trust(
    *, project_id: UUID, write: ClaudeTrustWrite, request: Request,
    signed_in: str | None = Header(default=None, alias=FACTORY_SIGNED_IN_HEADER),
) -> ClaudeTrustAnswers:
    """Save the person's answers to whether Claude Code agents may work in the Project's repositories and extra
    folders. Only the window's own request carries the window proof, so no agent can answer for the person."""
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    require_signed_in_owner(request=request, signed_in=signed_in)
    try:
        return save_claude_trust(db_uri=_db_uri(), project_id=project_id, write=write)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except ClaudeTrustTargetUnknown as refused:
        raise HTTPException(
            status_code=422, detail=refused.detail.model_dump(mode="json"),
            headers={ERROR_CODE_HEADER: refused.detail.code},
        ) from None


def _work_item_editor(
    *, request: Request, signed_in: str | None = Header(default=None, alias=FACTORY_SIGNED_IN_HEADER),
) -> str:
    """Who edits a work item: the caller in org mode, whom the gate proved, and else the desktop's signed-in window."""
    if in_org_mode():
        return require_factory_owner()
    # Outside a v2 desktop launch WindowProof has no handoff to validate.
    if app_secret.held_handoff() is None:
        raise HTTPException(status_code=401, detail=SIGNED_IN_ACCOUNT_REQUIRED)
    return require_signed_in_owner(request=request, signed_in=signed_in)


@router.patch("/work-items/{work_item_id}", dependencies=[Depends(require(WindowProof))], response_model=WorkItem)
async def edit_work_item(
    *, work_item_id: str, patch: WorkItemPatch, owner: Annotated[str, Depends(_work_item_editor)],
) -> WorkItem | JSONResponse:
    # A change of repositories looks the Project up.
    await learn_callers_teams()
    try:
        return await run_factory_write(lambda: patch_work_item(
            db_uri=_db_uri(), owner_user_id=owner, work_item_id=work_item_id, patch=patch,
        ))
    except (WorkItemNotFound, WorkItemProjectNotFound):
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    except WorkItemRepositoryError as error:
        raise HTTPException(status_code=422, detail=refusal_detail(error=error)) from None
    except (WorkKindFixed, PrFixNeedsStart):
        # Fix my PR's kind is set at its Start alone, so no edit makes it or changes it.
        return JSONResponse(status_code=409, content={"error": "work_kind_fixed"})
    except RepositoriesFixed:
        return JSONResponse(status_code=409, content={"error": "repositories_fixed"})


@router.get("/version", response_model=FactoryVersion)
async def get_factory_version() -> FactoryVersion:
    """The factory API contract markers this server speaks with their digest,
    and its checkout's branch and commit."""
    revision = await asyncio.to_thread(read_checkout_revision)
    return FactoryVersion(branch=revision.branch, commit=revision.commit)


@router.get("/state", response_model=FactoryState)
async def get_factory_state(
    *, include: list[FactoryStateInclude] = Query(default=[]), whose: Whose = Query(default="me"),
) -> FactoryState:
    """The snapshot a consumer loads before it follows the stream.

    It is lean unless ``?include=`` names more (``FactoryStateInclude``): each work item's ``repositories`` is null
    without ``include=repositories``, and dropped work items with no pending close are left out without
    ``include=dropped``. The parameter repeats, and an unknown value gets **422**. ``included`` names what was sent.

    In org mode it holds the caller's own agents, asks and work items in the projects they see. ``?whose=everyone``
    adds everyone else's there, each with its person's id and without the words that person typed, or anything a
    window acts on by itself (``snapshot``). On the desktop it changes nothing.
    """
    await learn_callers_teams()
    return await run_factory_read(lambda: read_factory_state(
        db_uri=_db_uri(), owner_user_id=factory_owner_user_id(), include=frozenset(include), whose=whose,
    ))


@router.get(
    "/stream",
    response_class=StreamingResponse,
    responses={400: {"model": StreamRefusal}, 409: {"model": StreamRefusal}},
)
async def stream_factory_events(
    after: str = Query(default="0"),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
):
    """The store's events after a cursor, then each new one as it commits.

    ``Last-Event-ID`` (``<epoch>:<seq>``) wins over ``?after=``, which takes
    ``<epoch>:<seq>`` or a bare ``<seq>``. A cursor from another epoch, or
    past the newest event, gets **409** ``cursor_stale``: the consumer loads
    the snapshot again rather than resume where events could be missing.
    """
    cursor = parse_event_id(value=last_event_id) if last_event_id else parse_after(value=after)
    if cursor is None:
        return JSONResponse(status_code=400, content=StreamRefusal(error="cursor_invalid").model_dump())
    db_uri = _db_uri()
    position = await asyncio.to_thread(stream_position, db_uri=db_uri)
    if not position.serves(cursor):
        return JSONResponse(status_code=409, content=StreamRefusal(error="cursor_stale").model_dump())
    return StreamingResponse(
        event_frames(db_uri=db_uri, epoch=position.epoch, after=cursor.seq),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _events_reader() -> str | None:
    """Who reads an agent's events: the caller in org mode, the signed-in account in the Factory desktop, and nobody
    by name outside both, where one person's own install reads every event."""
    if in_org_mode():
        return require_factory_owner()
    require_single_user()
    reader = factory_desktop_owner()
    if reader == "":
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return reader


@router.get(
    factory_route(SESSION_EVENTS_PATH),
    responses={
        200: {"model": SessionEventsPage},
        401: {"description": "signed_in_account_required: the Factory desktop's window is signed out"},
        403: {"description": "not available on shared deployments yet: a server that trusts identity headers"},
        404: {"description": "session_not_found: the session isn't an agent the signed-in account may read"},
    },
)
async def get_session_events(
    *,
    session_id: SessionIdText,
    reader: Annotated[str | None, Depends(_events_reader)],
    # SQLite can't bind a larger integer, and no seq passes it.
    after: int = Query(default=0, ge=0, le=SQLITE_MAX),
    limit: int = Query(default=SESSION_EVENTS_DEFAULT_LIMIT, ge=1, le=SESSION_EVENTS_MAX_LIMIT),
) -> Response:
    """One page of an agent's stored chat events (``SessionEventsPage``), for
    its Chat to load before it follows the stream. It writes nothing, so it
    needs no window proof.

    In the Factory desktop it serves only the signed-in account's own agent,
    and only that account's events of it. In org mode it serves an agent of
    any project the caller sees, without the words typed to someone else's
    agent. Outside both, with no owner in the launch environment, it serves
    every event of the session, as the stream sends every event in full
    there. The page's JSON is built on a worker thread, so a page of large tool steps never holds the event loop
    that serves the stream.
    """
    def page_json() -> str:
        return read_session_events(
            db_uri=_db_uri(), session_id=session_id, reader=reader, after=after, limit=limit,
        ).model_dump_json()

    await learn_callers_teams()
    try:
        body = await run_factory_read(page_json)
    except UnknownSession:
        raise HTTPException(status_code=404, detail="session_not_found") from None
    return Response(body, media_type="application/json")


@router.put(
    factory_route(SESSION_PICKS_PATH), response_model=SessionPicks, dependencies=[Depends(require(WindowProof))],
    responses={
        401: {"description": "signed_in_account_required: no signed-in account owns the window"},
        403: {"description": f"{WindowProof.REFUSAL}: the caller didn't prove it is the window"},
        404: {"description": "session_not_found: the session isn't one of the signed-in account's agents"},
        409: {"description": f"{SESSION_PICKS_LOCKED}: the window can't change this agent's picks"},
        422: {"description": (
            f"{SESSION_PICKS_EFFORT_REQUIRED}: Ultracode has no effort to ride on; a body the model refuses gets the "
            "standard validation error"
        )},
    },
)
async def put_session_picks(
    *, session_id: SessionIdText, write: SessionPicksWrite, owner: Annotated[str, Depends(start_owner)],
) -> SessionPicks:
    """Save a hosted Claude Code agent's model and effort picks from its
    composer, for its next resume to pass as ``--model`` and ``--effort``
    (``cowork.factory.session_picks``). Answers the agent's picks after the
    save. A Codex tab, a Codex engine agent, an Anton agent, a Done agent, an
    agent whose newest launch's process hasn't registered and a coordinator
    whose newest launch is open get 409 ``SESSION_PICKS_LOCKED``. Ultracode
    with no level for the resume to pass it beside gets 422
    ``SESSION_PICKS_EFFORT_REQUIRED``, and an effort Claude Code doesn't take
    gets the standard 422.
    """
    try:
        return await asyncio.to_thread(
            save_session_picks, db_uri=_db_uri(), owner=owner, session_id=session_id, write=write,
        )
    except UnknownSession:
        raise HTTPException(status_code=404, detail="session_not_found") from None
    except PicksLocked:
        raise HTTPException(status_code=409, detail=SESSION_PICKS_LOCKED) from None
    except EffortRequired:
        raise HTTPException(status_code=422, detail=SESSION_PICKS_EFFORT_REQUIRED) from None


def _continue_refusal(*, status_code: int, code: str) -> HTTPException:
    """A refusal of Continue's ``POST``, whose code goes both as the ``detail`` and in ``ERROR_CODE_HEADER``."""
    return HTTPException(status_code=status_code, detail=code, headers={ERROR_CODE_HEADER: code})


@router.get(
    factory_route(SESSION_CONTINUE_PATH), response_model=SessionContinue, dependencies=[Depends(require_single_user)],
    responses={
        401: {"description": "signed_in_account_required: no signed-in account owns the window"},
        404: {"description": "session_not_found: the session isn't one of the signed-in account's agents"},
    },
)
async def get_session_continue(
    *, session_id: SessionIdText, owner: Annotated[str, Depends(require_factory_owner)],
) -> SessionContinue:
    """Whether Continue's line is due for the agent, and the answered sign-off it carries
    (``cowork.factory.sign_off_line.continue_due``). It writes nothing, so it needs no window proof."""
    try:
        return await asyncio.to_thread(continue_due, db_uri=_db_uri(), owner=owner, session_id=session_id)
    except UnknownSession:
        raise HTTPException(status_code=404, detail="session_not_found") from None


@router.post(
    factory_route(SESSION_CONTINUE_PATH), response_model=SessionContinueSent,
    dependencies=[Depends(require(WindowProof))],
    responses={
        401: {"description": "signed_in_account_required: no signed-in account owns the window"},
        403: {"description": f"{WindowProof.REFUSAL}: the caller didn't prove it is the window"},
        404: {"description": "session_not_found: the session isn't one of the signed-in account's agents"},
        409: {"description": (
            f"{CONTINUE_NOT_DUE}: the line is no longer due; "
            f"{CONTINUE_ON_ITS_WAY}: a hosted tab's line is still on its way; "
            f"{EngineRecordsDeleted.code}: Code deleted the Codex engine agent's task"
        )},
        503: {"description": f"{CONTINUE_UNAVAILABLE}: the sidecar can't give the Codex engine agent its line now"},
    },
)
async def post_session_continue(
    *, session_id: SessionIdText, owner: Annotated[str, Depends(start_owner)],
) -> SessionContinueSent:
    """The person's Continue on the agent's page, checked again at the click
    (``cowork.factory.sign_off_line.send_continue_line``). A hosted tab's line
    is re-armed for the window to queue, and a Codex engine agent's line goes
    to Code from here."""
    try:
        return await asyncio.to_thread(send_continue_line, db_uri=_db_uri(), owner=owner, session_id=session_id)
    except UnknownSession:
        raise HTTPException(status_code=404, detail="session_not_found") from None
    except ContinueNotDue:
        raise _continue_refusal(status_code=409, code=CONTINUE_NOT_DUE) from None
    except ContinueOnItsWay:
        raise _continue_refusal(status_code=409, code=CONTINUE_ON_ITS_WAY) from None
    except EngineRecordsDeleted:
        raise _continue_refusal(status_code=409, code=EngineRecordsDeleted.code) from None
    except ContinueUnavailable:
        raise _continue_refusal(status_code=503, code=CONTINUE_UNAVAILABLE) from None
