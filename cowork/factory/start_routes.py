"""Accept a Start click only from the active desktop account's window."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from cowork import app_secret
from cowork.agent_warmup import request_agent_warmup
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, FACTORY_COORDINATOR_REPLACEMENT_HOLD_PATH,
    FACTORY_COORDINATOR_REPLACEMENTS_PATH, FACTORY_MODEL_MENU_PATH, FACTORY_SIGNED_IN_HEADER,
    FACTORY_SUB_SESSIONS_PATH, FACTORY_WORK_ITEMS_PATH, SESSION_SUB_SESSION_PATH, SESSION_SUB_SESSION_REPORT_PATH,
)
from cowork.factory.coordinator import FactoryCoordinator, read_coordinator
from cowork.factory.coordinator_lifecycle import (
    CoordinatorChanged, FactoryReadyReplacements, HoldRequest, LifecycleAction, act, hold_replacement, ready_replacements,
)
from cowork.factory.stop_commands import StopBatch
from cowork.factory.caller import in_org_mode
from cowork.factory.environment import factory_owner_user_id, require_factory_owner, require_signed_in_owner
from cowork.factory.first_start import FactoryFirstStart, FactoryLaunchOpening
from cowork.factory.launch_routes import LaunchRoute
from cowork.factory.model_menu import FactoryModelMenu, record_model_menu
from cowork.factory.snapshot import read_started_rows
from cowork.factory.start_box import (
    FactoryCoordinatorStartReceipt,
    FactoryCoordinatorStartRequest,
    FactoryStartAnswer,
    FactoryStartRequest,
    get_first_start,
    get_launch_opening,
    start_coordinator,
    start_work_item,
)
from cowork.factory.sub_session_reports import ask_for_report
from cowork.factory.sub_sessions import (
    SubSessionOpening, SubSessionStartReceipt, SubSessionStartRequest, start_sub_session, sub_session_opening,
)
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, WorkItemRepositoryError, refusal_detail


logger = logging.getLogger(__name__)

router = APIRouter(route_class=LaunchRoute)


def start_owner(*, request: Request) -> str:
    if in_org_mode():
        # The gate proved who calls, and no desktop window is there to prove anything more.
        return require_factory_owner()
    # WindowProof is optional on public servers without a launch hand-off.
    # Creating a Factory launch always needs a verified window and account.
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    require_single_user()
    return require_signed_in_owner(request=request, signed_in=request.headers.get(FACTORY_SIGNED_IN_HEADER))


@router.post(
    FACTORY_WORK_ITEMS_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    response_model=FactoryStartAnswer, status_code=201,
)
def start_from_box(*, request: Request, body: FactoryStartRequest) -> FactoryStartAnswer | JSONResponse:
    """Create, or an older window's Start (``FactoryStartRequest.coordinator_prepares``). The window's proof gates it,
    so only the person's window picks the mode a new work item starts in: an agent that holds the bearer token alone
    can't start work in Auto. The answer carries the new work item's row, so the window draws it without waiting on its
    next read of the state. That read runs after the request committed, on every replay too, so a read that fails logs
    a warning and answers ``started`` as None rather than failing a request that stands."""
    db_uri = get_app_settings().database.uri
    owner = start_owner(request=request)
    try:
        receipt = start_work_item(db_uri=db_uri, owner=owner, request=body)
    except WorkItemProjectNotFound:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except WorkItemRepositoryError as error:
        raise HTTPException(status_code=422, detail=refusal_detail(error=error)) from None
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    try:
        started = read_started_rows(db_uri=db_uri, owner_user_id=owner, work_item_id=receipt.id)
    except Exception as error:
        logger.warning("Could not read a started work item's rows for the Start box's answer",
                       extra={"work_item_id": receipt.id, "error_type": type(error).__name__})
        started = None
    return FactoryStartAnswer(**receipt.model_dump(), started=started)


@router.get(
    "/work-items/{work_item_id}/first-start", dependencies=[Depends(require(WindowProof))],
    response_model=FactoryFirstStart,
)
def first_start_status(work_item_id: str, request: Request) -> FactoryFirstStart | JSONResponse:
    try:
        return get_first_start(
            db_uri=get_app_settings().database.uri, owner=start_owner(request=request), work_item_id=work_item_id,
        )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)


@router.get(
    "/work-items/{work_item_id}/launch-opening", dependencies=[Depends(require(WindowProof))],
    response_model=FactoryLaunchOpening,
)
def launch_opening(work_item_id: str, request: Request, ask_id: str | None = None) -> FactoryLaunchOpening | JSONResponse:
    try:
        return get_launch_opening(
            db_uri=get_app_settings().database.uri, owner=start_owner(request=request), work_item_id=work_item_id,
            ask_id=ask_id,
        )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)


@router.post(
    FACTORY_COORDINATOR_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    response_model=FactoryCoordinatorStartReceipt, status_code=201,
)
def start_coordinator_from_card(
    *, request: Request, body: FactoryCoordinatorStartRequest,
) -> FactoryCoordinatorStartReceipt | JSONResponse:
    try:
        return start_coordinator(
            db_uri=get_app_settings().database.uri, owner=start_owner(request=request), request=body,
        )
    except WorkItemProjectNotFound:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except WorkItemRepositoryError as error:
        raise HTTPException(status_code=422, detail=refusal_detail(error=error)) from None
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)


@router.get(
    FACTORY_COORDINATOR_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require_single_user)],
    response_model=FactoryCoordinator,
)
def read_coordinator_panel(*, project_id: UUID) -> FactoryCoordinator:
    """The panel's read. It writes nothing, so it needs no window proof."""
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    try:
        return read_coordinator(db_uri=get_app_settings().database.uri, owner=owner, project_id=str(project_id))
    except WorkItemProjectNotFound:
        raise HTTPException(status_code=404, detail="project_not_found") from None


@router.get(
    SESSION_SUB_SESSION_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require_single_user)],
    response_model=SubSessionOpening,
)
def read_sub_session_opening(*, session_id: str) -> SubSessionOpening | JSONResponse:
    """What the popover opens on. It writes nothing, so it needs no window proof."""
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    try:
        return sub_session_opening(
            db_uri=get_app_settings().database.uri, owner=owner, parent_session_id=session_id,
        )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)


@router.post(
    FACTORY_SUB_SESSIONS_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    response_model=SubSessionStartReceipt, status_code=201,
)
def start_sub_session_from_popover(
    *, request: Request, body: SubSessionStartRequest,
) -> SubSessionStartReceipt | JSONResponse:
    try:
        return start_sub_session(
            db_uri=get_app_settings().database.uri, owner=start_owner(request=request), request=body,
        )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)


@router.post(
    SESSION_SUB_SESSION_REPORT_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    status_code=204,
)
async def ask_sub_session_for_its_report(*, request: Request, session_id: str) -> Response:
    try:
        await ask_for_report(
            db_uri=get_app_settings().database.uri, owner=start_owner(request=request), session_id=session_id,
            agent_warmup=request_agent_warmup(request=request),
        )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    return Response(status_code=204)


@router.post(
    FACTORY_COORDINATOR_LIFECYCLE_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    response_model=StopBatch,
)
def answer_coordinator_card(*, request: Request, body: LifecycleAction) -> StopBatch:
    try:
        return act(db_uri=get_app_settings().database.uri, owner=start_owner(request=request), request=body)
    except CoordinatorChanged:
        raise HTTPException(status_code=409, detail="coordinator_changed") from None


@router.get(
    FACTORY_COORDINATOR_REPLACEMENTS_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require_single_user)],
    response_model=FactoryReadyReplacements,
)
def read_ready_replacements() -> FactoryReadyReplacements:
    """Desktop main's read of the successors it should start now. It writes nothing, so it needs no window proof."""
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return FactoryReadyReplacements(replacements=ready_replacements(db_uri=get_app_settings().database.uri, owner=owner))


@router.post(
    FACTORY_COORDINATOR_REPLACEMENT_HOLD_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    status_code=204,
)
def hold_coordinator_replacement(*, request: Request, body: HoldRequest) -> Response:
    try:
        hold_replacement(db_uri=get_app_settings().database.uri, owner=start_owner(request=request), request=body)
    except CoordinatorChanged:
        raise HTTPException(status_code=409, detail="coordinator_changed") from None
    return Response(status_code=204)


@router.put(
    FACTORY_MODEL_MENU_PATH.removeprefix("/api/v1/factory"), dependencies=[Depends(require(WindowProof))],
    status_code=204,
)
def put_model_menu(*, request: Request, body: FactoryModelMenu) -> Response:
    """Keep the models the default harness's model menu lists, with the levels it offers each, as the signed-in
    user's newest (``cowork.factory.model_menu``)."""
    record_model_menu(db_uri=get_app_settings().database.uri, owner=start_owner(request=request), menu=body)
    return Response(status_code=204)
