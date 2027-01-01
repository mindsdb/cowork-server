"""Queue a next agent's Start behind the agent that holds its folder, cancel it, and hold it, for Cowork's window and
desktop main, and list the ones desktop main can start now (``cowork.factory.queued_starts``)."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_ids import decode_ask_id
from cowork.factory.contract import (
    FACTORY_QUEUED_STARTS_PATH, QUEUED_START_HOLD_PATH, QUEUED_START_PATH, QueuedGoRefusal, QueueStartRefusal,
)
from cowork.factory.environment import require_factory_owner
from cowork.factory.launch_routes import factory_route
from cowork.factory.queued_starts import (
    HoldRequest, QueuedStarts, QueueStartRequest, cancel_queued_start, hold_queued_start, queue_start,
    read_queued_starts,
)
from cowork.factory.start_routes import start_owner

router = APIRouter()
_PROOF = [Depends(require(WindowProof))]


class QueuedStartReceipt(BaseModel):
    queued_at: AwareDatetime


class CanceledStart(BaseModel):
    canceled: Literal[True] = True


class HeldStart(BaseModel):
    held: Literal[True] = True


class QueueRefused(BaseModel):
    reason: QueueStartRefusal


class CancelRefused(BaseModel):
    """``start_began`` once the go is recorded, so the start goes on; ``queue_changed`` when a newer click queued."""

    reason: Literal["start_began", "queue_changed"]


class HoldRefused(BaseModel):
    reason: QueuedGoRefusal


def _target(ask_id: str, id_encoding: Literal["base64url"] | None) -> str:
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    return target


@router.put(factory_route(QUEUED_START_PATH), dependencies=_PROOF, response_model=QueuedStartReceipt,
            responses={409: {"model": QueueRefused}})
def put_queued_start(
    ask_id: str, body: QueueStartRequest, request: Request, id_encoding: Literal["base64url"] | None = None,
) -> QueuedStartReceipt | JSONResponse:
    owner = start_owner(request=request)
    target = _target(ask_id, id_encoding)
    try:
        return QueuedStartReceipt(queued_at=queue_start(
            db_uri=get_app_settings().database.uri, owner=owner, ask_id=target, request=body))
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)


@router.delete(factory_route(QUEUED_START_PATH), dependencies=_PROOF, response_model=CanceledStart,
               responses={409: {"model": CancelRefused}})
def delete_queued_start(
    ask_id: str, queued_at: Annotated[AwareDatetime, Query()], request: Request,
    id_encoding: Literal["base64url"] | None = None,
) -> CanceledStart | JSONResponse:
    owner = start_owner(request=request)
    target = _target(ask_id, id_encoding)
    try:
        outcome = cancel_queued_start(db_uri=get_app_settings().database.uri, owner=owner, ask_id=target, queued_at=queued_at)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    if outcome == "start_began":
        return JSONResponse(CancelRefused(reason="start_began").model_dump(), status_code=409)
    return CanceledStart()


@router.put(factory_route(QUEUED_START_HOLD_PATH), dependencies=_PROOF, response_model=HeldStart,
            responses={409: {"model": HoldRefused}})
def put_queued_start_hold(
    ask_id: str, body: HoldRequest, request: Request, id_encoding: Literal["base64url"] | None = None,
) -> HeldStart | JSONResponse:
    owner = start_owner(request=request)
    target = _target(ask_id, id_encoding)
    try:
        hold_queued_start(db_uri=get_app_settings().database.uri, owner=owner, ask_id=target, request=body)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    return HeldStart()


@router.get(factory_route(FACTORY_QUEUED_STARTS_PATH), dependencies=[Depends(require_single_user)], response_model=QueuedStarts)
def get_queued_starts(owner: str = Depends(require_factory_owner)) -> QueuedStarts:
    """The signed-in person's queued Starts that desktop main can start now. It writes nothing, so it needs no window
    proof."""
    return read_queued_starts(db_uri=get_app_settings().database.uri, owner=owner)
