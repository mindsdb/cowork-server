"""Close, drop or reopen work from the signed-in desktop window."""

from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.lifecycle_contracts import Action, BulkChange, Confirmation, GroupUndo, LifecycleResult
from cowork.factory.setup_threads import off_the_shared_threads
from cowork.factory.start_routes import start_owner
from cowork.factory.work_item_cleanup import RestoreRefused
from cowork.factory.work_item_lifecycle import InvalidTransition, transition, undo_group
from cowork.factory.work_items import WorkItemNotFound

router = APIRouter(dependencies=[Depends(require(WindowProof))])
Owner = Annotated[str, Depends(start_owner)]


async def _transition(*, owner: str, ids: list[str], action: Action, choice: Confirmation) -> LifecycleResult | JSONResponse:
    try:
        return await off_the_shared_threads(partial(transition, db_uri=get_app_settings().database.uri, owner=owner,
                                                   ids=ids, action=action, choice=choice))
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    except RestoreRefused as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except InvalidTransition as error:
        return JSONResponse({"error": "invalid_transition", "state": error.state}, status_code=409)


@router.post("/work-items/bulk", response_model=LifecycleResult)
async def bulk_change(body: BulkChange, owner: Owner) -> LifecycleResult | JSONResponse:
    return await _transition(owner=owner, ids=body.ids, action=body.action, choice=body)


@router.post("/work-items/bulk/undo", response_model=LifecycleResult)
async def undo_dropped_items(body: GroupUndo, owner: Owner) -> LifecycleResult | JSONResponse:
    try:
        return await off_the_shared_threads(partial(undo_group, db_uri=get_app_settings().database.uri,
                                                    owner=owner, undo_token=body.undo_token))
    except RestoreRefused as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except InvalidTransition as error:
        return JSONResponse({"error": "invalid_transition", "state": error.state}, status_code=409)


@router.post("/work-items/{work_item_id}/done", response_model=LifecycleResult)
async def done(work_item_id: str, owner: Owner, body: Confirmation = Confirmation()) -> LifecycleResult | JSONResponse:
    return await _transition(owner=owner, ids=[work_item_id], action="done", choice=body)


@router.post("/work-items/{work_item_id}/drop", response_model=LifecycleResult)
async def drop(work_item_id: str, owner: Owner, body: Confirmation = Confirmation()) -> LifecycleResult | JSONResponse:
    return await _transition(owner=owner, ids=[work_item_id], action="drop", choice=body)


@router.post("/work-items/{work_item_id}/reopen", response_model=LifecycleResult)
async def reopen(work_item_id: str, owner: Owner, body: Confirmation = Confirmation()) -> LifecycleResult | JSONResponse:
    return await _transition(owner=owner, ids=[work_item_id], action="reopen", choice=body)
