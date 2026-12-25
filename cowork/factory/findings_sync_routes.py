"""The signed-in window's controls for syncing the findings document on one work item."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, PositiveInt

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import findings_sync
from cowork.factory.findings_sync import SyncState, SyncTarget
from cowork.factory.library import LibraryError
from cowork.factory.library_linear_markdown import ImageRefusal
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.start_routes import start_owner
from cowork.factory.work_items import WorkItemNotFound, get_work_item

router = APIRouter(prefix="/work-items/{work_item_id}/findings-sync", dependencies=[Depends(require(WindowProof))])


class Consent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    destination: SyncTarget | None = None


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["apply", "discard"]
    destination: SyncTarget
    conflict_version: PositiveInt
    common_version: PositiveInt


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except (LinearRefusal, LibraryError, WorkItemNotFound) as error:
        if isinstance(error, WorkItemNotFound) or isinstance(error, LibraryError) and error.code == "not_found":
            raise HTTPException(status_code=404, detail="not_found") from None
        code = findings_sync.sync_error_code(error)
        detail = {"error": code, "image": error.image} if isinstance(error, ImageRefusal) else code
        raise HTTPException(status_code=409, detail=detail) from None


@router.get("")
def sync_status(work_item_id: str, request: Request) -> SyncState:
    with _errors():
        return findings_sync.status(db_uri=get_app_settings().database.uri, owner_user_id=start_owner(request=request),
                                    work_item_id=work_item_id)


@router.put("")
def allow_sync(work_item_id: str, request: Request, body: Consent) -> SyncState:
    with _errors():
        return findings_sync.set_consent(db_uri=get_app_settings().database.uri, owner_user_id=start_owner(request=request),
                                         work_item_id=work_item_id, shown=body.destination, enabled=body.enabled)


@router.post("/retry")
def retry_sync(work_item_id: str, request: Request) -> SyncState:
    db_uri, owner = get_app_settings().database.uri, start_owner(request=request)
    with _errors():
        item = get_work_item(db_uri=db_uri, owner_user_id=owner, work_item_id=work_item_id)
        if item.findings_page_id is None:
            raise WorkItemNotFound
        findings_sync.reconcile_page(db_uri=db_uri, owner_user_id=owner, page_id=item.findings_page_id)
        return findings_sync.status(db_uri=db_uri, owner_user_id=owner, work_item_id=work_item_id)


@router.post("/resolve")
def resolve_sync_conflict(work_item_id: str, request: Request, body: Resolution) -> SyncState:
    with _errors():
        return findings_sync.resolve_conflict(
            db_uri=get_app_settings().database.uri, owner_user_id=start_owner(request=request), work_item_id=work_item_id,
            local_version=body.conflict_version, common_version=body.common_version, apply=body.action == "apply", shown=body.destination,
        )
