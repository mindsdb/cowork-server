"""The signed-in Library page's Linear upload, approval, and conflict controls."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import findings_sync, library_linear
from cowork.factory.findings_sync_routes import _errors
from cowork.factory.library_linear_contracts import (
    LibrarySyncState,
    PageResolution,
    PageTargets,
    TargetChoice,
    UploadConfirmation,
    UploadPreview,
)
from cowork.factory.start_routes import start_owner

Owner = Annotated[str, Depends(start_owner)]

router = APIRouter(prefix="/library/pages/{page_id}/linear-sync", dependencies=[Depends(require(WindowProof))])


@router.get("")
def page_sync_status(page_id: str, owner: Owner) -> LibrarySyncState:
    with _errors():
        return library_linear.status(db_uri=get_app_settings().database.uri, owner=owner,
                                     page_id=page_id)


@router.get("/targets")
def search_targets(page_id: str, owner: Owner, q: Annotated[str, Query(max_length=256)] = "") -> PageTargets:
    with _errors():
        return library_linear.targets(db_uri=get_app_settings().database.uri, owner=owner,
                                      page_id=page_id, query=q)


@router.post("/preview")
def preview_upload(page_id: str, owner: Owner, body: TargetChoice) -> UploadPreview:
    with _errors():
        return library_linear.preview(db_uri=get_app_settings().database.uri, owner=owner,
                                      page_id=page_id, choice=body)


@router.post("/confirm")
def confirm_upload(page_id: str, owner: Owner, body: UploadConfirmation) -> LibrarySyncState:
    with _errors():
        return library_linear.confirm(db_uri=get_app_settings().database.uri, owner=owner,
                                      page_id=page_id, shown=body.preview)


@router.post("/retry")
def retry_page(page_id: str, owner: Owner) -> LibrarySyncState:
    db_uri = get_app_settings().database.uri
    with _errors():
        library_linear.status(db_uri=db_uri, owner=owner, page_id=page_id)
        findings_sync.reconcile_page(db_uri=db_uri, owner_user_id=owner, page_id=page_id)
        return library_linear.status(db_uri=db_uri, owner=owner, page_id=page_id)


@router.post("/resolve")
def resolve_page(page_id: str, owner: Owner, body: PageResolution) -> LibrarySyncState:
    with _errors():
        return library_linear.resolve(db_uri=get_app_settings().database.uri, owner=owner,
                                      page_id=page_id, shown=body.destination, common_version=body.common_version,
                                      conflict_version=body.conflict_version, action=body.action)
