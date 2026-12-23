"""The signed-in Library page's Linear upload, approval, and conflict controls."""

from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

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
# Several windows can display the same page. Their status polls share the last completed remote read.
MIN_REFRESH_AGE = timedelta(seconds=15)

router = APIRouter(prefix="/library/pages/{page_id}/linear-sync", dependencies=[Depends(require(WindowProof))])


@router.get("")
def page_sync_status(page_id: str, request: Request, owner: Owner) -> LibrarySyncState:
    with _errors():
        state = library_linear.status(db_uri=get_app_settings().database.uri, owner=owner, page_id=page_id)
    # The open reader polls even when its local version is unchanged. The worker checks the
    # remote document asynchronously; local writes and failed transfers already have their own queue.
    worker = getattr(request.app.state, "findings_sync_worker", None)
    if (worker is not None and state.state in ("synced", "conflict")
            and state.last_synced_at is not None and datetime.now(UTC) - state.last_synced_at >= MIN_REFRESH_AGE):
        worker.page_opened(owner=owner, page_id=state.page_id)
    return state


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
def confirm_upload(page_id: str, request: Request, owner: Owner, body: UploadConfirmation) -> LibrarySyncState:
    with _errors():
        state = library_linear.confirm(db_uri=get_app_settings().database.uri, owner=owner,
                                       page_id=page_id, shown=body.preview)
    worker = getattr(request.app.state, "findings_sync_worker", None)
    if worker is not None:
        worker.page_opened(owner=owner, page_id=state.page_id)
    return state


@router.post("/stop")
def stop_page(page_id: str, owner: Owner) -> LibrarySyncState:
    with _errors():
        return library_linear.stop(db_uri=get_app_settings().database.uri, owner=owner, page_id=page_id)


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
