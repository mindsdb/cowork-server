from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, status

from cowork.api.body_limits import UploadFormRoute
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.api.v1.efs_file_response import EfsFileResponse
from cowork.db.scoped import ScopedSessionDep, TenantScopeDep
from cowork.db.units import run_db, run_efs_unit
from cowork.schemas.files import FileListResponse, FileResponse
from cowork.services.files import FileService, file_response, save_upload
from cowork.services.upload_types import UnsupportedFileType


# AuthenticatedInOrgMode, declared explicitly: ScopedSessionDep already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py.
router = APIRouter(route_class=UploadFormRoute, dependencies=[Depends(require(AuthenticatedInOrgMode))])


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=FileResponse,
    dependencies=[Depends(require(WindowProof))],
)
async def upload_file(
    file: UploadFile,
    purpose: Annotated[str, Form()],
    scope: TenantScopeDep,
):
    # The "attachment:" namespace is server-owned: conversation attachments
    # are tagged "attachment:{conversation_id}" by the compat routes, and the
    # legacy-format rekey (cowork.db.migrations) rewrites multi-colon rows in
    # that namespace on boot. A client-minted purpose like "attachment:a:b"
    # would be silently mangled by that pass (ENG-338 review) — reject the
    # prefix here so every attachment tag is provably server-shaped.
    if purpose.startswith("attachment:"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The 'attachment:' purpose namespace is reserved; upload "
            "conversation attachments via /v1/attachments/… instead.",
        )
    try:
        saved = await save_upload(file, purpose=purpose, scope=scope)
    except UnsupportedFileType as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=exc.detail) from exc
    return file_response(saved)


@router.get("/", response_model=FileListResponse)
def list_files(scoped: ScopedSessionDep, purpose: str | None = None):
    return FileListResponse(data=FileService(scoped).list_files(purpose=purpose))


@router.get("/{file_id}", response_model=FileResponse)
def retrieve_file(file_id: UUID, scoped: ScopedSessionDep):
    try:
        return FileService(scoped).get_file(file_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.delete("/{file_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require(WindowProof))])
async def delete_file(file_id: UUID, scope: TenantScopeDep):
    # The row and the stored bytes go together, on the file store's threads.
    found = await run_efs_unit(lambda session: FileService(session).delete_file(file_id), scope=scope)
    if not found:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")


@router.get("/{file_id}/content")
async def retrieve_file_content(file_id: UUID, scope: TenantScopeDep):
    # The row only: the response opens the file itself on the file store's
    # threads, and answers 404 when its bytes are gone.
    try:
        stored = await run_db(lambda session: FileService(session).stored_file(file_id=file_id), scope=scope)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    return EfsFileResponse(stored.path, scope=scope, media_type=stored.content_type, filename=stored.filename)
