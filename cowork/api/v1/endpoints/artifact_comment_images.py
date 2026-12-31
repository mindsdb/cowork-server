"""Images in artifact comments (ENG-4410).

``POST /api/v1/artifacts/workspace/{project_ref}/{artifact_id}/comment-images``
stores one image (multipart ``file``) and answers ``{"id", "mediaType",
"size"}``; the app puts the id in the comment's text
(services/comment_images.py). ``GET .../comment-images/{image_id}`` answers
the image.

The image is for whoever may review the artifact, the owner included; storing
one is for those of them who may comment. Another person's artifact answers 404, as its comments
do. An image is checked by its bytes (PNG, JPEG, GIF or WebP, up to 5 MB):
anything else answers 415, a larger one 413. It is answered with the type its
bytes say, ``nosniff`` and a sandboxing CSP, so it can only ever be an image.
"""
from __future__ import annotations

from functools import partial

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status

from cowork.api.body_limits import UploadFormRoute
from cowork.api.v1.artifact_scope import review_artifact_and_read, review_artifact_for_request, shared_with_caller
from cowork.api.v1.endpoints.artifact_workspace import ArtifactIdDep, ScopeDep
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.db.units import run_db, run_efs
from cowork.services.artifact_permissions import artifact_capabilities
from cowork.services.comment_images import (
    IMAGE_RESPONSE_HEADERS,
    MAX_IMAGE_BYTES,
    ImageRefused,
    read_comment_image,
    save_comment_image,
)

router = APIRouter(route_class=UploadFormRoute, dependencies=[Depends(require(AuthenticatedInOrgMode))])

_REFUSAL_STATUS = {
    "too_large": status.HTTP_413_CONTENT_TOO_LARGE,
    "unsupported": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
}


@router.post("/workspace/{project_ref}/{artifact_id}/comment-images", dependencies=[Depends(require(WindowProof))])
async def upload_comment_image(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
    file: UploadFile = File(...),
):
    # One byte past the cap is enough to refuse it; the rest is never read.
    data = await file.read(MAX_IMAGE_BYTES + 1)
    found = await review_artifact_for_request(scope, project_ref, artifact_id)
    capabilities = await run_db(
        lambda unit: artifact_capabilities(unit, found.source, found.folder.name), scope=scope
    )
    if scope.org_mode and not capabilities["canEdit"] and not await shared_with_caller(
        scope, found, artifact_id=artifact_id
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Only people this artifact is shared with can comment")
    try:
        return await run_efs(partial(save_comment_image, found.folder, data), scope=scope)
    except ImageRefused as exc:
        raise HTTPException(status_code=_REFUSAL_STATUS[exc.reason], detail=str(exc)) from exc


@router.get("/workspace/{project_ref}/{artifact_id}/comment-images/{image_id}")
async def comment_image(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    image_id: str,
    scope: ScopeDep,
):
    def read(found):
        try:
            return read_comment_image(found.folder, image_id)
        except FileNotFoundError:
            return None

    reviewed = await review_artifact_and_read(scope, project_ref, artifact_id, read=read)
    if reviewed.value is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    data, media_type = reviewed.value
    return Response(content=data, media_type=media_type, headers=dict(IMAGE_RESPONSE_HEADERS))

