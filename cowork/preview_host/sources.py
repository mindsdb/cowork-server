"""Answers a request with a verified preview capability, through the same code the
API's routes use for that source, in LOCAL_SCOPE: the listener runs only on a
desktop launch, where that scope is the one person's own."""
from __future__ import annotations

from functools import partial

from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import Response

from cowork.api.v1.artifact_preview import comment_layer_version
from cowork.api.v1.artifact_scope import review_artifact_and_read
from cowork.api.v1.endpoints.artifact_workspace import (
    _draft_file_response,
    _draft_selectors,
    revision_file_response,
)
from cowork.api.v1.endpoints.artifacts import preview_asset_response
from cowork.api.v1.endpoints.project_files import _preview_asset
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.units import run_efs
from cowork.preview_host.capability import Capability
from cowork.services import pdf_viewer
from cowork.services.artifacts import preview_mount_for
from cowork.services.preview_proxy import proxy_artifact_request


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Not Found")


async def read_source(cap: Capability, token: str, rel_path: str, request: Request) -> Response:
    ref = cap.ref
    if cap.source == "app":
        return await proxy_artifact_request(
            ref["token"], rel_path, request, scope=LOCAL_SCOPE, prefix=f"/_t/{token}"
        )
    if cap.source == "draft":
        project, artifact = _draft_selectors(ref["proj"], ref["art"])
        _artifact, response = await review_artifact_and_read(
            LOCAL_SCOPE,
            project,
            artifact,
            read=partial(
                _draft_file_response,
                rel_path=rel_path,
                scope=LOCAL_SCOPE,
                comment_layer=comment_layer_version(request),
                pdf_assets=f"/_t/{token}/{pdf_viewer.ASSET_PREFIX}",
                cors=True,
                dest=request.headers.get("sec-fetch-dest", "").strip().lower(),
                refuse_service_files=True,
                http_range=request.headers.get("range", ""),
                if_range=request.headers.get("if-range", ""),
            ),
        )
        return response
    if cap.source == "revision":
        return await revision_file_response(LOCAL_SCOPE, ref["proj"], ref["art"], ref["rev"], rel_path)
    if ref.get("file") and rel_path != ref["file"]:
        raise _not_found()
    if cap.source == "asset":
        parent = preview_mount_for(ref["token"], scope=LOCAL_SCOPE)
        if parent is None:
            raise _not_found()
        return await preview_asset_response(parent, rel_path, request, refuse_service_files_for=ref["page"])
    if cap.source == "project_asset":
        return await run_efs(
            partial(
                _preview_asset,
                token=ref["token"],
                rel_path=rel_path,
                scope=LOCAL_SCOPE,
                only_file=ref["file"],
                refuse_service_files_for=ref["page"],
            ),
            scope=LOCAL_SCOPE,
        )
    raise _not_found()
