"""GET /assets/image?url=…: an online image for the artifact preview (ENG-5493).

The app's preview frame loads images only from data: and blob: and has no
credential, so the app fetches an artifact's online images here and hands
the frame the bytes. See cowork.services.image_proxy for what is fetched and
refused.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, Response

from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
from cowork.services.image_proxy import ImageProxyError, fetch_image

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

# Opened directly, an SVG must not run a script or load anything.
_HEADERS = {
    "Cache-Control": "private, max-age=86400",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
}


@router.get("")
async def get_image(url: str = Query(..., max_length=4096)) -> Response:
    try:
        image = await fetch_image(url)
    except ImageProxyError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    return Response(content=image.body, media_type=image.media_type, headers=_HEADERS)
