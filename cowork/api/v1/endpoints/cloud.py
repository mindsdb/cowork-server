"""``/api/v1/cloud/<path>``: the desktop's pass-through to the person's Cowork Cloud.

Desktop cloud screens (cloud artifacts, cloud scheduled tasks, cloud
connectors) are the existing screens with this prefix as their API base.
cowork.services.cloud_proxy decides where a request may go and as whom; this
module only says who may ask.

Loopback and desktop only: the route sends the person's session token off the
machine, so a remote peer must not be able to make it, and an org pod has no
cloud to reach but itself. The window proof on every method, reads included,
because a read here returns the person's cloud data: agent code holding this
server's bearer token, or an artifact preview calling it (ENG-3693), must not
get it.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from cowork.api.v1.permissions import LoopbackDesktopOnly, WindowProof, require
from cowork.services.cloud_proxy import forward_to_cloud

router = APIRouter(dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof))])


@router.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
async def cloud_pass_through(path: str, request: Request) -> Response:
    """Forward to Cowork Cloud's ``/api/v1/<path>`` as the signed-in person."""
    return await forward_to_cloud(request, path)
