"""Claude Code's desktop session capabilities and the two routes they authorize."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import Field

from cowork import capability_tokens
from cowork.api.v1.permissions import WindowProof, require
from cowork.coding import anthropic_grant
from cowork.coding.anthropic_proxy import anthropic_error, forward_anthropic
from cowork.coding.inference_proxy import read_inference_body
from cowork.schemas.base import CamelRequest, CamelResponse

router = APIRouter()
MESSAGES = "v1/messages"
COUNT_TOKENS = "v1/messages/count_tokens"
AGENT_PATHS = frozenset(f"/api/v1/coding/anthropic/{path}" for path in (MESSAGES, COUNT_TOKENS))
# Anthropic documents 32 MB for a Messages request, and MindsHub sets no lower cap.
MAX_MESSAGES_BODY_BYTES = 32 * 1024 * 1024


class GrantResponse(CamelResponse):
    state: anthropic_grant.GrantState
    # Both are present only for a session_id. A sidecar holding no tab record for
    # the session, as after a restart, says unknown, and then revoked too.
    revoked: bool | None = None
    unknown: bool | None = None


class MintRequest(CamelRequest):
    session_id: UUID
    task_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]


class MintResponse(CamelResponse):
    token: str


@router.get("/grant", response_model_exclude_none=True)
async def grant(session_id: UUID | None = None) -> GrantResponse:
    desktop = anthropic_grant.is_desktop_sidecar()
    grants = anthropic_grant.desktop_grant
    state = grants.state if desktop else "hidden"
    if session_id is None:
        return GrantResponse(state=state)
    unknown = not capability_tokens.has_anthropic_tab(session_id=str(session_id))
    return GrantResponse(
        state=state,
        revoked=not desktop or unknown or not grants.has_live_token(str(session_id)),
        unknown=unknown,
    )


@router.post("/tokens", dependencies=[Depends(require(WindowProof))], response_model=MintResponse, status_code=201)
async def mint(body: MintRequest) -> MintResponse | Response:
    token = None
    if anthropic_grant.is_desktop_sidecar():
        token = await anthropic_grant.desktop_grant.mint(session_id=str(body.session_id), task_id=body.task_id)
    if not token:
        return anthropic_error(403, "permission_error", "MindsHub access could not be confirmed.")
    return MintResponse(token=token)


@router.delete("/tokens/{session_id}", dependencies=[Depends(require(WindowProof))], status_code=204)
async def revoke(session_id: UUID) -> Response:
    if not anthropic_grant.is_desktop_sidecar():
        return anthropic_error(403, "permission_error", "Desktop session required.")
    anthropic_grant.desktop_grant.close(str(session_id))
    return Response(status_code=204)


def _authorization(token: str | None) -> tuple[str, str] | Response:
    record = capability_tokens.verify(
        token=token, purpose="inference", anthropic=True,
    )
    if record is None or record.anthropic_tab is None:
        return anthropic_error(401, "authentication_error", "Invalid session token.")
    credential = anthropic_grant.current_credential()
    status = anthropic_grant.desktop_grant.status_for(record.anthropic_tab)
    if not anthropic_grant.is_desktop_sidecar() or not credential or status == 403:
        return anthropic_error(403, "permission_error", "MindsHub access ended.")
    if status == 401:
        return anthropic_error(401, "authentication_error", "This session token has been revoked.")
    return credential, record.anthropic_tab.task_id


async def _forward(request: Request, path: str) -> Response:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    token = value if scheme.lower() == "bearer" else None
    if isinstance(authorization := _authorization(token), Response):
        return authorization
    try:
        body = await read_inference_body(request, limit=MAX_MESSAGES_BODY_BYTES)
    except HTTPException as exc:
        return anthropic_error(exc.status_code, "request_too_large", "Inference request is too large")
    # The tab can close or the credential can rotate while the request body arrives.
    if isinstance(authorization := _authorization(token), Response):
        return authorization
    credential, task_id = authorization
    return await forward_anthropic(request=request, path=path, body=body, credential=credential, task_id=task_id)


@router.post(f"/{MESSAGES}")
async def messages(request: Request) -> Response:
    return await _forward(request, MESSAGES)


@router.post(f"/{COUNT_TOKENS}")
async def count_tokens(request: Request) -> Response:
    return await _forward(request, COUNT_TOKENS)
