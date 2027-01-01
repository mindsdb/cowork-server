"""Claude Code's desktop session capabilities and the two routes they authorize."""

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import Field

from cowork import capability_tokens
from cowork.api.v1.permissions import WindowProof, require
from cowork.coding import anthropic_access
from cowork.coding.anthropic_proxy import MAX_MESSAGES_BODY_BYTES, anthropic_error, forward_anthropic, request_model
from cowork.coding.inference_proxy import read_inference_body
from cowork.common.settings.app_settings import caller_inference_origin, get_app_settings
from cowork.common.settings.runtime_credential import missing_minds_key_message
from cowork.factory.claude_proxy_usage import record_proxy_reach
from cowork.schemas.base import CamelRequest, CamelResponse

router = APIRouter()
MESSAGES = "v1/messages"
COUNT_TOKENS = "v1/messages/count_tokens"
AGENT_PATHS = frozenset(f"/api/v1/coding/anthropic/{path}" for path in (MESSAGES, COUNT_TOKENS))


class TokenStatus(CamelResponse):
    revoked: bool
    unknown: bool


class MintRequest(CamelRequest):
    session_id: UUID
    task_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]


class MintResponse(CamelResponse):
    token: str


@router.get("/tokens/{session_id}")
async def token_status(session_id: UUID) -> TokenStatus:
    revoked, unknown = capability_tokens.anthropic_status(
        session_id=str(session_id), db_uri=get_app_settings().database.uri,
        generation=anthropic_access.desktop_access.generation,
    )
    return TokenStatus(revoked=revoked, unknown=unknown)


@router.post("/tokens", dependencies=[Depends(require(WindowProof))], response_model=MintResponse, status_code=201)
async def mint(body: MintRequest) -> MintResponse | Response:
    tab = anthropic_access.desktop_access.tab(body.task_id)
    if tab is None:
        return anthropic_error(403, "permission_error", missing_minds_key_message())
    token = capability_tokens.mint(purpose="inference", session_id=str(body.session_id), anthropic_tab=tab)
    return MintResponse(token=token)


@router.delete("/tokens/{session_id}", dependencies=[Depends(require(WindowProof))], status_code=204)
async def revoke(session_id: UUID, if_match: Annotated[str | None, Header()] = None, standalone: bool = False) -> Response:
    if not anthropic_access.is_desktop_sidecar():
        return anthropic_error(403, "permission_error", "Desktop session required.")
    if not capability_tokens.revoke_anthropic_tab(session_id=str(session_id), if_match=if_match, standalone=standalone):
        return Response(status_code=412)
    return Response(status_code=204)


def _authorization(token: str | None) -> tuple[anthropic_access.BillingCredential, capability_tokens.CapabilityRecord] | Response:
    row = capability_tokens.anthropic_registration(token=token, db_uri=get_app_settings().database.uri)
    access = anthropic_access.desktop_access
    if row is None or row.anthropic_tab is None or row.anthropic_tab.generation != access.generation:
        return anthropic_error(401, "authentication_error", "Invalid or revoked session token.")
    credential = access.billing_credential()
    if not anthropic_access.is_desktop_sidecar() or not credential:
        return anthropic_error(403, "permission_error", missing_minds_key_message())
    return credential, row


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
    credential, row = authorization
    store = row.scope.db_uri if row.scope else None
    requested_model = None
    usage_session_id = None
    if path == MESSAGES and store is not None:
        pinned_digest = credential.saved_key_digest
        identity = anthropic_access.desktop_access.identity
        origin = caller_inference_origin().rstrip("/")
        if identity is not None and row.scope.launch_seq is not None:
            usage_session_id = await asyncio.to_thread(
                record_proxy_reach, db_uri=store, session_id=row.session_id, identity=identity, origin=origin,
                key_digest=pinned_digest, credential_fingerprint=credential.fingerprint, launch_seq=row.scope.launch_seq,
            )
        if usage_session_id is None:
            return anthropic_error(403, "permission_error", "This session has no matching MindsHub billing record.")
        requested_model = await asyncio.to_thread(request_model, body, request.headers.get("content-encoding", "identity"))
        # Reading the model and recording the visit may wait. Honor any intervening revoke or organization change.
        if isinstance(authorization := _authorization(token), Response):
            return authorization
        credential, current = authorization
        if (current.registration_id != row.registration_id or caller_inference_origin().rstrip("/") != origin
                or anthropic_access.desktop_access.identity != identity or credential.saved_key_digest != pinned_digest):
            return anthropic_error(401, "authentication_error", "The session's inference registration changed.")
    return await forward_anthropic(
        request=request, path=path, body=body, credential=credential.value, task_id=row.anthropic_tab.task_id,
        store=store, requested_model=requested_model, usage_session_id=usage_session_id,
    )


@router.post(f"/{MESSAGES}")
async def messages(request: Request) -> Response:
    return await _forward(request, MESSAGES)


@router.post(f"/{COUNT_TOKENS}")
async def count_tokens(request: Request) -> Response:
    return await _forward(request, COUNT_TOKENS)
