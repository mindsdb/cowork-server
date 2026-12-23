"""Sort credentials by transport, purpose and the organization store this sidecar serves."""

import asyncio
import hmac
import logging
import re
from collections.abc import Collection

from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError
from starlette.datastructures import Headers
from starlette.middleware.base import RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from cowork import capability_tokens
from cowork.api.v1.endpoints.guards import require_local
from cowork.api.v1.permissions import WindowProof
from cowork.auth_middleware import _EXEMPT_PATHS, BearerTokenMiddleware
from cowork.capability_tokens import CapabilityPurpose
from cowork.coding.inference_proxy import INFERENCE_PATHS
from cowork.factory.ask_ids import decode_ask_id
from cowork.factory.ask_refusals import record_window_refusal
from cowork.factory.contract import (
    FACTORY_PROJECT_CLAUDE_TRUST_PATH,
    FACTORY_PROJECT_EXTRA_FOLDERS_PATH, GO_CHECK_PATH, HOSTED_TAB_PATH, OTLP_PATH, SESSION_END_PATH, SIDELOAD_PATH, STOP_ALL_NOW_PATH,
    STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, SESSION_RESUME_PATH,
)
from cowork.factory.engine_inference import observe_engine_response
from cowork.factory.event_stream import append_event
from cowork.factory.events import SecurityDenied, SecurityDeniedData
from cowork.factory.repository_import_contract import REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH
from cowork.factory.skill_layer_contract import FACTORY_SESSION_SKILL_FILES_PATH
from cowork.factory.kind_pick_contract import FACTORY_DEFAULT_PICKS_PATH, FACTORY_KIND_OF_WORK_PATH

logger = logging.getLogger(__name__)

HOOKS_PATH = "/api/v1/factory/hooks"
#: Where the desktop's hook on a Claude Code agent's SendMessage asks whether the message may go
#: (``cowork.factory.send_gate``). It takes the session's ``hooks`` token, as ``HOOKS_PATH`` does.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SEND_GATE_PATH = HOOKS_PATH + "/send-gate"
MCP_PATH = "/mcp"
MAIL_WAIT_PATH = MCP_PATH + "/mail-wait"
#: The ``cowork-mcp hooks`` bridge's relay of a Codex tab's ``permission_request`` calls. It takes the
#: session's ``mcp`` token, as ``/mcp`` does.
MCP_HOOKS_PATH = MCP_PATH + "/hooks"
HOOK_TOKEN_HEADER = "X-Cowork-Hook-Token"
MCP_TOKEN_HEADER = "X-Cowork-MCP-Token"
_OTLP_PREFIX = OTLP_PATH + "/"
_ANSWER_PATH = re.compile(r"/api/v1/factory/asks/([^/]+)/answer")
# Setup there runs the Project's commands, so these take desktop main's token even with authentication off.
_WORKTREES_PATH = "/api/v1/factory/worktrees"
#: The work item's branch check and creation, which run Git with the environment desktop main sends.
_BRANCH_PATH = re.compile(r"/api/v1/factory/work-items/[^/]+/branch(?:-check)?/?")
#: Where desktop main's launch routes sit: the go check and a failed launch,
#: then the tab's row. Like the tokens registry, they take the bearer even
#: on a server started without authentication.
_LAUNCH_PREFIXES = (GO_CHECK_PATH.rsplit("/", 1)[0] + "/", HOSTED_TAB_PATH.split("{", 1)[0])
#: Desktop main's End agent, which takes the same bearer.
_SESSION_SKILL_FILES = re.compile(FACTORY_SESSION_SKILL_FILES_PATH.format(session_id="[^/]+") + "/?")
_SESSION_END = re.compile(SESSION_END_PATH.format(session_id="[^/]+") + "/?")
_SESSION_RESUME = re.compile(SESSION_RESUME_PATH.format(session_id="[^/]+") + r"(?:/(?:confirm|signal|receipt|continuation|missing-transcript))?/?")
#: A Project's extra folders, which every agent of the Project may read and write.
_EXTRA_FOLDERS = re.compile(FACTORY_PROJECT_EXTRA_FOLDERS_PATH.format(project_id="[^/]+") + "/?")
#: A Project's Claude Code trust answers, which decide the folders Claude Code trusts on this computer.
_CLAUDE_TRUST = re.compile(FACTORY_PROJECT_CLAUDE_TRUST_PATH.format(project_id="[^/]+") + "/?")
_REPOSITORY_IMPORT = re.compile("|".join(
    path.format(project_id="[^/]+") + "/?" for path in (REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH)
))
_CODEX_INFERENCE = frozenset(f"/api/v1/coding/inference/{path}" for path in INFERENCE_PATHS)
_CLAUDE_INFERENCE = frozenset({
    "/api/v1/coding/anthropic/v1/messages",
    "/api/v1/coding/anthropic/v1/messages/count_tokens",
})


def _bearer(headers: Headers) -> str | None:
    scheme, _, credential = headers.get("authorization", "").partition(" ")
    return credential if scheme.lower() == "bearer" and credential else None


def _unauthorized() -> Response:
    return JSONResponse({"detail": "Unauthorized"}, status_code=401)


async def _authorize(
    request: Request, *, token: str | None, purpose: CapabilityPurpose, db_uri: str,
) -> Response | None:
    # Standalone Code sessions have no Factory store or launch to attribute an audit event to.
    row = capability_tokens.lookup(token=token, db_uri=db_uri)
    if row is None or row.scope is None:
        return _unauthorized()
    if row.purpose != purpose:
        await asyncio.to_thread(
            append_event,
            db_uri=db_uri,
            event=SecurityDenied(
                user_id=row.scope.user_id, project_id=row.scope.project_id, session_id=row.session_id,
                work_item_id=row.scope.work_item_id, harness=row.scope.harness, source="sidecar",
                data=SecurityDeniedData(route=request.url.path, reason="wrong_purpose"),
            ),
        )
        return JSONResponse({"detail": "wrong_purpose"}, status_code=403, headers={"X-Cowork-Reason": "wrong_purpose"})
    request.state.capability = row
    return None


class SocketCapabilityMiddleware:
    """The private app has no bearer API. Its listener verifies the peer's OS user."""

    def __init__(self, app: ASGIApp, *, db_uri: str) -> None:
        self.app = app
        self.db_uri = db_uri

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        path = scope["path"].rstrip("/")
        if path in (HOOKS_PATH, SEND_GATE_PATH):
            refusal = await _authorize(
                request, token=request.headers.get(HOOK_TOKEN_HEADER), purpose="hooks", db_uri=self.db_uri,
            )
        elif path in (MCP_PATH, MAIL_WAIT_PATH, MCP_HOOKS_PATH):
            refusal = await _authorize(
                request, token=request.headers.get(MCP_TOKEN_HEADER), purpose="mcp", db_uri=self.db_uri,
            )
        else:
            refusal = JSONResponse({"detail": "Not Found"}, status_code=404)
        if refusal is None:
            await self.app(scope, receive, send)
        else:
            await refusal(scope, receive, send)


class FactoryBearerTokenMiddleware(BearerTokenMiddleware):
    """The desktop TCP app keeps the existing bearer rules for its ordinary routes."""

    def __init__(self, app: ASGIApp, *, token: str | None, db_uri: str, exempt_paths: Collection[str] = ()) -> None:
        super().__init__(app, token=token or "", exempt_paths=exempt_paths)
        self.db_uri = db_uri

    async def _ordinary(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if self._token:
            return await super().dispatch(request, call_next)
        # A development server may accept anonymous requests; a presented Factory credential
        # still grants only its purpose. Keep the existing public probe and webhook exemptions.
        path = request.url.path
        if path not in _EXEMPT_PATHS and path not in self._exempt_paths:
            if capability_tokens.lookup(token=_bearer(request.headers), db_uri=self.db_uri) is not None:
                return _unauthorized()
        return await call_next(request)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        if request.method == "POST" and (match := _ANSWER_PATH.fullmatch(path)):
            caller = capability_tokens.lookup(token=_bearer(request.headers), db_uri=self.db_uri)
            if caller is not None and caller.scope is not None:
                try:
                    require_local(request)
                except HTTPException as refusal:
                    return JSONResponse({"detail": refusal.detail}, status_code=refusal.status_code)
                refusal = WindowProof.refusal(request=request)
                response = JSONResponse({"detail": refusal.detail}, status_code=refusal.status_code, headers=refusal.headers)
            else:
                # The window bearer follows the regular authentication and route's WindowProof check.
                response = await self._ordinary(request, call_next)
            if response.status_code == 403 and response.headers.get("X-Cowork-Reason") == WindowProof.REFUSAL:
                try:
                    encoding = request.query_params.get("id_encoding")
                    # The encoded segment may reversibly contain arbitrary display text.
                    audit_route = "/api/v1/factory/asks/{ask_id}/answer" if encoding else path
                    await asyncio.to_thread(
                        record_window_refusal, db_uri=self.db_uri, route=audit_route,
                        ask_id=decode_ask_id(match[1], encoding), caller=caller,
                    )
                except SQLAlchemyError:
                    # The credential remains refused if its audit cannot be written.
                    logger.error("Could not record a refused Factory answer", extra={
                        "event": "operation_failed", "operation": "record_window_refusal",
                    })
            return response
        if path.rstrip("/") in (HOOKS_PATH, SEND_GATE_PATH, MCP_PATH, MAIL_WAIT_PATH, MCP_HOOKS_PATH):
            if path.rstrip("/") in (MCP_PATH, MAIL_WAIT_PATH, MCP_HOOKS_PATH) and MCP_TOKEN_HEADER in request.headers:
                return _unauthorized()
            return JSONResponse({"detail": "Not Found"}, status_code=404)

        if path.startswith(_OTLP_PREFIX) or path in _CLAUDE_INFERENCE:
            # A single-user API can still listen on a network interface. These tokens grant loopback calls only.
            try:
                require_local(request)
            except HTTPException as refusal:
                return JSONResponse({"detail": refusal.detail}, status_code=refusal.status_code)

        if path.startswith(_OTLP_PREFIX):
            refusal = await _authorize(request, token=_bearer(request.headers), purpose="telemetry", db_uri=self.db_uri)
            return refusal if refusal is not None else await call_next(request)

        if path in _CLAUDE_INFERENCE:
            return await call_next(request)

        if path in _CODEX_INFERENCE:
            token = _bearer(request.headers)
            row = capability_tokens.lookup(token=token, db_uri=self.db_uri)
            if row is None:
                # The existing engine route verifies the runtime's own token.
                return observe_engine_response(request=request, response=await self._ordinary(request, call_next))
            if row.scope is None or row.purpose != "inference" or row.scope.harness != "codex_engine":
                return _unauthorized()
            request.state.capability = row
            return observe_engine_response(request=request, response=await call_next(request))

        if (path.startswith("/api/v1/factory/sessions/") and path.rstrip("/").endswith("/tokens")) or (
            path.rstrip("/") == _WORKTREES_PATH or path.startswith(_WORKTREES_PATH + "/") or _BRANCH_PATH.fullmatch(path)
            or path.startswith(_LAUNCH_PREFIXES) or _SESSION_END.fullmatch(path) or _SESSION_RESUME.fullmatch(path)
            or _SESSION_SKILL_FILES.fullmatch(path) or _EXTRA_FOLDERS.fullmatch(path) or _CLAUDE_TRUST.fullmatch(path)
            or _REPOSITORY_IMPORT.fullmatch(path)
            or path in (FACTORY_KIND_OF_WORK_PATH, FACTORY_DEFAULT_PICKS_PATH)
            or path.startswith((FACTORY_KIND_OF_WORK_PATH + "/", FACTORY_DEFAULT_PICKS_PATH + "/"))
            or path in {STOP_NOW_PATH, STOP_ALL_NOW_PATH, STOP_READY_PATH, STOP_OBSERVATION_PATH, SIDELOAD_PATH}
        ):
            token = _bearer(request.headers)
            if not self._token or token is None or not hmac.compare_digest(token.encode(), self._token.encode()):
                return _unauthorized()
            # These routes must still fail closed on a server started with authentication disabled.
            request.state.factory_registration_store = self.db_uri
            return await call_next(request)
        return await self._ordinary(request, call_next)
