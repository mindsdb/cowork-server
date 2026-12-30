"""The desktop preview listener's app: ``/_t/{token}/{rel_path}``.

No bearer layer, CORS or identity headers: the capability in the path is the
only pass, and it names one source. Each source has a host of its own,
``<label>.localhost``, so two artifacts' previews never share an origin or a
renderer process. A fullstack app takes any method, forwarded to its backend;
every other source is files, read with GET and HEAD. The boot-time route walker does not see this app;
tests/test_preview_host_listener.py::test_only_the_preview_route_is_served
pins its surface.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from http import HTTPStatus

from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.applications import Starlette
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, PlainTextResponse, Response

from cowork.api.v1.artifact_preview import HTML_SANDBOX_CSP
from cowork.common.request_logging import RequestLoggingMiddleware
from cowork.db.units import FilesystemBusy, busy_retry_seconds
from cowork.draft_host.app import _EXPIRED_PAGE, _REMOVED_RESPONSE_HEADERS, _NamedRoute
from cowork.preview_host.capability import CapabilityError, CapabilityKeys
from cowork.preview_host.sources import read_source
from cowork.services import pdf_viewer

logger = logging.getLogger(__name__)

PREVIEW_ROUTE = "/_t/{token}/{rel_path:path}"
_FILE_METHODS = ("GET", "HEAD")
_APP_METHODS = (*_FILE_METHODS, "POST", "PUT", "PATCH", "DELETE", "OPTIONS")
_FIXED_HEADERS = {
    "Cache-Control": "private, no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Origin-Agent-Cluster": "?1",
    "Access-Control-Allow-Origin": "*",
}
# Pages run as the preview. A PDF gets no CSP, as on the API's draft route: a
# sandboxed document could not use the browser's own viewer. Every other file
# is data and never runs script.
_STRICT_CSP = "sandbox"


def _csp_for(content_type: str, strict: bool) -> str | None:
    if strict:
        return _STRICT_CSP
    media = content_type.split(";", 1)[0].strip().lower()
    if media == pdf_viewer.PDF_TYPE:
        return None
    return HTML_SANDBOX_CSP if media == "text/html" else _STRICT_CSP


class _PreviewHeadersMiddleware:
    """Pure ASGI, so a streamed file is not buffered. A CSP goes on every
    response but a PDF: ``*.localhost`` is a secure context, and an SVG opened as a
    document without one could register a service worker. A fullstack app keeps
    the headers its proxy settled: it needs its origin, and that host is its own."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start" and not scope.get("preview_app"):
                headers = MutableHeaders(raw=list(message.get("headers") or []))
                for name in _REMOVED_RESPONSE_HEADERS:
                    del headers[name]
                for name, value in _FIXED_HEADERS.items():
                    headers[name] = value
                csp = _csp_for(headers.get("content-type", ""), bool(scope.get("preview_strict_csp")))
                if csp is not None:
                    headers["Content-Security-Policy"] = csp
                message = {**message, "headers": headers.raw}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _refuse(request: Request, reason: str) -> None:
    request.state._request_log_reason = reason


def _phrase(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "Error"


def create_preview_app(keys: CapabilityKeys, port: Callable[[], int]) -> Starlette:
    async def serve(request: Request) -> Response:
        if "sec-fetch-site" not in request.headers:
            _refuse(request, "preview_no_fetch_metadata")
            return PlainTextResponse("Unauthorized", status_code=401)
        token = request.path_params["token"]
        try:
            cap = keys.verify(token)
        except CapabilityError as exc:
            _refuse(request, f"preview_token_{exc.reason}")
            if request.headers.get("sec-fetch-mode") == "navigate":
                return HTMLResponse(_EXPIRED_PAGE, status_code=401)
            return PlainTextResponse("Unauthorized", status_code=401)
        if request.headers.get("host", "").strip().lower() != f"{cap.label}.localhost:{port()}":
            _refuse(request, "preview_host_mismatch")
            return PlainTextResponse("Not Found", status_code=404)
        if cap.source == "app":
            request.scope["preview_app"] = True
        elif request.method not in _FILE_METHODS:
            return PlainTextResponse(
                "Method Not Allowed", status_code=405, headers={"Allow": ", ".join(_FILE_METHODS)}
            )
        elif "download" in request.query_params:
            return PlainTextResponse("Bad Request", status_code=400)
        if cap.source == "revision":
            # Revision files keep the API port's strict sandbox, nested pages included.
            request.scope["preview_strict_csp"] = True
        try:
            return await read_source(cap, token, request.path_params["rel_path"], request)
        except HTTPException as exc:
            return PlainTextResponse(_phrase(exc.status_code), status_code=exc.status_code)
        except (FilesystemBusy, PoolTimeoutError) as exc:
            logger.warning(
                "Preview refused with 503: no file store slot or database connection freed in time",
                extra={"event": "preview_host_busy", "error_type": type(exc).__name__},
            )
            return PlainTextResponse(
                HTTPStatus.SERVICE_UNAVAILABLE.phrase,
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                headers={"Retry-After": str(busy_retry_seconds())},
            )
        except Exception:
            logger.exception("Preview file failed", extra={"event": "preview_host_failed"})
            return PlainTextResponse("Internal Server Error", status_code=500)

    class _PreviewApp(Starlette):
        def build_middleware_stack(self):
            return RequestLoggingMiddleware(super().build_middleware_stack())

    app = _PreviewApp(
        routes=[_NamedRoute(PREVIEW_ROUTE, serve, methods=list(_APP_METHODS))],
        middleware=[Middleware(_PreviewHeadersMiddleware)],
    )
    app.router.redirect_slashes = False
    return app
