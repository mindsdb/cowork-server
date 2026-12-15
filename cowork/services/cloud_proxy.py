"""The desktop's pass-through to the person's Cowork Cloud (ENG-4938).

Cowork Desktop and Cowork Cloud are the same app on the same API, so a cloud
screen on the desktop is the existing screen pointed at
``/api/v1/cloud/<path>``. This module turns that request into one to Cowork
Cloud, as the signed-in person.

**Where it goes.** One fixed origin: the Cowork Cloud sibling of the MindsHub
API origin the desktop app launched this server with
(``app_secret.desktop_minds_api_origin``), with the leading ``api`` token
swapped for ``cowork``, the way ``default_minds_auth_host`` swaps it for
``auth``: ``api.staging.mindshub.ai`` -> ``cowork.staging.mindshub.ai``,
``api-pr-42.dev.mindshub.ai`` -> ``cowork-pr-42.dev.mindshub.ai``. Nothing in
the request, the settings or a project ``.env`` can change it. A launch with no
MindsHub origin, or one that isn't a MindsHub ``api`` host (a self-hosted or
private deployment), has no cloud, and the pass-through answers 404.

**What may go.** Only the cloud routes a desktop cloud screen uses
(``ALLOWED_PREFIXES``). Every path segment is checked by
``upstream_proxy.join_segments``, so no ``..``, empty, encoded-slash or
absolute-URL path reaches the cloud.

**As whom.** The session token the desktop app hands this server
(``runtime_credential.get_minds_credential``), and only when it is a Keycloak
session JWT: Cowork Cloud's ingress validates it exactly as it validates the
browser's. A key the person typed in (``mdb_``) is never forwarded, so the
cloud is for signed-in people only. The agent's code never holds this token: a
desktop turn runs on a turn key pinned to its organization
(cowork.services.inference_key).

**What doesn't go.** Only the request headers in ``_FORWARDED_REQUEST_HEADERS``
reach the cloud. This server's own bearer, the window proof, cookies and
``X-MindsHub-Authorization`` never do. The cloud's cookies and CORS headers
never come back.

**Who can call it.** The route (cowork.api.v1.endpoints.cloud) is loopback and
desktop only, and needs the window proof on every method, reads included, so
neither agent code holding this server's bearer nor an artifact preview can
use the person's cloud through it.
"""

from __future__ import annotations

import logging
import re
import time

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from cowork.app_secret import desktop_minds_api_origin
from cowork.build_info import session_claims, session_organization_id
from cowork.common.http_client import get_proxy_client
from cowork.common.settings import runtime_credential
from cowork.principal import HEADER_EXPECTED_ORG_ID, HEADER_ORG_RELOAD, is_session_jwt
from cowork.services.upstream_proxy import bearer_headers, clean_segments, forward_stream, join_segments

# The cloud routes a desktop cloud screen calls, as leading path segments.
# Everything else on Cowork Cloud stays out of reach from the desktop.
ALLOWED_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("artifacts",),
    ("projects",),
    ("conversations",),
    ("responses",),
    ("schedules",),
    ("capabilities",),
    ("connectors", "datasources"),
    ("connectors", "specs"),
    # The model picker of a cloud scheduled task; the rest of settings stays out.
    ("settings", "recommended-models"),
)

_API_ORIGIN = re.compile(r"https://api([.-])((?:[a-z0-9-]+\.)*mindshub\.ai)")

_FORWARDED_REQUEST_HEADERS = ("content-type", "accept", "accept-language", "last-event-id", "if-none-match")

# The cloud's cookies and CORS answer are for its own browser origin, not ours.
_DROPPED_RESPONSE_HEADERS = (
    "set-cookie",
    "access-control-allow-origin",
    "access-control-allow-credentials",
    "access-control-allow-headers",
    "access-control-allow-methods",
    "access-control-expose-headers",
    "access-control-max-age",
    # The cloud's "reload this page" instruction is for its own web page, never
    # for the desktop window.
    HEADER_ORG_RELOAD.lower(),
)

_LABEL = "cloud pass-through"

logger = logging.getLogger(__name__)


def cloud_api_base() -> str | None:
    """``https://cowork…/api/v1`` for the launched MindsHub origin, or None when there's no cloud."""
    origin = desktop_minds_api_origin()
    match = _API_ORIGIN.fullmatch(origin or "")
    if match is None:
        return None
    separator, rest = match.groups()
    return f"https://cowork{separator}{rest}/api/v1"


def cloud_web_origin() -> str | None:
    """``https://cowork…``: the web app the desktop opens a cloud project in, or None."""
    base = cloud_api_base()
    return base.removesuffix("/api/v1") if base else None


def held_session_token() -> str | None:
    """The handed-over credential when it is a session JWT, else None."""
    credential = runtime_credential.get_minds_credential()
    return credential if credential and is_session_jwt(credential) else None


def allowed_segments(path: str) -> list[str] | None:
    """``path``'s segments when they are safe and under an allowed prefix, else None.

    One trailing slash is allowed (the cloud's collection routes end in one) and
    is not a segment; the caller puts it back.
    """
    try:
        segments = clean_segments(path.removesuffix("/").split("/"))
    except ValueError:
        return None
    for prefix in ALLOWED_PREFIXES:
        if tuple(segments[: len(prefix)]) == prefix:
            return segments
    return None


class CloudRefused(Exception):
    """Why a call can't reach the person's cloud, as the answer the app reads:
    a status and a ``detail.code`` (see the module docstring)."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message

    def response(self) -> JSONResponse:
        return JSONResponse(
            {"detail": {"code": self.code, "message": self.message}}, status_code=self.status_code
        )


def _no_cloud() -> CloudRefused:
    return CloudRefused(404, "cloud_unavailable", "This desktop has no MindsHub cloud.")


def _signed_out(message: str = "Sign in to MindsHub to reach your cloud.") -> CloudRefused:
    return CloudRefused(409, "cloud_sign_in_required", message)


def _cloud_target(path: str) -> tuple[str, str]:
    """The cloud URL for ``path`` (query not included) and the token to send,
    or CloudRefused: no cloud, a path off the allowlist, or no session."""
    base = cloud_api_base()
    if base is None:
        raise _no_cloud()
    segments = allowed_segments(path)
    if segments is None:
        raise CloudRefused(404, "cloud_route_not_allowed", "Not available from the desktop.")
    token = held_session_token()
    if token is None:
        raise _signed_out()
    return f"{base}/{join_segments(segments)}{'/' if path.endswith('/') else ''}", token


def _session_headers(token: str) -> dict[str, str]:
    """The bearer, and the organization the token is for.

    The cloud fences a browser session's requests by the organization the
    caller expects (``cowork.principal``, the reload protocol), and answers 426
    when none is named. The desktop has no page that pinned one, so it names
    the token's own active org, as the renderer does on first read. That can
    never pick a different org than the token's: the cloud still checks the
    token, and an org mismatch is refused there.
    """
    headers = bearer_headers(token, content_type=None)
    org_id = session_organization_id(token)
    if org_id:
        headers[HEADER_EXPECTED_ORG_ID] = org_id
    return headers


def _request_headers(request: Request, token: str) -> dict[str, str]:
    headers = _session_headers(token)
    for name in _FORWARDED_REQUEST_HEADERS:
        value = request.headers.get(name)
        if value:
            headers[name] = value
    accept = headers.get("accept", "")
    if "text/event-stream" in accept and "*/*" not in accept:
        # The cloud ingress checks the token with an nginx auth_request to auth,
        # forwarding this Accept, and auth (DRF) answers a bare event-stream
        # Accept with 406, which nginx turns into a 500. The same fix as
        # comments_proxy.forward_comments_stream.
        headers["accept"] = f"{accept}, */*"
    return headers


def _refuse_cloud_401(upstream: httpx.Response) -> Response | None:
    """The cloud refusing the session token is not this server refusing the app.

    Passing a 401 through would read as the desktop's own session expiring, so
    it becomes the same 409 a missing sign-in gets.
    """
    if upstream.status_code == 401:
        _log_refused_session(upstream)
        return _signed_out("Sign in to MindsHub again to reach your cloud.").response()
    return None


def _log_refused_session(upstream: httpx.Response) -> None:
    """Why the cloud may have refused the session, in what the token says about
    itself: its issuer, client and expiry. Never the token or the person."""
    claims = session_claims(held_session_token())
    exp = claims.get("exp")
    logger.warning(
        "The cloud refused the session",
        extra={
            "event": "cloud_session_refused",
            "status_code": upstream.status_code,
            "token_issuer": claims.get("iss"),
            "token_client": claims.get("azp"),
            "token_expired": (exp < time.time()) if isinstance(exp, (int, float)) else None,
            "upstream_www_authenticate": upstream.headers.get("www-authenticate"),
        },
    )


async def forward_to_cloud(request: Request, path: str) -> Response:
    """Forward ``request`` to Cowork Cloud's ``/api/v1/<path>``, or refuse it."""
    try:
        url, token = _cloud_target(path)
    except CloudRefused as refused:
        return refused.response()
    if request.url.query:
        url = f"{url}?{request.url.query}"
    content = None if request.method in ("GET", "HEAD", "DELETE") else request.stream()
    return await forward_stream(
        get_proxy_client(),
        request.method,
        url,
        headers=_request_headers(request, token),
        label=_LABEL,
        content=content,
        drop_headers=_DROPPED_RESPONSE_HEADERS,
        replace=_refuse_cloud_401,
    )


async def call_cloud(method: str, path: str, **kwargs) -> httpx.Response:
    """One call this server makes to the person's cloud for its own work (the
    artifact move, cowork.services.artifact_move), under the same rules as the
    pass-through: the fixed origin, the allowlist and the session token.
    ``kwargs`` go to ``httpx.AsyncClient.request`` (``json``, ``data``,
    ``files``, ``params``, ``timeout``); headers can't be passed.

    Raises CloudRefused for no cloud, no session, a cloud that refuses the
    session (409, as the pass-through answers it) and one that can't be
    reached (502). Any other answer is returned for the caller to read.
    """
    url, token = _cloud_target(path)
    try:
        response = await get_proxy_client().request(
            method, url, headers=_session_headers(token), **kwargs
        )
    except httpx.RequestError as exc:
        logger.warning("%s call failed: %s", _LABEL, exc)
        raise CloudRefused(502, "cloud_unreachable", "Can't reach MindsHub cloud right now.") from None
    if response.status_code == 401:
        _log_refused_session(response)
        raise _signed_out("Sign in to MindsHub again to reach your cloud.")
    return response
