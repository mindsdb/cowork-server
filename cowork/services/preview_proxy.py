"""HTTP forwarder for fullstack-artifact previews.

Ported from `cowork/server/anton_api/preview_proxy.py`. Unlike the
desktop version (which ran a second uvicorn on a loopback port), this
implementation hooks straight into the main FastAPI app as a route:
the proxy URL is `<server-base>/api/v1/artifacts/proxy/{token}/...`.
That works behind a reverse proxy because no extra port is involved.
The desktop preview listener (cowork/preview_host) calls it too, under a
prefix of its own on a host per app.

Each request looks up the artifact dir by token, re-reads `port` from
`metadata.json` on every call (so a backend restart on a fresh port is
picked up automatically), and streams the upstream response back. CORS
headers are injected on every response — artifact backends aren't
required to know about CORS, and a sandboxed frame inside the app's page is at
an opaque origin, so without these headers its fetches would be blocked
browser-side. (The app's own frame is NOT at an opaque origin: this branch is
the one preview path that gets `allow-same-origin` — see ArtifactViewerBody.jsx
in the cowork repo.)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import httpx
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response, StreamingResponse

from cowork import app_secret
from cowork.code_sandbox import backends_off_message, code_sandbox_on
from cowork.common.http_client import get_proxy_client
from cowork.db.scoped import TenantScope
from cowork.services.artifacts import (
    _NO_EXEC_DETAIL,
    _SHARED_PROJECT_BACKEND_DETAIL,
    _backends_cross_people,
    _org_mode,
    backend_port_is_the_callers,
    preview_mount_for,
    _ADOPTED_SNAPSHOTS,
    adopted_backend_port,
)
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.comments_layer import layer_version
from cowork.services.preview_html import prepare_preview_html

logger = logging.getLogger(__name__)

# Hop-by-hop headers (RFC 7230 §6.1) — never forwarded either direction.
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

# Any CORS headers from the upstream backend are dropped so we can
# inject our own consistent set — duplicates would be treated as a
# CORS error by the browser.
_CORS_RESPONSE_HEADERS = {
    "access-control-allow-origin",
    "access-control-allow-methods",
    "access-control-allow-headers",
    "access-control-allow-credentials",
    "access-control-expose-headers",
    "access-control-max-age",
}

# Backend response headers that would reach past the artifact's own path on
# the API origin: a service worker scope wider than the proxy path, and wiping
# the origin's cache and execution contexts. The draft host drops these too.
_REMOVED_BACKEND_RESPONSE_HEADERS = frozenset({"service-worker-allowed", "clear-site-data"})

# Headers the upstream `httpx` request must not carry — `Content-Length`
# is recomputed by httpx itself, and `Host` is rewritten below. The other
# three carry the app's own credentials: the window's bearer token, which
# desktop main adds to the preview frame's requests to this server, the
# window proof and the app secret. The backend runs the agent's code, so it
# gets none of them.
_UPSTREAM_BLOCKED_REQUEST_HEADERS = {
    "content-length",
    "host",
    "authorization",
    app_secret.WINDOW_PROOF_HEADER.lower(),
    app_secret.HEADER.lower(),
}


def _read_backend_port(artifact_dir: Path) -> Optional[int]:
    try:
        meta = ArtifactMetadata.parse((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    return meta.port


def _cors_headers(req: Request) -> dict[str, str]:
    requested = req.headers.get("access-control-request-headers") or "*"
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, PUT, PATCH, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": requested,
        "Access-Control-Max-Age": "600",
    }


def _strip_hop_headers(headers, *, drop_cors: bool) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    # multi_items, not items: items joins repeated headers with ", ", which
    # turns several Set-Cookie headers into one the browser reads as one cookie.
    for k, v in httpx.Headers(headers).multi_items():
        lk = k.lower()
        if lk in _HOP_HEADERS:
            continue
        if lk in _REMOVED_BACKEND_RESPONSE_HEADERS:
            continue
        if drop_cors and lk in _CORS_RESPONSE_HEADERS:
            continue
        out.append((k, v))
    return out


def _with_headers(response: Response, headers: list[tuple[str, str]]) -> Response:
    # Starlette's headers argument is a mapping, which keeps one value per name.
    for name, value in headers:
        response.headers.append(name, value)
    return response


def _through_proxy(location: str, backend_port: int, prefix: str) -> str:
    """A redirect to the backend's own address, moved under ``prefix``: a
    backend builds one from the Host or the Referer it was sent, and following
    it would leave the proxy for another origin. Any other target stays as it is."""
    try:
        target = urlsplit(location)
        own = target.scheme == "http" and target.hostname in ("127.0.0.1", "localhost") and target.port == backend_port
    except ValueError:
        return location
    if not own:
        return location
    return target._replace(scheme="", netloc="", path=f"{prefix}{target.path or '/'}").geturl()


def _build_upstream_headers(req: Request, backend_port: int, prefix: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for k, v in req.headers.items():
        lk = k.lower()
        if lk in _HOP_HEADERS or lk in _UPSTREAM_BLOCKED_REQUEST_HEADERS:
            continue
        if lk == "referer" and prefix in v:
            # The prefix opens the app, so it must not end up in the backend's
            # logs. The page gets the backend's own address, which a redirect
            # back to it brings through `_through_proxy`.
            v = f"http://127.0.0.1:{backend_port}{v.split(prefix, 1)[1] or '/'}"
        out.append((k, v))
    out.append(("host", f"127.0.0.1:{backend_port}"))
    return out


async def proxy_artifact_request(
    token: str, rel_path: str, request: Request, *, scope: TenantScope | None, prefix: str | None = None
) -> Response:
    """Forward an iframe request to the artifact's backend.

    `rel_path` is the path *after* `/proxy/{token}/`, e.g. an empty
    string for the index page, or `static/foo.js` for a relative asset
    the artifact's HTML loaded. It's joined onto the backend's root.
    `prefix` is the path the app is served under, this route's by default.

    The token resolves only inside ``scope``'s own artifacts roots
    (`preview_mount_for`), as on `/preview-asset`: presenting another
    person's token must not forward a request to their live backend, which runs with their
    connection secrets. For the same reason, where projects are
    partitioned the port must still be the caller's own live backend's
    (`backend_port_is_the_callers`); otherwise the answer is 503 and the
    client mounts the preview again.
    """
    cors = _cors_headers(request)
    prefix = prefix or f"/api/v1/artifacts/proxy/{token}"

    # Org mode has no artifact backends, and this forwarder is the only place
    # every proxied request passes: the /proxy/{token}/{rel_path} route needs
    # nothing but a token that exists, and mount_preview mints tokens on BOTH
    # of its branches. Refusing only on the proxy branch (as the first version
    # of this guard did) leaves a live chain: an artifact whose metadata.json
    # has no `port` takes the static branch and gets a token, the org's own
    # agent then writes {"port": 6379} into that same agent-writable file, and
    # _read_backend_port below picks it up on the next request, at which point
    # this function forwards the caller's method, path, query, headers and body
    # to 127.0.0.1:6379 inside the pod. That is an SSRF pivot onto the server's
    # own loopback surface, whether or not cowork-server ever launched
    # anything. Checked before the OPTIONS short-circuit so no part of the
    # proxy answers usefully in org mode.
    if _org_mode():
        return PlainTextResponse(_NO_EXEC_DETAIL, status_code=403, headers=cors)
    # Under the code sandbox no backend can run, so there is nothing to
    # forward to, and the same chain applies: a static preview's token plus a
    # `port` the agent writes would reach the server's own loopback port.
    if code_sandbox_on():
        return PlainTextResponse(backends_off_message(), status_code=403, headers=cors)

    # Short-circuit preflight so artifact backends don't need to
    # implement OPTIONS themselves.
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)

    artifact_dir = preview_mount_for(token, scope=scope)
    if artifact_dir is None:
        return PlainTextResponse(
            "Preview mount has expired or is unknown",
            status_code=404,
            headers=cors,
        )
    # A static preview's token still reaches here, and the agent can write a
    # `port` into the shared metadata.json. Where one backend would serve
    # several people's connections, forward to none (as mount_preview does).
    if _backends_cross_people():
        return PlainTextResponse(_SHARED_PROJECT_BACKEND_DETAIL, status_code=409, headers=cors)
    backend_port = (adopted_backend_port(token, artifact_dir) if token in _ADOPTED_SNAPSHOTS
                    else _read_backend_port(artifact_dir))
    if backend_port is None or not backend_port_is_the_callers(
        artifact_dir, port=backend_port, scope=scope
    ):
        return PlainTextResponse(
            "Artifact backend is not running yet",
            status_code=503,
            headers=cors,
        )

    client = get_proxy_client()

    body = await request.body()
    # `rel_path` from FastAPI's `{rel_path:path}` has no leading slash;
    # add one explicitly so the URL is well-formed when the iframe
    # requests the index (`rel_path == ""`).
    upstream_path = f"/{rel_path}" if rel_path else "/"
    url = f"http://127.0.0.1:{backend_port}{upstream_path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    upstream_headers = _build_upstream_headers(request, backend_port, prefix)

    upstream_req = client.build_request(
        request.method,
        url,
        headers=upstream_headers,
        content=body,
    )
    try:
        upstream = await client.send(upstream_req, stream=True)
    except httpx.RequestError as exc:
        # ECONNREFUSED while the backend is starting / dead — surface as
        # 502 so the iframe shows the upstream error rather than us.
        return PlainTextResponse(
            f"Proxy error: {exc}", status_code=502, headers=cors
        )

    # For the root HTML response, patch the `api-base` meta tag so that
    # absolute-path fetch calls (e.g. fetch('/api/top-cpu')) from the
    # artifact JS stay under the app's prefix: a bare /api/… path misses the
    # proxy entirely and hits a 404.
    content_type = upstream.headers.get("content-type", "")
    if (
        upstream_path == "/"
        and upstream.status_code == 200
        and "text/html" in content_type
    ):
        raw = await upstream.aread()
        await upstream.aclose()
        # Replace the conventional empty api-base value that Anton generates.
        patched = raw.replace(
            b'name="api-base" content=""',
            f'name="api-base" content="{prefix}"'.encode(),
        )
        # Inject the preview shim, and the on-artifact comment marker layer when
        # the renderer opts in (same activation flag as the static serve path).
        # Fullstack previews flow through this proxy rather than
        # serve_artifact_file, so this is the equivalent injection point.
        #
        # Only the root document is patched, so an HTML page on another path of
        # a fullstack artifact gets neither. Accepted: the anton template
        # generates a single static/index.html, so no generated artifact has
        # a second HTML entry point for this gap to affect today.
        try:
            patched = prepare_preview_html(
                patched.decode("utf-8"),
                comment_layer=layer_version(request.query_params),
            ).encode("utf-8")
        except UnicodeDecodeError:
            pass
        # Drop Content-Length — the patched body may be larger than the
        # original; Response sets the correct value.
        resp_headers = [
            (k, v)
            for k, v in _strip_hop_headers(upstream.headers, drop_cors=True)
            if k.lower() != "content-length"
        ]
        resp_headers.extend(cors.items())
        return _with_headers(Response(content=patched, status_code=upstream.status_code), resp_headers)

    resp_headers = [
        (k, _through_proxy(v, backend_port, prefix) if k.lower() == "location" else v)
        for k, v in _strip_hop_headers(upstream.headers, drop_cors=True)
    ]
    resp_headers.extend(cors.items())

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return _with_headers(StreamingResponse(body_iter(), status_code=upstream.status_code), resp_headers)
