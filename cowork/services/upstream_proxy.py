"""Forward a request from this server to an upstream service, REST or streamed.

The mechanics every proxy here shares: turning caller-supplied path segments
into an upstream path that cannot climb out of its prefix, the bearer header,
the response headers that don't survive the hop, and the REST and streaming
forwarders. Which upstream and which credential are the caller's decision,
never this module's: the artifact-comments proxy (cowork.services.comments_proxy)
and the desktop's cloud pass-through (cowork.services.cloud_proxy) each choose
their own.

Each forwarder takes the ``httpx.AsyncClient`` to send with, so a caller keeps
using ``get_proxy_client`` (cowork.common.http_client) from its own module.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from urllib.parse import quote

import httpx
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

logger = logging.getLogger(__name__)

# Response headers httpx/ASGI must recompute or that don't apply across the hop.
HOP_HEADERS = frozenset({
    "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
    "content-length", "content-encoding",
})

# Segments that would traverse out of an upstream prefix (httpx sends
# dot-segments verbatim; nginx normalizes them away).
_BAD_SEGMENTS = {"", ".", ".."}

# A long-lived stream must not be cut by a read timeout.
STREAM_TIMEOUT = httpx.Timeout(30.0, connect=5.0, read=None)


def clean_segments(segments: Iterable[str]) -> list[str]:
    """``segments`` unchanged, or ValueError on any that could escape a prefix.

    Refuses an empty or dot-segment, and any residual slash or backslash (an
    encoded %2F/%5C that slipped through routing), so a caller can't climb above
    the prefix or smuggle extra path structure.
    """
    cleaned = list(segments)
    for seg in cleaned:
        if seg in _BAD_SEGMENTS or "/" in seg or "\\" in seg:
            raise ValueError(f"invalid path segment: {seg!r}")
    return cleaned


def join_segments(segments: Iterable[str]) -> str:
    """Checked segments, each percent-encoded so a stray '?', '#' or '%' can't
    rewrite the URL, joined with '/'."""
    return "/".join(quote(seg, safe="") for seg in clean_segments(segments))


def bearer_headers(credential: str, *, content_type: str | None = "application/json") -> dict[str, str]:
    """``Authorization: Bearer <credential>`` (omitted when empty) plus a content type."""
    headers: dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type
    if credential:
        headers["Authorization"] = f"Bearer {credential}"
    return headers


def passthrough_headers(upstream: httpx.Response, *, drop: Iterable[str] = ()) -> dict[str, str]:
    """The upstream's response headers minus the hop headers and ``drop`` (lowercase)."""
    dropped = HOP_HEADERS | frozenset(drop)
    return {k: v for k, v in upstream.headers.items() if k.lower() not in dropped}


async def forward_rest(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    content: bytes | None,
    label: str,
) -> Response:
    """Send one buffered request and answer with the upstream's response.

    A connection failure answers 502 rather than raising, so the caller's route
    never turns an unreachable upstream into a 500."""
    try:
        r = await client.request(method, url, headers=dict(headers), content=content)
    except httpx.RequestError as exc:
        logger.warning("%s REST upstream error: %s", label, exc)
        return PlainTextResponse("upstream connection error", status_code=502)
    return Response(
        content=r.content,
        status_code=r.status_code,
        headers=passthrough_headers(r),
        media_type=r.headers.get("content-type"),
    )


async def forward_stream(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    label: str,
    content: bytes | AsyncIterator[bytes] | None = None,
    response_headers: Mapping[str, str] | None = None,
    media_type: str | None = None,
    drop_headers: Iterable[str] = (),
    replace: Callable[[httpx.Response], Response | None] | None = None,
) -> Response:
    """Send one request and stream the upstream's body back as it arrives.

    ``response_headers``/``media_type`` replace the upstream's own when given
    (an SSE route that answers with fixed headers); otherwise the upstream's
    headers pass through minus the hop headers and ``drop_headers``. Nothing is
    buffered, so an event stream reaches the client chunk by chunk.

    ``replace`` sees the upstream's status and headers before any of the body
    is read; a Response it returns is answered instead, and the upstream
    connection is closed unread.
    """
    body = {} if content is None else {"content": content}
    request = client.build_request(method, url, headers=dict(headers), timeout=STREAM_TIMEOUT, **body)
    try:
        upstream = await client.send(request, stream=True)
    except httpx.RequestError as exc:
        logger.warning("%s stream upstream error: %s", label, exc)
        return PlainTextResponse("upstream connection error", status_code=502)

    if replace is not None:
        replacement = replace(upstream)
        if replacement is not None:
            await upstream.aclose()
            return replacement

    async def body_iter() -> AsyncIterator[bytes]:
        try:
            # Decoded, because Content-Encoding is a hop header here and never
            # passes through: raw gzip bytes under the upstream's other headers
            # would reach the app as an unreadable body. Still chunk by chunk.
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    if response_headers is None:
        out_headers = passthrough_headers(upstream, drop=drop_headers)
        out_media_type = media_type or upstream.headers.get("content-type")
    else:
        out_headers = dict(response_headers)
        out_media_type = media_type
    return StreamingResponse(
        body_iter(),
        status_code=upstream.status_code,
        headers=out_headers,
        media_type=out_media_type,
    )
