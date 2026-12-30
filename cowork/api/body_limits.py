"""Validate hosted request bodies before dispatch and spool multipart uploads once."""
from __future__ import annotations

import re
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import AsyncExitStack, ExitStack
from dataclasses import dataclass
from tempfile import SpooledTemporaryFile
from typing import Any, BinaryIO, Literal

from anyio import CancelScope
from fastapi.routing import APIRoute
from python_multipart.exceptions import FormParserError
from starlette import status
from starlette._utils import get_route_path
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from cowork.db.units import run_to_completion
from cowork.services.comment_images import MAX_IMAGE_BYTES

#: The file upload routes. Matches the chart's ingress annotation
#: ``proxy-body-size: 500m`` (deployment/cowork-server/values.yaml); the two
#: change together.
UPLOAD_MAX_BYTES = 500 * 1024 * 1024
#: The skill upload: the skill zip's 200 MB expansion bound
#: (``SkillService._ZIP_MAX_UNCOMPRESSED`` in cowork/services/skills.py) plus
#: room for archive headers and multipart framing.
SKILL_UPLOAD_MAX_BYTES = 208 * 1024 * 1024
#: The comment image upload: the largest image (``MAX_IMAGE_BYTES`` in
#: cowork/services/comment_images.py) plus 64 KiB for the form's framing.
COMMENT_IMAGE_UPLOAD_MAX_BYTES = MAX_IMAGE_BYTES + 64 * 1024
#: Every other route. The largest real body found is a quick edit's four 5 MB
#: images in base64, about 27 MB (cowork/api/v1/endpoints/artifact_quick_edit.py).
DEFAULT_BODY_MAX_BYTES = 32 * 1024 * 1024

#: A Content-Length this layer reads: ASCII digits only, at most 19 of them,
#: so ``int`` never parses an unbounded string.
_CONTENT_LENGTH = re.compile(r"[0-9]{1,19}")


@dataclass(frozen=True)
class UploadRoute:
    """An upload route and the largest body it takes, in place of the default."""

    method: str
    #: Matched against the request's whole path with ``re.fullmatch``.
    path: re.Pattern[str]
    max_bytes: int


# Each segment a route fills in matches ``[^/]+``, as a Starlette path
# parameter does. The trailing slash is optional: Starlette redirects one form
# to the other without reading the body, so both forms take the route's cap.
UPLOAD_ROUTES: tuple[UploadRoute, ...] = (
    # upload_file, cowork/api/v1/endpoints/files.py
    UploadRoute(
        method="POST",
        path=re.compile(r"/api/v1/files/?"),
        max_bytes=UPLOAD_MAX_BYTES,
    ),
    # upload_project_files, cowork/api/v1/endpoints/project_files.py
    UploadRoute(
        method="POST",
        path=re.compile(r"/api/v1/projects/[^/]+/files/upload/?"),
        max_bytes=UPLOAD_MAX_BYTES,
    ),
    # upload_attachment, cowork/api/v1/endpoints/compat/stubs.py
    UploadRoute(
        method="POST",
        path=re.compile(r"/api/v1/attachments/[^/]+/[^/]+/upload/?"),
        max_bytes=UPLOAD_MAX_BYTES,
    ),
    # upload_skill, cowork/api/v1/endpoints/skills.py
    UploadRoute(
        method="POST",
        path=re.compile(r"/api/v1/skills/upload/?"),
        max_bytes=SKILL_UPLOAD_MAX_BYTES,
    ),
    # upload_comment_image, cowork/api/v1/endpoints/artifact_comment_images.py
    UploadRoute(
        method="POST",
        path=re.compile(r"/api/v1/artifacts/workspace/[^/]+/[^/]+/comment-images/?"),
        max_bytes=COMMENT_IMAGE_UPLOAD_MAX_BYTES,
    ),
)


@dataclass(frozen=True)
class BodyLimit:
    """The largest body one request may send, and what its refusal calls it."""

    max_bytes: int
    noun: Literal["upload", "request"]

    def refusal(self) -> str:
        """The 413's detail: one sentence the app shows as it is."""
        return f"This {self.noun} is larger than the {self.max_bytes // (1024 * 1024)} MB limit."


def body_limit_for(*, method: str, path: str) -> BodyLimit:
    """The cap on a request's body: its upload route's, or the default."""
    for route in UPLOAD_ROUTES:
        if route.method == method and route.path.fullmatch(path):
            return BodyLimit(max_bytes=route.max_bytes, noun="upload")
    return BodyLimit(max_bytes=DEFAULT_BODY_MAX_BYTES, noun="request")


# Starlette accepts at most 1,000 file parts. With a 4 KiB spool per part,
# their combined in-memory file data stays below 4 MiB.
_FILE_SPOOL_BYTES = 4 * 1024
_FORM_METADATA_BYTES = 1024 * 1024
_FORM_METADATA_REFUSAL = "The upload's form fields and headers exceed the 1 MiB limit."
_CHUNK_BYTES = 64 * 1024
_CHECKED_FORM = "cowork.checked_upload_form"


async def _close_spools(spools: list[BinaryIO]) -> None:
    remaining = [spool for spool in spools if not spool.closed]
    if not remaining:
        return

    def close_all() -> None:
        with ExitStack() as cleanup:
            for spool in remaining:
                cleanup.callback(spool.close)

    # A cancelled upload still owns its temporary files. A batch of disk
    # closes runs together on a worker, including when one close raises.
    with CancelScope(shield=True):
        await run_to_completion(run_in_threadpool(close_all))


class _UploadParser(MultiPartParser):
    spool_max_size = _FILE_SPOOL_BYTES

    def __init__(self, headers: Headers, stream: AsyncGenerator[bytes, None]) -> None:
        super().__init__(headers, stream, max_files=1000)
        self.metadata_bytes = 0
        self.spools: list[BinaryIO] = []

    def _count_metadata(self, size: int) -> None:
        self.metadata_bytes += size
        if self.metadata_bytes > _FORM_METADATA_BYTES:
            raise HTTPException(413, detail=_FORM_METADATA_REFUSAL)

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._count_metadata(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._count_metadata(end - start)
        super().on_header_value(data, start, end)

    def on_header_end(self) -> None:
        # Include the delimiters of short or empty headers in the aggregate.
        self._count_metadata(3)
        super().on_header_end()

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is None:
            self._count_metadata(end - start)
        super().on_part_data(data, start, end)

    def on_headers_finished(self) -> None:
        super().on_headers_finished()
        # Starlette normally closes all accumulated files synchronously for
        # some parser errors. Give their cleanup to the request's worker.
        self.spools.extend(self._files_to_close_on_error)
        self._files_to_close_on_error.clear()

    async def close_files(self) -> None:
        # Include a spool allocated by Starlette during an unfinished callback.
        await _close_spools([*self.spools, *self._files_to_close_on_error])


class UploadFormRoute(APIRoute):
    """Give FastAPI the already parsed hosted upload when it asks for the form."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            if _CHECKED_FORM in request.scope:
                request._form = request.scope[_CHECKED_FORM]
            return await handler(request)

        return handle


def _replay_message(message: Message, receive: Receive) -> Receive:
    pending: Message | None = message

    async def replay() -> Message:
        nonlocal pending
        if pending is None:
            return await receive()
        first, pending = pending, None
        return first

    return replay


async def _upload_chunks(request: Request) -> AsyncGenerator[bytes, None]:
    async for body in request.stream():
        # Bound the data Starlette queues for spool writes in a single parse step.
        for offset in range(0, len(body), _CHUNK_BYTES):
            yield body[offset : offset + _CHUNK_BYTES]


def _reads_limited_stream(scope: Scope) -> bool:
    # These handlers read Request.stream() under a smaller limit, before
    # performing their write or forwarding the request upstream. Preserve
    # their early refusals for chunked requests as well as declared bodies.
    path = get_route_path(scope)
    method = scope["method"]
    if method in {"GET", "POST"}:
        if path.startswith("/api/v1/coding/inference/") or re.fullmatch(
            r"/api/v1/coding/runtime/computers/[^/]+/runs/[^/]+/inference/.*", path
        ):
            return True
    return method == "POST" and (
        path == "/api/v1/browse/decisions" or re.fullmatch(r"/api/v1/docs/[^/]+/[^/]+/images", path) is not None
    )


async def _prepare_body(
    scope: Scope, receive: Receive, limit: BodyLimit, headers: Headers, files: AsyncExitStack
) -> Receive:
    content_type = headers.get("content-type", "").partition(";")[0].strip().lower()
    urlencoded_upload = limit.noun == "upload" and content_type == "application/x-www-form-urlencoded"
    received = 0

    async def counted_receive() -> Message:
        nonlocal received
        message = await receive()
        if message["type"] != "http.request":
            return message
        received += len(message.get("body", b""))
        if received > limit.max_bytes:
            raise HTTPException(413, detail=limit.refusal())
        if urlencoded_upload and received > _FORM_METADATA_BYTES:
            raise HTTPException(413, detail=_FORM_METADATA_REFUSAL)
        return message

    if limit.noun == "upload" and content_type == "multipart/form-data":
        parser = _UploadParser(headers, _upload_chunks(Request(scope, counted_receive)))
        files.push_async_callback(parser.close_files)
        try:
            scope[_CHECKED_FORM] = await parser.parse()
            files.callback(scope.pop, _CHECKED_FORM)
        except MultiPartException as exc:
            raise HTTPException(400, detail=exc.message) from exc
        except (FormParserError, OSError) as exc:
            raise HTTPException(400, detail="There was an error parsing the body") from exc
        return _replay_message({"type": "http.request", "body": b""}, receive)

    # The HTTP server enforces a declared length. Keep counting actual data
    # as the route reads it, without pulling bytes ahead of its own checks.
    if limit.noun == "request" and ("content-length" in headers or _reads_limited_stream(scope)):
        return counted_receive

    async def read_part() -> Message:
        message = await counted_receive()
        if message["type"] == "http.disconnect":
            raise ClientDisconnect()
        return message

    message = await read_part()
    if not message.get("more_body", False):
        return _replay_message(message, receive)

    # A route can perform a write without ever requesting its body. Finish
    # counting before dispatch, then replay in bounded chunks for consumers.
    spool = SpooledTemporaryFile(max_size=_CHUNK_BYTES)
    files.push_async_callback(_close_spools, [spool])
    body = UploadFile(spool)
    while True:
        chunk = message.get("body", b"")
        for offset in range(0, len(chunk), _CHUNK_BYTES):
            await body.write(chunk[offset : offset + _CHUNK_BYTES])
        if not message.get("more_body", False):
            break
        message = await read_part()
    await body.seek(0)
    remaining = received

    async def replay() -> Message:
        nonlocal remaining
        if spool.closed:
            return await receive()
        data = await body.read(_CHUNK_BYTES)
        remaining -= len(data)
        if not remaining:
            await body.close()
        return {"type": "http.request", "body": data, "more_body": remaining > 0}

    return replay


class BodyLimitMiddleware:
    """Reject oversized declarations and check unknown lengths before bodyless actions."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        limit = body_limit_for(method=scope["method"], path=get_route_path(scope))
        async with AsyncExitStack() as files:
            try:
                declared = headers.get("content-length")
                if declared is not None:
                    if not _CONTENT_LENGTH.fullmatch(declared):
                        raise HTTPException(400, detail="The request's Content-Length header is not a byte count.")
                    if int(declared) > limit.max_bytes:
                        raise HTTPException(413, detail=limit.refusal())
                replay = await _prepare_body(scope, receive, limit, headers, files)
            except HTTPException as exc:
                await JSONResponse({"detail": exc.detail}, status_code=exc.status_code)(scope, receive, send)
                return
            except ClientDisconnect:
                await Response(status_code=status.HTTP_400_BAD_REQUEST)(scope, receive, send)
                return
            await self.app(scope, replay, send)
