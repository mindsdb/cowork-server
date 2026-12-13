"""Forward Claude Code requests to the deployment's MindsHub Messages API."""

from __future__ import annotations

import json
import re
import threading
import zlib
from collections import OrderedDict
from collections.abc import AsyncIterator
from uuid import uuid4

import httpx
from fastapi import Request
from starlette.responses import JSONResponse, Response

from cowork.coding.inference_proxy import _inference_client, _UpstreamStreamingResponse
from cowork.common.settings.app_settings import caller_inference_origin

_PATHS = {"v1/messages", "v1/messages/count_tokens"}
_REQUEST_HEADERS = {b"content-type", b"content-encoding", b"accept", b"user-agent", b"x-app"}
_HOP_BY_HOP = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"proxy-connection", b"te", b"trailer", b"transfer-encoding", b"upgrade",
}
_MODEL_CAPACITY = 4096
_models: OrderedDict[tuple[str, str], str] = OrderedDict()
_models_lock = threading.Lock()
# A message_start contains the model and an empty content list. Stop looking
# after this much metadata, including for a peer that never terminates a frame.
_MAX_METADATA = 256 * 1024
_JSON = json.JSONDecoder()
_JSON_SPACE = re.compile(r"[ \t\n\r]*")


def served_model(*, request_id: str, task_id: str | None = None) -> str | None:
    """Resolve a gateway request ID. A repeated ID needs its saved task to disambiguate."""
    with _models_lock:
        if task_id is not None:
            return _models.get((task_id, request_id))
        matches = (model for (_, key), model in _models.items() if key == request_id)
        first = next(matches, None)
        return first if next(matches, None) is None else None


def anthropic_error(status: int, kind: str, message: str) -> JSONResponse:
    request_id = str(uuid4())
    return JSONResponse(
        {"type": "error", "error": {"type": kind, "message": message}, "request_id": request_id},
        status_code=status, headers={"request-id": request_id},
    )


def _remember(task_id: str, request_id: str, model: object) -> bool:
    if not isinstance(model, str) or not 0 < len(model) <= 512 or len(request_id) > 256:
        return False
    key = (task_id, request_id)
    with _models_lock:
        _models[key] = model
        _models.move_to_end(key)
        if len(_models) > _MODEL_CAPACITY:
            _models.popitem(last=False)
    return True


def _model_in(payload: bytes | bytearray, *, streaming: bool) -> object:
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    if streaming:
        if data.get("type") != "message_start":
            return None
        data = data.get("message")
    elif data.get("type") != "message":
        return None
    return data.get("model") if isinstance(data, dict) else None


def _model_in_prefix(prefix: bytes | bytearray) -> object:
    """The first top-level "model" of a JSON message whose body passed the window.

    Walk the object's members in order, and stop at the first one the prefix
    cuts off, so a "model" nested in the content never counts.
    """
    text = prefix.decode("utf-8", errors="replace")
    index = _JSON_SPACE.match(text).end()
    if not text.startswith("{", index):
        return None
    index += 1
    try:
        while True:
            key, index = _JSON.raw_decode(text, _JSON_SPACE.match(text, index).end())
            index = _JSON_SPACE.match(text, index).end()
            if not isinstance(key, str) or not text.startswith(":", index):
                return None
            value, index = _JSON.raw_decode(text, _JSON_SPACE.match(text, index + 1).end())
            if key == "model":
                return value
            if key == "type" and value != "message":
                return None
            index = _JSON_SPACE.match(text, index).end()
            if not text.startswith(",", index):
                return None
            index += 1
    except (ValueError, RecursionError):
        return None


class _ModelObserver:
    """Read a bounded prefix without holding up or changing the outgoing bytes."""

    def __init__(self, upstream: httpx.Response, task_id: str, request_id: str) -> None:
        self.task_id = task_id
        self.request_id = request_id
        media_type = upstream.headers.get("content-type", "").partition(";")[0].strip().lower()
        self.streaming = media_type == "text/event-stream"
        self.remaining = _MAX_METADATA if media_type in {"text/event-stream", "application/json"} else 0
        self.buffer = bytearray()
        self.previous_cr = False
        self.decoder = None
        encoding = upstream.headers.get("content-encoding", "identity").lower()
        if encoding in {"gzip", "deflate"} and not upstream.is_stream_consumed:
            window = zlib.MAX_WBITS + 16 if encoding == "gzip" else zlib.MAX_WBITS
            self.decoder = zlib.decompressobj(window)
        elif encoding not in {"identity", "gzip", "deflate"}:
            self.remaining = 0

    def feed(self, chunk: bytes) -> None:
        if not self.remaining or not chunk:
            return
        if self.decoder is not None:
            try:
                chunk = self.decoder.decompress(chunk, self.remaining)
            except zlib.error:
                self.remaining = 0
                return
            if not chunk:
                return
        chunk = chunk[:self.remaining]
        self.remaining -= len(chunk)
        if not self.streaming:
            self.buffer.extend(chunk)
            return
        # SSE allows CRLF, CR and LF. A CRLF may straddle two network reads.
        if self.previous_cr and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        self.previous_cr = chunk.endswith(b"\r")
        start = max(0, len(self.buffer) - 1)
        self.buffer.extend(chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
        frame_start = 0
        while (end := self.buffer.find(b"\n\n", start)) >= 0:
            frame = self.buffer[frame_start:end]
            frame_start = start = end + 2
            payload = b"\n".join(
                line[5:].removeprefix(b" ") for line in frame.split(b"\n") if line.startswith(b"data:")
            )
            if payload and _remember(self.task_id, self.request_id, _model_in(payload, streaming=True)):
                self.remaining = 0
                self.buffer.clear()
                return
        if frame_start:
            del self.buffer[:frame_start]

    def finish(self) -> None:
        if self.streaming or not self.buffer:
            return
        # A reply larger than the window still names its model near the start.
        model = _model_in(self.buffer, streaming=False) if self.remaining else _model_in_prefix(self.buffer)
        _remember(self.task_id, self.request_id, model)


class _AnthropicResponse(_UpstreamStreamingResponse):
    """Use the inference client's disconnect-safe close with raw end-to-end headers and bytes."""

    def __init__(self, upstream: httpx.Response, *, task_id: str, observe_model: bool) -> None:
        super().__init__(upstream)
        connection_headers = {
            token.strip().lower() for name, value in upstream.headers.raw
            if name.lower() == b"connection" for token in value.split(b",")
        }
        excluded = _HOP_BY_HOP | connection_headers
        self.raw_headers = [(k.lower(), v) for k, v in upstream.headers.raw if k.lower() not in excluded]
        request_id = self.headers.get("request-id") or self.headers.get("x-request-id") or str(uuid4())
        if not self.headers.get("request-id"):
            self.headers["request-id"] = request_id
        observer = _ModelObserver(upstream, task_id, request_id) if observe_model and upstream.is_success else None
        self.body_iterator = self._forward(upstream, observer)

    @staticmethod
    async def _forward(upstream: httpx.Response, observer: _ModelObserver | None) -> AsyncIterator[bytes]:
        if upstream.is_stream_consumed:
            # A custom transport may supply a response already read into memory.
            if observer is not None:
                observer.feed(upstream.content)
            yield upstream.content
        else:
            async for chunk in upstream.aiter_raw():
                if observer is not None:
                    observer.feed(chunk)
                yield chunk
        if observer is not None:
            observer.finish()


async def forward_anthropic(*, request: Request, body: bytes, path: str, credential: str, task_id: str) -> Response:
    """Send one request to the fixed gateway, returning its status and body even on errors.

    Langfuse groups the turns by the saved Code task or the hosted Factory session named by ``task_id``.
    """
    if path not in _PATHS:
        return anthropic_error(404, "not_found_error", "Unknown Messages API path")
    headers = [
        (name, value) for name, value in request.headers.raw
        if name.lower() in _REQUEST_HEADERS or name.lower().startswith(b"anthropic-")
    ]
    headers.extend([
        (b"authorization", f"Bearer {credential}".encode("ascii")),
        (b"langfuse-session-id", task_id.encode("ascii")),
        (b"accept-encoding", b"identity"),
    ])
    # The caller's credential goes only to the origin that minted it: a desktop
    # app's launch origin, otherwise this deployment's own MindsHub host.
    host = caller_inference_origin().rstrip("/")
    url = httpx.URL(f"{host}/{path}").copy_with(query=request.scope.get("query_string") or None)
    # Construct the request directly so cookies cached by another request never
    # accompany this caller's credential. Redirects also stay with the caller.
    outgoing = httpx.Request("POST", url, headers=headers, content=body)
    try:
        upstream = await _inference_client().send(outgoing, stream=True, follow_redirects=False)
    except httpx.HTTPError:
        return anthropic_error(502, "api_error", "MindsHub inference is unavailable")
    response = _AnthropicResponse(upstream, task_id=task_id, observe_model=path == "v1/messages")
    if "x-request-id" in response.headers:
        request.state.preserve_upstream_request_id = True
    return response
