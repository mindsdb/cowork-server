"""Forward Claude Code requests to the deployment's MindsHub Messages API."""

from __future__ import annotations

import json
import re
import threading
import zlib
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import NamedTuple
from uuid import uuid4

import httpx
from fastapi import Request
from pydantic import BaseModel, Field, ValidationError
from starlette.responses import JSONResponse, Response

from cowork.coding.inference_proxy import _inference_client, _UpstreamStreamingResponse
from cowork.common.claude_identifiers import model_identifier
from cowork.common.settings.app_settings import caller_inference_origin

# Anthropic's Messages request limit applies to the forwarded body and to its decoded model projection.
MAX_MESSAGES_BODY_BYTES = 32 * 1024 * 1024


class _MessagesRequest(BaseModel):
    """The sole request field retained for metering. All other members are ignored."""

    model: str = Field(strict=True)


class ProxyModels(NamedTuple):
    served: str
    requested: str | None


def request_model(body: bytes, encoding: str = "identity") -> str | None:
    """Read only the wire alias. A malformed, unsupported or oversized encoding leaves it unknown."""
    if len(body) > MAX_MESSAGES_BODY_BYTES:
        return None
    encoding = encoding.strip().lower()
    try:
        if encoding in {"gzip", "deflate"}:
            window = zlib.MAX_WBITS + 16 if encoding == "gzip" else zlib.MAX_WBITS
            decoder = zlib.decompressobj(window)
            body = decoder.decompress(body, MAX_MESSAGES_BODY_BYTES + 1)
            if not decoder.eof or decoder.unused_data or len(body) > MAX_MESSAGES_BODY_BYTES:
                return None
        elif encoding != "identity":
            return None
        return model_identifier(_MessagesRequest.model_validate_json(body).model)
    except (ValidationError, zlib.error):
        return None


_PATHS = {"v1/messages", "v1/messages/count_tokens"}
_REQUEST_HEADERS = {b"content-type", b"content-encoding", b"accept", b"user-agent", b"x-app"}
_HOP_BY_HOP = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"proxy-connection", b"te", b"trailer", b"transfer-encoding", b"upgrade",
}
_MODEL_CAPACITY = 4096
_models: OrderedDict[tuple[str | None, str, str], ProxyModels] = OrderedDict()
_models_lock = threading.Lock()
# A message_start contains the model and an empty content list. Stop looking
# after this much metadata, including for a peer that never terminates a frame.
_MAX_METADATA = 256 * 1024
_JSON = json.JSONDecoder()
_JSON_SPACE = re.compile(r"[ \t\n\r]*")


def response_models(*, request_id: str, task_id: str | None = None, store: str | None = None) -> ProxyModels | None:
    """Resolve a gateway request ID. A repeated ID needs its saved task to disambiguate."""
    with _models_lock:
        if task_id is not None:
            return _models.get((store, task_id, request_id))
        matches = (model for (db, _, key), model in _models.items() if db == store and key == request_id)
        first = next(matches, None)
        return first if next(matches, None) is None else None


def served_model(*, request_id: str, task_id: str | None = None, store: str | None = None) -> str | None:
    models = response_models(request_id=request_id, task_id=task_id, store=store)
    return models.served if models else None


def anthropic_error(status: int, kind: str, message: str) -> JSONResponse:
    request_id = str(uuid4())
    return JSONResponse(
        {"type": "error", "error": {"type": kind, "message": message}, "request_id": request_id},
        status_code=status, headers={"request-id": request_id},
    )


def _remember(
    task_id: str, request_id: str, model: object, *, store: str | None = None, requested_model: str | None = None,
) -> bool:
    served = model_identifier(model)
    if served is None or len(request_id) > 256:
        return False
    key = (store, task_id, request_id)
    with _models_lock:
        _models[key] = ProxyModels(served=served, requested=model_identifier(requested_model))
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
    model = None
    is_message = False
    try:
        while True:
            key, index = _JSON.raw_decode(text, _JSON_SPACE.match(text, index).end())
            index = _JSON_SPACE.match(text, index).end()
            if not isinstance(key, str) or not text.startswith(":", index):
                return None
            value, index = _JSON.raw_decode(text, _JSON_SPACE.match(text, index + 1).end())
            if key == "model":
                model = value
            elif key == "type":
                if value != "message":
                    return None
                is_message = True
            if is_message and model is not None:
                return model
            index = _JSON_SPACE.match(text, index).end()
            if not text.startswith(",", index):
                return None
            index += 1
    except (ValueError, RecursionError):
        return None


class _ModelObserver:
    """Read a bounded prefix without holding up or changing the outgoing bytes."""

    def __init__(self, upstream: httpx.Response, task_id: str, request_id: str, store: str | None,
                 requested_model: str | None = None) -> None:
        self.requested_model = requested_model
        self.store = store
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
            if payload and _remember(self.task_id, self.request_id, _model_in(payload, streaming=True),
                                     store=self.store, requested_model=self.requested_model):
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
        _remember(self.task_id, self.request_id, model, store=self.store, requested_model=self.requested_model)


class _AnthropicResponse(_UpstreamStreamingResponse):
    """Use the inference client's disconnect-safe close with raw end-to-end headers and bytes."""

    def __init__(self, upstream: httpx.Response, *, task_id: str, observe_model: bool, store: str | None,
                 requested_model: str | None) -> None:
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
        observer = None
        if observe_model and upstream.is_success:
            observer = _ModelObserver(upstream, task_id, request_id, store, requested_model)
        self.body_iterator = self._forward(upstream, observer)

    @staticmethod
    async def _forward(upstream: httpx.Response, observer: _ModelObserver | None) -> AsyncIterator[bytes]:
        if upstream.is_stream_consumed:
            # A custom transport may supply a response already read into memory.
            if observer is not None:
                observer.feed(upstream.content)
                observer.finish()
            yield upstream.content
            return
        last_chunk = None
        observing_json = observer is not None and not observer.streaming and observer.remaining > 0
        async for chunk in upstream.aiter_raw():
            if not chunk:
                continue
            if observer is not None:
                observer.feed(chunk)
                if observing_json and not observer.remaining:
                    # The bounded prefix is complete even if the upstream keeps sending bytes.
                    observer.finish()
                    observer = None
                    observing_json = False
                    if last_chunk is not None:
                        yield last_chunk
                        last_chunk = None
            if observing_json:
                # A client with Content-Length can finish before our iterator is exhausted.
                # Hold one JSON chunk so the model is visible before it receives the final bytes.
                if last_chunk is not None:
                    yield last_chunk
                last_chunk = chunk
            else:
                yield chunk
        if observer is not None:
            observer.finish()
        if last_chunk is not None:
            yield last_chunk


async def forward_anthropic(
    *, request: Request, body: bytes, path: str, credential: str, task_id: str, store: str | None = None,
    requested_model: str | None = None, usage_session_id: str | None = None,
) -> Response:
    """Send one request to the fixed gateway, returning its status and body even on errors.

    Langfuse groups hosted usage by the payer period and standalone usage by the saved Code task.
    """
    if path not in _PATHS:
        return anthropic_error(404, "not_found_error", "Unknown Messages API path")
    headers = [
        (name, value) for name, value in request.headers.raw
        if name.lower() in _REQUEST_HEADERS or name.lower().startswith(b"anthropic-")
    ]
    headers.extend([
        (b"authorization", f"Bearer {credential}".encode("ascii")),
        (b"langfuse-session-id", (usage_session_id or task_id).encode("ascii")),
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
    response = _AnthropicResponse(upstream, task_id=task_id, observe_model=path == "v1/messages",
                                  store=store, requested_model=requested_model)
    if "x-request-id" in response.headers:
        request.state.preserve_upstream_request_id = True
    return response
