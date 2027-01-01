from __future__ import annotations

import asyncio
import gzip
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest
from starlette.requests import Request
from starlette.responses import StreamingResponse

from cowork.coding import anthropic_proxy as proxy

pytestmark = pytest.mark.asyncio


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@asynccontextmanager
async def gateway(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]):
    monkeypatch.setattr(proxy, "caller_inference_origin", lambda: "https://gateway.test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        client.cookies.set("other-session", "unrelated", domain="gateway.test")
        monkeypatch.setattr(proxy, "_inference_client", lambda: client)
        yield


async def forward(*, path: str = "v1/messages", headers: list[tuple[bytes, bytes]] | None = None):
    async def receive():
        return {"type": "http.request", "body": b'{"model":"requested-alias"}'}

    request = Request(
        {"type": "http", "method": "POST", "path": "/", "query_string": b"beta=true&opt=a%2Fb", "headers": headers or []},
        receive=receive,
    )
    return await proxy.forward_anthropic(
        request=request, path=path, body=await request.body(), credential="fixture-account", task_id="task-1",
    )


@pytest.mark.parametrize("path", ["v1/messages", "v1/messages/count_tokens"])
async def test_429_passes_through_once_with_end_to_end_headers(monkeypatch, caplog, path):
    calls = []
    caplog.set_level(logging.DEBUG)
    error_body = b'{"type":"error", "error":{"message":"allowance spent"}}'

    def handler(request):
        calls.append(request)
        return httpx.Response(429, stream=Chunks(error_body), headers=[
            ("Connection", "keep-alive, x-hop"), ("x-hop", "private"), ("retry-after", "3600"),
            ("x-should-retry", "false"), ("x-request-id", "upstream-id"), ("x-extra", "one"), ("x-extra", "two"),
        ])

    async with gateway(monkeypatch, handler):
        response = await forward(path=path, headers=[
            (b"authorization", b"Bearer fixture-session"), (b"x-api-key", b"fixture-session"),
            (b"content-type", b"application/json"), (b"user-agent", b"claude-code"), (b"x-app", b"cli"),
            (b"anthropic-version", b"future-version"), (b"anthropic-new-header", b"one"),
            (b"anthropic-new-header", b"two"), (b"cookie", b"unrelated"), (b"langfuse-session-id", b"untrusted"),
        ])
        assert isinstance(response, StreamingResponse)
        assert b"".join([chunk async for chunk in response.body_iterator]) == error_body
    assert len(calls) == 1
    request = calls[0]
    assert str(request.url) == f"https://gateway.test/{path}?beta=true&opt=a%2Fb"
    assert request.content == b'{"model":"requested-alias"}'
    assert request.headers["authorization"] == "Bearer fixture-account"
    assert request.headers["langfuse-session-id"] == "task-1"
    assert "x-api-key" not in request.headers and "cookie" not in request.headers
    assert request.headers["user-agent"] == "claude-code"
    assert request.headers["x-app"] == "cli"
    assert request.headers["anthropic-version"] == "future-version"
    assert request.headers.get_list("anthropic-new-header") == ["one", "two"]
    assert response.status_code == 429
    assert response.headers["x-should-retry"] == "false"
    assert response.headers["retry-after"] == "3600"
    assert response.headers["x-request-id"] == response.headers["request-id"] == "upstream-id"
    assert response.headers.getlist("x-extra") == ["one", "two"]
    assert "connection" not in response.headers and "x-hop" not in response.headers
    assert all("fixture-account" not in rec.getMessage() and "fixture-session" not in rec.getMessage() for rec in caplog.records)


async def test_stream_records_only_the_reported_model_without_delaying_delivery(monkeypatch):
    chunks = (b": ping\r", b"\n\r\nevent: message_start\r\ndata: {\r\n",
              b'data: "type":"message_start","message":{"model":"served-model"}}\r', b"\n\r", b'\ndata: more\n\n')
    stream = Chunks(*chunks)
    async with gateway(monkeypatch, lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)):
        response = await forward()
        request_id = response.headers["request-id"]
        it = response.body_iterator
        assert await anext(it) == chunks[0]
        assert proxy.served_model(task_id="task-1", request_id=request_id) is None
        for expected in chunks[1:]:
            assert await anext(it) == expected
        with pytest.raises(StopAsyncIteration):
            await anext(it)
    assert proxy.served_model(task_id="task-1", request_id=request_id) == "served-model"
    assert proxy.served_model(request_id=request_id) == "served-model"
    assert proxy.served_model(task_id="other-task", request_id=request_id) is None
    proxy._remember("other-task", request_id, "another-model")
    assert proxy.served_model(request_id=request_id) is None
    assert stream.closed


async def test_preserves_compressed_bytes_and_headers_and_keeps_upstream_request_id(monkeypatch):
    body = gzip.compress(b'data: {"type":"message_start","message":{"model":"served-compressed"}}\n\n')
    upstream = httpx.Response(200, stream=Chunks(body[:5], body[5:]), headers={
        "content-type": "text/event-stream", "content-encoding": "gzip", "content-length": str(len(body)),
        "request-id": "anthropic-id", "x-request-id": "gateway-id",
    })
    async with gateway(monkeypatch, lambda _: upstream):
        response = await forward()
        assert b"".join([chunk async for chunk in response.body_iterator]) == body
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["content-length"] == str(len(body))
    assert response.headers["request-id"] == "anthropic-id"
    assert proxy.served_model(task_id="task-1", request_id="anthropic-id") == "served-compressed"


async def test_successful_json_messages_and_bounded_task_lookup(monkeypatch):
    monkeypatch.setattr(proxy, "_MODEL_CAPACITY", 2)
    monkeypatch.setattr(proxy, "_models", proxy.OrderedDict())
    def handler(_):
        return httpx.Response(200, json={"type": "message", "model": "served-json"})

    ids = []
    async with gateway(monkeypatch, handler):
        for _ in range(3):
            response = await forward()
            ids.append(response.headers["request-id"])
            assert json.loads(b"".join([chunk async for chunk in response.body_iterator]))["model"] == "served-json"
    assert proxy.served_model(task_id="task-1", request_id=ids[0]) is None
    assert [proxy.served_model(task_id="task-1", request_id=i) for i in ids[1:]] == ["served-json", "served-json"]


async def test_a_json_reply_past_the_window_still_records_its_top_level_model(monkeypatch):
    filler = "x" * (proxy._MAX_METADATA + 1024)
    replies = iter([
        {"id": "msg_1", "type": "message", "role": "assistant", "model": "served-large",
         "content": [{"type": "text", "text": filler}]},
        # The top-level model sits past the window, behind a nested one that must not count.
        {"type": "message", "content": [{"type": "tool_use", "input": {"model": "nested"}},
                                        {"type": "text", "text": filler}], "model": "late"},
        {"model": "invalid", "type": "error", "description": filler},
    ])
    ids = []
    async with gateway(monkeypatch, lambda _: httpx.Response(200, json=next(replies))):
        for _ in range(3):
            response = await forward()
            ids.append(response.headers["request-id"])
            assert len(b"".join([chunk async for chunk in response.body_iterator])) > proxy._MAX_METADATA
    assert proxy.served_model(task_id="task-1", request_id=ids[0]) == "served-large"
    assert proxy.served_model(task_id="task-1", request_id=ids[1]) is None
    assert proxy.served_model(task_id="task-1", request_id=ids[2]) is None


@pytest.mark.parametrize("buffered", [True, False])
async def test_json_model_is_available_as_soon_as_the_client_has_the_complete_body(monkeypatch, buffered):
    body = b'{"type":"message","model":"served-json"}'
    headers = {"content-type": "application/json", "content-length": str(len(body))}
    if buffered:
        upstream = httpx.Response(200, content=body, headers=headers)
    else:
        upstream = httpx.Response(200, stream=Chunks(body[:10], body[10:]), headers=headers)
    async with gateway(monkeypatch, lambda _: upstream):
        response = await forward()
        received = bytearray()
        async for chunk in response.body_iterator:
            received.extend(chunk)
            if len(received) == len(body):
                assert proxy.served_model(task_id="task-1", request_id=response.headers["request-id"]) == "served-json"
        assert received == body


async def test_json_past_the_observation_window_forwards_without_waiting_for_another_read(monkeypatch):
    monkeypatch.setattr(proxy, "_MAX_METADATA", 64)
    prefix = b'{"type":"message","model":"served","content":"' + b"x" * 64
    prefix_delivered = False

    class Reply(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield prefix
            assert prefix_delivered
            yield b'"}'

    async with gateway(monkeypatch, lambda _: httpx.Response(200, stream=Reply(), headers={"content-type": "application/json"})):
        response = await forward()
        stream = response.body_iterator
        assert await anext(stream) == prefix
        assert proxy.served_model(task_id="task-1", request_id=response.headers["request-id"]) == "served"
        prefix_delivered = True
        assert b"".join([chunk async for chunk in stream]) == b'"}'


@pytest.mark.parametrize("name", ["a multiline\nname", "free form text", "-invalid", "x" * 513, ""])
async def test_request_and_reply_models_use_the_same_identifier_rule(name):
    assert proxy.request_model(json.dumps({"model": name}).encode()) is None
    assert not proxy._remember("task", "invalid-reply", name)
    assert proxy._remember("task", "valid-reply", "claude-sonnet-5-5[1m]", requested_model=name)
    assert proxy.response_models(task_id="task", request_id="valid-reply") == ("claude-sonnet-5-5[1m]", None)


async def test_gateway_failure_returns_a_local_anthropic_error_and_never_follows_redirects(monkeypatch, caplog):
    calls = []
    caplog.set_level(logging.DEBUG)
    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(307, headers={"location": "https://different-host.test/"})
        raise httpx.ConnectError("could not connect", request=request)

    async with gateway(monkeypatch, handler):
        redirect = await forward()
        assert redirect.status_code == 307
        assert redirect.headers["location"] == "https://different-host.test/"
        assert len(calls) == 1
        unavailable = await forward()
    assert unavailable.status_code == 502
    assert json.loads(unavailable.body) == {
        "type": "error", "error": {"type": "api_error", "message": "MindsHub inference is unavailable"},
        "request_id": unavailable.headers["request-id"],
    }
    assert all("fixture-account" not in rec.getMessage() for rec in caplog.records)


async def test_unknown_path_does_not_reach_upstream(monkeypatch):
    async with gateway(monkeypatch, lambda _: pytest.fail("unexpected upstream request")):
        unknown = await forward(path="https://different-host.test/")
    assert unknown.status_code == 404


@pytest.mark.parametrize("disconnect_at", ["http.response.start", "http.response.body"])
async def test_downstream_disconnect_closes_the_connection(monkeypatch, disconnect_at):
    stream = Chunks(b"first", b"second")
    async with gateway(monkeypatch, lambda _: httpx.Response(200, stream=stream)):
        response = await forward()
        disconnected = asyncio.Event()
        async def receive():
            await disconnected.wait()
            return {"type": "http.disconnect"}
        async def send(message):
            if message["type"] == disconnect_at:
                disconnected.set()
                await asyncio.Event().wait()
        await asyncio.wait_for(response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send), timeout=2)
    assert stream.closed


async def test_a_desktop_launch_sends_the_callers_credential_to_the_launch_origin(monkeypatch, private_inference_launch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"type": "message", "model": "served-model"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(proxy, "_inference_client", lambda: client)
        response = await forward()
        assert response.status_code == 200
        assert b"".join([chunk async for chunk in response.body_iterator])
    assert len(calls) == 1
    assert str(calls[0].url) == f"{private_inference_launch}/v1/messages?beta=true&opt=a%2Fb"
    assert calls[0].headers["authorization"] == "Bearer fixture-account"
