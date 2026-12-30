"""Small multipart fixtures for the hosted parser's memory and cleanup rules."""

import asyncio
from contextlib import AsyncExitStack
from io import BytesIO

import httpx
import pytest
from fastapi import APIRouter, FastAPI, File, Request, UploadFile
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from cowork.api import body_limits
from cowork.api.body_limits import BodyLimit, BodyLimitMiddleware, UploadFormRoute


def test_hosted_file_spools_preserve_multiple_fields_and_their_contents():
    payload = "notes" * 820  # 4,100 bytes. Cross the deployed spool threshold.
    exact = "a" * 4096
    router = APIRouter(route_class=UploadFormRoute)
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware)
    uploads = []

    @router.post("/api/v1/projects/example/files/upload")
    async def accept(files: list[UploadFile] = File(...)):
        uploads.extend(files)
        return [
            [file.filename, file.content_type, file.file._rolled, (await file.read()).decode()]
            for file in files
        ]

    app.include_router(router)
    response = TestClient(app).post(
        "/api/v1/projects/example/files/upload",
        files=[
            ("files", ("first.txt", payload.encode(), "text/plain")),
            ("files", ("second.txt", exact.encode(), "text/plain")),
        ],
    )

    assert response.status_code == 200, response.text
    assert response.json() == [
        ["first.txt", "text/plain", True, payload],
        ["second.txt", "text/plain", False, exact],
    ]
    assert all(file.file.closed for file in uploads)

    async def empty_stream():
        yield b""

    parser = body_limits._UploadParser(Headers(), empty_stream())
    assert parser.max_files * parser.spool_max_size <= 4 * 1024 * 1024


def test_form_text_and_headers_share_one_budget(monkeypatch):
    async def stream():
        yield b""

    monkeypatch.setattr(body_limits, "_FORM_METADATA_BYTES", 12)
    parser = body_limits._UploadParser(Headers(), stream())
    parser.on_header_field(b"name", 0, 4)
    parser.on_header_value(b"tag", 0, 3)
    parser.on_header_end()
    parser.on_part_data(b"ok", 0, 2)
    with pytest.raises(HTTPException) as refusal:
        parser.on_part_data(b".", 0, 1)

    assert refusal.value.status_code == 413


def test_parser_setup_errors_return_bad_request(monkeypatch):
    async def invalid_form(self):
        raise body_limits.FormParserError("Invalid form")

    monkeypatch.setattr(body_limits._UploadParser, "parse", invalid_form)
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware)
    response = TestClient(app).post("/api/v1/files", files={"file": ("note.txt", b"notes")})

    assert response.status_code == 400


@pytest.mark.parametrize("disconnect", [True, False], ids=["disconnected", "over-limit"])
async def test_an_interrupted_form_closes_its_partial_file(monkeypatch, disconnect):
    headers = Headers({"content-type": "multipart/form-data; boundary=form"})
    prefix = b'--form\r\nContent-Disposition: form-data; name="file"; filename="note.txt"\r\n\r\nnote'
    messages = iter([
        {"type": "http.request", "body": prefix, "more_body": True},
        {"type": "http.disconnect"} if disconnect else {"type": "http.request", "body": b"s"},
    ])
    spools = []
    original_close = body_limits._UploadParser.close_files

    async def record_close(parser):
        spools.extend(parser.spools)
        await original_close(parser)

    monkeypatch.setattr(body_limits._UploadParser, "close_files", record_close)

    async def receive():
        return next(messages)

    with pytest.raises(ClientDisconnect if disconnect else HTTPException) as error:
        async with AsyncExitStack() as files:
            await body_limits._prepare_body(
                {"type": "http", "headers": headers.raw}, receive, BodyLimit(len(prefix), "upload"), headers, files,
            )

    if not disconnect:
        assert error.value.status_code == 413
    assert len(spools) == 1
    assert spools[0].closed


async def test_cancellation_waits_for_spool_cleanup(monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    spool = BytesIO()

    async def wait_for_worker(close):
        started.set()
        await release.wait()
        close()

    monkeypatch.setattr(body_limits, "run_in_threadpool", wait_for_worker)
    closing = asyncio.create_task(body_limits._close_spools([spool]))
    await started.wait()
    closing.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert spool.closed


async def _chunks(*parts):
    for part in parts:
        yield part


async def test_body_is_checked_before_an_action_that_does_not_read_it(monkeypatch):
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware)
    monkeypatch.setattr(body_limits, "DEFAULT_BODY_MAX_BYTES", 4)
    actions = []

    @app.post("/pause")
    def pause():
        actions.append("paused")
        return {"ok": True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/pause")).status_code == 200
        assert (await client.post("/pause", content=_chunks(b"no", b"te"))).status_code == 200
        response = await client.post("/pause", content=_chunks(b"no", b"tes"))

    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert actions == ["paused", "paused"]


async def test_a_chunked_body_is_replayed_in_full_to_a_consumer(monkeypatch):
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware)
    monkeypatch.setattr(body_limits, "_CHUNK_BYTES", 4)

    @app.post("/echo")
    async def echo(request: Request):
        return (await request.body()).decode()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=_chunks(b"meet", b"ing ", b"notes"))

    assert "content-length" not in response.request.headers
    assert response.status_code == 200
    assert response.json() == "meeting notes"


@pytest.mark.parametrize(
    ("path", "headers"),
    [
        ("/api/v1/browse/decisions", Headers()),
        ("/api/v1/docs/example/notes/images", Headers()),
        ("/api/v1/coding/inference/responses", Headers()),
        ("/api/v1/coding/runtime/computers/example/runs/sample/inference/responses", Headers()),
        ("/with-length", Headers({"content-length": "4"})),
    ],
)
async def test_a_declared_body_or_a_routes_own_reader_can_consume_at_its_own_pace(path, headers):
    reads = []
    messages = iter([
        {"type": "http.request", "body": b"no", "more_body": True},
        {"type": "http.request", "body": b"te"},
        {"type": "http.disconnect"},
    ])

    async def receive():
        reads.append(True)
        return next(messages)

    scope = {"type": "http", "method": "POST", "path": path, "headers": headers.raw}
    async with AsyncExitStack() as files:
        stream = await body_limits._prepare_body(scope, receive, BodyLimit(4, "request"), headers, files)
        assert not reads
        assert (await stream())["body"] == b"no"
        assert len(reads) == 1
        assert (await stream())["body"] == b"te"
        assert (await stream())["type"] == "http.disconnect"
