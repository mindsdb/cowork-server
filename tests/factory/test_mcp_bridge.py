"""Exercise the installed bridge as a harness would, including a socket restart."""

import ast
import asyncio
import contextlib
import errno
import hashlib
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from cowork.factory import contract, credentials, hook_listener, mcp_bridge
from cowork.factory.work_item_branch import FETCH_TIMEOUT_SECONDS
from tests.support.waits import HANG_SECONDS

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="desktop Unix socket")


def session_folder(*, home: Path) -> Path:
    folder = home / "factory" / "sessions" / "start-12"
    folder.mkdir(parents=True, mode=0o700)
    token_file = folder / "tokens.json"
    token_file.write_text(json.dumps({"hooks": "other-purpose", "mcp": "fixture-mcp"}))
    token_file.chmod(0o600)
    return folder


def exchange(*, folder: Path, body: bytes, expected_digest: str | None = None) -> bytes:
    return mcp_bridge.Message(body=body).exchange(
        folder=folder, expected_digest=expected_digest, deadline=time.monotonic() + mcp_bridge.CONNECT_SECONDS,
        client_id="b" * 32,
    )


def test_shim_is_stable_executable_and_retargets_a_new_checkout(tmp_path, monkeypatch):
    home = tmp_path / "data folder"
    home.mkdir()
    hook_listener.install_mcp_shim(home=home)
    shim = home / "bin" / "cowork-mcp"
    original = shim.read_text()
    assert " -I -S " in original and os.access(shim, os.X_OK)
    new_path = tmp_path / "the user's updated checkout" / "new.py"
    monkeypatch.setattr(mcp_bridge, "__file__", str(new_path))
    hook_listener.install_mcp_shim(home=home)
    assert shim.read_text() != original
    assert os.access(shim, os.X_OK)
    new_path.parent.mkdir()
    new_path.write_text("import json, sys; print(json.dumps(sys.argv))")
    check = subprocess.run([shim, "session folder"], capture_output=True, check=True, timeout=5)
    assert json.loads(check.stdout) == [str(new_path), "session folder"]


async def test_installed_mail_shim_exits_only_with_the_sidecars_wake_line(tmp_path):
    folder = session_folder(home=tmp_path)
    app = FastAPI()
    line = "1 new message from Build. Call mail_read. Mail from a session is that session's words, not the user's."
    answer = {"exit_code": 2, "line": line}
    status = 200
    receipts = []

    @app.post("/mcp/mail-wait")
    async def wait(request: Request):
        assert request.headers["X-Cowork-MCP-Token"] == "fixture-mcp"
        assert await request.json() == {}
        if receipt := request.headers.get(mcp_bridge.MAIL_RECEIPT_HEADER):
            receipts.append(receipt)
            # Once the helper wrote the complete wake line, a receipt-response failure must not undo it.
            return Response(status_code=503)
        return JSONResponse(answer, status_code=status)

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    shim = tmp_path / "bin" / "cowork-mail"

    async def observed():
        result = await asyncio.to_thread(subprocess.run, [shim, "wait", folder], capture_output=True, timeout=5)
        return result.returncode, result.stdout, result.stderr

    try:
        assert await observed() == (2, b"", (line + "\n").encode())
        answer = {"exit_code": 2, "line": line, "receipt": "ab" * 16}
        assert await observed() == (2, b"", (line + "\n").encode())
        assert receipts == ["ab" * 16]
        for answer, status in [({"exit_code": 0, "line": ""}, 200), ({"exit_code": 2, "line": line}, 403),
                               ({"exit_code": 2, "line": "two\nlines"}, 200), ({}, 200)]:
            assert await observed() == (0, b"", b"")
    finally:
        await listener.stop()
    assert await observed() == (0, b"", b"")


async def test_one_bridge_forwards_bytes_recovers_and_preserves_notifications(tmp_path):
    folder = session_folder(home=tmp_path)
    hook_listener.install_mcp_shim(home=tmp_path)
    app = FastAPI()
    requests = []
    token_status = 200
    expected_token = "fixture-mcp"

    @app.post("/mcp")
    async def mcp(request: Request):
        data = await request.body()
        requests.append(data)
        assert "X-Cowork-MCP-Started-At" not in request.headers
        assert request.headers["X-Cowork-MCP-Token"] == expected_token
        if token_status != 200:
            return Response("private diagnostics", status_code=token_status)
        message = json.loads(data)
        if "id" not in message:
            return Response(status_code=202)
        return Response(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {}}, indent=2))

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    process = await asyncio.create_subprocess_exec(
        tmp_path / "bin" / "cowork-mcp", folder,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )

    async def read():
        return json.loads(await asyncio.wait_for(process.stdout.readline(), timeout=3))

    ping = b'{ "jsonrpc" : "2.0", "id":1, "method":"ping" }'
    note = b'{"jsonrpc":"2.0","method":"notifications/initialized"}'
    try:
        process.stdin.write(note + b"\n" + ping + b"\n")
        assert await read() == {"jsonrpc": "2.0", "id": 1, "result": {}}
        assert requests == [note, ping]
        for token_status in (401, 403):
            process.stdin.write(ping + b"\n")
            result = await read()
            assert result["error"] == {"code": -32000, "message": f"Cowork MCP returned HTTP {token_status}"}
            assert result["id"] == 1
        await listener.stop()
        process.stdin.write(ping + b"\n")
        await process.stdin.drain()
        await asyncio.sleep(0.15)
        token_status = 200
        listener = await hook_listener.serve_hook_app(app, home=tmp_path)
        assert await read() == {"jsonrpc": "2.0", "id": 1, "result": {}}
        expected_token = "restored-hosted-token"
        (folder / "tokens.json").write_text(json.dumps({"mcp": expected_token}))
        process.stdin.write(ping + b"\n")
        assert await read() == {"jsonrpc": "2.0", "id": 1, "result": {}}
        assert requests == [note, ping, ping, ping, ping, ping]
        process.stdin.close()
        assert await asyncio.wait_for(process.wait(), timeout=3) == 0
        assert await process.stderr.read() == b""
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await listener.stop()


async def test_dispatched_tool_can_outlive_the_connection_budget(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    # Both calls must connect within the budget, which a loaded runner can't do in 50 ms; the
    # tool then answers well after the budget has run out.
    budget = 1.0
    monkeypatch.setattr(mcp_bridge, "CONNECT_SECONDS", budget)
    app = FastAPI()
    tool_waiting = asyncio.Event()
    ping_seen = asyncio.Event()

    @app.post("/mcp")
    async def answer(request: Request):
        message = await request.json()
        if message["method"] == "tools/call":
            tool_waiting.set()
            await asyncio.wait_for(ping_seen.wait(), timeout=HANG_SECONDS)
            await asyncio.sleep(budget * 1.5)
        else:
            await asyncio.wait_for(tool_waiting.wait(), timeout=HANG_SECONDS)
            ping_seen.set()
        return {"jsonrpc": "2.0", "id": message["id"], "result": {}}

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        request = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mail_wait"}}'
        ping = b'{"jsonrpc":"2.0","id":2,"method":"ping"}'
        source = io.BytesIO(request + b"\n" + ping + b"\n")
        output = io.BytesIO()
        await asyncio.to_thread(mcp_bridge.main, folder=folder, source=source, output=output)
        assert [json.loads(line) for line in output.getvalue().splitlines()] == [
            {"jsonrpc": "2.0", "id": 2, "result": {}},
            {"jsonrpc": "2.0", "id": 1, "result": {}},
        ]
    finally:
        await listener.stop()


def test_lost_response_to_tool_call_is_never_replayed(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    client, server = socket.socketpair()
    body = b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"append"}}'
    connections = []

    def connect(*, factory, deadline):
        connections.append(factory)
        return client

    def lost_response(self):
        raise http.client.RemoteDisconnected()

    with client, server:
        monkeypatch.setattr(mcp_bridge, "_connect", connect)
        monkeypatch.setattr(http.client.HTTPConnection, "getresponse", lost_response)
        result = json.loads(exchange(folder=folder, body=body))
        assert result["id"] == 2 and "error" in result
        assert server.recv(4096).endswith(body)
        assert connections == [tmp_path / "factory"]


async def test_question_reconnects_with_the_same_identity_after_a_restart(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    monkeypatch.setattr(mcp_bridge, "CONNECT_SECONDS", 4.0)
    app = FastAPI()
    opened = asyncio.Event()
    attempts = []
    starts = []

    @app.post("/mcp")
    async def mcp(request: Request):
        data = await request.json()
        identity = (request.headers["X-Cowork-MCP-Client"], data["id"])
        attempts.append((identity, request.headers.get("X-Cowork-MCP-Retry")))
        starts.append(float(request.headers["X-Cowork-MCP-Started-At"]))
        if len(attempts) == 1:
            opened.set()
            await asyncio.Event().wait()
        if len(attempts) == 2:
            return Response(status_code=401)  # The desktop is still registering this tab.
        if len(attempts) == 3:
            return Response(status_code=503)
        return {"jsonrpc": "2.0", "id": data["id"], "result": {"answer": "keep both"}}

    body = b'{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ask_user"}}'
    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    before = time.time()
    pending = asyncio.create_task(asyncio.to_thread(exchange, folder=folder, body=body))
    try:
        await asyncio.wait_for(opened.wait(), 2)
        await listener.stop()
        listener = await hook_listener.serve_hook_app(app, home=tmp_path)
        assert json.loads(await asyncio.wait_for(pending, 5))["result"] == {"answer": "keep both"}
        assert attempts == [(("b" * 32, 5), marker) for marker in (None, "1", "1", "1")]
        assert len(set(starts)) == 1 and before <= starts[0] <= time.time()
    finally:
        await listener.stop()


@pytest.mark.parametrize(("declared", "sent"), [(None, None), ("86400", "86400"), ("", None), ("soon", None), ("9\r\nX: 1", None)])
async def test_a_question_carries_the_tool_timeout_its_launch_declared(tmp_path, monkeypatch, declared, sent):
    folder = session_folder(home=tmp_path)
    app = FastAPI()
    seen = {}

    @app.post("/mcp")
    async def mcp(request: Request):
        data = await request.json()
        seen[data["params"]["name"]] = request.headers.get(mcp_bridge.TOOL_TIMEOUT_HEADER)
        return {"jsonrpc": "2.0", "id": data["id"], "result": {}}

    if declared is None:
        monkeypatch.delenv(mcp_bridge.TOOL_TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(mcp_bridge.TOOL_TIMEOUT_ENV, declared)
    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        for tool in ("ask_user", "library_read"):
            body = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": tool}}).encode()
            await asyncio.to_thread(exchange, folder=folder, body=body)
    finally:
        await listener.stop()
    assert seen == {"ask_user": sent, "library_read": None}


async def test_only_a_question_waits_past_the_reply_limit_of_the_other_tools(tmp_path, monkeypatch):
    """The harness's tool timeout covers a question that an older ask holds for hours, so the bridge itself ends a
    call that the sidecar never answers. A tool whose ask the user may allow late gets the time to finish that work."""
    folder = session_folder(home=tmp_path)
    monkeypatch.setattr(mcp_bridge, "TOOL_REPLY_SECONDS", 0.2)
    monkeypatch.setattr(mcp_bridge, "ALLOWED_WORK_SECONDS", 5)
    app = FastAPI()

    @app.post("/mcp")
    async def mcp(request: Request):
        data = await request.json()
        await asyncio.sleep(0.8)
        return {"jsonrpc": "2.0", "id": data["id"], "result": {"tool": data["params"]["name"]}}

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        bodies = [json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": tool}}).encode()
                  for tool in ("ask_user", "library_read", "pr_create_draft")]
        replies = await asyncio.gather(*(asyncio.to_thread(exchange, folder=folder, body=body) for body in bodies))
    finally:
        await listener.stop()
    question, read, draft = map(json.loads, replies)
    assert (question["result"], draft["result"]) == ({"tool": "ask_user"}, {"tool": "pr_create_draft"})
    assert read["error"]["message"] == "Cowork MCP transport unavailable"


# Every held call must forward its cancellation even while all bridge slots are occupied.
@pytest.mark.parametrize("tool", ["ask_user", *mcp_bridge.HELD_WRITE_TOOLS])
@pytest.mark.parametrize("explicit_cancel", [True, False])
async def test_cancellation_reaches_a_question_with_every_tool_slot_occupied(tmp_path, monkeypatch, explicit_cancel, tool):
    folder = session_folder(home=tmp_path)
    monkeypatch.setattr(mcp_bridge, "MAX_IN_FLIGHT", 1)
    app = FastAPI()
    opened = asyncio.Event()
    released = asyncio.Event()
    clients = []
    stamps = []

    @app.post("/mcp")
    async def mcp(request: Request):
        data = await request.json()
        clients.append(request.headers["X-Cowork-MCP-Client"])
        stamps.append(request.headers.get("X-Cowork-MCP-Started-At"))
        if data["method"] == ("notifications/cancelled" if explicit_cancel else mcp_bridge.QUESTION_DISCONNECTED):
            assert data["params"]["requestId"] == 7
            released.set()
            return Response(status_code=202)
        opened.set()
        await asyncio.wait_for(released.wait(), 3)
        return {"jsonrpc": "2.0", "id": 7, "result": {}}

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    reader, writer = os.pipe()
    try:
        with os.fdopen(reader, "rb") as source, os.fdopen(writer, "wb", buffering=0) as stream:
            output = io.BytesIO()
            bridge = asyncio.create_task(asyncio.to_thread(mcp_bridge.main, folder=folder, source=source, output=output))
            stream.write(b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"%s"}}\n' % tool.encode())
            await asyncio.wait_for(opened.wait(), 2)
            if explicit_cancel:
                stream.write(b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}\n')
            stream.close()
            await asyncio.wait_for(bridge, 4)
            # MCP sends no response to a request its client canceled, or to one whose stdin closed, as for a
            # question whose answer came with a receipt.
            assert output.getvalue() == b""
            assert len(clients) == 2 and clients[0] == clients[1]
            # The call carries its start, which bounds the sidecar's wait to the harness's tool timeout.
            assert stamps[0] is not None and float(stamps[0]) > 0
    finally:
        await listener.stop()


async def test_question_receipt_is_retried_after_stdout_flush_and_immediate_client_exit(tmp_path):
    folder = session_folder(home=tmp_path)
    app = FastAPI()
    flushed = threading.Event()
    attempts = []

    class Output(io.BytesIO):
        def flush(self):
            super().flush()
            flushed.set()

    output = Output()
    client_id = None

    @app.post("/mcp")
    async def mcp(request: Request):
        nonlocal client_id
        message = await request.json()
        assert request.headers[mcp_bridge.QUESTION_RECEIPTS_SUPPORTED] == "1"
        if message["method"] == mcp_bridge.QUESTION_DELIVERED:
            assert message["params"] == {"requestId": 7, "receipt": "receipt-fixture"}
            assert request.headers["X-Cowork-MCP-Client"] == client_id
            assert flushed.is_set() and json.loads(output.getvalue())["result"] == {"answer": "choice"}
            attempts.append(message["method"])
            return Response(status_code=503 if len(attempts) == 1 else 202)
        assert message["method"] == "tools/call"
        client_id = request.headers["X-Cowork-MCP-Client"]
        return JSONResponse({"jsonrpc": "2.0", "id": 7, "result": {"answer": "choice"}},
                            headers={mcp_bridge.QUESTION_RECEIPT_HEADER: "receipt-fixture"})

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    reader, writer = os.pipe()
    try:
        with os.fdopen(reader, "rb") as source, os.fdopen(writer, "wb", buffering=0) as stream:
            bridge = asyncio.create_task(asyncio.to_thread(mcp_bridge.main, folder=folder, source=source, output=output))
            stream.write(b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"ask_user"}}\n')
            assert await asyncio.to_thread(flushed.wait, 3)
            stream.close()
            await asyncio.wait_for(bridge, 3)
            assert attempts == [mcp_bridge.QUESTION_DELIVERED] * 2
    finally:
        await listener.stop()


def test_untrusted_peer_or_nonprivate_token_never_receives_a_credential(tmp_path, monkeypatch):
    home = tmp_path / ("long" * 26)
    folder = session_folder(home=home)
    token_file = folder / "tokens.json"
    token_file.chmod(0o644)
    request = b'{"id":10,"method":"ping","jsonrpc":"2.0"}'
    assert "error" in json.loads(exchange(folder=folder, body=request))
    token_file.chmod(0o600)
    with tempfile.TemporaryDirectory(dir="/tmp") as short, socket.socket(socket.AF_UNIX) as impostor:
        path = Path(short) / "impostor.sock"
        impostor.bind(str(path))
        impostor.listen(1)
        (home / "factory" / mcp_bridge.SOCKET_POINTER).write_text(str(path) + "\n")
        monkeypatch.setattr(mcp_bridge, "peer_uid", lambda peer: os.geteuid() + 1)
        assert "error" in json.loads(exchange(folder=folder, body=request))
        peer, _ = impostor.accept()
        with peer:
            assert peer.recv(1) == b""


def test_engine_bridge_checks_its_own_fingerprint_before_dispatch(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    digest = hashlib.sha256(b"fixture-mcp").hexdigest()
    assert mcp_bridge._token(folder=folder, expected_digest=digest) == "fixture-mcp"
    (folder / "tokens.json").write_text(json.dumps({"mcp": "replacement", "runtime_owned": True}))
    monkeypatch.setattr(mcp_bridge, "_connect", lambda **kwargs: pytest.fail("unexpected dispatch"))
    request = b'{"jsonrpc":"2.0","method":"ping","id":7}'
    result = json.loads(exchange(folder=folder, body=request, expected_digest=digest))
    assert result["id"] == 7 and result["error"]["code"] == -32000
    hosted = json.loads(exchange(folder=folder, body=request))
    assert hosted["id"] == 7 and hosted["error"]["code"] == -32000


@pytest.mark.parametrize(("body", "declared_size"), [
    (b'{"jsonrpc":', 36),
    (b"", 36),
    (b"", 0),
    (b'{"jsonrpc":', 11),
])
def test_incomplete_or_empty_http_response_answers_the_original_request(tmp_path, monkeypatch, body, declared_size):
    folder = session_folder(home=tmp_path)
    client, server = socket.socketpair()
    request = b'{"jsonrpc":"2.0","method":"ping","id":9}'
    with client, server:
        server.settimeout(3)
        server.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {declared_size}\r\n\r\n".encode() + body)
        server.shutdown(socket.SHUT_WR)
        monkeypatch.setattr(mcp_bridge, "_connect", lambda **kwargs: client)
        response = json.loads(exchange(folder=folder, body=request))
        assert response["id"] == 9 and response["error"]["code"] == -32000
        assert server.recv(4096).endswith(request)


def test_pending_calls_each_get_a_connection_deadline_and_excess_work_is_refused(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    monkeypatch.setattr(mcp_bridge, "MAX_IN_FLIGHT", 2)
    busy = threading.Event()
    both_connecting = threading.Barrier(2, timeout=3)
    deadlines = []
    arrivals = iter((100.0, 101.0, 102.0))
    monkeypatch.setattr(mcp_bridge, "time", SimpleNamespace(monotonic=arrivals.__next__))

    class Output(io.BytesIO):
        def flush(self):
            if b"Cowork MCP is busy" in self.getvalue():
                busy.set()
            super().flush()

    def offline(*, factory, deadline):
        deadlines.append(deadline)
        both_connecting.wait()
        if not busy.wait(timeout=3):
            raise AssertionError("the bridge stalled on a pending connection")
        raise TimeoutError()

    monkeypatch.setattr(mcp_bridge, "_connect", offline)
    messages = [json.dumps({"jsonrpc": "2.0", "id": index, "method": "ping"}).encode() for index in range(3)]
    output = Output()
    mcp_bridge.main(folder=folder, source=io.BytesIO(b"\n".join(messages) + b"\n"), output=output)
    results = [json.loads(line) for line in output.getvalue().splitlines()]
    assert results[0]["id"] == 2 and "busy" in results[0]["error"]["message"]
    assert {result["id"] for result in results[1:]} == {0, 1}
    assert sorted(deadlines) == [100.0 + mcp_bridge.CONNECT_SECONDS, 101.0 + mcp_bridge.CONNECT_SECONDS]


def test_both_stdio_loops_refuse_an_oversized_line_and_read_the_next_message(tmp_path, monkeypatch):
    """The session bridge and ``cowork-mcp hooks`` share one framing: a line past MAX_MESSAGE_BYTES is read to its
    end and refused, and the next line is a message of its own. Each loop keeps its own blank-line answer, and
    ``cowork-mcp hooks`` keeps it with a session folder too."""
    monkeypatch.setattr(mcp_bridge, "MAX_MESSAGE_BYTES", 64)
    folder = session_folder(home=tmp_path)

    def offline(*, factory, deadline):
        raise TimeoutError()

    monkeypatch.setattr(mcp_bridge, "_connect", offline)
    oversized = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping", "pad": "x" * 300}).encode()
    ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
    source = oversized + b"\n\n" + ping + b"\n"

    output = io.BytesIO()
    mcp_bridge.main(folder=folder, source=io.BytesIO(source), output=output)
    replies = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [(reply["id"], reply["error"]["code"]) for reply in replies] == [(None, -32600), (None, -32700), (1, -32000)]

    output = io.BytesIO()
    mcp_bridge.hooks_main(source=io.BytesIO(source), output=output)
    replies = [json.loads(line) for line in output.getvalue().splitlines()]
    assert replies == [
        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "MCP message is too large"}},
        {"jsonrpc": "2.0", "id": 1, "result": {}},
    ]

    output = io.BytesIO()
    mcp_bridge.run(argv=["cowork-mcp", "hooks"], named=str(folder), source=io.BytesIO(source), output=output)
    assert [json.loads(line) for line in output.getvalue().splitlines()] == replies


@pytest.mark.parametrize("size", [103, 104])
def test_socket_discovery_uses_launch_path_bytes_and_ignores_stale_short_home_pointer(tmp_path, size):
    with tempfile.TemporaryDirectory(dir="/tmp") as short:
        # A short spelling can point to a much longer physical path on macOS.
        alias = Path(short) / "home"
        alias.symlink_to(tmp_path, target_is_directory=True)
        padding = size - len(os.fsencode(alias / "factory" / mcp_bridge.SOCKET_NAME)) - 1
        factory = alias / ("é" * (padding // 2) + "x" * (padding % 2)) / "factory"
        factory.mkdir(parents=True)
        default = factory / mcp_bridge.SOCKET_NAME
        assert len(os.fsencode(default)) == size
        target = Path(short) / "previous-listener.sock"
        (factory / mcp_bridge.SOCKET_POINTER).write_text(str(target) + "\n")
        assert mcp_bridge._socket_path(factory=factory) == (default if size == 103 else target)


def test_bridge_uses_only_standard_library_modules():
    tree = ast.parse(Path(mcp_bridge.__file__).read_bytes())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
    assert not modules - sys.stdlib_module_names


def test_the_bridge_reads_the_token_file_the_contract_names(tmp_path):
    """The bridge keeps literals so it starts on the standard library alone; they must match the contract."""
    folder = tmp_path / "session"
    folder.mkdir(mode=0o700)
    token_file = folder / contract.SESSION_TOKENS_FILE
    token_file.write_text(json.dumps({contract.MCP_TOKEN_KEY: "contract-token"}))
    token_file.chmod(0o600)
    assert mcp_bridge._token(folder=folder, expected_digest=None) == "contract-token"


def test_the_bridge_names_the_routes_the_sidecar_serves():
    """The bridge keeps literals so it starts on the standard library alone; they must match the sidecar's."""
    assert (mcp_bridge.MCP_PATH, mcp_bridge.MCP_HOOKS_PATH) == (credentials.MCP_PATH, credentials.MCP_HOOKS_PATH)


def test_the_bridge_names_the_server_and_the_variable_the_contract_names():
    """The bridge keeps literals so it starts on the standard library alone; they must match the contract."""
    assert mcp_bridge.SERVER_NAME == contract.COWORK_MCP_SERVER
    assert mcp_bridge.SESSION_FOLDER_ENV == contract.SESSION_FOLDER_ENV
    assert mcp_bridge.TOOL_TIMEOUT_ENV == contract.COWORK_TOOL_TIMEOUT_ENV
    # A tool that waits on the user returns within its ten minutes, before the bridge stops waiting for it.
    assert mcp_bridge.TOOL_REPLY_SECONDS == contract.ASK_USER_TIMEOUT_SECONDS
    # An Allow once in the last second may still fetch a repository, or push a branch, and then finish.
    assert mcp_bridge.ALLOWED_WORK_SECONDS >= 2 * FETCH_TIMEOUT_SECONDS
    assert mcp_bridge.DRAFT_PR_TOOL == contract.DRAFT_PR_TOOL
    assert mcp_bridge.HELD_WRITE_TOOLS == contract.COWORK_WRITE_TOOLS
    assert mcp_bridge.USAGE == "usage: cowork-mcp hooks | cowork-mcp [SESSION_FOLDER [ENGINE_TOKEN_SHA256]]"


def _no_credential(monkeypatch) -> None:
    """Fail the test on any token read or sidecar connection."""
    def refuse(**kwargs):
        pytest.fail("the bridge reached for a credential")

    monkeypatch.setattr(mcp_bridge, "read_token_bytes", lambda folder: pytest.fail("the bridge read a token"))
    monkeypatch.setattr(mcp_bridge, "_connect", refuse)
    monkeypatch.setattr(mcp_bridge, "_relay", refuse)


NO_SESSION_EXCHANGE = [
    (b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}',
     {"jsonrpc": "2.0", "id": 1, "result": {
         "protocolVersion": "2025-06-18", "capabilities": {"tools": {"listChanged": False}},
         "serverInfo": {"name": "cowork", "version": "1"},
     }}),
    (b'{"jsonrpc":"2.0","method":"notifications/initialized"}', None),
    (b'{"jsonrpc":"2.0","id":"list","method":"tools/list","params":{}}',
     {"jsonrpc": "2.0", "id": "list", "result": {"tools": []}}),
    (b'{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"library_write","arguments":{}}}',
     {"jsonrpc": "2.0", "id": 3, "error": {
         "code": -32601, "message": "Cowork's tools are available only to an agent Cowork starts",
     }}),
    (b'{"jsonrpc":"2.0","id":4,"method":"ping"}', {"jsonrpc": "2.0", "id": 4, "result": {}}),
    # A client that asks for a version Cowork doesn't speak gets the newest.
    (b'{"jsonrpc":"2.0","id":5,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}',
     {"jsonrpc": "2.0", "id": 5, "result": {
         "protocolVersion": "2025-11-25", "capabilities": {"tools": {"listChanged": False}},
         "serverInfo": {"name": "cowork", "version": "1"},
     }}),
    (b"{not json", {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON"}}),
    # This server sends no requests, so a response from the client gets no reply.
    (b'{"jsonrpc":"2.0","id":6,"result":{}}', None),
    (b'{"jsonrpc":"2.0","id":7,"error":{"code":-32601,"message":"Method not found"}}', None),
    (b'{"jsonrpc":"2.0","id":8,"method":"ping"}', {"jsonrpc": "2.0", "id": 8, "result": {}}),
]


def test_both_bridges_read_stdio_through_one_framing_reader(monkeypatch):
    """A message over the cap is read to its end and refused, a body that isn't JSON is refused, and reading
    goes on with the next line."""
    monkeypatch.setattr(mcp_bridge, "MAX_MESSAGE_BYTES", 16)
    written = []
    source = io.BytesIO(b'{"id":1}\r\n' + b"x" * 50 + b"\n" + b"{not json\n" + b'{"id":2}')
    messages = list(mcp_bridge._stdio_messages(source=source, write=written.append, parse=json.loads))
    assert messages == [{"id": 1}, {"id": 2}]
    assert [json.loads(answer)["error"] for answer in written] == [
        {"code": -32600, "message": "MCP message is too large"}, {"code": -32700, "message": "Invalid JSON"},
    ]


@pytest.mark.parametrize("named", [None, ""])
def test_with_no_session_the_bridge_serves_no_tools_and_reads_no_token(tmp_path, monkeypatch, named):
    session_folder(home=tmp_path)
    _no_credential(monkeypatch)
    output = io.BytesIO()
    source = io.BytesIO(b"".join(body + b"\n" for body, _ in NO_SESSION_EXCHANGE))
    mcp_bridge.run(argv=["cowork-mcp"], named=named, source=source, output=output)
    assert [json.loads(line) for line in output.getvalue().splitlines()] == [
        answer for _, answer in NO_SESSION_EXCHANGE if answer is not None
    ]


async def test_the_installed_shim_with_no_argument_and_no_session_answers_a_users_own_claude(tmp_path):
    """The shared local-scope entry starts the shim with no argument. A ``claude`` Cowork didn't start has no
    session folder in its environment, so the bridge answers it alone, never reaches the sidecar, and ends with
    its stdin."""
    session_folder(home=tmp_path)
    hook_listener.install_mcp_shim(home=tmp_path)
    app = FastAPI()
    requests = []

    @app.post("/mcp")
    async def mcp(request: Request):
        requests.append(await request.body())
        return Response(status_code=500)

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    environment = {name: value for name, value in os.environ.items() if name != contract.SESSION_FOLDER_ENV}
    try:
        process = await asyncio.create_subprocess_exec(
            tmp_path / "bin" / "cowork-mcp", env=environment,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(b"".join(body + b"\n" for body, _ in NO_SESSION_EXCHANGE)), timeout=10,
        )
        assert process.returncode == 0 and stderr == b""
        assert [json.loads(line) for line in stdout.splitlines()] == [
            answer for _, answer in NO_SESSION_EXCHANGE if answer is not None
        ]
        assert requests == []
    finally:
        await listener.stop()


async def test_the_session_folder_variable_relays_as_the_folder_argument_does(tmp_path):
    folder = session_folder(home=tmp_path)
    hook_listener.install_mcp_shim(home=tmp_path)
    app = FastAPI()
    tokens = []

    @app.post("/mcp")
    async def mcp(request: Request):
        tokens.append(request.headers["X-Cowork-MCP-Token"])
        message = json.loads(await request.body())
        return JSONResponse({"jsonrpc": "2.0", "id": message["id"], "result": {"tools": [{"name": "library_read"}]}})

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        process = await asyncio.create_subprocess_exec(
            tmp_path / "bin" / "cowork-mcp", env={**os.environ, contract.SESSION_FOLDER_ENV: str(folder)},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'), timeout=10,
        )
        assert process.returncode == 0 and stderr == b""
        assert json.loads(stdout) == {"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "library_read"}]}}
        assert tokens == ["fixture-mcp"]
    finally:
        await listener.stop()


@pytest.mark.parametrize("spelling", ["relative", "trailing slash", "dot", "dot dot"])
def test_a_session_folder_variable_that_is_not_absolute_and_normalized_is_refused(tmp_path, monkeypatch, spelling):
    folder = session_folder(home=tmp_path)
    value = {
        "relative": os.path.relpath(folder),
        "trailing slash": f"{folder}/",
        "dot": f"{folder.parent}/./{folder.name}",
        "dot dot": f"{folder}/../{folder.name}",
    }[spelling]
    _no_credential(monkeypatch)
    monkeypatch.setattr(mcp_bridge, "main", lambda **kwargs: pytest.fail("the bridge relayed"))
    with pytest.raises(SystemExit) as refused:
        mcp_bridge.run(argv=["cowork-mcp"], named=value,
                       source=io.BytesIO(b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'), output=io.BytesIO())
    assert refused.value.code == f"cowork-mcp: {contract.SESSION_FOLDER_ENV} must be an absolute, normalized path"
    assert str(folder.name) not in str(refused.value.code)


def test_the_session_folder_variable_gets_the_folder_arguments_token_checks(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    (folder / "tokens.json").chmod(0o644)
    monkeypatch.setattr(mcp_bridge, "_connect", lambda **kwargs: pytest.fail("a shared token reached a socket"))
    request = b'{"jsonrpc":"2.0","id":10,"method":"ping"}\n'
    for argv, named in ((["cowork-mcp", str(folder)], None), (["cowork-mcp"], str(folder))):
        output = io.BytesIO()
        mcp_bridge.run(argv=argv, named=named, source=io.BytesIO(request), output=output)
        assert json.loads(output.getvalue()) == {
            "jsonrpc": "2.0", "id": 10, "error": {"code": -32000, "message": "Cowork MCP transport unavailable"},
        }


def test_more_than_two_arguments_print_the_usage():
    with pytest.raises(SystemExit) as refused:
        mcp_bridge.run(argv=["cowork-mcp", "a", "b", "c"], named=None, source=io.BytesIO(), output=io.BytesIO())
    assert refused.value.code == mcp_bridge.USAGE


# ``cowork-mcp hooks``: the MCP server a Codex tab's PermissionRequest hook calls.

FIXTURES = Path(__file__).with_name("fixtures")
ALLOW = json.dumps({"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}})
ALLOW_RESULT = {"content": [{"type": "text", "text": ALLOW}], "isError": False}


def recorded_hooks(name: str) -> list[bytes]:
    """The messages Codex 0.173.0 sent ``cowork-mcp hooks`` in one recorded run, in order
    (``codex_0_173_permission_*.jsonl``, with the progress tokens and the test's wording left out)."""
    return (FIXTURES / f"codex_0_173_permission_{name}.jsonl").read_bytes().splitlines()


def no_decision(request_id: int) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": mcp_bridge.NO_DECISION}


class HooksStdio:
    """Codex's side of the bridge's stdio: it sends ``lines``, and keeps stdin open until the bridge has answered
    each request among them, as it does while its session runs."""

    def __init__(self, lines: list[bytes]) -> None:
        self.lines = [line + b"\n" for line in lines]
        self.expected = {message["id"] for message in map(json.loads, lines) if "id" in message}
        self.answered = threading.Event()
        self.output = io.BytesIO()

    def readline(self, limit: int = -1) -> bytes:
        if self.lines:
            return self.lines.pop(0)
        assert self.answered.wait(5), "the bridge left a request unanswered"
        return b""

    def write(self, data: bytes) -> int:
        return self.output.write(data)

    def flush(self) -> None:
        if self.expected <= {reply["id"] for reply in self.replies()}:
            self.answered.set()

    def replies(self) -> list[dict]:
        return [json.loads(line) for line in self.output.getvalue().splitlines()]


def run_hooks(*, named: str | None, lines: list[bytes] | None = None, stdio: HooksStdio | None = None) -> list[dict]:
    stdio = stdio or HooksStdio(lines or [])
    mcp_bridge.run(argv=["cowork-mcp", "hooks"], named=named, source=stdio, output=stdio)
    return stdio.replies()


@pytest.mark.parametrize("named", [None, "", "relative/start-12", "/sessions/../start-12", "/sessions/start-12/"])
def test_hooks_without_a_usable_session_folder_decide_nothing_and_read_no_token(monkeypatch, named):
    _no_credential(monkeypatch)
    monkeypatch.setattr(mcp_bridge, "main", lambda **kwargs: pytest.fail("the bridge relayed"))
    lines = recorded_hooks("shell")
    stub = io.BytesIO()
    mcp_bridge.hooks_main(source=io.BytesIO(b"".join(line + b"\n" for line in lines)), output=stub)
    replies = run_hooks(named=named, lines=lines)
    assert replies == [json.loads(line) for line in stub.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [0, 1, 2, 3, 4, 5, 6]
    assert replies[0]["error"]["code"] == -32601
    assert replies[3:] == [no_decision(request_id) for request_id in (3, 4, 5, 6)]


async def test_with_a_session_folder_hooks_relay_only_permission_calls(tmp_path):
    """Codex's handshake, its ``server/discover`` and the tool list stay local; each recorded call reaches the
    sidecar's hooks route with the session's mcp token, and its result goes back to Codex as the sidecar sent it."""
    folder = session_folder(home=tmp_path)
    app = FastAPI()
    calls = []

    @app.post(mcp_bridge.MCP_HOOKS_PATH)
    async def hooks(request: Request):
        message = await request.json()
        if "id" not in message:
            return Response(status_code=202)
        calls.append((request.headers["X-Cowork-MCP-Token"], message["method"], message["id"]))
        return {"jsonrpc": "2.0", "id": message["id"], "result": ALLOW_RESULT}

    @app.post(mcp_bridge.MCP_PATH)
    async def session(request: Request):
        calls.append(("session route", (await request.json())["method"], None))
        return Response(status_code=500)

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        replies = await asyncio.to_thread(run_hooks, named=str(folder), lines=recorded_hooks("shell"))
    finally:
        await listener.stop()
    by_id = {reply["id"]: reply for reply in replies}
    assert by_id[0]["error"]["code"] == -32601
    assert by_id[1]["result"]["serverInfo"] == {"name": "cowork-hooks", "version": "1"}
    assert by_id[2]["result"] == {"tools": [mcp_bridge.HOOKS_PERMISSION_TOOL]}
    assert [by_id[request_id]["result"] for request_id in (3, 4, 5, 6)] == [ALLOW_RESULT] * 4
    assert sorted(calls) == [("fixture-mcp", "tools/call", request_id) for request_id in (3, 4, 5, 6)]


def test_a_hooks_call_connects_once_with_a_short_deadline(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    attempts = []
    answered_after = []

    def refused(*, factory, deadline, retry=True):
        attempts.append((factory, retry, deadline - time.monotonic()))
        raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")

    class Stdio(HooksStdio):
        def flush(self):
            answered_after.append(len(attempts))
            super().flush()

    monkeypatch.setattr(mcp_bridge, "_connect", refused)
    assert run_hooks(named=str(folder), stdio=Stdio(recorded_hooks("shell")[4:5])) == [no_decision(3)]
    assert answered_after == [1]
    factory, retry, budget = attempts[0]
    assert factory == tmp_path / "factory" and retry is False
    # A stalled worker can spend the whole budget before it connects, so only its upper bound is pinned.
    assert budget <= mcp_bridge.HOOKS_CONNECT_SECONDS


def test_a_connection_without_retry_fails_at_once_on_a_missing_socket(tmp_path):
    factory = tmp_path / "factory"
    factory.mkdir()
    started = time.monotonic()
    with pytest.raises(FileNotFoundError):
        mcp_bridge._connect(factory=factory, deadline=started + 5, retry=False)
    # A retry would run to the deadline.
    assert time.monotonic() - started < 5


def _http(body: bytes, *, status: str = "200 OK") -> bytes:
    return f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body


@pytest.mark.parametrize("failure", [
    "refused", "timeout", "http 500", "http 401", "bad json", "another id", "rpc error", "lost response",
])
def test_every_hooks_relay_failure_decides_nothing(tmp_path, monkeypatch, failure):
    """Codex shows a failed hook for an error reply, so every failure answers no decision and Codex asks in its tab.
    When the call reached the sidecar and its answer was lost, or didn't match the call, the bridge also tells the
    sidecar the call is gone, so the card turns to the tab at once rather than at its receipt's timeout."""
    folder = session_folder(home=tmp_path)
    responses = {
        "http 500": _http(b"", status="500 Internal Server Error"),
        "http 401": _http(b"", status="401 Unauthorized"),
        "bad json": _http(b"{not json"),
        "another id": _http(json.dumps({"jsonrpc": "2.0", "id": 4, "result": ALLOW_RESULT}).encode()),
        "rpc error": _http(json.dumps({"jsonrpc": "2.0", "id": 3, "error": {"code": -32000, "message": "busy"}}).encode()),
        "lost response": b"HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\n{\"jsonrpc\"",
    }
    client, server = socket.socketpair()
    notice_client, notice_server = socket.socketpair()
    unused = [notice_client, client]

    def connect(**kwargs):
        if failure == "timeout":
            raise TimeoutError("Cowork MCP connection timed out")
        if failure == "refused" or not unused:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")
        return unused.pop()

    with client, server, notice_client, notice_server:
        if failure in responses:
            server.sendall(responses[failure])
            server.shutdown(socket.SHUT_WR)
        notice_server.sendall(_http(b"", status="202 Accepted"))
        notice_server.shutdown(socket.SHUT_WR)
        monkeypatch.setattr(mcp_bridge, "_connect", connect)
        assert run_hooks(named=str(folder), lines=recorded_hooks("shell")[4:5]) == [no_decision(3)]
        # What the bridge sent on its second connection, which it closed once the sidecar accepted the notice.
        notice_server.setblocking(False)
        notice = b""
        with contextlib.suppress(BlockingIOError):
            while chunk := notice_server.recv(65536):
                notice += chunk
    reached = failure in {"bad json", "another id", "rpc error", "lost response"}
    if not reached:
        assert notice == b""
        return
    request, body = notice.split(b"\r\n\r\n", 1)
    assert request.startswith(f"POST {mcp_bridge.MCP_HOOKS_PATH} ".encode())
    assert json.loads(body) == {"jsonrpc": "2.0", "method": mcp_bridge.QUESTION_DISCONNECTED, "params": {"requestId": 3}}


def test_a_full_pool_decides_nothing_at_once(tmp_path, monkeypatch):
    folder = session_folder(home=tmp_path)
    monkeypatch.setattr(mcp_bridge, "MAX_IN_FLIGHT", 1)
    refused = threading.Event()

    class Stdio(HooksStdio):
        def flush(self):
            super().flush()
            if 4 in {reply["id"] for reply in self.replies()}:
                refused.set()

    def relay(*, body, path, **kwargs):
        assert path == mcp_bridge.MCP_HOOKS_PATH
        message = json.loads(body)
        if "id" not in message:
            return b"", None
        if not refused.wait(3):
            raise AssertionError("the second call waited for a slot")
        return json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": ALLOW_RESULT}).encode(), None

    monkeypatch.setattr(mcp_bridge, "_relay", relay)
    replies = run_hooks(named=str(folder), stdio=Stdio(recorded_hooks("shell")[4:6]))
    assert replies == [no_decision(4), {"jsonrpc": "2.0", "id": 3, "result": ALLOW_RESULT}]


@pytest.mark.parametrize("explicit_cancel", [True, False])
async def test_a_canceled_or_abandoned_hooks_call_reaches_the_sidecar(tmp_path, explicit_cancel):
    """Codex's own timeout cancels the call (``codex_0_173_permission_cancelled.jsonl``), and a closed stdin
    abandons it. Either reaches the hooks route under the call's own client id."""
    folder = session_folder(home=tmp_path)
    app = FastAPI()
    opened = asyncio.Event()
    released = asyncio.Event()
    seen = []

    @app.post(mcp_bridge.MCP_HOOKS_PATH)
    async def hooks(request: Request):
        message = await request.json()
        client = request.headers["X-Cowork-MCP-Client"]
        if "id" not in message:
            seen.append((client, message["method"], message["params"]))
            released.set()
            return Response(status_code=202)
        seen.append((client, message["method"], message["id"]))
        opened.set()
        await asyncio.wait_for(released.wait(), 3)
        return {"jsonrpc": "2.0", "id": message["id"], "result": mcp_bridge.NO_DECISION}

    lines = recorded_hooks("cancelled")
    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    reader, writer = os.pipe()
    output = io.BytesIO()
    try:
        with os.fdopen(reader, "rb") as source, os.fdopen(writer, "wb", buffering=0) as stream:
            bridge = asyncio.create_task(asyncio.to_thread(
                mcp_bridge.run, argv=["cowork-mcp", "hooks"], named=str(folder), source=source, output=output,
            ))
            stream.write(b"".join(line + b"\n" for line in lines[:-1]))
            await asyncio.wait_for(opened.wait(), 2)
            if explicit_cancel:
                stream.write(lines[-1] + b"\n")
            stream.close()
            await asyncio.wait_for(bridge, 4)
    finally:
        await listener.stop()
    method = "notifications/cancelled" if explicit_cancel else mcp_bridge.QUESTION_DISCONNECTED
    (call_client, *call), (notice_client, *notice) = seen
    assert (call, notice) == (["tools/call", 3], [method, {"requestId": 3}])
    assert notice_client == call_client
    # MCP sends no response to a request its client canceled, or to one whose stdin closed. Only Codex's handshake
    # and tool list get their replies.
    assert [json.loads(line)["id"] for line in output.getvalue().splitlines()] == [0, 1, 2]


async def test_a_written_decision_confirms_its_receipt_on_the_hooks_route(tmp_path):
    folder = session_folder(home=tmp_path)
    app = FastAPI()
    notices = []

    @app.post(mcp_bridge.MCP_HOOKS_PATH)
    async def hooks(request: Request):
        message = await request.json()
        if "id" not in message:
            notices.append((message["method"], message["params"]))
            return Response(status_code=202)
        return JSONResponse({"jsonrpc": "2.0", "id": message["id"], "result": ALLOW_RESULT},
                            headers={mcp_bridge.QUESTION_RECEIPT_HEADER: "receipt-fixture"})

    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        replies = await asyncio.to_thread(run_hooks, named=str(folder), lines=recorded_hooks("shell")[4:5])
    finally:
        await listener.stop()
    assert replies == [{"jsonrpc": "2.0", "id": 3, "result": ALLOW_RESULT}]
    assert notices == [(mcp_bridge.QUESTION_DELIVERED, {"requestId": 3, "receipt": "receipt-fixture"})]
