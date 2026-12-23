"""Factory's standalone stdio MCP bridge. The shim runs this file with isolated Python.

``cowork-mcp SESSION_FOLDER [ENGINE_TOKEN_SHA256]`` relays to the sidecar
with the token in the session folder. With no argument, the bridge reads the
folder from ``COWORK_SESSION_FOLDER``, which a hosted tab's environment sets
and Claude Code passes to the MCP servers it starts. Without that variable,
as in a ``claude`` that Cowork didn't start loading the repository's shared
``cowork`` entry, it serves no tools and never reaches the sidecar.

``cowork-mcp hooks`` is the MCP server a Codex tab's PermissionRequest hook
calls. With ``COWORK_SESSION_FOLDER`` it relays the hook's
``permission_request`` calls with the same token and socket
(``HookMessage``); without it, it decides nothing and never reaches the
sidecar (``hooks_main``).
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import http.client
import json
import os
import socket
import stat
import struct
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import BinaryIO

# A 2 MiB Library body can use six JSON bytes per control character on input,
# and seven in a tool's JSON text nested in the JSON-RPC reply.
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
# The March 2025 revision requires batch requests. Cowork's MCP servers handle individual messages.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2024-11-05")
# The contract's COWORK_MCP_SERVER, SESSION_FOLDER_ENV and DRAFT_PR_TOOL; a test pins these literals to them.
SERVER_NAME = "cowork"
SESSION_FOLDER_ENV = "COWORK_SESSION_FOLDER"
DRAFT_PR_TOOL = "pr_create_draft"
# The contract's COWORK_TOOL_TIMEOUT_ENV: the tool timeout, in seconds, that the launch gave its harness for this server.
TOOL_TIMEOUT_ENV = "COWORK_MCP_TOOL_TIMEOUT"
TOOL_TIMEOUT_HEADER = "X-Cowork-MCP-Tool-Timeout"
# Mirrored from the contract. This standalone bridge runs without package imports.
HELD_WRITE_TOOLS = (DRAFT_PR_TOOL, "linear_issue_create", "linear_issue_update")
# The contract's REPOSITORY_ADD_TOOL, whose call also waits on the user's answer in the Inbox but writes only to Cowork.
HELD_ASK_TOOLS = ("repository_add",)
USAGE = "usage: cowork-mcp hooks | cowork-mcp [SESSION_FOLDER [ENGINE_TOKEN_SHA256]]"
CONNECT_SECONDS = 30.0
MAX_IN_FLIGHT = 8
# How long the bridge waits for the sidecar's reply to any message but a question, whose older asks can hold it for
# hours. The harness's own tool timeout covers that question, so it no longer ends a call the sidecar never answers.
TOOL_REPLY_SECONDS = 600.0
# How much longer it waits for a tool whose ask the user may allow at the end of those ten minutes, so the fetch or
# the push that follows can finish and the agent reads its result. The sidecar closes the ask itself.
ALLOWED_WORK_SECONDS = 300.0
# The private hook app's routes for the session bridge and ``cowork-mcp hooks``; a test pins them to the
# credentials module's.
MCP_PATH = "/mcp"
MCP_HOOKS_PATH = "/mcp/hooks"
#: How long ``cowork-mcp hooks`` waits, in one connection attempt, for the sidecar's socket. A call that can't
#: reach it at once decides nothing, so Codex asks in its tab without waiting.
HOOKS_CONNECT_SECONDS = 1.0
QUESTION_RECEIPTS_SUPPORTED = "X-Cowork-MCP-Question-Receipts"
QUESTION_RECEIPT_HEADER = "X-Cowork-MCP-Receipt"
MAIL_RECEIPT_HEADER = "X-Cowork-Mail-Receipt"
QUESTION_DELIVERED = "notifications/cowork/question-delivered"
QUESTION_DISCONNECTED = "notifications/cowork/question-disconnected"
# Mirrored by the desktop hook helper. Darwin's sockaddr_un reserves a byte for NUL.
SOCKET_PATH_BYTES = 104
SOCKET_NAME = "cowork.sock"
SOCKET_POINTER = "cowork.sock.path"


def shim_interpreter() -> tuple[str, str, str]:
    """The interpreter argv the installed shim execs before its path and session folder."""
    return sys.executable, "-I", "-S"


@cache
def _getpeereid():
    # Python's macOS socket wrapper does not export getpeereid(3).
    function = ctypes.CDLL(None, use_errno=True).getpeereid
    function.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
    function.restype = ctypes.c_int
    return function


def peer_uid(peer: socket.socket) -> int:
    if sys.platform == "darwin":
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        if _getpeereid()(peer.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return uid.value
    credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    return struct.unpack("iII", credentials)[1]


def read_token_bytes(folder: Path) -> bytes:
    path = folder / "tokens.json"
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_reparse_tag", 0):
        raise ValueError("invalid token file")
    if os.name != "nt" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise ValueError("invalid token file")
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError("token file changed")
        data = stream.read(16385)
    if len(data) > 16384:
        raise ValueError("invalid token file")
    return data


def scoped_token(tokens: dict, expected_digest: str | None) -> str:
    if not isinstance(tokens, dict):
        raise ValueError("invalid token bundle")
    value = tokens.get("mcp")
    if not isinstance(value, str) or not value.isascii() or not value.isprintable() or not value.strip():
        raise ValueError("invalid token")
    # A hosted bridge can keep reading its session folder during a handoff to an engine.
    if tokens.get("runtime_owned") and expected_digest is None:
        raise ValueError("an engine credential requires its launch fingerprint")
    if expected_digest is not None and hashlib.sha256(value.encode("ascii")).hexdigest() != expected_digest:
        raise ValueError("the engine credential has changed")
    return value


def _socket_path(*, factory: Path) -> Path:
    # Match the listener and desktop hook: measure the launch path as supplied,
    # including any alias such as /tmp, before considering a pointer file.
    path = factory / SOCKET_NAME
    if len(os.fsencode(path)) < SOCKET_PATH_BYTES:
        return path
    with (factory / SOCKET_POINTER).open("rb") as stream:
        pointer = stream.read(4097).removesuffix(b"\n")
    path = Path(os.fsdecode(pointer))
    if not path.is_absolute() or b"\n" in pointer or len(pointer) >= SOCKET_PATH_BYTES:
        raise ValueError("invalid socket path")
    return path


class RelayError(Exception):
    """A transport failure safe to report to the stdio client."""


class LostResponse(RelayError):
    """Dispatch may have succeeded, but its result did not arrive."""


class HttpRefusal(RelayError):
    def __init__(self, *, status: int) -> None:
        super().__init__(f"Cowork MCP returned HTTP {status}")
        self.status = status


def _connect(*, factory: Path, deadline: float, retry: bool = True) -> socket.socket:
    """Connect to the sidecar's socket and check its owner. With ``retry``, a missing or refusing socket, as
    while the sidecar restarts, is tried again until ``deadline``."""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Cowork MCP connection timed out")
        peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            peer.settimeout(remaining)
            peer.connect(os.fspath(_socket_path(factory=factory)))
            # A second account can claim a short socket path while the sidecar restarts.
            if peer_uid(peer) != os.geteuid():
                raise PermissionError("unexpected socket owner")
            # The reconnect deadline ends at dispatch. A tool may wait for the user's answer, which _relay bounds.
            peer.settimeout(None)
            return peer
        except OSError as error:
            peer.close()
            remaining = deadline - time.monotonic()
            if not retry or error.errno not in {errno.ENOENT, errno.ECONNREFUSED, errno.ECONNRESET} or remaining <= 0:
                raise
            time.sleep(min(0.1, remaining))
        except BaseException:
            peer.close()
            raise


def _token(*, folder: Path, expected_digest: str | None) -> str:
    return scoped_token(json.loads(read_token_bytes(folder)), expected_digest)


def mail_wait(argv: list[str]) -> int:
    """The standalone cowork-mail shim. One Stop waits on the sidecar that owns this launch."""
    if len(argv) != 2 or argv[0] != "wait" or not os.path.isabs(argv[1]):
        return 0
    folder = Path(argv[1])
    connection = http.client.HTTPConnection("localhost")
    connection.auto_open = False
    try:
        token = _token(folder=folder, expected_digest=None)
        connection.sock = _connect(factory=folder.parent.parent, deadline=time.monotonic() + CONNECT_SECONDS, retry=False)
        connection.sock.settimeout(86400)
        connection.request("POST", "/mcp/mail-wait", body=b"{}", headers={
            "Content-Type": "application/json", "X-Cowork-MCP-Token": token,
        })
        response = connection.getresponse()
        if response.status != 200:
            return 0
        raw = response.read(4097)
        if len(raw) > 4096 or response.length:
            return 0
        answer = json.loads(raw)
        if not isinstance(answer, dict) or type(answer.get("exit_code")) is not int or answer["exit_code"] != 2:
            return 0
        line = answer.get("line")
        if not isinstance(line, str) or not line or not line.isprintable():
            return 0
        receipt = answer.get("receipt")
        if receipt is not None and (not isinstance(receipt, str) or len(receipt) != 32
                                    or any(ch not in "0123456789abcdef" for ch in receipt)):
            return 0
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
        if receipt:
            # The authorized line is already written. A lost acknowledgement cannot suppress this wake.
            # If the receipt never reaches the listener, Claude's native observation can settle it.
            connection.close()
            try:
                connection.sock = _connect(factory=folder.parent.parent, deadline=time.monotonic() + 1, retry=False)
                connection.sock.settimeout(1)
                connection.request("POST", "/mcp/mail-wait", body=b"{}", headers={
                    "Content-Type": "application/json", "X-Cowork-MCP-Token": token, MAIL_RECEIPT_HEADER: receipt,
                })
                connection.getresponse().read(4096)
            except (OSError, http.client.HTTPException):
                pass
        return 2
    except (OSError, ValueError, http.client.HTTPException, RecursionError):
        return 0
    finally:
        connection.close()


def _unix_transport(folder: Path, expected_digest: str | None, deadline: float):
    token = _token(folder=folder, expected_digest=expected_digest)
    return token, _connect(factory=folder.parent.parent, deadline=deadline)


def _hooks_transport(folder: Path, expected_digest: str | None, deadline: float):
    """``_unix_transport`` with one connection attempt, for ``cowork-mcp hooks``."""
    token = _token(folder=folder, expected_digest=expected_digest)
    return token, _connect(factory=folder.parent.parent, deadline=deadline, retry=False)


def _relay(*, folder: Path, body: bytes, expected_digest: str | None, deadline: float, transport,
           client_id: str, started_at: str | None = None, retry: bool = False,
           path: str = MCP_PATH, question: bool = False, held_call: bool = False) -> tuple[bytes, str | None]:
    # Connect before sending. A lost response to a dispatched tool call is ambiguous:
    # replaying the call could perform the operation twice.
    token, stream = transport(folder, expected_digest, deadline)
    if not question:
        stream.settimeout(TOOL_REPLY_SECONDS + (ALLOWED_WORK_SECONDS if held_call else 0))
    connection = http.client.HTTPConnection("localhost")
    connection.auto_open = False
    connection.sock = stream
    try:
        headers = {
            "X-Cowork-MCP-Token": token, "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-Cowork-MCP-Client": client_id, QUESTION_RECEIPTS_SUPPORTED: "1",
        }
        if started_at is not None:
            headers["X-Cowork-MCP-Started-At"] = started_at
        declared = os.environ.get(TOOL_TIMEOUT_ENV, "")
        if question and declared.isascii() and declared.isdigit():
            headers[TOOL_TIMEOUT_HEADER] = declared
        if retry:
            headers["X-Cowork-MCP-Retry"] = "1"
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            raise HttpRefusal(status=response.status)
        result = response.read(MAX_MESSAGE_BYTES + 1)
        if len(result) > MAX_MESSAGE_BYTES:
            raise RelayError("Cowork MCP response is too large")
        if response.length:
            # HTTPResponse.read(limit) can return early on EOF without raising IncompleteRead.
            raise LostResponse("Cowork MCP response was incomplete")
        return result, response.getheader(QUESTION_RECEIPT_HEADER)
    except (ConnectionError, http.client.IncompleteRead) as error:
        raise LostResponse("Cowork MCP response was lost") from error
    finally:
        connection.close()


def _error(*, request_id: int | str | None, code: int, message: str) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}).encode()


#: The reply to a stdio line longer than MAX_MESSAGE_BYTES.
_TOO_LARGE_REPLY = _error(request_id=None, code=-32600, message="MCP message is too large")


def _stdio_bodies(source: BinaryIO) -> Iterator[bytes | None]:
    """Each stdio message without its line ending, until EOF. A line longer than MAX_MESSAGE_BYTES yields None,
    after the rest of it is read, so the next message starts on its own line."""
    while line := source.readline(MAX_MESSAGE_BYTES + 2):
        body = line.removesuffix(b"\n").removesuffix(b"\r")
        if len(body) > MAX_MESSAGE_BYTES:
            while line and not line.endswith(b"\n"):
                line = source.readline(MAX_MESSAGE_BYTES + 2)
            yield None
        else:
            yield body


def _stdio_messages[Parsed](
    *, source: BinaryIO, write: Callable[[bytes], None], parse: Callable[[bytes], Parsed], skip_blank: bool = False,
) -> Iterator[Parsed]:
    """Each stdio message from ``_stdio_bodies``, as ``parse`` reads it, until stdin closes. A message over
    ``MAX_MESSAGE_BYTES`` is answered ``MCP message is too large``, and one ``parse`` refuses is answered
    ``Invalid JSON``; neither is yielded. With ``skip_blank``, a blank line gets no answer, as ``cowork-mcp hooks``
    serves it."""
    for body in _stdio_bodies(source):
        if body is None:
            write(_TOO_LARGE_REPLY)
            continue
        if skip_blank and not body.strip():
            continue
        try:
            message = parse(body)
        except (ValueError, RecursionError):
            write(_error(request_id=None, code=-32700, message="Invalid JSON"))
            continue
        yield message


def initialize_result(*, requested: object) -> dict:
    """The ``initialize`` answer of Cowork's MCP servers: the client's protocol version when it is one of
    ``PROTOCOL_VERSIONS``, else the newest."""
    return {
        "protocolVersion": requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": SERVER_NAME, "version": "1"},
    }


def serve_without_session(*, source: BinaryIO, output: BinaryIO) -> None:
    """Serve a ``claude`` that Cowork didn't start: ``initialize`` and an empty ``tools/list`` until stdin closes.
    It reads no token and never reaches the sidecar."""

    def write(result: bytes) -> None:
        output.write(result + b"\n")
        output.flush()

    for data in _stdio_messages(source=source, write=write, parse=json.loads):
        fields = data if isinstance(data, dict) else {}
        # A notification gets no reply, and neither does a response: this server sends no requests.
        if "id" not in fields or "result" in fields or "error" in fields:
            continue
        request_id = fields["id"] if type(fields["id"]) in (int, str) else None
        params = fields.get("params")
        method = fields.get("method")
        if method == "initialize":
            requested = params.get("protocolVersion") if isinstance(params, dict) else None
            result: dict = initialize_result(requested=requested)
        elif method == "tools/list":
            result = {"tools": []}
        elif method == "ping":
            # MCP requires every server to answer a ping with an empty result.
            result = {}
        else:
            write(_error(request_id=request_id, code=-32601,
                         message="Cowork's tools are available only to an agent Cowork starts"))
            continue
        write(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}).encode())


class Message:
    """A stdio message and the fields needed to route its reply."""

    #: The tool whose call waits on the user. Its call keeps its request id until it ends, so a cancellation can
    #: reach it, and the bridge confirms its result's receipt once the result is written.
    HELD_TOOL = "ask_user"

    def __init__(self, *, body: bytes) -> None:
        data = json.loads(body)
        fields = data if isinstance(data, dict) else {}
        self.receipt: str | None = None
        self.body = body
        self.method = fields.get("method")
        self.notification = "method" in fields and "id" not in fields
        request_id = fields.get("id")
        self.request_id = request_id if type(request_id) in (int, str) else None
        params = fields.get("params")
        call = self.method == "tools/call" and self.request_id is not None and isinstance(params, dict)
        self.question = call and params.get("name") == self.HELD_TOOL
        # External writes and a repository ask wait for the window, so send the harness's cancellation or
        # disconnect to the sidecar.
        self.held_call = call and params.get("name") in (*HELD_WRITE_TOOLS, *HELD_ASK_TOOLS)
        # The client's tool timeout includes queuing, dispatch and any reconnect.
        self.started_at = f"{time.time():.6f}" if self.question or self.held_call else None
        target = params.get("requestId") if isinstance(params, dict) else None
        self.cancel_id = target if (self.notification and self.method == "notifications/cancelled"
                                    and type(target) in (str, int)) else None

    def transport_error(self, message: str) -> bytes:
        return b"" if self.notification else _error(request_id=self.request_id, code=-32000, message=message)

    def exchange(self, *, folder: Path, expected_digest: str | None, deadline: float, client_id: str,
                 cancelled: threading.Event | None = None, transport=_unix_transport) -> bytes:
        try:
            try:
                result, receipt = _relay(folder=folder, transport=transport, body=self.body, expected_digest=expected_digest,
                                         client_id=client_id, started_at=self.started_at, deadline=deadline,
                                         question=self.question, held_call=self.held_call)
            except (LostResponse, HttpRefusal) as error:
                # A graceful sidecar shutdown can send HTTP 500 as it cancels held handlers.
                if not self.question or (isinstance(error, HttpRefusal) and error.status not in {500, 503}):
                    raise
                # Only the question broker recognizes this identity after a restart.
                # It checks the prior card before admitting one replacement.
                deadline = time.monotonic() + CONNECT_SECONDS
                while True:
                    if cancelled is not None and cancelled.is_set():
                        raise RelayError("Cowork MCP question was cancelled")
                    try:
                        result, receipt = _relay(folder=folder, transport=transport, body=self.body, expected_digest=expected_digest,
                                                 client_id=client_id, started_at=self.started_at, deadline=deadline, retry=True,
                                                 question=True)
                        break
                    except (LostResponse, HttpRefusal) as failure:
                        # Main re-registers a running tab after the new socket starts.
                        if isinstance(failure, HttpRefusal) and failure.status not in {401, 500, 503}:
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise
                        time.sleep(min(0.1, remaining))
            if self.notification:
                return b""
            parsed = json.loads(result)
            if self.question and receipt is not None:
                if not isinstance(parsed, dict) or parsed.get("id") != self.request_id or "result" not in parsed:
                    raise RelayError("Cowork MCP question response did not match its request")
                self.receipt = receipt
            # HTTP permits formatting line breaks. MCP stdio requires one line per message.
            if b"\n" in result or b"\r" in result:
                return json.dumps(parsed, separators=(",", ":")).encode()
            return result
        except (OSError, ValueError, http.client.HTTPException, RelayError, RecursionError) as error:
            message = str(error) if isinstance(error, RelayError) else "Cowork MCP transport unavailable"
            return self.transport_error(message)


def main(*, folder: Path, source: BinaryIO, output: BinaryIO, expected_digest: str | None = None,
         transport=_unix_transport, hooks: bool = False) -> None:
    """Relay stdio to the sidecar's ``MCP_PATH``. With ``hooks``, serve ``cowork-mcp hooks`` instead: only a
    ``permission_request`` call and its cancellation reach the sidecar, at ``MCP_HOOKS_PATH`` (``HookMessage``)."""
    path = MCP_HOOKS_PATH if hooks else MCP_PATH
    connect_seconds = HOOKS_CONNECT_SECONDS if hooks else CONNECT_SECONDS
    kind = HookMessage if hooks else Message
    slots = threading.BoundedSemaphore(MAX_IN_FLIGHT)
    output_lock = threading.Lock()
    handshake: threading.Event | None = None
    client_id = uuid.uuid4().hex
    pending: dict[int | str, threading.Event] = {}
    pending_lock = threading.Lock()

    def write(result: bytes) -> None:
        if result:
            with output_lock:
                output.write(result + b"\n")
                output.flush()

    def notify(method: str, request_id: int | str, **extra: str) -> None:
        body = json.dumps({"jsonrpc": "2.0", "method": method, "params": {"requestId": request_id, **extra}}).encode()
        deadline = time.monotonic() + connect_seconds
        while True:
            try:
                _relay(folder=folder, body=body, expected_digest=expected_digest, deadline=deadline, transport=transport,
                       client_id=client_id, path=path)
                return
            except (OSError, ValueError, http.client.HTTPException, RelayError) as failure:
                if isinstance(failure, HttpRefusal) and failure.status not in {401, 500, 503}:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                time.sleep(min(0.1, remaining))

    def dispatch(message: Message, deadline: float, after: threading.Event | None, done: threading.Event | None,
                 cancelled: threading.Event | None = None) -> None:
        try:
            if after is not None and not after.wait(max(0.0, deadline - time.monotonic())):
                write(message.transport_error("Cowork MCP initialization timed out"))
            else:
                result = message.exchange(folder=folder, expected_digest=expected_digest, deadline=deadline,
                                          client_id=client_id, cancelled=cancelled, transport=transport)
                if message.question and message.receipt:
                    # Serialize the stdout flush with EOF/cancellation. After a successful
                    # flush, disconnect can no longer withdraw this delivery.
                    assert cancelled is not None and message.request_id is not None
                    with pending_lock:
                        if cancelled.is_set():
                            return
                        try:
                            write(result)
                        except OSError:
                            cancelled.set()
                            control.submit(notify, QUESTION_DISCONNECTED, message.request_id)
                            return
                        pending.pop(message.request_id, None)
                    notify(QUESTION_DELIVERED, message.request_id, receipt=message.receipt)
                elif cancelled is not None and cancelled.is_set():
                    # MCP sends no response to a request its client canceled, or to one whose stdin closed.
                    return
                else:
                    write(result)
                    if isinstance(message, HookMessage) and message.lost:
                        # The sidecar may still hold the call, or wait on the receipt of an answer Codex never
                        # got, while Codex shows its own prompt.
                        assert cancelled is not None and message.request_id is not None
                        with pending_lock:
                            if cancelled.is_set():
                                return
                            cancelled.set()
                        control.submit(notify, QUESTION_DISCONNECTED, message.request_id)
        finally:
            if done is not None:
                done.set()
            if cancelled is not None:
                with pending_lock:
                    if pending.get(message.request_id) is cancelled:
                        pending.pop(message.request_id, None)
            slots.release()

    # Cancellations must reach the sidecar even when every ordinary slot holds a question.
    with ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT) as workers, ThreadPoolExecutor(max_workers=1) as control:
        for message in _stdio_messages(source=source, write=write, parse=lambda body: kind(body=body), skip_blank=hooks):
            if isinstance(message, HookMessage) and not message.question and message.cancel_id is None:
                # Codex's handshake and tool list never wait on the sidecar.
                write(_hooks_reply(request=message.data))
                continue
            deadline = time.monotonic() + connect_seconds
            if message.cancel_id is not None:
                with pending_lock:
                    target = pending.get(message.cancel_id)
                    if target is not None and not target.is_set():
                        target.set()
                        control.submit(notify, "notifications/cancelled", message.cancel_id)
                continue
            if not slots.acquire(blocking=False):
                write(message.transport_error("Cowork MCP is busy"))
                continue
            # Preserve initialize -> initialized -> subsequent requests even when stdin is pipelined.
            after = handshake
            done = None
            if message.method in ("initialize", "notifications/initialized"):
                done = threading.Event()
                handshake = done
            cancelled = None
            if message.question or message.held_call:
                with pending_lock:
                    if message.request_id in pending:
                        slots.release()
                        write(message.transport_error("Cowork MCP request ID is already in use"))
                        continue
                    cancelled = threading.Event()
                    pending[message.request_id] = cancelled
            workers.submit(dispatch, message, deadline, after, done, cancelled)

        # EOF closes the stdio session even when the harness sends no cancellation.
        with pending_lock:
            for request_id, flag in pending.items():
                if not flag.is_set():
                    flag.set()
                    control.submit(notify, QUESTION_DISCONNECTED, request_id)


#: The one tool of ``cowork-mcp hooks``, which Codex's PermissionRequest hook calls in a Codex tab. Its name is
#: mirrored in cowork's src/shared/factory-contract.ts (``CODEX_PERMISSION_TOOL``), and in
#: ``codex_permission_asks.PermissionCall.name``.
HOOKS_PERMISSION_TOOL = {
    "name": "permission_request",
    "description": "Cowork's ask broker for a Codex tab's permission requests.",
    "inputSchema": {"type": "object", "additionalProperties": True},
}
#: The protocol version ``cowork-mcp hooks`` answers when the client names none.
HOOKS_PROTOCOL_VERSION = "2025-06-18"
#: The ``permission_request`` result that decides nothing, so Codex asks in its own tab.
NO_DECISION = {"content": [{"type": "text", "text": ""}], "isError": False}


def _hooks_reply(*, request: object) -> bytes:
    """The reply of ``cowork-mcp hooks`` to one message, empty for a notification."""
    if not isinstance(request, dict) or not isinstance(request.get("method"), str):
        return _error(request_id=None, code=-32600, message="Invalid request")
    if "id" not in request:
        return b""
    request_id, method = request["id"], request["method"]
    params = request.get("params")
    params = params if isinstance(params, dict) else {}
    if method == "initialize":
        version = params.get("protocolVersion")
        result: dict = {
            "protocolVersion": version if isinstance(version, str) else HOOKS_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "cowork-hooks", "version": "1"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [HOOKS_PERMISSION_TOOL]}
    elif method == "tools/call":
        if params.get("name") != HOOKS_PERMISSION_TOOL["name"]:
            return _error(request_id=request_id, code=-32602, message="Unknown tool")
        result = NO_DECISION
    else:
        return _error(request_id=request_id, code=-32601, message="Method not found")
    return json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}).encode()


class HookMessage(Message):
    """A message to ``cowork-mcp hooks`` with a session folder. Only a ``permission_request`` call, and a
    cancellation of one, reach the sidecar; ``main`` answers every other message with ``_hooks_reply``.

    The call connects once (``_hooks_transport``) and never retries. Any transport failure, a full pool included,
    answers ``NO_DECISION``, never an error, so Codex asks in its tab and shows no failed hook. The route's
    ``wrong_agent`` refusal is the call's result, with ``isError``, so it reaches Codex as the tool's error. When the
    sidecar's answer was lost, or Codex can't take it, ``main`` also tells the sidecar the call is gone
    (``QUESTION_DISCONNECTED``)."""

    HELD_TOOL = HOOKS_PERMISSION_TOOL["name"]

    def __init__(self, *, body: bytes) -> None:
        super().__init__(body=body)
        #: The parsed message that ``main`` answers itself (``_hooks_reply``): Codex's handshake and tool list, a
        #: few hundred bytes each. A call or a cancellation, which reaches the sidecar, keeps only its body.
        self.data: object = None if self.question or self.cancel_id is not None else json.loads(body)
        #: The call reached the sidecar, and its answer was lost or did not match the call.
        self.lost = False

    def transport_error(self, message: str) -> bytes:
        if self.notification:
            return b""
        return json.dumps({"jsonrpc": "2.0", "id": self.request_id, "result": NO_DECISION}).encode()

    def exchange(self, *, folder: Path, expected_digest: str | None, deadline: float, client_id: str,
                 cancelled: threading.Event | None = None, transport=_hooks_transport) -> bytes:
        try:
            result, receipt = _relay(folder=folder, transport=transport, body=self.body, expected_digest=expected_digest,
                                     client_id=client_id, deadline=deadline, path=MCP_HOOKS_PATH)
        except LostResponse:
            self.lost = True
            return self.transport_error("Cowork MCP response was lost")
        except (OSError, ValueError, http.client.HTTPException, RelayError, RecursionError):
            return self.transport_error("Cowork MCP transport unavailable")
        try:
            parsed = json.loads(result)
            if not isinstance(parsed, dict) or parsed.get("id") != self.request_id or not isinstance(parsed.get("result"), dict):
                raise RelayError("Cowork MCP permission response did not match its request")
        except (ValueError, RelayError, RecursionError):
            self.lost = True
            return self.transport_error("Cowork MCP permission response did not match its request")
        self.receipt = receipt
        return json.dumps(parsed, separators=(",", ":")).encode()


def hooks_main(*, source: BinaryIO, output: BinaryIO) -> None:
    """Serve ``cowork-mcp hooks``, the MCP server a Codex tab's hook definitions name.

    It reads no session folder or token and reaches no sidecar, so Codex can
    load and trust the hooks before Cowork starts its agent."""

    def write(reply: bytes) -> None:
        # A notification gets no reply.
        if reply:
            output.write(reply + b"\n")
            output.flush()

    for data in _stdio_messages(source=source, write=write, parse=json.loads, skip_blank=True):
        write(_hooks_reply(request=data))


def _absolute_normalized(path: str) -> bool:
    return os.path.isabs(path) and os.path.normpath(path) == path


def hooks_run(*, named: str | None, source: BinaryIO, output: BinaryIO) -> None:
    """``cowork-mcp hooks``. ``named``, the value of ``SESSION_FOLDER_ENV``, relays a Codex tab's
    ``permission_request`` calls once it is an absolute, normalized path. With no value, or another, the bridge
    serves ``hooks_main``, which decides nothing and reaches no sidecar, so Codex can load and trust the hooks
    before Cowork starts its agent."""
    if not named or not _absolute_normalized(named):
        hooks_main(source=source, output=output)
        return
    main(folder=Path(named), source=source, output=output, transport=_hooks_transport, hooks=True)


def run(*, argv: list[str], named: str | None, source: BinaryIO, output: BinaryIO) -> None:
    """The command line: ``hooks`` serves ``hooks_run``, and a folder argument relays as before. With neither,
    ``named``, the value of ``SESSION_FOLDER_ENV``, relays the same way once it is an absolute, normalized path,
    and an unset or empty variable serves no tools."""
    if argv[1:] == ["hooks"]:
        hooks_run(named=named, source=source, output=output)
        return
    if len(argv) > 3:
        sys.exit(USAGE)
    if len(argv) > 1:
        main(folder=Path(argv[1]), expected_digest=argv[2] if len(argv) == 3 else None, source=source, output=output)
        return
    if not named:
        serve_without_session(source=source, output=output)
        return
    # The value never reaches stderr: it names a folder on the user's computer.
    if not _absolute_normalized(named):
        sys.exit(f"cowork-mcp: {SESSION_FOLDER_ENV} must be an absolute, normalized path")
    main(folder=Path(named), source=source, output=output)


if __name__ == "__main__":
    run(argv=sys.argv, named=os.environ.get(SESSION_FOLDER_ENV), source=sys.stdin.buffer, output=sys.stdout.buffer)
