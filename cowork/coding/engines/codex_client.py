"""Defer desktop user input without parking the pinned SDK's only reader, and name a patch's files on the request
to approve it."""
from __future__ import annotations

import json
import logging
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from threading import Condition, Event, Thread

from openai_codex.client import ApprovalHandler, CodexClient, CodexConfig
from openai_codex.errors import TransportClosedError
from openai_codex.models import JsonObject

from cowork.coding.approvals import FILE_CHANGE_METHOD, PATCH_FILES
from cowork.coding.input_request import InputRequest
from cowork.coding.service_questions import LocalEngineRequests

logger = logging.getLogger(__name__)

# One card is visible at a time. Allow a burst of parallel tools without
# retaining an unbounded backlog if the person steps away or the pipe stalls.
MAX_QUEUED_INPUTS = 64
#: Most patches need no approval, so the client keeps the files of only the latest few.
KEPT_PATCHES = 16
RAW_ITEM_METHOD = "rawResponseItem/completed"
_PATCH_HEADERS = {"*** Add File: ": "add", "*** Update File: ": "update", "*** Delete File: ": "delete"}
_MOVE_TO = "*** Move to: "


def patch_files(item: object) -> list[dict[str, str]]:
    """The files the model's ``apply_patch`` call writes, each with how the patch changes it, as Codex's raw item
    holds the call: freeform input, or JSON arguments with an ``input``. A move deletes its source and creates its
    destination. Any other item writes none."""
    if not isinstance(item, dict) or item.get("name") != "apply_patch":
        return []
    patch: object = None
    if item.get("type") == "custom_tool_call":
        patch = item.get("input")
    elif item.get("type") == "function_call":
        try:
            arguments = json.loads(item.get("arguments") or "")
        except (TypeError, ValueError):
            return []
        patch = arguments.get("input") if isinstance(arguments, dict) else None
    if not isinstance(patch, str):
        return []
    files: list[dict[str, str]] = []
    for line in patch.splitlines():
        if line.startswith(_MOVE_TO) and files and files[-1]["kind"] == "update":
            files[-1]["kind"] = "delete"
            files.append({"path": line.removeprefix(_MOVE_TO).strip(), "kind": "add"})
            continue
        for header, kind in _PATCH_HEADERS.items():
            if line.startswith(header):
                files.append({"path": line.removeprefix(header).strip(), "kind": kind})
    return [file for file in files if file["path"]]


class PatchFilesCodexClient(CodexClient):
    """A client that names a patch's files on the request to approve it. Codex asks to approve a patch outside the
    task's folder before it sends the patch's item, and its request names no files. A thread started with raw events
    (``CodexEngine``) sends the model's ``apply_patch`` call first, so this client keeps each call's files until its
    request arrives (``PATCH_FILES``). It passes no raw item on."""

    def __init__(self, *, config: CodexConfig, approval_handler: ApprovalHandler | None = None) -> None:
        super().__init__(config=config, approval_handler=approval_handler)
        self._patches: dict[str, list[dict[str, str]]] = {}

    def _read_message(self) -> JsonObject:
        # The SDK's one reader thread reads every message in order, so a call's raw item comes before its request.
        while True:
            message = super()._read_message()
            params = message.get("params")
            if message.get("method") == RAW_ITEM_METHOD:
                self._keep_patch(params.get("item") if isinstance(params, dict) else None)
                continue
            if message.get("method") == FILE_CHANGE_METHOD and "id" in message and isinstance(params, dict):
                files = self._patches.pop(params.get("itemId"), None) if isinstance(params.get("itemId"), str) else None
                if files:
                    params[PATCH_FILES] = files
            return message

    def _keep_patch(self, item: object) -> None:
        files = patch_files(item)
        call_id = item.get("call_id") if isinstance(item, dict) else None
        if not files or not isinstance(call_id, str):
            return
        self._patches[call_id] = files
        while len(self._patches) > KEPT_PATCHES:
            del self._patches[next(iter(self._patches))]


@dataclass
class _OpenInput:
    message: JsonObject
    request: InputRequest[dict] | None = None
    withdrawn: Event = field(default_factory=Event)


def _matches_resolution(message: JsonObject, params: JsonObject) -> bool:
    original = message.get("params")
    return (
        isinstance(original, dict) and isinstance(params.get("threadId"), str)
        and original.get("threadId") == params["threadId"] and message["id"] == params.get("requestId")
    )


class LocalCodexClient(PatchFilesCodexClient):
    def __init__(self, *, config: CodexConfig, requests: LocalEngineRequests) -> None:
        super().__init__(config=config, approval_handler=requests)
        self._requests = requests
        self._input_ready = Condition()
        self._active: _OpenInput | None = None
        self._withdrawal: InputRequest[dict] | None = None
        self._queued: deque[JsonObject] = deque()
        self._replies: deque[tuple[JsonObject, JsonObject]] = deque()
        self._input_ids: set[int | str] = set()
        self._disconnected = False

    def _read_message(self) -> JsonObject:
        # Let the SDK route responses and notifications while the input worker
        # presents cards in the order their requests arrived.
        while True:
            message = super()._read_message()
            if "id" not in message or not isinstance(message.get("method"), str):
                if message.get("method") == "serverRequest/resolved" and isinstance(message.get("params"), dict):
                    self._withdraw_input(message["params"])
                return message
            self._queue_input(message)

    def _queue_input(self, message: JsonObject) -> None:
        request_id = message["id"]
        if not isinstance(request_id, (int, str)):
            raise TransportClosedError("Invalid Codex input request ID")
        with self._input_ready:
            if self._disconnected:
                raise TransportClosedError("Codex input connection closed")
            if request_id in self._input_ids:
                # A redelivery of a pending ID already has one reply in flight.
                return
            self._input_ids.add(request_id)
            if len(self._queued) >= MAX_QUEUED_INPUTS:
                if len(self._replies) >= MAX_QUEUED_INPUTS:
                    raise TransportClosedError("Codex input queue is full and its replies are backed up")
                logger.warning("Codex input queue is full; refusing an additional request")
                self._replies.append((message, {"error": {
                    "code": -32000, "message": "Cowork's input queue is full. Retry after an outstanding request closes.",
                }}))
            else:
                self._queued.append(message)
            self._input_ready.notify()

    def _run_inputs(self) -> None:
        # No pipe I/O runs on the reader, on the API thread resolving a future,
        # or under the condition that shutdown needs to wake this worker.
        try:
            while True:
                with self._input_ready:
                    self._input_ready.wait_for(
                        lambda: self._disconnected or self._withdrawal or self._replies
                        or (self._active is None and self._queued)
                    )
                    if self._disconnected:
                        return
                    withdrawal, self._withdrawal = self._withdrawal, None
                    if withdrawal is None:
                        if self._replies:
                            message, reply = self._replies.popleft()
                            active = None
                        else:
                            active = self._active = _OpenInput(self._queued.popleft())
                if withdrawal is not None:
                    try:
                        withdrawal.withdraw()
                    except Exception as exc:
                        # Both brokers settle the future even if its history write fails.
                        logger.warning("Could not save Codex input withdrawal (%s)", type(exc).__name__)
                elif active is not None:
                    self._open_input(active)
                else:
                    self._write_message({"id": message["id"], **reply})
                    with self._input_ready:
                        self._input_ids.discard(message["id"])
        except (OSError, TransportClosedError) as exc:
            self._disconnect_inputs(exc)

    def _open_input(self, active: _OpenInput) -> None:
        message = active.message
        method = message["method"]
        assert isinstance(method, str)
        params = message.get("params")
        try:
            request = self._requests.begin(
                method, params if isinstance(params, dict) else None, withdrawn=active.withdrawn,
            )
        except Exception as exc:
            logger.warning("Could not open Codex input request (%s)", type(exc).__name__)
            self._finish_input(active, {"error": {"code": -32603, "message": "Cowork could not open this input request"}})
            return
        with self._input_ready:
            active.request = request
            disconnected = self._disconnected
            if active.withdrawn.is_set() and not disconnected:
                self._withdrawal = request
        request.future.add_done_callback(partial(self._complete_input, active=active))
        if disconnected:
            request.abandon()

    def _withdraw_input(self, params: JsonObject) -> None:
        with self._input_ready:
            for message in self._queued:
                if _matches_resolution(message, params):
                    self._queued.remove(message)
                    self._input_ids.discard(message["id"])
                    return
            for item in self._replies:
                if _matches_resolution(item[0], params):
                    self._replies.remove(item)
                    self._input_ids.discard(item[0]["id"])
                    return
            active = self._active
            if active is None or active.withdrawn.is_set() or not _matches_resolution(active.message, params):
                return
            # The broker checks this signal before accepting a click, including
            # while its open is being persisted. The worker saves the withdrawal.
            active.withdrawn.set()
            self._withdrawal = active.request
            self._input_ready.notify()

    def _complete_input(self, future: Future[dict], *, active: _OpenInput) -> None:
        self._finish_input(active, {"result": future.result()})

    def _finish_input(self, active: _OpenInput, reply: JsonObject) -> None:
        with self._input_ready:
            if self._disconnected:
                return
            self._active = None
            if active.withdrawn.is_set():
                self._input_ids.discard(active.message["id"])
            else:
                self._replies.append((active.message, reply))
            self._input_ready.notify()

    def _write_message(self, payload: JsonObject) -> None:
        # The SDK registers an RPC waiter before it writes. A caller racing
        # with disconnect must either fail here or be woken by fail_all().
        with self._input_ready:
            if self._disconnected:
                raise TransportClosedError("Codex input connection closed")
        try:
            super()._write_message(payload)
        except (AttributeError, ValueError):
            # The SDK closes stdin and clears _proc during a concurrent close.
            with self._input_ready:
                if self._disconnected:
                    raise TransportClosedError("Codex input connection closed") from None
            raise

    def _disconnect_inputs(self, error: BaseException | None = None) -> None:
        with self._input_ready:
            if self._disconnected:
                return
            self._disconnected = True
            self._router.fail_all(error or TransportClosedError("Codex input connection closed"))
            self._queued.clear()
            self._replies.clear()
            self._input_ids.clear()
            active, self._active = self._active, None
            if active is not None:
                active.withdrawn.set()
            self._withdrawal = None
            self._input_ready.notify_all()
        if active is not None and active.request is not None:
            active.request.abandon()

    def close(self) -> None:
        process = self._proc
        try:
            self._disconnect_inputs()
        finally:
            # SDK close flushes stdin before terminating the child. Stop the
            # peer first so a writer inside flush can release the stream lock.
            try:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except Exception:
                        # A timed-out or failed wait must still release stdin.
                        if process.poll() is None:
                            process.kill()
                            process.wait(timeout=2)
            finally:
                super().close()

    def _reader_loop(self) -> None:
        try:
            Thread(target=self._run_inputs, name="codex-input", daemon=True).start()
            super()._reader_loop()
        finally:
            self._disconnect_inputs()
