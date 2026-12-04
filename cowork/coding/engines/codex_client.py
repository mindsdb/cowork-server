"""Defer desktop user input without parking the pinned SDK's only reader."""
from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from threading import RLock

from openai_codex.client import CodexClient, CodexConfig
from openai_codex.errors import TransportClosedError
from openai_codex.models import JsonObject

from cowork.coding.input_request import InputRequest
from cowork.coding.service_questions import LocalEngineRequests, USER_INPUT_METHOD

logger = logging.getLogger(__name__)


@dataclass
class _OpenInput:
    message: JsonObject
    request: InputRequest[dict]
    withdrawn: bool = False


def _matches_resolution(message: JsonObject, params: JsonObject) -> bool:
    original = message.get("params")
    return (
        isinstance(original, dict) and isinstance(params.get("threadId"), str)
        and original.get("threadId") == params["threadId"] and message["id"] == params.get("requestId")
    )


class LocalCodexClient(CodexClient):
    def __init__(self, *, config: CodexConfig, requests: LocalEngineRequests) -> None:
        super().__init__(config=config, approval_handler=requests)
        self._requests = requests
        self._input_lock = RLock()
        self._active: _OpenInput | None = None
        self._queued: JsonObject | None = None
        self._disconnected = False

    def _read_message(self) -> JsonObject:
        # The SDK immediately writes its synchronous handler's return value.
        # Consume input requests here. Responses and notifications continue
        # through the SDK's normal dispatch, including while a card is open.
        while True:
            message = super()._read_message()
            if "id" not in message or not isinstance(message.get("method"), str):
                if message.get("method") == "serverRequest/resolved" and isinstance(message.get("params"), dict):
                    self._withdraw_input(message["params"])
                return message
            with self._input_lock:
                if self._disconnected:
                    raise TransportClosedError("Codex input connection closed")
                self._dispatch_input(message)

    def _dispatch_input(self, message: JsonObject) -> None:
        if self._active is None:
            self._open_input(message)
            return
        is_question = message["method"] == USER_INPUT_METHOD
        if is_question != (self._active.message["method"] == USER_INPUT_METHOD) and self._queued is None:
            # The synchronous SDK showed these in arrival order. Retain one
            # of the other kind so a question cannot hide an active approval.
            self._queued = message
            return
        result = {"answers": {}} if is_question else {"decision": "decline"}
        self._write_message({"id": message["id"], "result": result})

    def _open_input(self, message: JsonObject) -> None:
        method = message["method"]
        assert isinstance(method, str)
        params = message.get("params")
        try:
            request = self._requests.begin(method, params if isinstance(params, dict) else None)
        except Exception as exc:
            # A stopped turn or a failed store write cannot authorize a tool.
            # Avoid putting request arguments or private answers in the error.
            logger.warning("Could not open Codex input request (%s)", type(exc).__name__)
            self._write_message({
                "id": message["id"],
                "error": {"code": -32603, "message": "Cowork could not open this input request"},
            })
            return
        active = self._active = _OpenInput(message=message, request=request)
        request.future.add_done_callback(partial(self._complete_input, active=active))

    def _withdraw_input(self, params: JsonObject) -> None:
        with self._input_lock:
            if self._queued is not None and _matches_resolution(self._queued, params):
                self._queued = None
            active = self._active
            if active is None or not _matches_resolution(active.message, params):
                return
            # Codex can clear an input on interrupt or turn completion. It no
            # longer wants a reply, even if a concurrent click is being saved.
            active.withdrawn = True
        active.request.withdraw()

    def _complete_input(self, future: Future[dict], *, active: _OpenInput) -> None:
        with self._input_lock:
            self._active = None
            queued, self._queued = self._queued, None
            if self._disconnected:
                return
            try:
                if not active.withdrawn:
                    self._write_message({"id": active.message["id"], "result": future.result()})
                if queued is not None:
                    self._open_input(queued)
            except (OSError, TransportClosedError) as exc:
                self._disconnected = True
                self._router.fail_all(exc)

    def _write_message(self, payload: JsonObject) -> None:
        # The SDK registers an RPC waiter before it writes. Once the reader
        # exits, a new caller must fail here instead of waiting for a reply.
        with self._input_lock:
            if self._disconnected:
                raise TransportClosedError("Codex input connection closed")
            super()._write_message(payload)

    def _disconnect_inputs(self) -> None:
        with self._input_lock:
            self._disconnected = True
            self._router.fail_all(TransportClosedError("Codex input connection closed"))
            self._queued = None
            active, self._active = self._active, None
        if active is not None:
            active.request.abandon()

    def close(self) -> None:
        process = self._proc
        try:
            self._disconnect_inputs()
        finally:
            try:
                super().close()
            except Exception:
                # The SDK clears _proc before it closes stdin. If that fails,
                # it never reaches terminate() and the child can still own a thread.
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait(timeout=2)
                raise

    def _reader_loop(self) -> None:
        try:
            super()._reader_loop()
        finally:
            self._disconnect_inputs()
