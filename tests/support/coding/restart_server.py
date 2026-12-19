"""A real HTTP server for the Code mode process restart tests."""
from __future__ import annotations

import socket
from unittest.mock import patch

from fastapi import FastAPI
import httpx
from pydantic import SecretStr
import uvicorn

from cowork.api.v1.endpoints import coding, coding_runtime
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding import service
from cowork.coding.runtime_client import RemoteRuntimeClient
from cowork.coding.runtime_worker import CodeOnlyRuntime
from cowork.common.settings.user_settings import UserSettings
from cowork.db.session import get_session
# Code Projects are desktop Projects, whose mapper needs Schedule. The full
# server's routers import it; this process serves only Code mode.
import cowork.models.schedule  # noqa: F401
from tests.support.coding.service_fakes import CREDS, FakeEngine, FakeSession


class RestartSession(FakeSession):
    def start_turn(self, prompt, attachments=()):
        self.engine.block_until_release = prompt == "Hold this turn open"
        self.engine.release_timeout = 180
        return super().start_turn(prompt, attachments)


class RestartEngine(FakeEngine):
    def open_session(self, *, existing_session_id, **kwargs):
        # Closing a fork's source releases only that task's engine.
        return RestartSession(FakeEngine(), existing_session_id)


class ApprovalSession(FakeSession):
    def __init__(self, engine, existing_session_id, approval_handler):
        super().__init__(engine, existing_session_id)
        self.approval_handler = approval_handler

    def events(self, turn_id):
        if self.engine.prompts[-1] == "Ask for approval":
            decision = self.approval_handler("item/commandExecution/requestApproval", {"command": "echo ready"})
            assert decision == {"decision": "accept"}
        yield from super().events(turn_id)


class ApprovalEngine(FakeEngine):
    def open_session(self, *, existing_session_id, approval_handler, **kwargs):
        return ApprovalSession(self, existing_session_id, approval_handler)


def run_worker(root, server_url, identity, poll_failed):
    # The parent holds the listening socket across the restart. A short read
    # timeout lets a real command poll observe the gap between server processes.
    class ObservedTransport(httpx.HTTPTransport):
        def handle_request(self, request):
            try:
                return super().handle_request(request)
            except httpx.TransportError:
                if request.url.path.endswith("/commands/claim"):
                    poll_failed.set()
                raise

    registry = CodingEngineRegistry()
    registry.register(ApprovalEngine())
    with httpx.Client(transport=ObservedTransport(), timeout=2, trust_env=False) as http:
        client = RemoteRuntimeClient(server_url, identity, http)
        runtime = CodeOnlyRuntime(root, client, registry)
        for _ in range(2):
            while not runtime.run_once(wait_seconds=1):
                pass


def serve(listener: socket.socket) -> None:
    registry = CodingEngineRegistry()
    registry.register(RestartEngine())
    settings = UserSettings.model_construct(
        coding_agent_engine="fake",
        coding_agent_model="fake-model",
        minds_url=CREDS.minds_url,
        minds_api_key=SecretStr(CREDS.minds_api_key),
    )
    app = FastAPI()
    app.include_router(coding.router, prefix="/api/v1/coding")
    app.include_router(coding_runtime.router, prefix="/api/v1/coding/runtime")
    app.dependency_overrides[get_session] = lambda: None
    with (
        patch.object(coding, "_settings", return_value=settings),
        patch.object(service, "engine_registry", registry),
    ):
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
