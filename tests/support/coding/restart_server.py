"""A real HTTP server for the Code mode process restart tests."""
from __future__ import annotations

import socket
from unittest.mock import patch

from fastapi import FastAPI
from pydantic import SecretStr
import uvicorn

from cowork.api.v1.endpoints import coding, coding_runtime
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding import service
from cowork.common.settings.user_settings import UserSettings
from cowork.db.session import get_session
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
