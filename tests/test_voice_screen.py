"""The server's own read of the person's work for the voice operator's
"Right now" block (ENG-5748): their latest task, from the database."""
from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cowork.api.v1.router import api_router
from cowork.principal import get_principal
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import voice_screen


def test_the_work_is_the_persons_latest_task_read_by_the_server():
    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_principal] = lambda: None
    client = TestClient(app)
    created = client.post("/api/v1/conversations/", json={"title": "Voice screen work probe"})
    assert created.status_code in (200, 201), created.text
    try:
        work = asyncio.run(voice_screen.work_now(LOCAL_SCOPE))
        assert work is not None
        assert work.title == "Voice screen work probe" and work.status == "idle"
    finally:
        client.delete(f"/api/v1/conversations/{created.json()['id']}")


def test_a_read_that_fails_is_none(monkeypatch):
    async def boom(scope):
        raise RuntimeError("db down")

    monkeypatch.setattr(voice_screen, "_work_now", boom)
    assert asyncio.run(voice_screen.work_now(LOCAL_SCOPE)) is None
