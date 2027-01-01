"""The server's own read of the person's work for the voice operator's
"Right now" block (ENG-5748): their latest task, from the database."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cowork.api.v1.router import api_router
from cowork.principal import get_principal
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_open_session
from cowork.models.conversation import Conversation
from cowork.services import voice_screen


def test_the_work_is_the_persons_latest_task_read_by_the_server(monkeypatch):
    # The test checks what the read finds, not how fast: a loaded runner can
    # take longer than the operator's 0.5 s for a real database read.
    monkeypatch.setattr(voice_screen, "WORK_TIMEOUT_S", 30)
    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_principal] = lambda: None
    client = TestClient(app)
    created = client.post("/api/v1/conversations/", json={"title": "Voice screen work probe"})
    assert created.status_code in (200, 201), created.text
    try:
        # SQLite's creation time is in whole seconds: a task another test made in the same second would tie.
        with get_open_session() as db:
            db.get(Conversation, UUID(created.json()["id"])).created_at = datetime.now(timezone.utc) + timedelta(minutes=1)
            db.commit()
        work = asyncio.run(voice_screen.work_now(LOCAL_SCOPE))
        assert work is not None
        assert work.task == "Voice screen work probe" and work.status == "idle"

        async def running(scope):
            return {"in_flight": [{"conversation_id": created.json()["id"]}]}

        busy = asyncio.run(voice_screen.work_now(LOCAL_SCOPE, running))
        assert busy is not None and busy.status == "running"
    finally:
        client.delete(f"/api/v1/conversations/{created.json()['id']}")


def test_a_read_that_fails_is_none(monkeypatch):
    async def boom(scope, running_turns):
        raise RuntimeError("db down")

    monkeypatch.setattr(voice_screen, "_work_now", boom)
    assert asyncio.run(voice_screen.work_now(LOCAL_SCOPE)) is None
