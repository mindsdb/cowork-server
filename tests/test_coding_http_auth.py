"""Exercise the desktop approval, question, and SSE routes with the real bearer middleware."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from cowork import app_secret
from cowork.api.v1.endpoints import coding
from cowork.coding.contracts import CodingEvent, EventType, SessionStatus
from cowork.common.settings.app_settings import get_app_settings
from tests._launch_handoff import PROOF, TOKEN
from tests.support.coding.http import serve_coding_app
from tests.support.coding.service_fakes import CREDS, wait_for_status
from test_coding_approval_lifecycle import make_task
from test_coding_command_approvals import request as command_request
from test_coding_task_control_lifecycle import task as make_question_task

BEARER = {"Authorization": f"Bearer {TOKEN}"}
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


@pytest.fixture
async def desktop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handoff_held) -> AsyncIterator[httpx.AsyncClient]:
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "desktop"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    get_app_settings.cache_clear()
    async with serve_coding_app() as port:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}/api/v1/coding/", trust_env=False) as client:
            yield client


async def require_bearer(client: httpx.AsyncClient, method: str, path: str, body: dict | None = None) -> None:
    # Keep the desktop proof valid so only bearer authentication can refuse the request.
    for headers in (WINDOW, {**WINDOW, "Authorization": "Bearer invalid-test-token"}):
        async with client.stream(method, path, headers=headers, json=body) as response:
            assert response.status_code == 401


async def test_approval_resumes_only_after_an_authenticated_desktop_decision(desktop, tmp_path, monkeypatch):
    service, engine, task = make_task(tmp_path)
    monkeypatch.setattr(coding, "_service", lambda: service)
    engine.next_request = command_request()
    service.submit_turn(task.id, "Run the command", CREDS)
    pending = wait_for_status(service, task.id, SessionStatus.awaiting_approval).pending_approval
    assert pending
    path = f"sessions/{task.id}/approvals/{pending.id}"
    decision = {"decision": "approve_once"}
    await require_bearer(desktop, "POST", path, decision)
    assert (await desktop.post(path, headers=BEARER, json=decision)).status_code == 403
    assert service.get_session(task.id).pending_approval == pending
    response = await desktop.post(path, headers=BEARER | WINDOW, json=decision)
    assert response.status_code == 200, response.text
    assert response.json()["pending_approval"] is None
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "accept"}]


async def test_question_delivers_only_the_authenticated_desktop_answer(desktop, tmp_path, monkeypatch):
    service, engine, task = make_question_task(tmp_path)
    monkeypatch.setattr(coding, "_service", lambda: service)
    engine.next_question = True
    service.submit_turn(task.id, "Ask about layout", CREDS)
    pending = wait_for_status(service, task.id, SessionStatus.awaiting_approval).pending_question
    assert pending
    path = f"sessions/{task.id}/questions/{pending.id}"
    answer = {"answers": {"layout": ["Compact"]}}
    await require_bearer(desktop, "POST", path, answer)
    assert (await desktop.post(path, headers=BEARER, json=answer)).status_code == 403
    assert service.get_session(task.id).pending_question == pending
    response = await desktop.post(path, headers=BEARER | WINDOW, json=answer)
    assert response.status_code == 200, response.text
    assert response.json()["pending_question"] is None
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.answers == [{"answers": {"layout": {"answers": ["Compact"]}}}]


@pytest.mark.parametrize("stream", ["session", "terminal", "named-terminal"])
async def test_authenticated_desktop_receives_a_stream_event(desktop, tmp_path, monkeypatch, stream):
    service, _, task = make_task(tmp_path)
    monkeypatch.setattr(coding, "_service", lambda: service)
    if stream == "session":
        event = service.store.append_event(task.id, CodingEvent(type=EventType.agent_message, text="Hello"))
        path = f"sessions/{task.id}/stream?after={event.seq - 1}"
        expected_type = "coding-event"
        expected_data = event.model_dump(mode="json")
    else:
        tab = service.create_terminal_tab(task.id, "Output")
        suffix = f"terminals/{tab.id}" if stream == "named-terminal" else "terminal"
        path = f"sessions/{task.id}/{suffix}/stream"
        expected_type = "terminal-state"
        expected_data = service.terminal_tab(task.id, tab.id).model_dump(mode="json")
    await require_bearer(desktop, "GET", path)
    async with asyncio.timeout(10), desktop.stream("GET", path, headers=BEARER) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = response.aiter_lines()
        async for line in lines:
            if line.startswith("event: "):
                assert line == f"event: {expected_type}"
                data = await anext(lines)
                assert data.startswith("data: ")
                assert json.loads(data.removeprefix("data: ")) == expected_data
                break
        else:
            pytest.fail("Stream ended before the expected event")
