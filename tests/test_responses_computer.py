"""A turn gets the computer only when it says ``computer: true`` (ENG-5748).

The floating widget's turns say it. The handler runs every other turn on a
copy of its settings snapshot with computer_control_enabled off, so the
harness's _computer_config (tests/test_computer.py) sees it off and anton gets
no `computer` tool, whatever the person's setting says.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

import cowork.common.settings.user_settings as user_settings
import cowork.handlers.responses as responses_mod
from cowork.handlers.response_routing import DELEGATED_AGENTIC, RouteDecision
from cowork.schemas.responses import ResponsesRequest
from cowork.server import create_app
from cowork.streaming import registry

from _fakes import PausedHarness


class _SeesComputer(PausedHarness):
    """Records computer_control_enabled as each turn's harness reads it, and answers at once."""

    def __init__(self) -> None:
        super().__init__()
        self.release.set()
        self.seen: list[bool] = []

    def stream_response(self, **kwargs):
        self.seen.append(user_settings.get_user_settings().computer_control_enabled)
        return super().stream_response(**kwargs)


@pytest.fixture(autouse=True)
def _forget_turns():
    yield
    registry.reset()


async def _ask(monkeypatch, harness: _SeesComputer, *, stored: bool, **body) -> httpx.Response:
    async def decide(**_kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        put = await client.put(
            "/api/v1/settings/computer_control_enabled", json={"value": "true" if stored else "false"},
        )
        assert put.status_code == 200, put.text
        try:
            return await asyncio.wait_for(
                client.post(
                    "/api/v1/responses/",
                    json={"input": "hi", "stream": True, "conversation": str(uuid4()), **body},
                ),
                timeout=10,
            )
        finally:
            await client.delete("/api/v1/settings/computer_control_enabled")


@pytest.mark.parametrize(("stored", "body", "sees"), [
    (True, {"computer": True}, True),
    (True, {}, False),
    (True, {"computer": False}, False),
    (False, {"computer": True}, False),
    (False, {}, False),
])
async def test_only_a_turn_that_asks_with_the_setting_on_sees_the_computer(monkeypatch, stored, body, sees):
    harness = _SeesComputer()
    answered = await _ask(monkeypatch, harness, stored=stored, **body)
    assert answered.status_code == 200 and "response.completed" in answered.text, answered.text
    assert harness.seen == [sees]


@pytest.mark.parametrize("value", ["true", 1, "yes", None])
def test_computer_takes_only_a_real_boolean(value):
    assert ResponsesRequest(input="hi").computer is False
    assert ResponsesRequest(input="hi", computer=True).computer is True
    with pytest.raises(ValidationError):
        ResponsesRequest(input="hi", computer=value)


async def test_a_computer_turn_always_goes_to_the_agent(monkeypatch):
    """The route gate never answers a `computer: true` turn: only the agent
    has the `computer` tool, so a direct answer could only say it can't act.
    The gate here would answer directly if asked, and is never asked."""
    from cowork.handlers.response_routing import DIRECT_CONTEXT

    asked = []

    async def decide(**_kwargs):
        asked.append(_kwargs)
        return RouteDecision(route=DIRECT_CONTEXT, reason="gate", text="I can't open apps on your Mac.")

    harness = _SeesComputer()
    monkeypatch.setattr(responses_mod, "decide_route", decide)
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        await client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
        try:
            answered = await asyncio.wait_for(client.post("/api/v1/responses/", json={
                "input": "open Safari", "stream": True, "conversation": str(uuid4()), "computer": True,
            }), timeout=10)
        finally:
            await client.delete("/api/v1/settings/computer_control_enabled")
    assert answered.status_code == 200, answered.text
    assert "I can't open apps" not in answered.text
    assert harness.seen == [True]
    assert asked == []


def test_the_gate_finds_a_computer_turn_ineligible():
    from cowork.handlers.response_routing import ineligible_reason

    shape = {"has_non_text_input": False, "has_attachments": False, "has_disabled_connections": False}
    assert ineligible_reason(**shape) is None
    assert ineligible_reason(**shape, is_computer=True) == "computer_control"
