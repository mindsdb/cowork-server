"""A send hands its turn the model and effort the turn runs on
(TurnContext.picks), which an Anton agent's observer compares with the
agent's recorded pick.

- The harness runs on the send's own picks, so a pick the send leaves out
  runs on Model Router or the default effort, whatever the chat saved.
- ``carried`` names the picks the send made: one it sent or one its reset
  names. A pick it leaves out with no reset is not the person's.
- A comparison side runs on its pin, whatever the send picked.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

import cowork.handlers.responses as responses_mod
from cowork.handlers.response_routing import DELEGATED_AGENTIC, RouteDecision
from cowork.server import create_app
from cowork.streaming import registry
from cowork.streaming.turn_observers import TurnContext, TurnPicks, register_turn_observer_factory

from _fakes import PausedHarness
from _turn_hooks import isolated_hooks


@pytest.fixture(autouse=True)
def _isolated():
    with isolated_hooks():
        yield
    registry.reset()


@pytest.fixture()
def contexts(monkeypatch) -> list[TurnContext]:
    """The context of every turn a send starts, with a harness that answers at once."""
    harness = PausedHarness()
    harness.release.set()
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)

    async def decide(**kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)
    seen: list[TurnContext] = []
    register_turn_observer_factory(factory=lambda context: seen.append(context))
    return seen


async def _send(client: httpx.AsyncClient, *, conversation_id: str, **body) -> None:
    response = await client.post(
        "/api/v1/responses/", json={"input": "hello", "stream": True, "conversation": conversation_id, **body},
    )
    assert response.status_code == 200, response.text
    handle = registry.get(conversation_id)
    await asyncio.wait_for(asyncio.gather(handle.task, return_exceptions=True), timeout=5)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://testserver")


async def test_each_turn_gets_the_picks_its_send_carried(contexts):
    conversation_id = "8c0d1f4e-5b6a-4c3d-9e2f-1a7b8c9d0e1f"
    async with _client() as client:
        await _send(client, conversation_id=conversation_id, model="picked-model", reasoning_effort="low")
        # The chat keeps its saved model for a send that leaves it out, as for a pinned model the
        # picker no longer offers, but the harness runs that turn on Model Router.
        await _send(client, conversation_id=conversation_id, reasoning_effort="high")
        saved = (await client.get(f"/api/v1/conversations/{conversation_id}")).json()
        await _send(client, conversation_id=conversation_id, reset_picks=["model", "reasoning_effort"])

    assert (saved["model"], saved["reasoningEffort"]) == ("picked-model", "high")
    assert [context.picks for context in contexts] == [
        TurnPicks(model="picked-model", effort="low"),
        TurnPicks(model=None, effort="high", carried=frozenset({"reasoning_effort"})),
        TurnPicks(model=None, effort=None),
    ]


async def test_a_comparison_sides_turn_gets_its_pin_whatever_the_send_picked(contexts, monkeypatch):
    monkeypatch.setattr(responses_mod, "blocked_connections", AsyncMock(return_value=[]))
    async with _client() as client:
        created = await client.post("/api/v1/comparisons/", json={"title": "Build a sales dashboard", "sides": [
            {"model": "kimi", "reasoningEffort": None}, {"model": "qwen", "reasoningEffort": "xhigh"},
        ]})
        assert created.status_code == 201, created.text
        side = created.json()["sides"][1]
        await _send(client, conversation_id=side["conversationId"], model="something-else", reasoning_effort="low")

    assert [context.picks for context in contexts] == [TurnPicks(model="qwen", effort="xhigh")]
