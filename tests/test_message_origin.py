"""A message a voice call hands to the agent says so (ENG-5766): POST
/responses takes ``origin: "voice"``, the user message it stores keeps it, and
every read of the conversation's messages returns it as the message's
``origin``, so the chat can leave the bubble out on any device. Typed messages
have none, and any other value is dropped."""
from __future__ import annotations

from uuid import uuid4

import httpx
import pytest

import cowork.handlers.responses as responses_mod
from cowork.handlers.response_routing import DELEGATED_AGENTIC, RouteDecision
from cowork.schemas.responses import ResponsesRequest
from cowork.server import create_app
from cowork.streaming import registry, sse_frame

from _fakes import PausedHarness


@pytest.fixture(autouse=True)
def _forget_turns():
    yield
    registry.reset()


class _Answers(PausedHarness):
    async def formatter(self, stream, model, event_sink, **_kwargs):
        yield sse_frame("response.created", {"type": "response.created"})
        delta = {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "m", "delta": "On it."}
        event_sink("response.output_text.delta", delta)
        yield sse_frame("response.output_text.delta", delta)
        yield sse_frame("response.completed", {"type": "response.completed", "response": {"output": []}})


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: _Answers())

    async def decide(**kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)


async def _send_and_read(**extra) -> tuple[dict, dict]:
    """The stored user message, as the whole list and as a page return it."""
    conversation_id = str(uuid4())
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        sent = await client.post(
            "/api/v1/responses/",
            json={"input": "Find flights to Lisbon.", "stream": True, "conversation": conversation_id, **extra},
        )
        assert sent.status_code == 200, sent.text
        whole = (await client.get(f"/api/v1/conversations/{conversation_id}/items")).json()
        page = (await client.get(f"/api/v1/conversations/{conversation_id}/items", params={"limit": 10})).json()
    page_items = page["items"] if isinstance(page, dict) else page
    (user,) = [item for item in whole if item["role"] == "user"]
    (paged,) = [item for item in page_items if item["role"] == "user"]
    return user, paged


async def test_a_voice_message_keeps_its_origin_and_every_read_returns_it(agent):
    user, paged = await _send_and_read(origin="voice")
    assert user["origin"] == "voice"
    assert paged["origin"] == "voice"
    assert user["content"] == "Find flights to Lisbon."


async def test_a_typed_message_has_no_origin(agent):
    user, paged = await _send_and_read()
    assert "origin" not in user and "origin" not in paged


@pytest.mark.parametrize("junk", ["typed", "VOICE", "voice ", "", 1, True, {"kind": "voice"}, ["voice"], None])
async def test_any_other_origin_is_dropped(agent, junk):
    user, _paged = await _send_and_read(origin=junk)
    assert "origin" not in user


@pytest.mark.parametrize(("sent", "kept"), [("voice", "voice"), ("chat", None), (None, None), (7, None)])
def test_the_request_keeps_only_a_voice_origin(sent, kept):
    assert ResponsesRequest(input="hi", origin=sent).origin == kept
    assert ResponsesRequest(input="hi").origin is None
