"""A reply on a router names the model that answered it (ENG-5543)."""

from __future__ import annotations

import json

from anton.core.llm.provider import StreamTextDelta
from cowork.harnesses.anton_harness.served_models import (
    ServedModels,
    calls_from_wire,
    served_models_payload,
)
from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream
from cowork.turnqueue import producer as prod


async def _events(*items):
    for item in items:
        yield item


async def _frames(*items, event_sink=None) -> list[tuple[str, dict]]:
    chunks = [c async for c in format_responses_stream(_events(*items), model="auto", event_sink=event_sink)]
    frames = []
    for chunk in chunks:
        head, body = chunk.split("data:", 1)
        frames.append((head.removeprefix("event: ").strip(), json.loads(body)))
    return frames


def test_the_reply_is_the_last_planning_call():
    calls = (
        ("planning", "auto", "claude-sonnet-5-5"),
        ("coding", "auto", "claude-haiku-5-5"),
        ("planning", "auto", "claude-opus-5-5"),
    )
    assert served_models_payload(calls) == {
        "model": "auto", "served": "claude-opus-5-5", "also": ["claude-sonnet-5-5", "claude-haiku-5-5"],
    }


def test_also_leaves_out_calls_sent_to_another_model():
    calls = (("coding", "haiku", "claude-haiku-5-5"), ("planning", "latest:auto", "claude-opus-5-5"))
    assert served_models_payload(calls) == {"model": "auto", "served": "claude-opus-5-5", "also": []}


def test_no_planning_call_means_no_label():
    assert served_models_payload((("coding", "auto", "claude-haiku-5-5"),)) is None


def test_calls_from_wire_drops_malformed_entries():
    raw = [["planning", "auto", "claude-opus-5-5"], ["planning", "auto"], "x", ["planning", "auto", ""], 3]
    assert calls_from_wire(raw) == (("planning", "auto", "claude-opus-5-5"),)
    assert calls_from_wire(None) == ()


def test_the_producer_rebuilds_the_pod_line():
    events = prod.step_stream_events({"step": "served_models", "calls": [["planning", "auto", "claude-opus-5-5"]]})
    assert events == [ServedModels(calls=(("planning", "auto", "claude-opus-5-5"),))]
    assert prod.step_stream_events({"step": "served_models", "calls": []}) == []


async def test_the_formatter_sends_and_saves_one_event_before_the_answer_completes():
    recorded = []
    frames = await _frames(
        StreamTextDelta(text="Hello."),
        ServedModels(calls=(("planning", "auto", "claude-opus-5-5"),)),
        event_sink=lambda event_type, data: recorded.append(event_type),
    )
    names = [name for name, _ in frames]
    assert names.count("response.served_models") == 1
    assert names.index("response.served_models") < names.index("response.completed")
    payload = dict(frames)["response.served_models"]
    assert (payload["model"], payload["served"], payload["also"]) == ("auto", "claude-opus-5-5", [])
    assert "response.served_models" in recorded, "saved with the turn, so reload shows the label"


async def test_a_turn_without_it_sends_nothing():
    frames = await _frames(StreamTextDelta(text="Hello."))
    assert "response.served_models" not in [name for name, _ in frames]
