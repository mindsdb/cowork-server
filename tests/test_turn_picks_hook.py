"""A send that changes a conversation's model or effort pick reaches the
turn picks hooks (turn_observers.register_turn_picks_hook).

- ConversationService.record_turn_picks returns the change it saved as a
  typed TurnPicksChange, which names the harness the send runs on, and None
  when the picks stay as saved.
- ResponsesHandler hands the change to the hooks after its unit commits,
  only for an interactive send a person made, never for a scheduled run.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from cowork.handlers.responses import ResponsesHandler
from cowork.harnesses import base as harness_base
from cowork.services.conversations import ConversationService
from cowork.streaming.turn_observers import TurnPicksChange, register_turn_picks_hook

from _turn_hooks import isolated_hooks


@pytest.fixture(autouse=True)
def _isolated():
    with isolated_hooks():
        yield


# ── record_turn_picks ─────────────────────────────────────────────────


class _Session:
    def __init__(self) -> None:
        self.commits = 0

    def add(self, row) -> None:
        pass

    def commit(self) -> None:
        self.commits += 1

    def refresh(self, row) -> None:
        pass


def _service() -> tuple[ConversationService, _Session]:
    service = object.__new__(ConversationService)
    session = _Session()
    service.session = session
    return service, session


def _conversation(*, model: str | None, effort: str | None) -> SimpleNamespace:
    return SimpleNamespace(id=uuid4(), model=model, reasoning_effort=effort)


def test_a_new_model_pick_is_returned_as_a_typed_change():
    service, session = _service()
    conversation = _conversation(model="old-model", effort="low")

    change = service.record_turn_picks(
        conversation=conversation, harness="anton", model="new-model", reasoning_effort=None,
    )

    assert change == TurnPicksChange(
        conversation_id=str(conversation.id), harness="anton",
        from_model="old-model", to_model="new-model", model_changed=True,
        from_effort="low", to_effort="low", effort_changed=False,
    )
    assert (conversation.model, conversation.reasoning_effort) == ("new-model", "low")
    assert session.commits == 1


def test_a_reset_to_model_router_names_no_model():
    service, _session = _service()
    conversation = _conversation(model="old-model", effort="high")

    change = service.record_turn_picks(
        conversation=conversation, harness="anton", model=None, reasoning_effort="low", reset=("model",),
    )

    assert (change.from_model, change.to_model, change.model_changed) == ("old-model", None, True)
    assert (change.from_effort, change.to_effort, change.effort_changed) == ("high", "low", True)


@pytest.mark.parametrize(
    ("model", "effort"),
    [("old-model", "low"), (None, None), ("old-model", None)],
    ids=["same-picks", "picks-left-out", "effort-left-out"],
)
def test_picks_that_stay_as_saved_return_none_and_commit_nothing(model, effort):
    service, session = _service()
    conversation = _conversation(model="old-model", effort="low")

    assert service.record_turn_picks(
        conversation=conversation, harness="anton", model=model, reasoning_effort=effort,
    ) is None
    assert session.commits == 0


# ── the hook, through a send ──────────────────────────────────────────


class _StubHarness:
    """One text delta, then a clean end of turn."""

    id = "stub"

    def stream_response(self, **kwargs):
        self.conversation = kwargs["conversation"]
        return None

    async def formatter(self, stream, model, event_sink, **_kwargs):
        event_sink("response.output_text.delta", {"type": "response.output_text.delta", "delta": "ok"})
        if False:
            yield


@pytest.fixture()
def harness():
    return _StubHarness()


@pytest.fixture()
def client(harness):
    from cowork.server import create_app

    with patch("cowork.handlers.responses.get_harness", return_value=harness):
        yield TestClient(create_app())


@pytest.fixture()
def changes() -> list[TurnPicksChange]:
    seen: list[TurnPicksChange] = []
    register_turn_picks_hook(hook=seen.append)
    return seen


def _send(client, **body) -> None:
    resp = client.post("/api/v1/responses/", json={"input": "hello", "stream": False, **body})
    assert resp.status_code == 200, resp.text


def test_a_send_that_changes_the_picks_reaches_the_hook_once(client, harness, changes):
    # The first send stores its picks on the new conversation: no change.
    _send(client, model="picked-model", reasoning_effort="low")
    assert changes == []
    conversation_id = str(harness.conversation.id)

    _send(client, conversation=conversation_id, model="other-model", reasoning_effort="low")
    # The account's default harness, as the send names none.
    assert changes == [TurnPicksChange(
        conversation_id=conversation_id, harness="anton",
        from_model="picked-model", to_model="other-model", model_changed=True,
        from_effort="low", to_effort="low", effort_changed=False,
    )]

    # The same picks again change nothing.
    _send(client, conversation=conversation_id, model="other-model", reasoning_effort="low")
    assert len(changes) == 1

    # Back to Model Router and the default effort.
    _send(client, conversation=conversation_id, reset_picks=["model", "reasoning_effort"])
    assert (changes[-1].to_model, changes[-1].to_effort) == (None, None)
    assert changes[-1].model_changed and changes[-1].effort_changed


def test_the_change_names_the_harness_the_send_runs_on(client, harness, changes, monkeypatch):
    """The server registers only Anton's responses harness today, so "second"
    is a test double registered as a second responses harness would be. A
    pick that names no registered harness runs on the account's default, and
    its change names that one."""
    monkeypatch.setitem(harness_base._registry, "second", _StubHarness)
    _send(client, model="picked-model")
    conversation_id = str(harness.conversation.id)

    _send(client, conversation=conversation_id, harness="second", model="other-model")
    _send(client, conversation=conversation_id, harness="unregistered", model="picked-model")

    assert [(change.harness, change.to_model) for change in changes] == [
        ("second", "other-model"), ("anton", "picked-model"),
    ]


def test_a_chat_created_with_its_picks_stores_both_so_its_first_send_changes_none(client, changes):
    """Factory creates an agent's chat with the model and effort it launched
    with, before the first send. That send carries the same picks."""
    created = client.post("/api/v1/conversations/", json={
        "topic": "agent", "model": "picked-model", "reasoningEffort": "high",
    })
    assert created.status_code == 201, created.text
    assert (created.json()["model"], created.json()["reasoningEffort"]) == ("picked-model", "high")

    _send(client, conversation=created.json()["id"], model="picked-model", reasoning_effort="high")

    assert changes == []


def test_a_scheduled_run_s_picks_reach_no_hook(client, harness, changes, monkeypatch):
    _send(client, model="picked-model")
    conversation_id = str(harness.conversation.id)
    monkeypatch.setattr(
        "cowork.api.v1.endpoints.responses.ResponsesHandler",
        partial(ResponsesHandler, interactive=False, schedule_id="schedule-1"),
    )

    _send(client, conversation=conversation_id, model="other-model")

    assert changes == []
    # The pick itself is still saved as the conversation's.
    assert client.get(f"/api/v1/conversations/{conversation_id}").json()["model"] == "other-model"


def test_a_failing_hook_leaves_the_send_alone(client, harness):
    def broken(change: TurnPicksChange) -> None:
        raise RuntimeError("hook down")

    register_turn_picks_hook(hook=broken)
    _send(client, model="picked-model")
    _send(client, conversation=str(harness.conversation.id), model="other-model")
