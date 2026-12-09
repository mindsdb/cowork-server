"""A send's model and effort picks reach an Anton agent's records only when
the send picked Anton, and each is measured from the agent's own pick.

The conversation saves every send's picks, whichever harness the send runs on
(``ConversationService.record_turn_picks``), so a send on another harness in
the agent's chat moves the conversation's picks, which the agent never ran on.
The server registers only Anton's responses harness today, so ``SECOND`` is a
test double registered as a second responses harness would be.
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel

from cowork.db import session as db_session
from cowork.factory.anton_events import AntonEvents
from cowork.factory.lineage import run_factory_migrations
from cowork.harnesses import base as harness_base
from cowork.server import create_app
from cowork.streaming.turn_observers import register_turn_picks_hook
from tests._turn_hooks import isolated_hooks
from tests.factory.test_anton_events import MODEL, after_launch, agent_row, launch_anton

SECOND = "second"
OTHER_MODEL = "gpt-5.1"


class _StubHarness:
    """One text delta, then a clean end of turn."""

    id = "stub"

    def stream_response(self, **_kwargs):
        return None

    async def formatter(self, stream, model, event_sink, **_kwargs):
        event_sink("response.output_text.delta", {"type": "response.output_text.delta", "delta": "ok"})
        if False:
            yield


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    # The app's own tables, beside Factory's in the one database file, as on a local server.
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    return factory_home


@pytest.fixture
def adapter(store):
    """The Anton adapter with only its picks hook registered, so no send's turn writes a record of its own."""
    with isolated_hooks():
        adapter = AntonEvents(db_uri=store.db_uri)
        adapter.start()
        register_turn_picks_hook(hook=adapter.picks_changed)
        yield adapter
        adapter.close(timeout=5)


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setitem(harness_base._registry, SECOND, _StubHarness)
    with patch("cowork.handlers.responses.get_harness", return_value=_StubHarness()):
        yield TestClient(create_app())


class AgentChat:
    """Sends in an Anton agent's chat, as the window sends them, each with its model and effort picks."""

    def __init__(self, *, client, adapter, store, project, agent):
        self.client = client
        self.adapter = adapter
        self.store = store
        self.project = project
        self.agent = agent

    def send(self, *, harness=None, model=MODEL, effort=None, reset=()) -> None:
        body = {"input": "Go on", "stream": False, "conversation": self.agent, "model": model,
                "reset_picks": list(reset)}
        if harness is not None:
            body["harness"] = harness
        if effort is not None:
            body["reasoning_effort"] = effort
        response = self.client.post("/api/v1/responses/", json=body)
        assert response.status_code == 200, response.text
        assert self.adapter.writer.flush()

    def pick_events(self) -> list[tuple]:
        """Each model or effort change the agent's records hold: its kind, source, from and to."""
        return [
            (row.kind, row.source, *(row.data[key] for key in (("from_model", "to_model") if row.kind == "model.changed"
                                                                 else ("from_effort", "to_effort"))))
            for row in after_launch(store=self.store, session_id=self.agent)
            if row.kind in {"model.changed", "effort.changed"}
        ]

    def agent_pick(self) -> tuple[str | None, str | None]:
        pick = agent_row(store=self.store, project=self.project, session_id=self.agent).pick
        return pick.model, pick.effort

    def saved_picks(self) -> tuple[str | None, str | None]:
        saved = self.client.get(f"/api/v1/conversations/{self.agent}").json()
        return saved["model"], saved["reasoningEffort"]


@pytest.fixture
def chat(client, adapter, store, factory_work_item_project) -> AgentChat:
    """An agent launched at medium effort, whose chat its first send creates on the same picks."""
    agent = launch_anton(store=store, project=factory_work_item_project, effort="medium")
    chat = AgentChat(client=client, adapter=adapter, store=store, project=factory_work_item_project, agent=agent)
    chat.send(effort="medium")
    return chat


def test_a_send_on_another_harness_in_the_agents_chat_changes_none_of_its_picks(chat):
    chat.send(harness=SECOND, model=OTHER_MODEL, effort="high")
    # The conversation took the send's picks, so the picks hook was called with a change.
    assert chat.saved_picks() == (OTHER_MODEL, "high")
    assert chat.pick_events() == []
    assert chat.agent_pick() == (MODEL, "medium")


def test_an_anton_send_back_on_the_agents_own_picks_after_another_harness_changes_none(chat):
    """The send back moves the conversation's picks from the other harness's
    to the agent's own, which the agent never left."""
    chat.send(harness=SECOND, model=OTHER_MODEL, effort="high")
    chat.send(effort="medium")
    assert chat.saved_picks() == (MODEL, "medium")
    assert chat.pick_events() == []
    assert chat.agent_pick() == (MODEL, "medium")


def test_a_reset_to_the_default_effort_stores_one_effort_change_from_high(chat):
    chat.send(effort="high")
    # The window's send when the person goes back to the default effort: no effort, and its reset.
    chat.send(reset=["reasoning_effort"])
    assert chat.pick_events() == [
        ("effort.changed", "window", "medium", "high"), ("effort.changed", "window", "high", None),
    ]
    assert chat.agent_pick() == (MODEL, None)
