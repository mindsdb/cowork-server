"""An Anton agent's model and effort change only when one of its own turns
runs on other picks than the agent's, measured from the agent's own pick.

Each turn runs on the picks its send carried (``TurnContext.picks``), while
the conversation saves them for the composer, whichever harness the send runs
on (``ConversationService.record_turn_picks``), and keeps a saved pick the send
leaves out. The agent's observer compares the turn's picks with the agent's
recorded pick when its turn starts, so a send on another harness changes none
of the agent's picks, and an Anton send on other picks changes them, whatever
the conversation saved. The server registers only Anton's responses harness
today, so ``SECOND`` is a test double registered as a second responses harness
would be.
"""

import asyncio

import httpx
import pytest
from sqlmodel import SQLModel

import cowork.handlers.responses as responses_mod
from cowork.db import session as db_session
from cowork.factory.anton_events import AntonEvents
from cowork.factory.lineage import run_factory_migrations
from cowork.handlers.response_routing import DELEGATED_AGENTIC, RouteDecision
from cowork.harnesses import base as harness_base
from cowork.server import create_app
from cowork.streaming import registry
from tests._fakes import PausedHarness
from tests._turn_hooks import WRITE_WAIT_SECONDS, isolated_hooks
from tests.factory.test_anton_events import MODEL, after_launch, agent_row, launch_anton

SECOND = "second"
OTHER_MODEL = "gpt-5.1"


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    # The app's own tables, beside Factory's in the one database file, as on a local server.
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    return factory_home


@pytest.fixture
def adapter(store):
    """The Anton adapter, registered as the server's start registers it."""
    with isolated_hooks():
        adapter = AntonEvents(db_uri=store.db_uri)
        adapter.start()
        adapter.register()
        yield adapter
        adapter.close(timeout=5)
    registry.reset()


class _NamedHarness(PausedHarness):
    """A harness that answers at once under the id the handler names in the turn's ``response.created``."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.id = name
        self.release.set()


@pytest.fixture
def harness(monkeypatch) -> None:
    """Each harness answers at once, through the agent's own path rather than a direct answer."""
    monkeypatch.setitem(harness_base._registry, SECOND, PausedHarness)
    monkeypatch.setattr(responses_mod, "get_harness", _NamedHarness)

    async def decide(**kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)


class AgentChat:
    """Sends in an Anton agent's chat, as the window sends them, each with its model and effort picks."""

    def __init__(self, *, client, adapter, store, project, agent):
        self.client = client
        self.adapter = adapter
        self.store = store
        self.project = project
        self.agent = agent

    async def send(self, *, harness=None, model=MODEL, effort=None, reset=()) -> None:
        body = {"input": "Go on", "stream": True, "conversation": self.agent, "model": model,
                "reset_picks": list(reset)}
        if harness is not None:
            body["harness"] = harness
        if effort is not None:
            body["reasoning_effort"] = effort
        response = await self.client.post("/api/v1/responses/", json=body)
        assert response.status_code == 200, response.text
        handle = registry.get(self.agent)
        await asyncio.wait_for(asyncio.gather(handle.task, return_exceptions=True), timeout=5)
        # The turn's end reaches its observer in the task's done callback.
        await asyncio.sleep(0)
        assert self.adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)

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

    async def saved_picks(self) -> tuple[str | None, str | None]:
        saved = (await self.client.get(f"/api/v1/conversations/{self.agent}")).json()
        return saved["model"], saved["reasoningEffort"]


@pytest.fixture
async def chat(harness, adapter, store, factory_work_item_project):
    """An agent launched at medium effort, whose chat its first send creates on the same picks,
    as Factory's start creates the chat on the picks the agent launched with."""
    agent = launch_anton(store=store, project=factory_work_item_project, effort="medium")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                                 base_url="http://testserver") as client:
        chat = AgentChat(client=client, adapter=adapter, store=store, project=factory_work_item_project, agent=agent)
        await chat.send(effort="medium")
        assert [row.kind for row in after_launch(store=store, session_id=agent)] == [
            "session.started", "turn.started", "turn.ended",
        ]
        yield chat


async def test_a_send_on_another_harness_in_the_agents_chat_changes_none_of_its_picks(chat):
    await chat.send(harness=SECOND, model=OTHER_MODEL, effort="high")
    # The conversation took the send's picks; the agent never ran on them, and the turn is no turn of the agent's.
    assert await chat.saved_picks() == (OTHER_MODEL, "high")
    assert chat.pick_events() == []
    assert [row.kind for row in after_launch(store=chat.store, session_id=chat.agent)].count("turn.started") == 1
    assert chat.agent_pick() == (MODEL, "medium")


async def test_an_anton_send_back_on_the_agents_own_picks_after_another_harness_changes_none(chat):
    """The send back moves the conversation's picks from the other harness's
    to the agent's own, which the agent never left."""
    await chat.send(harness=SECOND, model=OTHER_MODEL, effort="high")
    await chat.send(effort="medium")
    assert await chat.saved_picks() == (MODEL, "medium")
    assert chat.pick_events() == []
    assert chat.agent_pick() == (MODEL, "medium")


async def test_an_anton_send_that_keeps_another_harness_s_picks_changes_the_agents(chat):
    """The Anton send changes nothing in the conversation, which already holds
    the other harness's picks, and the agent now runs on them."""
    await chat.send(harness=SECOND, model=OTHER_MODEL, effort="high")
    await chat.send(model=OTHER_MODEL, effort="high")
    assert await chat.saved_picks() == (OTHER_MODEL, "high")
    assert chat.pick_events() == [
        ("model.changed", "window", MODEL, OTHER_MODEL), ("effort.changed", "window", "medium", "high"),
    ]
    assert chat.agent_pick() == (OTHER_MODEL, "high")
    # The next turn on the same picks changes nothing more.
    await chat.send(model=OTHER_MODEL, effort="high")
    assert len(chat.pick_events()) == 2


async def test_an_anton_send_that_carries_no_model_changes_none_of_the_agents_whatever_the_chat_saved(chat):
    """The window sends no model for a pinned model its picker no longer offers, or with no model
    picker at all. The person picked nothing, so the agent keeps its model, and the model another
    harness's send saved in the chat never reaches it."""
    await chat.send(harness=SECOND, model=OTHER_MODEL, effort="medium")
    await chat.send(model=None, effort="medium")
    assert await chat.saved_picks() == (OTHER_MODEL, "medium")
    assert chat.pick_events() == []
    assert chat.agent_pick() == (MODEL, "medium")


async def test_an_anton_send_back_to_model_router_stores_one_model_change(chat):
    """The window's send when the person picks Model Router: no model, and its reset."""
    await chat.send(model=None, effort="medium", reset=["model"])
    assert chat.pick_events() == [("model.changed", "window", MODEL, None)]
    assert chat.agent_pick() == (None, "medium")


async def test_a_reset_to_the_default_effort_stores_one_effort_change_from_high(chat):
    await chat.send(effort="high")
    # The window's send when the person goes back to the default effort: no effort, and its reset.
    await chat.send(reset=["reasoning_effort"])
    assert chat.pick_events() == [
        ("effort.changed", "window", "medium", "high"), ("effort.changed", "window", "high", None),
    ]
    assert chat.agent_pick() == (MODEL, None)
