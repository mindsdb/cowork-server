"""A Stop's wrap-up start in an Anton agent's chat against the person's own send there, and what a start the chat
refuses leaves behind (cowork.factory.anton_wrap_up, RunRegistry.pending_start).

The person's sends go through the responses route, with its in-flight check and its pending count, to a handler that
waits in its routing gate and then starts its turn on the process's turn registry. The wrap-up's handler is the one
tests/factory/test_anton_wrap_up.py gives, except in the tests that take ``real_handler``: those run the real
``ResponsesHandler`` on the app's own database, as tests/test_turn_observers.py does.
"""

import asyncio
from functools import partial
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import cowork.handlers.responses as responses_mod
from cowork.api.v1.endpoints import responses as responses_ep
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.units import run_db
from cowork.factory import anton_wrap_up
from cowork.factory.events import HarnessPick
from cowork.factory.stop_commands import StopCommand, StopRequest
from cowork.schemas.responses import ResponsesRequest
from cowork.services.conversations import ConversationService
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunRegistry, TurnInProgress, TurnLifecycle, registry
from cowork.streaming.sse import sse_from_buffer
from tests._fakes import opens
from tests._turn_hooks import WRITE_WAIT_SECONDS, isolated_hooks
from tests.factory.test_anton_events import MODEL, adapter, store  # noqa: F401  (fixtures)
from tests.factory.test_anton_wrap_up import (  # noqa: F401  (fixtures)
    Chat, chat, ended, opened, openers, ready, receipts, row, stops, warned, working,
)

#: The model the person picked last in the agent's chat, which the agent never ran on.
THEIR_MODEL = "gpt-5.1"
#: The agent's own pick, which its wrap-up turn runs on.
AGENT_PICK = HarnessPick(harness="anton", model=MODEL, mode="manual")


def _post() -> Request:
    """The window's POST to the responses route, with none of the headers the route reads."""
    return Request({"type": "http", "method": "POST", "path": "/api/v1/responses/", "headers": []})


async def _runtime_ready(_request) -> None:
    return None


class Person:
    """The person's sends in the agent's chat, through the responses route. Each send waits in its routing gate until
    ``gate`` is set, then starts its turn in the chat as the real handler does."""

    def __init__(self, *, chat: Chat) -> None:
        self.chat = chat
        #: Set once a send reached its routing gate.
        self.in_gate = asyncio.Event()
        self.gate = asyncio.Event()
        #: The chat's pending sends, as each send counted them in its gate.
        self.pending_in_gate: list[int] = []

    def handler(self, **_keywords):
        """``ResponsesHandler`` as the responses route builds it."""
        person = self

        class SendHandler:
            def __init__(self) -> None:
                self.last_run_handle = None

            async def handle(self, request: ResponsesRequest):
                person.pending_in_gate.append(registry.pending_start_count(conversation_id=request.conversation))
                person.in_gate.set()
                await person.gate.wait()
                turn = await person.chat.start(conversation_id=request.conversation)
                self.last_run_handle = turn.handle
                return sse_from_buffer(turn.handle.buffer, 0)

        return SendHandler()

    def send(self, *, conversation_id: str) -> asyncio.Task:
        """The person's follow-up, posted to the responses route."""
        return asyncio.create_task(responses_ep.responses(
            ResponsesRequest(input="One more thing first", conversation=conversation_id, stream=True), _post(), None,
        ))


@pytest.fixture
def person(chat, monkeypatch):
    sender = Person(chat=chat)
    monkeypatch.setattr(responses_mod, "ResponsesHandler", sender.handler)
    monkeypatch.setattr(responses_ep, "wait_for_request_agent_runtime", _runtime_ready)
    yield sender
    sender.gate.set()


def _command(*, conversation_id: str) -> StopCommand:
    """A claim's command for the Anton agent whose chat is ``conversation_id``."""
    return StopCommand(session_id=conversation_id, attempt_id="attempt-1", harness="anton", how="wrap_up",
                       force=False, turn_index=1, harness_session_id=conversation_id, engine_turn_id=None)


@pytest.fixture
def real_handler(monkeypatch):
    """The wrap-up's start on the real ``ResponsesHandler``, which ends before it would build the agent: no turn runs
    on the wrap-up's text here."""

    def no_agent(name):
        raise AssertionError(f"the wrap-up's start reached the {name} harness")

    monkeypatch.setattr(responses_mod, "get_harness", no_agent)
    with isolated_hooks():
        yield
    registry.reset()


def _agent_chat(session, *, model: str) -> str:
    """The agent's chat, saved on the person's latest model."""
    conversation = ConversationService(session).create_conversation(
        "Fix the sync job", project_id=GENERAL_PROJECT_ID, harness="anton", model=model,
    )
    return str(conversation.id)


def _saved_picks(session, *, conversation_id: str) -> tuple[str | None, str | None]:
    conversation = ConversationService(session).get_conversation(UUID(conversation_id))
    return conversation.model, conversation.reasoning_effort


def _chat_exists(session, *, conversation_id: str) -> bool:
    try:
        ConversationService(session).get_conversation(UUID(conversation_id))
    except ValueError:
        return False
    return True


async def test_a_send_in_its_routing_gate_when_the_poll_claims_opens_its_turn_and_the_text_goes_after_it(
    store, adapter, chat, person, factory_work_item_project, caplog,
):
    """The person sends a follow-up just after the reply ended. Their send waits in its routing gate when the
    stop-ready poll claims the wrap-up, so the sidecar refuses its own start before the handler reads anything, and
    their turn opens as theirs."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    send = person.send(conversation_id=agent)
    await asyncio.wait_for(person.in_gate.wait(), timeout=WRITE_WAIT_SECONDS)
    assert registry.pending_start_count(conversation_id=agent) == 1

    assert (await ready(store)).commands == []
    assert (chat.handlers, chat.requests, chat.wrap_ups()) == ([], [], [])
    assert receipts(store, agent)[-1] == "unconfirmed"
    # The chat refused the start as it refuses any send while another one goes first, which is no failure.
    assert warned(caplog) == []

    person.gate.set()
    await asyncio.wait_for(send, timeout=WRITE_WAIT_SECONDS)
    assert person.pending_in_gate == [1]
    assert registry.pending_start_count(conversation_id=agent) == 0
    theirs = chat.turns[-1]
    await opened(adapter, theirs)
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]
    assert row(store, agent).stop_attempt.phase == "awaiting_turn_end"
    assert (await ready(store)).commands == [] and chat.requests == []

    await ended(adapter, theirs)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "user"), (3, "wrap_up")]
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"
    assert len(chat.requests) == 1


async def test_a_send_that_arrives_while_the_wrap_up_turn_starts_gets_its_turn_and_the_text_goes_after_it(
    store, adapter, chat, person, factory_work_item_project, caplog,
):
    """The person's send passes the chat's in-flight check after the sidecar's own check, while the wrap-up's handler
    reads the chat. The registry refuses the wrap-up turn, so their send never meets the 409 a registered wrap-up turn
    would give it."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    sends: list[asyncio.Task] = []

    async def their_send_arrives():
        sends.append(person.send(conversation_id=agent))
        await asyncio.wait_for(person.in_gate.wait(), timeout=WRITE_WAIT_SECONDS)

    chat.before_start = their_send_arrives
    assert (await ready(store)).commands == []
    assert (len(chat.requests), chat.wrap_ups()) == (1, [])
    assert receipts(store, agent)[-1] == "unconfirmed"
    assert warned(caplog) == []

    chat.before_start = None
    person.gate.set()
    send, = sends
    await asyncio.wait_for(send, timeout=WRITE_WAIT_SECONDS)
    assert registry.pending_start_count(conversation_id=agent) == 0
    theirs = chat.turns[-1]
    await opened(adapter, theirs)
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]

    await ended(adapter, theirs)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "user"), (3, "wrap_up")]
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"
    assert len(chat.requests) == 2


@pytest.mark.parametrize("spelling", [str, str.upper], ids=["as-allocated", "upper-case"])
async def test_a_send_counts_as_pending_until_it_fails_and_then_no_more(monkeypatch, spelling):
    """A send counts under the registry's key for its chat, however the request spells the id, and stops counting
    when its request fails before any turn started."""
    conversation_id = str(uuid4())
    seen: list[int] = []

    class FailingHandler:
        def __init__(self, **_keywords) -> None:
            self.last_run_handle = None

        async def handle(self, request: ResponsesRequest):
            seen.append(registry.pending_start_count(conversation_id=conversation_id))
            raise RuntimeError("the routing gate failed")

    monkeypatch.setattr(responses_mod, "ResponsesHandler", FailingHandler)
    monkeypatch.setattr(responses_ep, "wait_for_request_agent_runtime", _runtime_ready)
    with pytest.raises(RuntimeError, match="the routing gate failed"):
        await responses_ep.responses(
            ResponsesRequest(input="Hello", conversation=spelling(conversation_id), stream=True), _post(), None,
        )
    assert seen == [1]
    assert registry.pending_start_count(conversation_id=conversation_id) == 0


def test_a_chat_counts_each_pending_send_and_a_send_that_starts_a_new_chat_counts_nowhere():
    runs = RunRegistry()
    with runs.pending_start(conversation_id="chat-1"):
        with runs.pending_start(conversation_id="chat-1"), runs.pending_start(conversation_id=None):
            assert runs.pending_start_count(conversation_id="chat-1") == 2
        assert runs.pending_start_count(conversation_id="chat-1") == 1
        assert runs.pending_start_count(conversation_id="chat-2") == 0
    assert runs.pending_start_count(conversation_id="chat-1") == 0


async def test_the_registry_refuses_a_wrap_up_turn_while_a_send_is_pending_and_starts_the_persons(tmp_path):
    runs = RunRegistry()
    produced = []

    async def answer(buffer):
        produced.append(buffer)
        await buffer.close("completed")

    with runs.pending_start(conversation_id="c"):
        with pytest.raises(TurnInProgress) as refused:
            await runs.start(
                conversation_id="c", turn_id=3, open_buffer=opens(FileStreamBuffer(tmp_path / "wrap-up.jsonl")),
                produce=answer, lifecycle=TurnLifecycle(wrap_up_attempt_id="attempt-1"),
            )
        assert (refused.value.conversation_id, refused.value.turn_id) == ("c", None)
        assert runs.get("c") is None and produced == []
        theirs = await runs.start(
            conversation_id="c", turn_id=3, open_buffer=opens(FileStreamBuffer(tmp_path / "theirs.jsonl")),
            produce=answer,
        )
        await theirs.task
    assert runs.get("c") is theirs and len(produced) == 1


async def test_the_wrap_up_turn_runs_with_the_browser_off(store, adapter, chat, factory_work_item_project):
    """The note needs only ``resume_card_write``, and the chat's own Browser switch lives in the renderer."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    await ready(store)
    request, = chat.requests
    assert request.browser == "off"
    wrap_up, = chat.wrap_ups()
    await ended(adapter, wrap_up)


async def test_a_wrap_up_whose_chat_is_gone_records_unconfirmed_and_starts_no_turn(
    store, adapter, chat, factory_work_item_project, caplog,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)

    async def chat_deleted():
        # The real handler's answer for a chat that no longer exists, since the wrap-up's handler adopts none.
        raise HTTPException(status_code=404, detail="Conversation not found")

    chat.before_start = chat_deleted
    assert (await ready(store)).commands == []
    keywords, = chat.handlers
    assert keywords["adopt_missing_conversation"] is False
    assert (chat.wrap_ups(), receipts(store, agent)[-1]) == ([], "unconfirmed")
    assert warned(caplog) == ["Could not start a Stop's wrap-up turn in an Anton agent's chat"]


async def test_the_real_handler_refuses_a_wrap_up_for_a_deleted_chat_and_brings_no_chat_back(real_handler):
    gone = str(uuid4())
    with pytest.raises(HTTPException) as refused:
        await anton_wrap_up._start_on_loop(command=_command(conversation_id=gone), pick=AGENT_PICK, agent_warmup=None)
    assert refused.value.status_code == 404
    assert registry.get(gone) is None
    assert await run_db(partial(_chat_exists, conversation_id=gone), scope=LOCAL_SCOPE) is False


async def test_a_start_another_turn_refuses_leaves_the_chats_saved_picks_as_the_person_left_them(
    real_handler, tmp_path,
):
    """The person's turn on a model they just picked holds the agent's chat. The sidecar refuses its start before the
    handler's reads, which would save the agent's own model as the chat's again."""
    agent = await run_db(partial(_agent_chat, model=THEIR_MODEL), scope=LOCAL_SCOPE)
    release = asyncio.Event()

    async def their_turn(buffer):
        await release.wait()
        await buffer.close("completed")

    theirs = await registry.start(
        conversation_id=agent, turn_id=0, open_buffer=opens(FileStreamBuffer(tmp_path / "theirs.jsonl")),
        produce=their_turn,
    )
    try:
        with pytest.raises(TurnInProgress) as refused:
            await anton_wrap_up._start_on_loop(command=_command(conversation_id=agent), pick=AGENT_PICK,
                                               agent_warmup=None)
    finally:
        release.set()
        await theirs.task
    assert refused.value.turn_id == 0
    assert await run_db(partial(_saved_picks, conversation_id=agent), scope=LOCAL_SCOPE) == (THEIR_MODEL, None)
