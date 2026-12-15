"""Stop's wrap-up on an Anton agent: the sidecar starts the chat's next turn on the fixed text once the agent's reply
ended, that turn reads as the wrap-up's, and its end stops the row (cowork.factory.anton_wrap_up).

The chats run on the process's turn registry, followed by the Anton adapter as the server's start registers it.
``ResponsesHandler`` in ``anton_wrap_up`` is replaced by one that starts its turn there with the lifecycle the real
handler builds from its keywords; tests/test_turn_observers.py pins the real handler's part.
"""

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from uuid import UUID

import anyio.from_thread
import anyio.to_thread
import httpx
import pytest
from sqlmodel import col, select

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import anton_wrap_up, events, session_wrap_up
from cowork.factory.anton_bridge import agent_scope, agent_tools
from cowork.factory.anton_events import sweep_interrupted_anton_agents
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.contract import STOP_NOW_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import (
    StopBatch, StopCommand, StopObservation, StopRequest, lifecycle_stop_capability, observe_sidecar_delivery,
    observe_stop, request_stops,
)
from cowork.factory.write_path import read_transaction
from cowork.handlers.responses import ResponsesHandler
from cowork.handlers.turn_errors import response_failed_sse
from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream
from cowork.schemas.responses import ResponsesRequest
from cowork.server import create_app
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunHandle, TurnLifecycle, registry
from cowork.streaming.sse import sse_from_buffer
from tests._fakes import opens
from tests._launch_handoff import GOOD
from tests._turn_hooks import WRITE_WAIT_SECONDS, isolated_hooks
from tests.factory.test_anton_events import (  # noqa: F401  (fixtures)
    MODEL, USER, AntonTurnDriver, adapter, after_launch, launch_anton, store,
)
from tests.factory.test_stop_commands import HEADERS


@dataclass
class Turn:
    """One turn of a chat on the registry. Its frames after ``response.created`` wait for ``release``."""

    handle: RunHandle
    #: Set once the turn wrote its ``response.created``.
    created: asyncio.Event
    #: Lets the turn write its ``response.created``, when it started held.
    go: asyncio.Event
    release: asyncio.Event


class Chat:
    """The Anton agents' chats on the process's turn registry, and the wrap-up's handler for them."""

    def __init__(self, *, tmp_path) -> None:
        self.tmp_path = tmp_path
        #: Each wrap-up handler's keywords and request, in the order the sidecar built and sent them.
        self.handlers: list[dict] = []
        self.requests: list[ResponsesRequest] = []
        #: Every turn the registry started, the person's and the wrap-up's.
        self.turns: list[Turn] = []
        #: Run by the wrap-up's handler before it starts its turn, after the sidecar took the grant.
        self.before_start = None
        #: The next turn holds its ``response.created`` until its ``go``.
        self.hold_next = False

    async def start(self, *, conversation_id: str, wrap_up_attempt_id: str | None = None,
                     interactive: bool = True, harness: str = "anton") -> Turn:
        """Start a turn as a send in the chat starts it: the person's own unless a wrap-up attempt names it.
        ``harness`` runs it, which its ``response.created`` names."""
        lifecycle = TurnLifecycle(interactive=interactive, harness=harness, wrap_up_attempt_id=wrap_up_attempt_id)

        async def nothing():
            return
            yield

        frames = [frame async for frame in format_responses_stream(nothing(), model=MODEL)]
        frames[0] = ResponsesHandler._inject_created(frames[0], UUID(conversation_id), harness,
                                                     run_id=lifecycle.identity.run_id)
        created, go, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        if not self.hold_next:
            go.set()
        self.hold_next = False

        async def produce(buffer):
            await go.wait()
            await buffer.append("sse", {"sse": frames[0]})
            created.set()
            await release.wait()
            for frame in frames[1:]:
                await buffer.append("sse", {"sse": frame})
            await buffer.close("completed")

        number = len(self.turns)
        handle = await registry.start(
            conversation_id=conversation_id, turn_id=number,
            open_buffer=opens(FileStreamBuffer(self.tmp_path / f"turn-{number}.jsonl")),
            produce=produce, lifecycle=lifecycle,
        )
        turn = Turn(handle=handle, created=created, go=go, release=release)
        self.turns.append(turn)
        return turn

    def handler(self, **keywords):
        """``ResponsesHandler`` as the wrap-up builds it."""
        chat = self

        class WrapUpHandler:
            def __init__(self) -> None:
                chat.handlers.append(keywords)
                self.last_run_handle = None

            async def handle(self, request: ResponsesRequest):
                chat.requests.append(request)
                if chat.before_start is not None:
                    await chat.before_start()
                turn = await chat.start(conversation_id=request.conversation, interactive=keywords["interactive"],
                                        wrap_up_attempt_id=keywords["wrap_up_attempt_id"], harness=request.harness)
                self.last_run_handle = turn.handle
                return sse_from_buffer(turn.handle.buffer, 0)

        return WrapUpHandler()

    def wrap_ups(self) -> list[Turn]:
        return [turn for turn in self.turns if turn.handle.lifecycle.wrap_up_attempt_id is not None]


@pytest.fixture
async def chat(adapter, tmp_path, monkeypatch):
    """The chats, with the adapter following their turns, as the server's start registers it. Every turn a test
    leaves running ends with it."""
    chats = Chat(tmp_path=tmp_path)
    monkeypatch.setattr(anton_wrap_up, "ResponsesHandler", chats.handler)
    with isolated_hooks():
        adapter.register()
        yield chats
        for turn in chats.turns:
            turn.go.set()
            turn.release.set()
        await asyncio.gather(*(turn.handle.task for turn in chats.turns), return_exceptions=True)
    registry.reset()


@pytest.fixture
async def routes(store, monkeypatch):
    """Desktop main's calls to the app's stop routes. The app serves them on this test's event loop, so each sync
    route runs on a worker thread of the loop the chats' turns run on, as the server runs it."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, USER)
    monkeypatch.setattr(app_secret, "_handoff", app_secret.LaunchHandoff(**GOOD))
    get_app_settings.cache_clear()
    # A port in the URL, so the app's loopback check sees a TCP socket.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                                 base_url="http://127.0.0.1:8769") as client:
        yield client


async def stops(store, **kwargs) -> StopBatch:
    """``request_stops`` on a worker thread, as its routes run it."""
    return await anyio.to_thread.run_sync(partial(request_stops, db_uri=store.db_uri, owner=USER, **kwargs))


async def ready(store) -> StopBatch:
    """Desktop main's stop-ready poll."""
    return await stops(store, ready_only=True)


def written(adapter) -> None:
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)


async def opened(adapter, turn: Turn) -> None:
    """Wait until the turn wrote its ``response.created`` and the adapter recorded its start."""
    turn.go.set()
    await asyncio.wait_for(turn.created.wait(), timeout=WRITE_WAIT_SECONDS)
    written(adapter)


async def ended(adapter, turn: Turn) -> None:
    """Let the turn finish, and wait until the adapter recorded its end."""
    turn.go.set()
    turn.release.set()
    await asyncio.wait_for(asyncio.gather(turn.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)
    # The observation's done callback runs after the task's end.
    await asyncio.sleep(0)
    written(adapter)


def row(store, agent) -> SessionProjection:
    with read_transaction(db_uri=store.db_uri) as reader:
        return SessionProjection.model_validate(reader.get(FactorySessionRow, agent).projection)


def openers(store, agent) -> list[tuple[int, str]]:
    return [(event.data["turn_index"], event.data["opened_by"])
            for event in after_launch(store=store, session_id=agent) if event.kind == "turn.started"]


#: A started wrap-up's receipts. ``_deliver`` records ``dispatched`` after the turn's start, so when the adapter
#: records that start first, the attempt is already past ``authorized`` and the stale receipt is left out.
STARTED_RECEIPTS = (["claimed", "authorized", "dispatched"], ["claimed", "authorized"])


def receipts(store, agent) -> list[str]:
    with read_transaction(db_uri=store.db_uri) as reader:
        return [event.data["outcome"] for event in reader.exec(
            select(FactoryEventRow).where(FactoryEventRow.session_id == agent, FactoryEventRow.kind == "stop.updated")
            .order_by(col(FactoryEventRow.seq)),
        )]


def stopped(store, agent) -> list[tuple[str, bool]]:
    return [(event.data["how"], event.data.get("wrote_note", False))
            for event in after_launch(store=store, session_id=agent) if event.kind == "stopped"]


def claimed(store, agent) -> StopCommand:
    """The command a claim of the agent's wrap-up gives."""
    attempt = row(store, agent).stop_attempt
    return StopCommand(session_id=agent, attempt_id=attempt.id, harness="anton", how="wrap_up", force=False,
                       turn_index=attempt.turn_index, harness_session_id=agent, engine_turn_id=None)


async def deliver(store, *commands: StopCommand) -> StopBatch:
    """The sidecar's part of a ``request_stops`` whose claim gave ``commands``."""
    return await anyio.to_thread.run_sync(partial(
        anton_wrap_up.deliver_anton_wrap_ups, db_uri=store.db_uri, owner=USER,
        batch=StopBatch(commands=list(commands), pending=True),
    ))


def warned(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == anton_wrap_up.__name__]


@contextmanager
def writes_held(adapter) -> Iterator[None]:
    """Hold the adapter's writes queued in the block until the block ends, so what the test records in it lands
    first."""
    gate = threading.Event()
    adapter.writer.submit(work=partial(gate.wait, WRITE_WAIT_SECONDS))
    try:
        yield
    finally:
        gate.set()


def desktop_main_cancels(store, key: StopCommand) -> None:
    """Desktop main's part of an Anton agent's Stop now whose run already ended: it takes the grant, and the chat's
    cancel answers ``cancelled: false``."""
    for outcome in ("authorized", "unconfirmed"):
        observe_stop(db_uri=store.db_uri, owner=USER, observation=StopObservation(
            session_id=key.session_id, attempt_id=key.attempt_id, outcome=outcome, at=datetime.now(UTC),
        ))


def card(store, agent, project) -> None:
    append_event(db_uri=store.db_uri, event=events.ResumeCardWritten(
        user_id=USER, project_id=project, session_id=agent, harness="anton",
        data=events.ResumeCardWrittenData(page_id="page-1", version=1),
    ))


async def working(*, store, adapter, chat, project) -> tuple[str, Turn]:
    """An Anton agent whose start line's reply runs."""
    agent = launch_anton(store=store, project=project)
    turn = await chat.start(conversation_id=agent)
    await opened(adapter, turn)
    assert row(store, agent).state == "working"
    return agent, turn


@pytest.mark.parametrize("wrote", [True, False], ids=["card", "no-card"])
async def test_stop_waits_for_the_reply_then_sends_the_text_once_as_the_wrap_up_turn(
    store, adapter, chat, factory_work_item_project, wrote,
):
    project = factory_work_item_project
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=project)
    batch = await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    assert (batch.commands, batch.pending) == ([], True)
    stopping = row(store, agent)
    assert (stopping.state, stopping.line_code, stopping.stop_attempt.how) == ("stopping", "stopping_wrap_up", "wrap_up")
    assert (await ready(store)).commands == []
    assert chat.requests == []

    await ended(adapter, reply)
    assert row(store, agent).stop_attempt.phase == "ready"
    # The poll claims it, and the sidecar keeps the command from desktop main.
    assert (await ready(store)).commands == []
    attempt = row(store, agent).stop_attempt.id
    request, = chat.requests
    assert (request.input, request.conversation, request.stream, request.harness, request.model, request.browser) == (
        WRAP_UP_TEXT, agent, True, "anton", MODEL, "off",
    )
    assert chat.handlers == [{"principal": None, "interactive": True, "wrap_up_attempt_id": attempt,
                              "adopt_missing_conversation": False}]
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    assert row(store, agent).stop_attempt.phase == "wrap_up_running"
    assert receipts(store, agent) in STARTED_RECEIPTS
    assert (await ready(store)).commands == [] and len(chat.requests) == 1

    if wrote:
        card(store, agent, project)
    await ended(adapter, wrap_up)
    done = row(store, agent)
    assert (done.state, done.line_code, done.action_code) == (
        "stopped", "stopped_wrote_note" if wrote else "stopped_no_note", "resume",
    )
    assert stopped(store, agent) == [("wrap_up", wrote)]
    assert len(chat.requests) == 1


async def test_the_wrap_up_turn_writes_its_card_with_the_bridged_tool_and_the_agent_stops_with_its_note(
    store, adapter, chat, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert row(store, agent).stop_attempt.phase == "wrap_up_running"

    # The wrap-up turn's tools, as the harness builds them for the agent's chat (anton_bridge).
    scope = agent_scope(db_uri=store.db_uri, session_id=agent)
    write, = [tool for tool in agent_tools(scope=scope, session_id=agent) if tool.name == "resume_card_write"]
    outcome = await write.handler(None, {"markdown": "# Where I stand\n\nThe sync job retries three times."})
    assert outcome.ok, outcome.content
    assert row(store, agent).stop_attempt.wrote_note

    await ended(adapter, wrap_up)
    done = row(store, agent)
    assert (done.state, done.line_code, done.action_code) == ("stopped", "stopped_wrote_note", "resume")
    assert stopped(store, agent) == [("wrap_up", True)]


async def test_a_message_the_person_sends_as_the_text_goes_opens_their_turn_and_the_text_goes_after_it(
    store, adapter, chat, factory_work_item_project, caplog,
):
    """The person's next message holds the chat when the poll claims the wrap-up. The sidecar refuses its start
    before the handler reads anything, and their turn reads as theirs, not the wrap-up's."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    theirs = await chat.start(conversation_id=agent)

    assert (await ready(store)).commands == []
    assert (chat.handlers, chat.requests, chat.wrap_ups()) == ([], [], [])
    assert receipts(store, agent)[-1] == "unconfirmed"
    # The chat refused the start as it refuses any send while a turn runs, which is no failure.
    assert warned(caplog) == []
    await opened(adapter, theirs)
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]
    waiting = row(store, agent).stop_attempt
    assert (waiting.phase, waiting.turn_index) == ("awaiting_turn_end", 2)
    assert (await ready(store)).commands == [] and chat.requests == []

    await ended(adapter, theirs)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "user"), (3, "wrap_up")]
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"
    assert len(chat.requests) == 1


async def test_a_start_refused_while_another_turn_holds_the_chat_is_claimed_again_after_the_wait_and_sent_once(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
    """A send in the agent's chat that picked another harness holds the chat, and the adapter records none of it."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    other = await chat.start(conversation_id=agent, harness="claude")
    assert (await ready(store)).commands == []
    assert (chat.wrap_ups(), len(chat.requests)) == ([], 0)
    assert receipts(store, agent)[-1] == "unconfirmed"
    refused = row(store, agent).stop_attempt
    assert (refused.phase, refused.retry) == ("ready", True)
    await ended(adapter, other)
    # Within the wait the poll claims nothing, and still reports the stop pending.
    assert await ready(store) == StopBatch(commands=[], pending=True)
    assert len(chat.requests) == 0
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", session_wrap_up.WRAP_UP_RETRY_AFTER * 0)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    assert (await ready(store)).commands == [] and len(chat.requests) == 1
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"


async def test_the_text_waits_for_the_agent_runtime_to_start_as_every_turn_does(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    started = asyncio.Event()
    warmup = asyncio.ensure_future(started.wait())
    assert (await stops(store, ready_only=True, agent_warmup=warmup)).commands == []
    assert chat.requests == []
    assert receipts(store, agent)[-1] == "unconfirmed"
    started.set()
    await warmup
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", session_wrap_up.WRAP_UP_RETRY_AFTER * 0)
    await stops(store, ready_only=True, agent_warmup=warmup)
    wrap_up, = chat.wrap_ups()
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"


async def test_a_runtime_that_could_not_start_sends_nothing(store, adapter, chat, factory_work_item_project, caplog):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)

    async def refused():
        raise ImportError("the agent SDK")

    warmup = asyncio.ensure_future(refused())
    await asyncio.gather(warmup, return_exceptions=True)
    await stops(store, ready_only=True, agent_warmup=warmup)
    assert (chat.requests, receipts(store, agent)[-1]) == ([], "unconfirmed")
    assert warned(caplog) == ["Could not start a Stop's wrap-up turn in an Anton agent's chat"]
    # Stop now still stops it.
    assert (await stops(store, request=StopRequest(session_id=agent))).commands == []
    assert row(store, agent).state == "stopped"


async def test_a_wrap_up_the_registry_already_runs_is_never_started_again(
    store, adapter, chat, factory_work_item_project,
):
    """A start that answered, and whose receipt was then lost, gives the text again on the next claim."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    await ready(store)
    first, = chat.wrap_ups()
    command = claimed(store, agent)
    started = await anyio.to_thread.run_sync(partial(
        anton_wrap_up._start_turn, db_uri=store.db_uri, command=command, pick=row(store, agent).pick, agent_warmup=None,
    ))
    assert started is first.handle
    assert (chat.wrap_ups(), len(chat.requests), len(chat.handlers)) == ([first], 1, 1)
    await ended(adapter, first)


async def test_a_claim_whose_grant_was_used_sends_nothing_when_it_comes_again(
    store, adapter, chat, factory_work_item_project,
):
    """The grant is single use: a command given again after its start was refused starts nothing until the next
    claim."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    other = await chat.start(conversation_id=agent, harness="claude")
    await ready(store)
    command = claimed(store, agent)
    assert receipts(store, agent)[-1] == "unconfirmed"
    await ended(adapter, other)
    assert (await deliver(store, command)).commands == []
    assert (chat.wrap_ups(), len(chat.requests)) == ([], 0)
    assert receipts(store, agent)[-1] == "unconfirmed"


async def test_a_stop_now_between_the_grant_and_the_start_stops_the_agent_at_once_and_sends_nothing(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
    """No turn runs, so Stop now stops the agent with no key. A key would name the reply that already ended, whose
    cancel stops nothing."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    real = anton_wrap_up.observe_sidecar_delivery
    keys = []

    def stop_now_after_the_grant(**kwargs):
        granted = real(**kwargs)
        if kwargs["outcome"] == "authorized":
            keys.extend(request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands)
        return granted

    monkeypatch.setattr(anton_wrap_up, "observe_sidecar_delivery", stop_now_after_the_grant)
    await ready(store)
    assert (chat.requests, keys) == ([], [])
    done = row(store, agent)
    assert (done.state, done.line_code, done.action_code, done.stop_attempt) == ("stopped", "stopped", "resume", None)
    assert (stopped(store, agent), receipts(store, agent)) == ([("now", False)], ["claimed", "authorized"])
    assert (await ready(store)).commands == [] and chat.requests == []
    assert row(store, agent).state == "stopped"


async def test_a_stop_now_while_a_refused_start_is_in_flight_stops_the_agent_at_once(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
    """The start fails after the Stop now replaced the wrap-up, so its receipt names an attempt that is gone."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    keys = []

    def refused_after_a_stop_now(*, db_uri):
        keys.extend(request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands)
        return False

    monkeypatch.setattr(anton_wrap_up, "serves_desktop_store", refused_after_a_stop_now)
    await ready(store)
    assert (chat.requests, keys) == ([], [])
    assert (row(store, agent).state, stopped(store, agent)) == ("stopped", [("now", False)])
    assert receipts(store, agent) == ["claimed", "authorized"]


async def test_a_sidecar_that_does_not_serve_the_desktop_s_store_sends_nothing(
    store, adapter, chat, factory_work_item_project, monkeypatch, caplog,
):
    """Only the desktop's window sends as the local principal the turn would run as."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    monkeypatch.setattr(anton_wrap_up, "serves_desktop_store", lambda *, db_uri: False)
    assert (await ready(store)).commands == []
    assert (chat.requests, receipts(store, agent)[-1]) == ([], "unconfirmed")
    assert warned(caplog) == ["Could not start a Stop's wrap-up turn in an Anton agent's chat"]


async def test_stop_now_leaves_a_turn_of_the_persons_its_key_does_not_name(
    store, adapter, chat, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await ended(adapter, reply)
    chat.hold_next = True
    theirs = await chat.start(conversation_id=agent)
    key = StopCommand(session_id=agent, attempt_id="attempt-1", harness="anton", how="now", force=False, turn_index=1,
                      harness_session_id=agent, engine_turn_id=reply.handle.run_id)
    assert (await deliver(store, key)).commands == [key]
    assert not theirs.handle.lifecycle.cancel_requested
    await ended(adapter, theirs)


async def test_stop_all_wraps_up_an_anton_agent(store, adapter, chat, factory_work_item_project):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    batch = await stops(store, how="wrap_up")
    assert batch.commands == []
    assert (row(store, agent).state, row(store, agent).stop_attempt.how) == ("stopping", "wrap_up")
    await ended(adapter, reply)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent)[-1] == (2, "wrap_up")
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"


async def test_stop_now_while_the_reply_runs_replaces_the_wrap_up_and_nothing_is_sent(
    store, adapter, chat, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    command, = (await stops(store, request=StopRequest(session_id=agent))).commands
    # Desktop main cancels the reply its key names.
    assert (command.how, command.engine_turn_id) == ("now", reply.handle.run_id)
    assert row(store, agent).stop_attempt.how == "now"
    await ended(adapter, reply)
    await ready(store)
    await ready(store)
    assert chat.requests == []


async def test_stop_now_after_the_reply_ended_stops_the_agent_at_once_and_nothing_is_sent(
    store, adapter, chat, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    assert row(store, agent).stop_attempt.phase == "ready"
    assert (await stops(store, request=StopRequest(session_id=agent))).commands == []
    assert (row(store, agent).state, stopped(store, agent)) == ("stopped", [("now", False)])
    assert (await ready(store)).commands == []
    assert chat.requests == []


async def test_stop_now_while_the_turn_starts_stops_the_agent_and_the_turn_it_cancels_is_the_persons(
    store, adapter, chat, factory_work_item_project,
):
    """The Stop now lands after the sidecar read the wrap-up as current and before the turn started. No turn ran, so
    it stopped the agent with no key. The turn then opens as the person's, and the sidecar cancels it."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    keys, states = [], []

    async def stop_now_lands():
        keys.extend((await stops(store, request=StopRequest(session_id=agent))).commands)
        states.append(row(store, agent).state)

    chat.before_start = stop_now_lands
    await ready(store)
    assert (keys, states) == ([], ["stopped"])
    started, = chat.wrap_ups()
    await asyncio.wait_for(asyncio.gather(started.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)
    await asyncio.sleep(0)
    written(adapter)
    assert started.handle.lifecycle.cancel_requested
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]
    assert "dispatched" not in receipts(store, agent)
    done = row(store, agent)
    assert (done.state, done.line_code, done.action_code) == ("stopped", "stopped", "resume")
    assert stopped(store, agent) == [("now", False)]


async def test_a_wrap_up_turn_that_opens_after_a_stop_now_reopens_the_row_as_the_persons_until_it_is_cancelled(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
    """The Stop now lands after the turn started and before the adapter recorded its start, so it stopped the agent
    with no key. The turn's start then reads as the person's and reopens the row, and the sidecar cancels the turn,
    whose end stops the row again."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    real = anton_wrap_up.observe_sidecar_delivery
    keys, states = [], []

    def stop_now_as_the_turn_opens(**kwargs):
        if kwargs["outcome"] == "dispatched":
            keys.extend(request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands)
            states.append(row(store, agent).state)
            started, = chat.wrap_ups()
            anyio.from_thread.run(opened, adapter, started)
            states.append(row(store, agent).state)
        return real(**kwargs)

    monkeypatch.setattr(anton_wrap_up, "observe_sidecar_delivery", stop_now_as_the_turn_opens)
    await ready(store)
    assert (keys, states) == ([], ["stopped", "working"])
    started, = chat.wrap_ups()
    assert started.handle.lifecycle.cancel_requested
    await asyncio.wait_for(asyncio.gather(started.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)
    await asyncio.sleep(0)
    written(adapter)
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]
    assert "dispatched" not in receipts(store, agent)
    done = row(store, agent)
    assert (done.state, done.line_code, done.action_code) == ("stopped", "stopped", "resume")
    assert stopped(store, agent) == [("now", False)]


async def test_stop_now_cancels_a_wrap_up_turn_its_key_does_not_name_and_that_turn_s_end_stops_the_agent(
    store, adapter, chat, factory_work_item_project,
):
    """The turn started and its start isn't recorded yet, so the row's last run is still the reply's. Desktop main's
    cancel of the reply stops nothing, and the end of the turn the sidecar cancelled stops the row."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    await ready(store)
    started, = chat.wrap_ups()
    assert row(store, agent).stop_attempt.phase == "dispatched"
    with writes_held(adapter):
        key, = (await stops(store, request=StopRequest(session_id=agent))).commands
        assert (key.how, key.engine_turn_id) == ("now", reply.handle.run_id)
        assert started.handle.lifecycle.cancel_requested
        await asyncio.wait_for(asyncio.gather(started.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)
        await asyncio.sleep(0)
        desktop_main_cancels(store, key)
        answered = row(store, agent)
        assert (answered.state, answered.line_code, answered.stop_attempt) == ("working", "stop_unconfirmed", None)
    written(adapter)
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]
    done = row(store, agent)
    assert (done.state, done.line_code, done.action_code) == ("stopped", "stopped", "resume")


async def test_stop_now_leaves_desktop_main_the_wrap_up_turn_its_key_names(
    store, adapter, chat, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    await ready(store)
    started, = chat.wrap_ups()
    await opened(adapter, started)
    key, = (await stops(store, request=StopRequest(session_id=agent))).commands
    assert (key.how, key.engine_turn_id) == ("now", started.handle.run_id)
    assert not started.handle.lifecycle.cancel_requested
    await ended(adapter, started)


async def test_a_turn_that_names_a_wrap_up_a_stop_now_replaced_is_the_persons(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    reply = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    reply.feed(frames=(await reply.frames())[:1])
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    replaced = row(store, agent).stop_attempt.id
    await stops(store, request=StopRequest(session_id=agent))
    assert row(store, agent).stop_attempt.how == "now"
    reply.end()
    late = AntonTurnDriver(adapter=adapter, conversation_id=agent, wrap_up_attempt_id=replaced)
    late.feed(frames=(await late.frames())[:1])
    late.end()
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]


async def test_an_anton_agent_offers_the_close_dialog_its_graceful_stop(store, adapter, chat, factory_work_item_project):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    assert lifecycle_stop_capability(row(store, agent)) == "graceful"
    await ended(adapter, reply)


async def test_a_wrap_up_turn_that_fails_leaves_the_agent_failed_and_writes_no_stop(
    store, adapter, factory_work_item_project,
):
    """As a Code mode engine agent's failed wrap-up turn does: the row reads Failed, not Stopped."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    reply = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    reply.feed(frames=(await reply.frames())[:1])
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    reply.end()
    attempt = row(store, agent).stop_attempt
    assert attempt.phase == "ready"
    wrap_up = AntonTurnDriver(adapter=adapter, conversation_id=agent, wrap_up_attempt_id=attempt.id)
    created, *_ = await wrap_up.frames()
    wrap_up.feed(frames=[created, response_failed_sse("The turn could not go on.", "provider_auth")])
    assert row(store, agent).stop_attempt.phase == "wrap_up_running"
    wrap_up.end(reason="error")
    failed = row(store, agent)
    assert (failed.state, failed.stop_attempt) == ("failed", None)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    assert stopped(store, agent) == []


@pytest.mark.parametrize("phase", ["ready", "claimed", "authorized"])
async def test_a_restart_before_the_wrap_up_turn_starts_keeps_the_stop_and_the_next_poll_sends_the_text(
    store, adapter, chat, factory_work_item_project, monkeypatch, phase,
):
    """The previous process ended after the reply did and before it started the wrap-up turn, so no turn ran. A grant
    it held goes back to ready."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    if phase != "ready":
        def process_ends(*, db_uri, owner, command, agent_warmup):
            if phase == "authorized":
                observe_sidecar_delivery(db_uri=db_uri, owner=owner, command=command, outcome="authorized")

        with monkeypatch.context() as ending:
            ending.setattr(anton_wrap_up, "_deliver", process_ends)
            await ready(store)
    assert row(store, agent).stop_attempt.phase == phase
    # The order the server's start runs them in.
    get_ask_broker(db_uri=store.db_uri).recover()
    sweep_interrupted_anton_agents(db_uri=store.db_uri)
    kept = row(store, agent)
    assert (kept.state, kept.line_code, kept.stop_attempt.phase) == ("stopping", "stopping_wrap_up", "ready")
    assert "interrupted" not in [event.kind for event in after_launch(store=store, session_id=agent)]
    assert receipts(store, agent) == {
        "ready": [], "claimed": ["claimed", "unconfirmed"], "authorized": ["claimed", "authorized", "unconfirmed"],
    }[phase]
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", session_wrap_up.WRAP_UP_RETRY_AFTER * 0)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    await ended(adapter, wrap_up)
    done = row(store, agent)
    assert (done.state, done.line_code) == ("stopped", "stopped_no_note")


async def test_desktop_main_s_stop_ready_poll_starts_the_wrap_up_turn_through_the_app(
    store, adapter, chat, routes, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    stop = await routes.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": agent, "how": "wrap_up"})
    assert stop.status_code == 200, stop.text
    assert stop.json()["commands"] == []
    await ended(adapter, reply)
    poll = await routes.post(STOP_READY_PATH, headers=HEADERS)
    assert poll.status_code == 200, poll.text
    assert poll.json()["commands"] == []
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    assert receipts(store, agent) in STARTED_RECEIPTS
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"


async def test_desktop_main_s_stop_now_cancels_a_wrap_up_turn_its_key_does_not_name_through_the_app(
    store, adapter, chat, routes, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    await ready(store)
    started, = chat.wrap_ups()
    response = await routes.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": agent})
    assert response.status_code == 200, response.text
    key, = response.json()["commands"]
    assert (key["how"], key["engine_turn_id"]) == ("now", reply.handle.run_id)
    assert started.handle.lifecycle.cancel_requested
    await asyncio.wait_for(asyncio.gather(started.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)
