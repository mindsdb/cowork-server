"""Stop's wrap-up on an Anton agent: the sidecar starts the chat's next turn on the fixed text once the agent's reply
ended, that turn reads as the wrap-up's, and its end stops the row (cowork.factory.anton_wrap_up).

The chats run on the process's turn registry, followed by the Anton adapter as the server's start registers it.
``ResponsesHandler`` in ``anton_wrap_up`` is replaced by one that starts its turn there with the lifecycle the real
handler builds from its keywords; tests/test_turn_observers.py pins the real handler's part.
"""

import asyncio
from dataclasses import dataclass
from functools import partial
from uuid import UUID

import anyio.to_thread
import pytest
from sqlmodel import col, select

from cowork.factory import anton_wrap_up, events, session_wrap_up
from cowork.factory.anton_bridge import agent_scope, agent_tools
from cowork.factory.contract import WRAP_UP_TEXT
from cowork.factory.event_stream import append_event
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import (
    StopBatch, StopCommand, StopRequest, lifecycle_stop_capability, request_stops,
)
from cowork.factory.write_path import read_transaction
from cowork.handlers.responses import ResponsesHandler
from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream
from cowork.schemas.responses import ResponsesRequest
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunHandle, TurnLifecycle, registry
from cowork.streaming.sse import sse_from_buffer
from tests._fakes import opens
from tests._turn_hooks import WRITE_WAIT_SECONDS, isolated_hooks
from tests.factory.test_anton_events import (  # noqa: F401  (fixtures)
    MODEL, USER, AntonTurnDriver, adapter, after_launch, launch_anton, store,
)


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
    assert (request.input, request.conversation, request.stream, request.harness, request.model) == (
        WRAP_UP_TEXT, agent, True, "anton", MODEL,
    )
    assert chat.handlers == [{"principal": None, "interactive": True, "wrap_up_attempt_id": attempt}]
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    assert row(store, agent).stop_attempt.phase == "wrap_up_running"
    assert receipts(store, agent) == ["claimed", "authorized", "dispatched"]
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
    """The person's next message reaches the chat while the sidecar holds the grant. Their turn holds the chat, so
    the start is refused, and their turn reads as theirs, not the wrap-up's."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    theirs = await chat.start(conversation_id=agent)

    async def their_turn_opens():
        assert row(store, agent).stop_attempt.phase == "authorized"
        await opened(adapter, theirs)

    chat.before_start = their_turn_opens
    assert (await ready(store)).commands == []
    assert openers(store, agent) == [(1, "start_line"), (2, "user")]
    assert chat.wrap_ups() == [] and len(chat.requests) == 1
    assert receipts(store, agent)[-1] == "unconfirmed"
    # The chat refused the start as it refuses any send while a turn runs, which is no failure.
    assert warned(caplog) == []
    waiting = row(store, agent).stop_attempt
    assert (waiting.phase, waiting.turn_index) == ("awaiting_turn_end", 2)
    assert (await ready(store)).commands == [] and len(chat.requests) == 1

    chat.before_start = None
    await ended(adapter, theirs)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "user"), (3, "wrap_up")]
    await ended(adapter, wrap_up)
    assert row(store, agent).line_code == "stopped_no_note"
    assert len(chat.requests) == 2


async def test_a_start_refused_while_another_turn_holds_the_chat_is_claimed_again_after_the_wait_and_sent_once(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
    """A send in the agent's chat that picked another harness holds the chat, and the adapter records none of it."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    other = await chat.start(conversation_id=agent, harness="claude")
    assert (await ready(store)).commands == []
    assert (chat.wrap_ups(), len(chat.requests)) == ([], 1)
    assert receipts(store, agent)[-1] == "unconfirmed"
    refused = row(store, agent).stop_attempt
    assert (refused.phase, refused.retry) == ("ready", True)
    await ended(adapter, other)
    # Within the wait the poll claims nothing, and still reports the stop pending.
    assert await ready(store) == StopBatch(commands=[], pending=True)
    assert len(chat.requests) == 1
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", session_wrap_up.WRAP_UP_RETRY_AFTER * 0)
    await ready(store)
    wrap_up, = chat.wrap_ups()
    await opened(adapter, wrap_up)
    assert openers(store, agent) == [(1, "start_line"), (2, "wrap_up")]
    assert (await ready(store)).commands == [] and len(chat.requests) == 2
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
    assert (chat.wrap_ups(), len(chat.requests)) == ([], 1)
    assert receipts(store, agent)[-1] == "unconfirmed"


async def test_a_stop_now_between_the_grant_and_the_start_sends_nothing(
    store, adapter, chat, factory_work_item_project, monkeypatch,
):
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
    assert chat.requests == []
    # The key goes to desktop main, as for a turn about to open on the text.
    key, = keys
    assert (key.how, key.engine_turn_id) == ("now", reply.handle.run_id)
    assert row(store, agent).stop_attempt.how == "now"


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


async def test_stop_now_while_the_turn_starts_cancels_it_and_its_turn_is_not_the_wrap_ups(
    store, adapter, chat, factory_work_item_project,
):
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    keys = []

    async def stop_now_lands():
        keys.extend((await stops(store, request=StopRequest(session_id=agent))).commands)

    chat.before_start = stop_now_lands
    await ready(store)
    key, = keys
    assert (key.how, key.engine_turn_id) == ("now", reply.handle.run_id)
    started, = chat.wrap_ups()
    await asyncio.wait_for(asyncio.gather(started.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)
    await asyncio.sleep(0)
    written(adapter)
    assert started.handle.lifecycle.cancel_requested
    assert "wrap_up" not in [opener for _, opener in openers(store, agent)]
    assert "dispatched" not in receipts(store, agent)


async def test_stop_now_cancels_a_wrap_up_turn_its_key_does_not_name(store, adapter, chat, factory_work_item_project):
    """The turn started and its start isn't recorded yet, so the row's last run is still the reply's."""
    agent, reply = await working(store=store, adapter=adapter, chat=chat, project=factory_work_item_project)
    await stops(store, request=StopRequest(session_id=agent, how="wrap_up"))
    await ended(adapter, reply)
    chat.hold_next = True
    await ready(store)
    started, = chat.wrap_ups()
    assert row(store, agent).stop_attempt.phase == "dispatched"
    key, = (await stops(store, request=StopRequest(session_id=agent))).commands
    assert (key.how, key.engine_turn_id) == ("now", reply.handle.run_id)
    assert started.handle.lifecycle.cancel_requested
    await asyncio.wait_for(asyncio.gather(started.handle.task, return_exceptions=True), timeout=WRITE_WAIT_SECONDS)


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
