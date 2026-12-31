"""Anton Plan resumes its original private chat exactly once after signing the ticket draft, and after the person
answers a stop that its skill declares."""

import asyncio
import logging
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session

from cowork.db.session import get_engine
from cowork.factory import anton_ticket_line, events, launch_routes
from cowork.factory.anton_ticket_line import send_anton_ticket_lines
from cowork.factory.contract import GO_CHECK_PATH
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.models import AskRow, FactoryProjectLinearTeam, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.send_record_contracts import SKILL_STEP_LINE
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.work_item_lifecycle import transition
from cowork.factory.work_items import add_linear_source_in_transaction, get_work_item, record_no_ticket_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.handlers.responses import ResponsesHandler
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.models.project import Project
from cowork.schemas.responses import Role
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import TurnLifecycle, registry
from tests._fakes import opens
from tests.factory.test_anton_launch import _go, _opening, api, app_store, body, starts  # noqa: F401
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import _answer, _submit_draft
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_skill_stops import agent_scope, emit, open_design, set_row


@pytest.fixture
def session_id(factory_home, monkeypatch):
    """The chat each test's Plan runs in. Its first turn is replaced, so only the tests start turns in it."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(launch_routes, "start_anton_turn", AsyncMock())
    return str(uuid4())


@pytest.fixture
def sent(factory_home, session_id, monkeypatch):
    """The requests the line's turns ran on. Each one saves its question, as the real handler does."""
    requests = []

    async def handle(handler, request):
        assert handler.adopt_missing_conversation is False and handler.interactive
        assert request.conversation == session_id and request.harness == "anton"
        await handler.before_start()
        with Session(get_engine(factory_home.db_uri)) as db:
            db.add(Message(conversation_id=UUID(session_id), content=request.input, role=Role.user))
            db.commit()
        requests.append(request)
        handler.last_run_handle = Mock(wait_for_saved_question=AsyncMock(return_value=True))

    monkeypatch.setattr(ResponsesHandler, "handle", handle)
    return requests


async def _drafted(client, *, db_uri, body, starts, session_id):
    """Start an Anton Plan whose Project names a Linear team, and answer the sign-off that holds its draft."""
    receipt = await _opening(client, body, starts)
    await _prepare(client=client, receipt=receipt, session_id=session_id)
    response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
    assert response.status_code == 200, response.text
    project_id = UUID(body["project_id"])
    with write_transaction(db_uri=db_uri) as db:
        db.get(Project, project_id).code_connections = [{"provider": "linear", "name": "tracker"}]
        db.add(FactoryProjectLinearTeam(project_id=project_id, connection_name="tracker", team_key="ENG"))
    item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
    return _submit_draft(db_uri=db_uri, item=item, sid=session_id, draft="Title\n\nScope and checks.")


async def _at_a_stop(client, *, db_uri, body, starts, session_id):
    """Start an Anton Plan whose skill declares a stop, and let its chat rest there: the stop's ask."""
    start = await _opening(client, body, starts)
    await _prepare(client=client, receipt=start, session_id=session_id)
    launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(start, session_id))
    assert launched.status_code == 200, launched.text
    set_row(agent_scope(db_uri, session_id), session_id, state="idle")
    return open_design(db_uri, session_id)


def _stored(db_uri, ask_id):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, ask_id)


async def _until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.02)


async def test_sign_off_resumes_the_original_anton_plan_and_a_restart_recognizes_the_saved_question(
    api, app_store, body, starts, factory_home, session_id, sent,
):
    uri = factory_home.db_uri
    async with api as client:
        gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
        assert sent == []
        signed = await _answer(client, gate, "sign_off")
        assert signed.status_code == 200, signed.text
        assert len(sent) == 1 and "linear_issue_create" in sent[0].input
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER, ask_id=gate.ask_id)
        # The app exited after the chat saved the message but before its handler recorded the receipt.
        with write_transaction(db_uri=uri) as db:
            row = db.get(AskRow, gate.ask_id)
            assert row.go_used_at is not None
            row.go_used_at = None
            db.add(row)
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
        assert len(sent) == 1


async def test_skill_stop_continues_the_same_anton_chat_once(
    api, app_store, body, starts, factory_home, session_id, sent,
):
    async with api as client:
        card = await _at_a_stop(client, db_uri=factory_home.db_uri, body=body, starts=starts, session_id=session_id)
        assert (await _answer(client, card, "continue_step")).status_code == 200
        await send_anton_ticket_lines(db_uri=factory_home.db_uri, owner=OWNER)
    assert [line.input for line in sent] == [f"{SKILL_STEP_LINE} (record {card.opened_seq})"]
    assert sent[0].conversation == session_id


async def test_the_ticket_turn_runs_on_the_plans_own_model_and_effort(
    api, app_store, body, starts, factory_home, session_id, sent,
):
    """A turn runs on its request's picks, and on the account's default for one the request leaves out."""
    uri = factory_home.db_uri
    async with api as client:
        gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
        assert (await _answer(client, gate, "sign_off")).status_code == 200
    request, = sent
    assert (request.model, request.reasoning_effort) == (starts["model"], starts["effort"])


async def test_a_sign_off_during_the_plans_own_turn_sends_the_line_once_that_turn_ends(
    api, app_store, body, starts, factory_home, session_id, sent, tmp_path,
):
    """The turn that submits the draft is often still writing when the person signs off. No ready poll runs then, so
    the answer's own delivery waits for that turn, and a poll that does come starts no second one."""
    uri = factory_home.db_uri
    release = asyncio.Event()

    async def produce(buffer):
        await release.wait()
        await buffer.close("completed")

    answering = turn = None
    try:
        async with api as client:
            gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
            turn = await registry.start(
                conversation_id=session_id, turn_id=0, open_buffer=opens(FileStreamBuffer(tmp_path / "turn-0.jsonl")),
                produce=produce, lifecycle=TurnLifecycle(interactive=True, harness="anton"),
            )
            # The in-process transport answers only once the route's background task is done.
            answering = asyncio.create_task(_answer(client, gate, "sign_off"))
            await _until(lambda: (uri, gate.ask_id) in anton_ticket_line._sending)
            await asyncio.wait_for(send_anton_ticket_lines(db_uri=uri, owner=OWNER), 5)
            assert turn.is_answering and sent == []
            release.set()
            signed = await asyncio.wait_for(answering, 10)
            assert signed.status_code == 200, signed.text
            assert len(sent) == 1 and "linear_issue_create" in sent[0].input
            assert _stored(uri, gate.ask_id).go_used_at is not None
    finally:
        release.set()
        if turn is not None:
            await asyncio.gather(turn.task, return_exceptions=True)
        if answering is not None and not answering.done():
            answering.cancel()
            await asyncio.gather(answering, return_exceptions=True)
        registry.reset()


async def test_the_line_goes_after_a_send_of_the_persons_that_is_on_its_way(
    api, app_store, body, starts, factory_home, session_id, sent, monkeypatch,
):
    monkeypatch.setattr(anton_ticket_line, "_RETRY_SECONDS", 0.01)
    uri = factory_home.db_uri
    answering = None
    try:
        async with api as client:
            gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
            with registry.pending_start(conversation_id=session_id):
                answering = asyncio.create_task(_answer(client, gate, "sign_off"))
                await _until(lambda: (uri, gate.ask_id) in anton_ticket_line._sending)
                await asyncio.sleep(0.1)
                assert sent == []
            signed = await asyncio.wait_for(answering, 10)
            assert signed.status_code == 200, signed.text
            assert len(sent) == 1
    finally:
        if answering is not None and not answering.done():
            answering.cancel()
            await asyncio.gather(answering, return_exceptions=True)
        registry.reset()


async def test_a_chat_that_stays_busy_leaves_the_line_due_for_a_later_poll(
    api, app_store, body, starts, factory_home, session_id, sent, monkeypatch,
):
    monkeypatch.setattr(anton_ticket_line, "_RETRY_SECONDS", 0)
    monkeypatch.setattr(anton_ticket_line, "_MAX_TRIES", 3)
    uri = factory_home.db_uri
    try:
        async with api as client:
            gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
            with registry.pending_start(conversation_id=session_id):
                assert (await asyncio.wait_for(_answer(client, gate, "sign_off"), 10)).status_code == 200
            assert sent == [] and _stored(uri, gate.ask_id).go_used_at is None
            await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
            assert len(sent) == 1
    finally:
        registry.reset()


@pytest.mark.parametrize(("change", "used"), [
    ("linear_source", True), ("no_ticket", True), ("chat_deleted", True), ("newer_sign_off", True),
    ("team_removed", False), ("item_dropped", False),
])
async def test_a_line_that_can_never_go_stops_being_due_and_any_other_waits(
    api, app_store, body, starts, factory_home, session_id, sent, monkeypatch, change, used,
):
    """A ready poll reads every due line again, so one that can never go is marked used with nothing sent. A removed
    team and a dropped work item can both come back, so their lines wait."""
    uri = factory_home.db_uri
    async with api as client:
        gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
        with monkeypatch.context() as held:
            # The answer's own delivery never runs, as when the app quits right after the Sign off.
            held.setattr(anton_ticket_line, "_send", AsyncMock())
            assert (await _answer(client, gate, "sign_off")).status_code == 200
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=gate.work_item_id)
        if change == "newer_sign_off":
            _submit_draft(db_uri=uri, item=item, sid=session_id, draft="Title\n\nA revised scope.")
        else:
            with write_transaction(db_uri=uri) as db:
                if change == "no_ticket":
                    record_no_ticket_in_transaction(session=db, owner_user_id=OWNER, work_item_id=item.id)
                elif change == "linear_source":
                    add_linear_source_in_transaction(
                        session=db, owner_user_id=OWNER, work_item_id=item.id,
                        source=SourceLink(provider="linear", ref="ENG-1", url="https://linear.app/example/issue/ENG-1"),
                    )
                elif change == "chat_deleted":
                    db.delete(db.get(Conversation, UUID(session_id)))
                elif change == "item_dropped":
                    db.get(FactoryWorkItemRow, item.id).state = "dropped"
                else:
                    db.delete(db.get(FactoryProjectLinearTeam, UUID(body["project_id"])))
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
    assert sent == []
    assert (_stored(uri, gate.ask_id).go_used_at is not None) is used


def _stop(db_uri, session_id, *, finished):
    """The person's Stop now of the agent, still under way unless ``finished``."""
    scope = agent_scope(db_uri, session_id)
    emit(scope, session_id, events.StopRequested, source="window",
         data=events.StopRequestedData(attempt_id="stop", how="now"))
    if finished:
        emit(scope, session_id, events.Stopped, source="window", data=events.StoppedData(attempt_id="stop", how="now"))


@pytest.mark.parametrize(("change", "used"), [
    ("own_turn", True), ("chat_deleted", True), ("stopped", True), ("stopping", False),
])
async def test_a_stops_line_that_can_never_go_stops_being_due_and_waits_out_a_stop_under_way(
    api, app_store, body, starts, factory_home, session_id, sent, monkeypatch, change, used,
):
    uri = factory_home.db_uri
    async with api as client:
        card = await _at_a_stop(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
        with monkeypatch.context() as held:
            # The answer's own delivery never runs, as when the app quits right after Continue.
            held.setattr(anton_ticket_line, "_send", AsyncMock())
            assert (await _answer(client, card, "continue_step")).status_code == 200
        if change == "own_turn":
            emit(agent_scope(uri, session_id), session_id, events.TurnStarted, source="anton_stream",
                 data=events.TurnStartedData(turn_index=1, opened_by="user"))
        elif change == "chat_deleted":
            with write_transaction(db_uri=uri) as db:
                db.delete(db.get(Conversation, UUID(session_id)))
        else:
            _stop(uri, session_id, finished=change == "stopped")
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
    assert sent == []
    assert (_stored(uri, card.ask_id).go_used_at is not None) is used


async def test_a_stops_line_whose_delivery_fails_stays_due_and_its_log_names_an_answered_ask(
    api, app_store, body, starts, factory_home, session_id, sent, monkeypatch, caplog,
):
    monkeypatch.setattr(anton_ticket_line, "_send", AsyncMock(side_effect=RuntimeError("no model")))
    uri, name = factory_home.db_uri, anton_ticket_line.logger.name
    async with api as client:
        card = await _at_a_stop(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
        with caplog.at_level(logging.WARNING, logger=name):
            assert (await _answer(client, card, "continue_step")).status_code == 200
    assert [record.getMessage() for record in caplog.records if record.name == name] == [
        "Could not deliver the line of its answered ask to an Anton agent",
    ]
    assert _stored(uri, card.ask_id).go_used_at is None


@pytest.mark.parametrize("delivered", [False, True], ids=["line due", "line sent"])
async def test_a_close_lists_an_idle_plan_until_its_ticket_line_went(
    api, app_store, body, starts, factory_home, session_id, sent, monkeypatch, delivered,
):
    uri = factory_home.db_uri
    async with api as client:
        gate = await _drafted(client, db_uri=uri, body=body, starts=starts, session_id=session_id)
        with monkeypatch.context() as held:
            held.setattr(anton_ticket_line, "_send", AsyncMock())
            assert (await _answer(client, gate, "sign_off")).status_code == 200
    if delivered:
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
    with write_transaction(db_uri=uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state": "idle", "blocking_asks": {}}
    result = transition(db_uri=uri, owner=OWNER, ids=[gate.work_item_id], action="done", choice=Confirmation())
    assert [(agent.session_id, agent.doing) for agent in result.running_agents] == (
        [] if delivered else [(session_id, "working")])
