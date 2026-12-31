"""A Sign off sends its agent a fixed line when the agent's own work goes on after its sign-off.

Review goes on to its closing note and PR review to Post, and Build and Debug to their draft PR requests once
``pr_create_draft`` is offered to them. Their Sign off opens no next agent, so the answer marks the hand-off's
``continue_line`` on a harness Cowork has a sender for, and Cowork sends the agent ``SIGN_OFF_LINE`` as the person's
input: through desktop main's send queue into a hosted tab, or as a Code turn for a Codex engine agent. Send back, a
Sign off that offers the next agent, and an Anton agent's Sign off send nothing. Each Sign off sends one line, and a
stopped or ended Codex engine agent gets none. test_sign_off_both_ways.py runs every sign-off both ways.

A person's answer to a stop that the stage's skill declares goes the same ways as ``SKILL_STEP_LINE``. That line names
no step, so it never goes by itself once the agent was stopped or went on, and only the person's Continue sends it after
a Resume.
"""

import asyncio
import logging
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlmodel import col, select

from cowork.coding.contracts import SessionStatus
from cowork.coding.control_errors import NoActiveTurn
from cowork.factory import ask_routes, events, mcp_tools, sign_off_line
from cowork.factory.ask_records import Handoff
from cowork.factory.contract import DRAFT_PR_TOOL, FACTORY_SEND_RECORD_PATH, SESSION_CONTINUE_PATH, SESSION_END_PATH
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.send_record_contracts import FACTORY_MAIL_DELIVERY_TEXT, SIGN_OFF_LINE, SKILL_STEP_LINE
from cowork.factory.session_launches import last_launch_state_in_transaction, stored_projection
from cowork.factory.sign_off_line import send_due_sign_off_lines, send_engine_line
from cowork.factory.snapshot import read_factory_state
from cowork.factory.stop_commands import StopObservation, StopRequest, observe_stop, request_stops
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_engine_plan_go, test_handoff_answers
from tests.factory.both_ways_sign_off import MAIN, SignOffCell, open_sign_off, plant_agent
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_engine_plan_go import _writer
from tests.factory.test_handoff_answers import _answer, _gate, _only_card, _set_state, _start_item
from tests.factory.test_handoff_engine_roles import _parser_repository
from tests.factory.test_launch_go import DESKTOP
from tests.factory.test_send_records import (  # noqa: F401 - store and writer are fixtures
    OTHER_RECORD,
    _held_message,
    _put,
    _queued,
    _record,
    _spans,
    _typed_writer,
    _written,
    store,
    writer,
)
from tests.factory.test_skill_stops import agent_scope, emit, install_steps, open_design, set_row
from tests.factory.test_start_box import START
from tests.factory.tray_setup import OWNER, PROJECT, WRITER, hook, spawn
from tests.support.coding.service_fakes import CREDS, wait_for_status

api = test_handoff_answers.api
body = test_handoff_answers.body
local_engine = test_engine_plan_go.local_engine


@pytest.mark.parametrize(("kind", "agent", "harness", "draft_pr", "line", "offered"), [
    # A hosted Review's and PR review's Sign off asks for the line, and offers no next agent.
    ("feature", "review", "claude_code", False, True, []),
    ("debug", "review", "codex_tab", True, True, []),
    ("pr_review", "pr_review", "claude_code", False, True, []),
    # Start work's Sign off offers the next agent, and asks for no line.
    ("feature", "start_work", "claude_code", True, False, [("next_agent", "build")]),
    ("general", "start_work", "codex_tab", False, False, [("next_agent", "answer")]),
    # Build and Debug go on to their draft PR requests once the tool is offered, and offer Review before that.
    ("feature", "build", "claude_code", True, True, []),
    ("debug", "debug", "codex_engine", True, True, []),
    ("small_fix", "build", "codex_tab", False, False, [("next_agent", "review")]),
    # Cowork has no sender of an Anton agent's line, so its Sign off asks for none.
    ("feature", "review", "anton", False, False, []),
    ("debug", "debug", "anton", True, False, []),
])
async def test_a_sign_off_asks_for_the_line_only_where_the_agents_own_work_goes_on(
    api, factory_home, factory_work_item_project, monkeypatch, kind, agent, harness, draft_pr, line, offered,
):
    offer_draft_pr(monkeypatch, offered=draft_pr)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness=harness, draft_pr=draft_pr, decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    async with api as client:
        answered = await _answer(client, sign_off, "sign_off")
    assert answered.status_code == 200, answered.text
    assert ("continue_line" in answered.json()) is line
    if line:
        assert answered.json()["continue_line"] is True
    # The answer's event carries the same mark, which a work item's page reads from its history.
    with read_transaction(db_uri=db_uri) as db:
        event, = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "ask.answered", col(FactoryEventRow.data)["ask_id"].as_string() == sign_off.ask_id,
        )).all()
    assert event.data.get("continue_line", False) is line
    opened = [(ask.kind, ask.proposal.flow_agent) for ask in read_factory_state(db_uri=db_uri).open_asks
              if ask.work_item_id == item_id]
    assert opened == offered


@pytest.mark.parametrize(("kind", "agent"), [("feature", "build"), ("debug", "debug")])
async def test_an_anton_writers_sign_off_offers_review_since_the_tool_leaves_anton_out(
    api, factory_home, factory_work_item_project, kind, agent,
):
    """The real tool, unlike ``DraftPrTool`` in the cells above, isn't offered on Anton, so an Anton Build's or
    Debug's Sign off owes no draft PR, asks for no line and offers Review."""
    assert mcp_tools.TOOLS[DRAFT_PR_TOOL] is mcp_tools.PR_CREATE_DRAFT
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness="anton", draft_pr=True, decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    async with api as client:
        answered = await _answer(client, sign_off, "sign_off")
    assert answered.status_code == 200, answered.text
    assert "continue_line" not in answered.json()
    opened = [(ask.kind, ask.proposal.flow_agent) for ask in read_factory_state(db_uri=db_uri).open_asks
              if ask.work_item_id == item_id]
    assert opened == [("next_agent", "review")]


async def test_signing_off_a_pr_review_asks_for_its_line_and_its_send_back_is_refused(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "pr_review")
        await _gate(client, item_id, "sign_off")
        sign_off = _only_card(factory_home)
        # PR review's sign-off takes no Send back.
        refused = await _answer(client, sign_off, "send_back", note="Post fewer comments.")
        assert refused.status_code == 422, refused.text
        answered = await _answer(client, sign_off, "sign_off")
        assert answered.status_code == 200, answered.text
        assert answered.json()["continue_line"] is True
    with read_transaction(db_uri=factory_home.db_uri) as db:
        row = db.get(AskRow, sign_off.ask_id)
        assert Handoff.model_validate(row.handoff).continue_line and row.go_used_at is None
    # The line goes to the agent, and opens no next agent's ask.
    assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []


@pytest.mark.parametrize(("kind", "role"), [("small_fix", "build"), ("debug", "debug")])
async def test_a_writers_sign_off_and_a_reviews_send_back_send_no_line(
    api, body, factory_home, kind, role, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """A Build or Debug Sign off with no draft PR tool offers Review, and a Review's Send back offers a redo, so
    neither sends the line."""
    offer_draft_pr(monkeypatch, offered=False)
    from tests.factory.test_handoff_answers import _branch_start, _launch_writer, _release
    from tests.factory.test_start_box import PICK
    from tests.factory.test_worktrees import make_repository
    from cowork.coding.project_models import RepositoryResource

    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, kind)
        await _gate(client, item_id)
        writer_gate = _only_card(factory_home)
        assert (await _branch_start(client, writer_gate, pick=PICK)).status_code == 200
        writer_id = await _launch_writer(client, writer_gate)
        await _gate(client, item_id, "sign_off")
        signed = await _answer(client, _only_card(factory_home), "sign_off")
        assert (signed.status_code, "continue_line" in signed.json()) == (200, False)
        await _gate(client, item_id)
        review_gate = _only_card(factory_home)
        assert review_gate.proposal.flow_agent == "review"
        assert (await _answer(client, review_gate, "start", pick=PICK)).status_code == 200
        await _release(client, writer_id)
        await _launch_writer(client, review_gate)
        await _gate(client, item_id, "sign_off")
        sent_back = await _answer(client, _only_card(factory_home), "send_back", note="Retry three times.")
        assert (sent_back.status_code, "continue_line" in sent_back.json()) == (200, False)
        assert _only_card(factory_home).proposal.flow_agent == role


def _signed_off(*, db_uri: str, session_id: str = WRITER, harness: str = "claude_code", continue_line: bool = True,
                decision: str = "sign_off", flow_agent: str = "pr_review") -> str:
    """An answered sign-off of the agent in ``session_id``, as the answer stores it."""
    ask_id = str(uuid4())
    handoff = Handoff(kind="sign_off", flow_agent=flow_agent, report_written=True, continue_line=continue_line)
    with write_transaction(db_uri=db_uri) as db:
        db.add(AskRow(
            ask_id=ask_id, opened_seq=1, user_id=OWNER, project_id=PROJECT, source="sidecar", kind="sign_off",
            session_id=session_id, harness=harness, summary="Two findings.", questions=[], parts=[], secret=False,
            rules=[], messages_unchecked=False, handoff=handoff.model_dump(mode="json"), changes=[], files=[],
            answerable_in=["inbox", "tab"], state="answered", opened_at=datetime.now(UTC),
            answered_at=datetime.now(UTC), answered_in="inbox", decision=decision,
        ))
    return ask_id


def test_a_sign_off_types_its_fixed_line_once(*, store, library_api, writer):
    ask_id = _signed_off(db_uri=store.db_uri)
    line = _queued(text=SIGN_OFF_LINE, box="sign_off_delivery", ask_id=ask_id)
    # The line is fixed, and names its sign-off.
    assert _put(client=library_api, body={**line, "text": "Post every comment."}).status_code == 422
    assert _put(client=library_api, body={key: value for key, value in line.items() if key != "ask_id"}).status_code == 422
    assert _put(client=library_api, body=_queued(ask_id=ask_id)).status_code == 422
    sent = _put(client=library_api, body=line)
    assert sent.status_code == 200, sent.text
    assert sent.json()["delivered"] == "to_type"
    assert _record(store=store).box == "sign_off_delivery"
    # A second send of the same Sign off is refused: one Sign off types one line.
    again = _put(client=library_api, body=line, record_id=OTHER_RECORD)
    assert (again.status_code, again.json()["detail"]) == (409, "send_record_closed")


@pytest.mark.parametrize("change", ["send_back", "no_line", "other_agent", "unknown"])
def test_only_the_agents_own_due_sign_off_types_the_line(*, store, library_api, writer, change):
    ask_id = {
        "send_back": lambda: _signed_off(db_uri=store.db_uri, decision="send_back", continue_line=False),
        "no_line": lambda: _signed_off(db_uri=store.db_uri, continue_line=False, flow_agent="start_work"),
        "other_agent": lambda: _signed_off(db_uri=store.db_uri, session_id=str(uuid4())),
        "unknown": lambda: str(uuid4()),
    }[change]()
    refused = _put(client=library_api, body=_queued(text=SIGN_OFF_LINE, box="sign_off_delivery", ask_id=ask_id))
    assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
    assert _record(store=store) is None


@pytest.mark.parametrize("box", ["mail_delivery", "sign_off_delivery"])
def test_the_prompt_that_carries_a_fixed_line_marks_it_typed_with_no_typed_span(*, store, library_api, box):
    """A fixed line is Cowork's words, never the person's, so the rule card's quote check can't count it as typed."""
    capability = _typed_writer(store=store)
    if box == "mail_delivery":
        text = FACTORY_MAIL_DELIVERY_TEXT
        fields = {"mail_batch_id": _held_message(db_uri=store.db_uri, mail_id="held")}
    else:
        text, fields = SIGN_OFF_LINE, {"ask_id": _signed_off(db_uri=store.db_uri)}
    assert _put(client=library_api, body=_queued(text=text, box=box, **fields)).status_code == 200
    entered = datetime.now(UTC)
    assert _put(client=library_api, body=_written(entered_at=entered, box=box)).status_code == 200
    hook(capability=capability, kind="UserPromptSubmit", prompt=text, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _spans(store=store, prompt_id="p-1") == []
    # The record is still marked, so the start read closes it as written.
    assert _record(store=store).typed_at == entered + timedelta(seconds=1)
    # A fixed line wants no answer: its prompt never reads it, no check falls due, and its turn's end leaves it be.
    hook(capability=capability, kind="Stop", last_assistant_message="", prompt_id="p-1")
    stored = _record(store=store)
    assert (stored.state, stored.read_at, stored.check_due_at) == ("written", None, None)
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "send_record.changed")).all() == []


async def _engine_review_signed_off(client, factory_home, service, body):
    """A Codex · MindsHub Review, idle with its sign-off open: its session id and the sign-off's card."""
    session_id = await _writer(client, factory_home, service, body, role="review")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        launch, _ = last_launch_state_in_transaction(session=db, session_id=session_id)
    await _gate(client, launch.work_item_id, "sign_off")
    card, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks if ask.kind == "sign_off"]
    return session_id, card


def _turns_with(service, engine, session_id, prompt, count):
    """Wait until Code ran ``count`` turns on ``prompt``, and the task's last turn ended."""
    deadline = time.monotonic() + 20
    while engine.prompts.count(prompt) < count:
        assert time.monotonic() < deadline, engine.prompts
        time.sleep(0.05)
    wait_for_status(service, session_id, SessionStatus.completed, timeout=20)


def _go_used_at(*, db_uri: str, ask_id: str):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, ask_id).go_used_at


async def test_skill_stop_starts_the_same_engine_review_once(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="review")
        card = open_design(factory_home.db_uri, session_id)
        assert (await _answer(client, card, "continue_step")).status_code == 200
        await asyncio.to_thread(_turns_with, service, engine, session_id, SKILL_STEP_LINE, 1)
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts.count(SKILL_STEP_LINE) == 1


async def test_a_codex_engine_reviews_sign_off_starts_its_next_turn_with_the_line(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, card = await _engine_review_signed_off(client, factory_home, service, body)
        sent = len(engine.prompts)
        answered = await _answer(client, card, "sign_off")
        assert (answered.status_code, answered.json()["continue_line"]) == (200, True)
        await asyncio.to_thread(_turns_with, service, engine, session_id, SIGN_OFF_LINE, 1)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]
    # The line is sent once: a later sweep finds nothing due.
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]


async def test_a_codex_engine_line_answered_while_the_agents_turn_runs_queues_behind_that_turn(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    check = "Check the thread replies too."
    async with api as client:
        session_id, card = await _engine_review_signed_off(client, factory_home, service, body)
        # The person asks the Review for one more check in the Chat, and its turn still runs at the Sign off.
        engine.block_until_release, engine.release_timeout = True, 30
        engine.release_events.clear()
        engine.started.clear()
        await asyncio.to_thread(service.submit_turn, session_id, check, CREDS)
        assert await asyncio.to_thread(engine.started.wait, 20)
        sent = len(engine.prompts)
        answered = await _answer(client, card, "sign_off")
        assert (answered.status_code, answered.json()["continue_line"]) == (200, True)
        assert [item.prompt for item in service.get_session(session_id).queued_instructions] == [SIGN_OFF_LINE]
        assert engine.prompts[sent:] == []
        engine.release_events.set()
        await asyncio.to_thread(_turns_with, service, engine, session_id, SIGN_OFF_LINE, 1)
    # The line runs as the turn after the running one.
    assert engine.prompts[sent - 1:] == [check, SIGN_OFF_LINE]


async def test_a_codex_engine_line_waits_for_the_key_and_the_sweep_sends_it(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    async with api as client:
        session_id, card = await _engine_review_signed_off(client, factory_home, service, body)
        assert (await _answer(client, card, "sign_off")).status_code == 200
    sent = len(engine.prompts)
    assert send_engine_line(db_uri=factory_home.db_uri, ask_id=card.ask_id, service=service,
                            credentials=replace(CREDS, minds_api_key="")) is False
    assert engine.prompts[sent:] == []
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=card.ask_id) is None
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    await asyncio.to_thread(_turns_with, service, engine, session_id, SIGN_OFF_LINE, 1)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]


async def test_a_codex_engine_send_that_fails_leaves_the_line_due(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    async with api as client:
        _, card = await _engine_review_signed_off(client, factory_home, service, body)
        assert (await _answer(client, card, "sign_off")).status_code == 200

    class Refusing:
        def get_session(self, session_id):
            return service.get_session(session_id)

        def submit_turn(self, session_id, prompt, credentials, attachments=(), *, factory_input=None):
            raise RuntimeError("engine closed")

        def queue_turn(self, session_id, prompt, attachments=(), *, factory_input=None, first=False):
            raise RuntimeError("engine closed")

        def withdraw_wrap_up(self, session_id):
            raise AssertionError("a Sign off line withdraws nothing")

    with pytest.raises(RuntimeError):
        send_engine_line(db_uri=factory_home.db_uri, ask_id=card.ask_id, service=Refusing(), credentials=CREDS)
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=card.ask_id) is None


async def test_a_codex_engine_line_whose_send_ended_before_its_turn_goes_at_the_next_sweep(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    async with api as client:
        session_id, card = await _engine_review_signed_off(client, factory_home, service, body)
        assert (await _answer(client, card, "sign_off")).status_code == 200
    # A send claimed the line, and Cowork quit before Code took it: nothing changed the task after the claim.
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(AskRow, card.ask_id).go_used_at = datetime.now(UTC)
    sent = len(engine.prompts)
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    await asyncio.to_thread(_turns_with, service, engine, session_id, SIGN_OFF_LINE, 1)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]
    # The line's turn changed the task after the new claim, so a later sweep sends it no more.
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]


async def test_a_stopped_codex_engine_agent_gets_no_line_now_nor_at_a_later_sweep(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, card = await _engine_review_signed_off(client, factory_home, service, body)
        _set_state(factory_home, session_id, "stopped")
        sent = len(engine.prompts)
        answered = await _answer(client, card, "sign_off")
        assert (answered.status_code, answered.json()["continue_line"]) == (200, True)
    # The line is claimed unsent, so it never fires late.
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=card.ask_id) is not None
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == []
    # The person resumes the agent with a turn of their own; its frame has it read its sign-off first.
    await asyncio.to_thread(service.submit_turn, session_id, "Go on.", CREDS)
    await asyncio.to_thread(_turns_with, service, engine, session_id, "Go on.", 1)
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == ["Go on."]


async def test_an_ended_codex_engine_agent_gets_no_line_at_a_later_sweep(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    # The answer's own send went nowhere, as with no MindsHub key.
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    async with api as client:
        session_id, card = await _engine_review_signed_off(client, factory_home, service, body)
        assert (await _answer(client, card, "sign_off")).status_code == 200
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        ended = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
    sent = len(engine.prompts)
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == []
    # The sweep claimed the ended agent's line unsent, so no later sweep reads it as due.
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=card.ask_id) is not None


def _review_with_stops(factory_home, project_id, *, harness="claude_code") -> str:
    """An idle Review whose skill declares two stops with a work step between them: its session id."""
    cell = SignOffCell(work_kind="feature", flow_agent="review", harness=harness, draft_pr=False,
                       decisions=("sign_off",))
    _, session_id = plant_agent(db_uri=factory_home.db_uri, project_id=project_id, cell=cell)
    _set_state(factory_home, session_id, "idle")
    install_steps(agent_scope(factory_home.db_uri, session_id), session_id,
                  "design: Design (stop), risks: Risks, due: Due diligence (stop)")
    return session_id


def _report(factory_home, session_id, **report) -> dict:
    """The agent's own ``step_done``."""
    scope = agent_scope(factory_home.db_uri, session_id)
    return step_done(scope=scope, session_id=session_id, args=StepDoneInput(**report))


def _open_stop(factory_home, session_id, step="design") -> AskRow:
    """The ask of the declared stop ``step``, as the agent's report opens it."""
    opened = _report(factory_home, session_id, agent_step=step, summary=f"Read the {step}.")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        return db.get(AskRow, opened["gate_ask_id"])


def _request_stop(factory_home, session_id, attempt="stop") -> None:
    """The person's Stop now of the agent, which is under way until _finish_stop."""
    emit(agent_scope(factory_home.db_uri, session_id), session_id, events.StopRequested, source="window",
         data=events.StopRequestedData(attempt_id=attempt, how="now"))


def _finish_stop(factory_home, session_id, attempt="stop") -> None:
    emit(agent_scope(factory_home.db_uri, session_id), session_id, events.Stopped, source="window",
         data=events.StoppedData(attempt_id=attempt, how="now"))


def _stored_row(factory_home, session_id):
    with read_transaction(db_uri=factory_home.db_uri) as db:
        return stored_projection(session=db, session_id=session_id)


def _resume(factory_home, session_id) -> None:
    """The person's Resume, whose new launch brings the agent back at its prompt."""
    emit(agent_scope(factory_home.db_uri, session_id), session_id, events.SessionLaunching, source="launcher",
         data=events.SessionLaunchingData(name="Review", flow_agent="review", mode="manual", launch_mode="own_login",
                                          relaunch="resume"))
    _set_state(factory_home, session_id, "idle")


async def _queue_line(client, session_id, card, *, record_id=None, clear=True, send_now=False):
    """Desktop main creates or checks a queued line, normally with a clear input box."""
    path = FACTORY_SEND_RECORD_PATH.replace("{record_id}", record_id or f"rec_{uuid4().hex}")
    text = SIGN_OFF_LINE if card.kind == "sign_off" else SKILL_STEP_LINE
    return await client.put(path, headers=MAIN, json={
        "state": "queued", "session_id": session_id, "box": "sign_off_delivery", "text": text,
        "ask_id": card.ask_id, "send_now": send_now,
        "screen": {"session_id": session_id, "turn": "idle", "box": "clear"} if clear else None,
    })


async def _refuses_line(client, session_id, card) -> bool:
    refused = await _queue_line(client, session_id, card)
    return (refused.status_code, refused.json().get("detail")) == (409, "send_record_closed")


async def _continue_due(client, session_id) -> bool:
    read = await client.get(SESSION_CONTINUE_PATH.format(session_id=session_id), headers=START)
    assert read.status_code == 200, read.text
    return read.json()["due"]


async def _continue(client, session_id, card) -> None:
    """The person's Continue on the agent's page, which names the stop's line."""
    path = SESSION_CONTINUE_PATH.format(session_id=session_id)
    line = {"ask_id": card.ask_id, "line": "skill_stop"}
    assert (await client.get(path, headers=START)).json() == {"due": True, **line}
    sent = await client.post(path, headers=START)
    assert (sent.status_code, sent.json()) == (200, {"delivery": "window", **line}), sent.text


def _tab_at_sign_off(*, db_uri, project_id, harness, agent="review", running=False, registered=True):
    cell = SignOffCell(work_kind="feature", flow_agent=agent, harness=harness, draft_pr=False, decisions=("sign_off",))
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=project_id, cell=cell)
    if registered:
        spawn(db_uri=db_uri, session_id=session_id)
    scope = agent_scope(db_uri, session_id)
    emit(scope, session_id, events.TurnStarted, source="hook",
         data=events.TurnStartedData(turn_index=1, opened_by="user"))
    card = open_sign_off(db_uri=db_uri, project_id=project_id, item_id=item_id, session_id=session_id, flow_agent=agent)
    if not running:
        emit(scope, session_id, events.TurnEnded, source="hook", data=events.TurnEndedData(turn_index=1, reason="stop"))
    return session_id, card


def _turns(*, db_uri, session_id):
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(FactoryEventRow.turn_index).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started",
        ).order_by(col(FactoryEventRow.seq))).all()


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("resume_first", [False, True])
async def test_a_live_review_gets_its_sign_off_line_once(
    api, factory_home, factory_work_item_project, harness, resume_first,
):
    db_uri = factory_home.db_uri
    session_id, card = _tab_at_sign_off(db_uri=db_uri, project_id=factory_work_item_project, harness=harness)
    scope = agent_scope(db_uri, session_id)
    if resume_first:
        # An answer given after Resume still belongs to the live Review.
        assert not request_stops(db_uri=db_uri, owner=OWNER, request=StopRequest(session_id=session_id)).commands
        assert _stored_row(factory_home, session_id).state == "stopped"
        emit(scope, session_id, events.TurnStarted, source="hook",
             data=events.TurnStartedData(turn_index=2, opened_by="resume"))
        emit(scope, session_id, events.TurnEnded, source="hook", data=events.TurnEndedData(turn_index=2, reason="stop"))
    next_turn = 3 if resume_first else 2
    async with api as client:
        answered = await _answer(client, card, "sign_off")
        assert (answered.status_code, answered.json().get("continue_line")) == (200, True), answered.text
        record_id = f"rec_{uuid4().hex}"
        sent = await _queue_line(client, session_id, card, record_id=record_id)
        assert (sent.status_code, sent.json()["delivered"]) == (200, "to_type"), sent.text
        path = FACTORY_SEND_RECORD_PATH.replace("{record_id}", record_id)
        written = await client.put(path, headers=MAIN, json={
            "state": "written", "session_id": session_id, "box": "sign_off_delivery",
            "entered_at": datetime.now(UTC).isoformat(),
        })
        assert written.status_code == 200, written.text
        emit(scope, session_id, events.TurnStarted, source="hook",
             data=events.TurnStartedData(turn_index=next_turn, opened_by="user", prompt=SIGN_OFF_LINE))
        assert await _refuses_line(client, session_id, card)
        assert not await _continue_due(client, session_id)
    assert _turns(db_uri=db_uri, session_id=session_id) == list(range(1, next_turn + 1))


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("timing", [
    "queued_before_stop", "answered_while_stopping", "answered_when_stopped", "send_now_before_spawn_receipt",
])
async def test_a_review_sign_off_cannot_start_a_turn_while_stopping_or_after_resume(
    api, factory_home, factory_work_item_project, harness, timing,
):
    db_uri = factory_home.db_uri
    before = timing == "queued_before_stop"
    running = timing == "answered_while_stopping"
    send_now = timing == "send_now_before_spawn_receipt"
    session_id, card = _tab_at_sign_off(db_uri=db_uri, project_id=factory_work_item_project, harness=harness,
                                        running=running, registered=not (before or send_now))
    record_id = f"rec_{uuid4().hex}"
    async with api as client:
        if before:
            # The missing screen and spawn receipt hold the line in the queue before the click.
            answered = await _answer(client, card, "sign_off")
            assert (answered.status_code, answered.json().get("continue_line")) == (200, True), answered.text
            queued = await _queue_line(client, session_id, card, record_id=record_id, clear=False)
            assert (queued.status_code, queued.json()["delivered"]) == (200, "queued"), queued.text
            spawn(db_uri=db_uri, session_id=session_id)
        batch = request_stops(db_uri=db_uri, owner=OWNER, request=StopRequest(session_id=session_id))
        if running:
            command, = batch.commands
        else:
            assert batch.commands == []
            assert _stored_row(factory_home, session_id).state == "stopped"
        if not before:
            answered = await _answer(client, card, "sign_off")
            assert (answered.status_code, answered.json().get("continue_line")) == (200, True), answered.text
        if running:
            # A clear box can appear before the interrupt has been confirmed.
            waiting = await _queue_line(client, session_id, card, record_id=record_id)
            assert (waiting.status_code, waiting.json()["delivered"]) == (200, "queued"), waiting.text
            for outcome in ("authorized", "dispatched"):
                observe_stop(db_uri=db_uri, owner=OWNER, observation=StopObservation(
                    session_id=session_id, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
                ))
            emit(agent_scope(db_uri, session_id), session_id, events.TurnEnded,
                 source="agent_view" if harness == "claude_code" else "hook",
                 data=events.TurnEndedData(turn_index=1, reason="interrupt"))
        held = await _queue_line(client, session_id, card, record_id=record_id, send_now=send_now)
        assert (held.status_code, held.json()["delivered"]) == (200, "queued"), held.text
        assert held.json()["record"]["reason"] == "stopped"
        assert await _refuses_line(client, session_id, card)
        assert _stored_row(factory_home, session_id).state == "stopped"
        assert _turns(db_uri=db_uri, session_id=session_id) == [1]
        if send_now:
            spawn(db_uri=db_uri, session_id=session_id)
        # The hook reports the person's Resume. The next release must not type a second prompt.
        emit(agent_scope(db_uri, session_id), session_id, events.TurnStarted, source="hook",
             data=events.TurnStartedData(turn_index=2, opened_by="resume"))
        released = await _queue_line(client, session_id, card, record_id=record_id)
        assert released.status_code == 200, released.text
        record = released.json()["record"]
        assert (released.json()["delivered"], record["state"], record["reason"]) == (None, "removed", "not_due")
        assert not await _continue_due(client, session_id)
        assert _turns(db_uri=db_uri, session_id=session_id) == [1, 2]


@pytest.mark.parametrize(("harness", "change"), [
    ("claude_code", "clear"), ("codex_tab", "clear"), ("claude_code", "same_conversation"),
    ("claude_code", "user"), ("claude_code", "peer_message"), ("codex_tab", "late_receipt"),
])
async def test_a_queued_sign_off_follows_the_answer_when_the_tab_changes_during_stop(
    api, factory_home, factory_work_item_project, harness, change,
):
    from cowork.factory.event_stream import append_event
    from cowork.factory.models import FactoryHostedTab

    db_uri = factory_home.db_uri
    session_id, card = _tab_at_sign_off(db_uri=db_uri, project_id=factory_work_item_project, harness=harness,
                                        running=True)
    scope = agent_scope(db_uri, session_id)
    command, = request_stops(db_uri=db_uri, owner=OWNER, request=StopRequest(session_id=session_id)).commands
    record_id = f"rec_{uuid4().hex}"
    async with api as client:
        assert (await _answer(client, card, "sign_off")).status_code == 200
        held = await _queue_line(client, session_id, card, record_id=record_id)
        assert (held.status_code, held.json()["delivered"]) == (200, "queued"), held.text
        if change in {"clear", "same_conversation"}:
            # A conversation start cancels the interrupt. A new conversation must never receive the old prompt.
            with read_transaction(db_uri=db_uri) as db:
                previous = db.get_one(FactoryHostedTab, session_id).harness_session_id
            current = str(uuid4()) if change == "clear" else previous
            append_event(db_uri=db_uri, event=events.ConversationStarted(
                user_id=OWNER, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id=session_id,
                harness=harness, source="hook", harness_session_id=current,
                data=events.ConversationStartedData(opened_by="clear" if change == "clear" else "resume",
                                                    previous_harness_session_id=previous),
            ))
            assert _stored_row(factory_home, session_id).stop_attempt is None
        else:
            observe_stop(db_uri=db_uri, owner=OWNER, observation=StopObservation(
                session_id=session_id, attempt_id=command.attempt_id, outcome="authorized", at=datetime.now(UTC),
            ))
            dispatched = StopObservation(session_id=session_id, attempt_id=command.attempt_id,
                                         outcome="dispatched", at=datetime.now(UTC))
            if change == "late_receipt":
                # Codex reports both the interrupt and the next turn before desktop main reports its key.
                emit(scope, session_id, events.TurnEnded, source="hook",
                     data=events.TurnEndedData(turn_index=1, reason="interrupt"))
            else:
                observe_stop(db_uri=db_uri, owner=OWNER, observation=dispatched)
            emit(scope, session_id, events.TurnStarted, source="hook", data=events.TurnStartedData(
                turn_index=2, opened_by="peer_message" if change == "peer_message" else "user",
            ))
            if change == "late_receipt":
                observe_stop(db_uri=db_uri, owner=OWNER, observation=dispatched)
            with read_transaction(db_uri=db_uri) as db:
                stop = db.exec(select(FactoryEventRow).where(
                    FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "stopped",
                )).one()
            assert stop.data["preserve_current_turn" if change == "late_receipt" else "next_prompt"]
        released = await _queue_line(client, session_id, card, record_id=record_id)
        assert released.status_code == 200, released.text
        if change in {"same_conversation", "peer_message"}:
            assert released.json()["delivered"] == "to_type", released.text
        else:
            record = released.json()["record"]
            assert (released.json()["delivered"], record["state"], record["reason"]) == (None, "removed", "not_due")
            assert not await _continue_due(client, session_id)


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_a_stopped_plan_sign_off_offers_no_line_to_its_tab(api, factory_home, factory_work_item_project, harness):
    db_uri = factory_home.db_uri
    session_id, card = _tab_at_sign_off(db_uri=db_uri, project_id=factory_work_item_project,
                                        harness=harness, agent="start_work")
    assert not request_stops(db_uri=db_uri, owner=OWNER, request=StopRequest(session_id=session_id)).commands
    assert _stored_row(factory_home, session_id).state == "stopped"
    async with api as client:
        answered = await _answer(client, card, "sign_off")
        assert answered.status_code == 200 and "continue_line" not in answered.json(), answered.text
        assert await _refuses_line(client, session_id, card)
    assert _stored_row(factory_home, session_id).state == "stopped"
    assert _turns(db_uri=db_uri, session_id=session_id) == [1]


async def test_a_stops_wrap_up_turn_keeps_continue(api, factory_home, factory_work_item_project):
    """The wrap-up text of a Stop carries no answer, so its turn doesn't use the line up."""
    session_id = _review_with_stops(factory_home, factory_work_item_project)
    card = _open_stop(factory_home, session_id)
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
        emit(agent_scope(factory_home.db_uri, session_id), session_id, events.TurnStarted, source="hook",
             data=events.TurnStartedData(turn_index=1, opened_by="wrap_up"))
        _set_state(factory_home, session_id, "stopped")
        _resume(factory_home, session_id)
        await _continue(client, session_id, card)


@pytest.mark.parametrize("state", ["stopping", "stopped", "failed"])
async def test_continue_carries_an_answer_given_while_the_agent_was_stopping_stopped_or_failed(
    api, factory_home, factory_work_item_project, state,
):
    session_id = _review_with_stops(factory_home, factory_work_item_project)
    card = _open_stop(factory_home, session_id)
    if state == "stopping":
        request_stops(db_uri=factory_home.db_uri, owner=OWNER, request=StopRequest(session_id=session_id))
    else:
        _set_state(factory_home, session_id, state)
    async with api as client:
        answered = await _answer(client, card, "continue_step")
        assert answered.status_code == 200, answered.text
        if state != "failed":
            # Neither the window nor Continue types a line into an agent that is stopping or stopped.
            assert "continue_line" not in answered.json()
            assert await _refuses_line(client, session_id, card)
            assert not await _continue_due(client, session_id)
        if state == "stopping":
            # The agent ended its turn at the stop, so the window's next read of the Stops settles this one.
            assert request_stops(db_uri=factory_home.db_uri, owner=OWNER, ready_only=True).commands == []
            row = _stored_row(factory_home, session_id)
            assert (row.state, row.action_code, row.stop_attempt) == ("stopped", "resume", None)
            assert await _refuses_line(client, session_id, card)
            assert not await _continue_due(client, session_id)
        _resume(factory_home, session_id)
        await _continue(client, session_id, card)
        typed = await _queue_line(client, session_id, card)
        assert (typed.status_code, typed.json()["delivered"]) == (200, "to_type"), typed.text
        assert await _refuses_line(client, session_id, card)


@pytest.mark.parametrize("closing", ["allow", "deny", "withdrawn"])
async def test_a_stop_settles_after_continue_once_the_agents_other_ask_closes(
    api, factory_home, factory_work_item_project, closing,
):
    """A subagent's permission ask can stay open between the agent's turns, so Continue isn't always the last answer."""
    session_id = _review_with_stops(factory_home, factory_work_item_project)
    card = _open_stop(factory_home, session_id)
    scope = agent_scope(factory_home.db_uri, session_id)
    other = "subagent-permission"
    emit(scope, session_id, events.AskOpened, source="hook", data=events.AskOpenedData(
        ask_id=other, kind="permission", summary="Run the tests", answerable_in=["inbox"],
    ))
    request_stops(db_uri=factory_home.db_uri, owner=OWNER, request=StopRequest(session_id=session_id))
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
        waiting = _stored_row(factory_home, session_id)
        assert (waiting.state, waiting.stop_attempt.phase) == ("needs_you", "pending_ask")
        if closing == "withdrawn":
            emit(scope, session_id, events.AskWithdrawn, source="hook",
                 data=events.AskWithdrawnData(ask_id=other, reason="turn_ended"))
        else:
            emit(scope, session_id, events.AskAnswered, source="hook",
                 data=events.AskAnsweredData(ask_id=other, decision=closing, answered_in="inbox"))
        assert request_stops(db_uri=factory_home.db_uri, owner=OWNER, ready_only=True).commands == []
        row = _stored_row(factory_home, session_id)
        assert (row.state, row.action_code, row.stop_attempt) == ("stopped", "resume", None)
        _resume(factory_home, session_id)
        await _continue(client, session_id, card)


async def test_an_answer_given_to_a_stopped_agent_leaves_nothing_for_its_next_turn_to_wait_on(
    api, factory_home, factory_work_item_project,
):
    session_id = _review_with_stops(factory_home, factory_work_item_project)
    card = _open_stop(factory_home, session_id)
    # Stop now waits for the answer. Stop now on the row again interrupts the agent under its open card.
    request_stops(db_uri=factory_home.db_uri, owner=OWNER, request=StopRequest(session_id=session_id))
    command, = request_stops(db_uri=factory_home.db_uri, owner=OWNER, request=StopRequest(
        session_id=session_id, interrupt_pending=True,
    )).commands
    for outcome in ("authorized", "dispatched", "stopped"):
        observe_stop(db_uri=factory_home.db_uri, owner=OWNER, observation=StopObservation(
            session_id=session_id, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
        ))
    stopped = _stored_row(factory_home, session_id)
    assert (stopped.state, list(stopped.blocking_asks)) == ("stopped", [card.opened_seq])
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
    row = _stored_row(factory_home, session_id)
    assert (row.state, row.blocking_asks) == ("stopped", {})
    # The person types in the agent's own tab instead of clicking Resume.
    emit(agent_scope(factory_home.db_uri, session_id), session_id, events.TurnStarted, source="hook",
         data=events.TurnStartedData(turn_index=2, opened_by="user"))
    assert _stored_row(factory_home, session_id).state == "working"


async def test_a_stops_line_that_was_due_before_a_stop_goes_only_by_continue_after_resume(
    api, factory_home, factory_work_item_project,
):
    session_id = _review_with_stops(factory_home, factory_work_item_project)
    card = _open_stop(factory_home, session_id)
    async with api as client:
        answered = await _answer(client, card, "continue_step")
        assert (answered.status_code, answered.json()["continue_line"]) == (200, True)
        # The first Stop follows the answer. The second one follows Continue's click, before the window's send.
        for attempt in ("first", "second"):
            _request_stop(factory_home, session_id, attempt)
            assert await _refuses_line(client, session_id, card)
            assert not await _continue_due(client, session_id)
            _finish_stop(factory_home, session_id, attempt)
            assert await _refuses_line(client, session_id, card)
            assert not await _continue_due(client, session_id)
            _resume(factory_home, session_id)
            assert await _refuses_line(client, session_id, card)
            await _continue(client, session_id, card)
        assert (await _queue_line(client, session_id, card)).status_code == 200
        assert await _refuses_line(client, session_id, card)


@pytest.mark.parametrize("change", ["next_step", "next_stop", "stopped"])
async def test_a_queued_stop_line_is_dropped_at_its_release_once_it_is_no_longer_due(
    api, factory_home, factory_work_item_project, change,
):
    """The line names no step, so typed at the agent's next stop it would read as that stop's answer."""
    session_id = _review_with_stops(factory_home, factory_work_item_project)
    card = _open_stop(factory_home, session_id)
    record_id = f"rec_{uuid4().hex}"
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
        for _ in ("create", "release check"):
            queued = await _queue_line(client, session_id, card, record_id=record_id)
            assert (queued.status_code, queued.json()["delivered"]) == (200, "to_type"), queued.text
        if change == "next_step":
            _report(factory_home, session_id, agent_step="risks")
        elif change == "next_stop":
            due = _open_stop(factory_home, session_id, "due")
        else:
            _request_stop(factory_home, session_id)
            _finish_stop(factory_home, session_id)
            _resume(factory_home, session_id)
        released = await _queue_line(client, session_id, card, record_id=record_id)
        assert released.status_code == 200, released.text
        record = released.json()["record"]
        assert (released.json()["delivered"], record["state"], record["reason"]) == (None, "removed", "not_due")
        assert await _refuses_line(client, session_id, card)
        # Continue carries the answer only while the agent still waits where the answer left it.
        assert await _continue_due(client, session_id) is (change == "stopped")
    if change == "next_stop":
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(AskRow, due.ask_id).state == "open"


class _IdleCode:
    """The part of Code's service that takes a line for a task that runs no turn, or fails on it with ``error``."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.lines: list[str] = []

    def get_session(self, session_id):
        return SimpleNamespace(id=session_id, status=SessionStatus.completed, updated_at=datetime.now(UTC),
                               queued_instructions=[])

    def queue_turn(self, session_id, prompt, attachments=(), *, factory_input=None, first=False):
        raise NoActiveTurn

    def submit_turn(self, session_id, prompt, credentials, attachments=(), *, factory_input=None):
        if self.error is not None:
            raise self.error
        self.lines.append(prompt)


def _engine_with(monkeypatch, code) -> None:
    """``code`` as the desktop's Code service. The answer route's own send goes nowhere, so the line waits for the
    sweep."""
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    monkeypatch.setattr(sign_off_line, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(sign_off_line, "desktop_credentials", lambda: CREDS)


@pytest.mark.parametrize("change", ["next_step", "own_turn", "stopped"])
async def test_the_sweep_retires_an_engine_agents_stop_line_that_can_never_go(
    api, factory_home, factory_work_item_project, monkeypatch, change,
):
    code = _IdleCode()
    _engine_with(monkeypatch, code)
    uri = factory_home.db_uri
    session_id = _review_with_stops(factory_home, factory_work_item_project, harness="codex_engine")
    card = _open_stop(factory_home, session_id)
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
    if change == "next_step":
        _report(factory_home, session_id, agent_step="risks")
    elif change == "own_turn":
        emit(agent_scope(uri, session_id), session_id, events.TurnStarted, source="engine",
             data=events.TurnStartedData(turn_index=1, opened_by="user"))
    else:
        _request_stop(factory_home, session_id)
        _finish_stop(factory_home, session_id)
    send_due_sign_off_lines(db_uri=uri)
    assert code.lines == []
    assert _go_used_at(db_uri=uri, ask_id=card.ask_id) is not None


@pytest.mark.parametrize("ends", ["dropped", "stopped"])
async def test_the_sweep_keeps_an_engine_agents_stop_line_while_a_stop_is_under_way(
    api, factory_home, factory_work_item_project, monkeypatch, ends,
):
    code = _IdleCode()
    _engine_with(monkeypatch, code)
    uri = factory_home.db_uri
    session_id = _review_with_stops(factory_home, factory_work_item_project, harness="codex_engine")
    card = _open_stop(factory_home, session_id)
    _request_stop(factory_home, session_id)
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
    send_due_sign_off_lines(db_uri=uri)
    assert (code.lines, _go_used_at(db_uri=uri, ask_id=card.ask_id)) == ([], None)
    if ends == "dropped":
        set_row(agent_scope(uri, session_id), session_id, stop_attempt=None, stop_pending=None)
    else:
        _finish_stop(factory_home, session_id)
    for _ in range(2):
        send_due_sign_off_lines(db_uri=uri)
        assert code.lines == ([SKILL_STEP_LINE] if ends == "dropped" else [])
        assert _go_used_at(db_uri=uri, ask_id=card.ask_id) is not None


async def test_a_stops_line_that_code_refuses_stays_due_and_its_log_names_an_answered_ask(
    api, factory_home, factory_work_item_project, monkeypatch, caplog,
):
    _engine_with(monkeypatch, _IdleCode(error=RuntimeError("engine closed")))
    uri = factory_home.db_uri
    session_id = _review_with_stops(factory_home, factory_work_item_project, harness="codex_engine")
    card = _open_stop(factory_home, session_id)
    async with api as client:
        assert (await _answer(client, card, "continue_step")).status_code == 200
    with caplog.at_level(logging.WARNING, logger=sign_off_line.logger.name):
        send_due_sign_off_lines(db_uri=uri)
    assert [record.getMessage() for record in caplog.records if record.name == sign_off_line.logger.name] == [
        "Could not send a Factory agent the line of its answered ask",
    ]
    assert _go_used_at(db_uri=uri, ask_id=card.ask_id) is None
