"""A Codex engine agent's kept question takes its Answer and Ask again through the answer route, which gives Code the
line. The card closes once Code has the line, and stays open and clickable whenever the line doesn't go."""

import asyncio
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.contracts import QueuedInstruction, SessionStatus
from cowork.coding.control_errors import EngineRecordsDeleted, InstructionQueueFull, NoActiveTurn, StateConflict
from cowork.factory import branch_worktrees, engine_kept_line
from cowork.factory.ask_broker import get_ask_broker, record_opening_in_transaction
from cowork.factory.ask_records import Ask, AskOption, AskQuestion
from cowork.factory.contract import SESSION_END_PATH
from cowork.factory.engine_branch_use import RECLAIM, engine_branch_busy
from cowork.factory.models import AskRow
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_engine_plan_go, test_handoff_answers
from tests.factory.test_engine_plan_go import _writer
from tests.factory.test_handoff_answers import BEARER, START, _answer, _gate, _set_state
from tests.factory.test_handoff_engine_roles import ENGINE, _parser_repository, prepare, start_engine
from tests.factory.test_launch_go import DESKTOP, WINDOW
from tests.factory.test_sign_off_line import _turns_with
from tests.support.coding.service_fakes import CREDS, wait_for_status

api = test_handoff_answers.api
body = test_handoff_answers.body
local_engine = test_engine_plan_go.local_engine

ANSWER = {"decision": "answer", "answers": [{"index": 0, "values": ["part b"]}]}
ASK_AGAIN = {"decision": "ask_again"}
UNSENT = ("open", None, None, None)


def _card(*, db_uri: str, ask_id: str) -> tuple:
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        return row.state, row.sent_at, row.decision, row.answer_chars


def _keep_question(*, db_uri: str, session_id: str) -> str:
    """The agent asks one question, and nobody answers it within its ten minutes: the kept card's id."""
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        agent, _ = last_launch_state_in_transaction(session=db, session_id=session_id)
        ask = Ask(ask_id=str(uuid4()), kind="question", session_id=session_id, harness="codex_engine",
                  work_item_id=agent.work_item_id, summary="Which side wins?", answerable_in=["inbox", "tab"],
                  questions=[AskQuestion(text="Which side wins?", options=[AskOption(label="part a"),
                                                                          AskOption(label="part b")])],
                  opened_at=now, expires_at=now + timedelta(minutes=10), expiry_effect="no_answer")
        opened, _ = record_opening_in_transaction(db=db, ask=ask, user_id=agent.user_id, project_id=agent.project_id,
                                                  source="mcp", tool_name="ask_user")
        assert opened is not None
    get_ask_broker(db_uri=db_uri).settle_deadlines(ask_ids=[ask.ask_id], now=now + timedelta(minutes=11))
    with read_transaction(db_uri=db_uri) as db:
        kept = db.exec(select(AskRow.ask_id).where(AskRow.kept_from == ask.ask_id)).one()
    return kept


async def _click(client, ask_id: str, click: dict, *, headers=START):
    return await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=headers, json=click)


@pytest.fixture
async def kept(api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources):
    """An idle Codex engine agent with one kept question: the client, its session id, the card and Code's fakes."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        # Its plan may wait for a go, which this set leaves alone.
        ask_id = await asyncio.to_thread(_keep_question, db_uri=factory_home.db_uri, session_id=session_id)
        yield client, session_id, ask_id, service, engine


def _line(prompts: list[str]) -> list[str]:
    return [prompt for prompt in prompts if prompt.startswith("Cowork: ")]


async def _lines_reach(engine, count: int) -> list[str]:
    """The ``count`` lines the engine got. A turn's own thread hands the engine its prompt after the click returns."""
    async with asyncio.timeout(20):
        while len(_line(engine.prompts)) < count:
            await asyncio.sleep(0.01)
    return _line(engine.prompts)


async def test_an_answer_and_an_ask_again_each_reach_an_idle_agent_once(kept, factory_home):
    client, session_id, first, service, engine = kept
    # The window's proof guards the line, as it guards every answer.
    assert (await _click(client, first, ANSWER, headers=BEARER)).status_code == 403
    clicks = await asyncio.gather(*(_click(client, first, ANSWER) for _ in range(2)))
    assert sorted(click.status_code for click in clicks) == [200, 409]
    line, = await _lines_reach(engine, 1)
    assert line.endswith("was cut off. The user's answer: part b")
    assert _card(db_uri=factory_home.db_uri, ask_id=first)[0] == "answered"
    await asyncio.to_thread(_turns_with, service, engine, session_id, line, 1)
    # A click on the closed card sends nothing.
    late = await _click(client, first, ASK_AGAIN)
    assert (late.status_code, late.json()) == (409, {"state": "answered"})
    second = await asyncio.to_thread(_keep_question, db_uri=factory_home.db_uri, session_id=session_id)
    again = await _click(client, second, ASK_AGAIN)
    assert (again.status_code, again.json()["state"]) == (200, "answered")
    _, repeat = await _lines_reach(engine, 2)
    assert repeat.endswith("the user asked to see it again. Ask it again.")
    await asyncio.to_thread(_turns_with, service, engine, session_id, repeat, 1)


async def test_an_answer_to_a_working_agent_queues_behind_its_turn(kept, factory_home):
    client, session_id, ask_id, service, engine = kept
    engine.block_until_release, engine.release_timeout = True, 30
    engine.release_events.clear()
    engine.started.clear()
    await asyncio.to_thread(service.submit_turn, session_id, "Check the parser.", CREDS)
    assert await asyncio.to_thread(engine.started.wait, 20)
    try:
        assert (await _click(client, ask_id, ANSWER)).status_code == 200
        queued, = [item.prompt for item in service.get_session(session_id).queued_instructions]
        assert queued.endswith("part b") and _line(engine.prompts) == []
        assert _card(db_uri=factory_home.db_uri, ask_id=ask_id)[0] == "answered"
    finally:
        engine.release_events.set()
    await asyncio.to_thread(_turns_with, service, engine, session_id, queued, 1)


@pytest.mark.parametrize("state", ["interrupted", "failed"])
async def test_an_agent_that_a_quit_or_a_failure_ended_takes_the_answer_as_a_new_turn(kept, factory_home, state):
    client, session_id, ask_id, service, engine = kept
    _set_state(factory_home, session_id, state)
    assert (await _click(client, ask_id, ANSWER)).status_code == 200
    line, = await _lines_reach(engine, 1)
    await asyncio.to_thread(_turns_with, service, engine, session_id, line, 1)


async def test_a_stopped_agent_is_never_started_and_its_card_stays(kept, factory_home):
    client, session_id, ask_id, _, engine = kept
    _set_state(factory_home, session_id, "stopped")
    refused = await _click(client, ask_id, ANSWER)
    assert (refused.status_code, refused.json()) == (409, {"reason": "agent_stopped"})
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT and _line(engine.prompts) == []


async def test_end_agent_closes_the_card_and_a_dismiss_sends_nothing(kept, factory_home):
    client, session_id, ask_id, _, engine = kept
    other = await asyncio.to_thread(_keep_question, db_uri=factory_home.db_uri, session_id=session_id)
    dismissed = await _click(client, other, {"decision": "dismiss"})
    assert (dismissed.status_code, dismissed.json()["state"]) == (200, "answered")
    assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id)[0] == "withdrawn"
    assert (await _click(client, ask_id, ANSWER)).status_code == 409
    assert _line(engine.prompts) == []


class _Code:
    """Code's service with a scripted error for each try, and the lines it took."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.taken: list[str] = []

    def queue_turn(self, session_id, prompt, attachments=(), *, factory_input=None, first=False):
        raise NoActiveTurn

    def submit_turn(self, session_id, prompt, credentials, attachments=(), *, factory_input=None):
        if self.errors:
            raise self.errors.pop(0)
        self.taken.append(prompt)


@pytest.mark.parametrize(("error", "reason", "tries"), [
    (InstructionQueueFull("full"), "queue_full", 1),
    (StateConflict(RECLAIM), "folder_moved", 1),
    (EngineRecordsDeleted(), "line_not_sent", 1),
    (KeyError("deleted"), "line_not_sent", 1),
    (RuntimeError("The task is busy"), "line_not_sent", 4),
])
async def test_a_line_code_refuses_leaves_the_card_open_and_says_why(kept, factory_home, monkeypatch, error, reason, tries):
    client, _, ask_id, _, _ = kept
    code = _Code(*[error] * 4)
    monkeypatch.setattr(engine_kept_line, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_kept_line, "REFUSED_MOVE_WAITS", (0, 0, 0))
    refused = await _click(client, ask_id, ANSWER)
    assert (refused.status_code, refused.json()) == (409, {"reason": reason})
    assert (4 - len(code.errors), code.taken) == (tries, [])
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT


async def test_a_refusal_that_passes_is_tried_again(kept, monkeypatch):
    client, _, ask_id, _, _ = kept
    code = _Code(StateConflict("The task changed"), RuntimeError("The task is busy"))
    monkeypatch.setattr(engine_kept_line, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_kept_line, "REFUSED_MOVE_WAITS", (0, 0, 0))
    assert (await _click(client, ask_id, ANSWER)).status_code == 200
    assert len(code.taken) == 1


@pytest.mark.parametrize("meanwhile", ["dismiss", "stop"])
async def test_a_dismiss_or_a_stop_between_two_tries_sends_nothing(kept, factory_home, monkeypatch, meanwhile):
    client, session_id, ask_id, _, _ = kept
    with read_transaction(db_uri=factory_home.db_uri) as db:
        owner = db.get(AskRow, ask_id).user_id

    class Busy(_Code):
        def submit_turn(self, *args, **kwargs):
            if self.errors and meanwhile == "dismiss":
                get_ask_broker(db_uri=factory_home.db_uri).answer(ask_id=ask_id, body={"decision": "dismiss"},
                                                                  owner_for_mcp=lambda: owner)
            elif self.errors:
                _set_state(factory_home, session_id, "stopped")
            super().submit_turn(*args, **kwargs)

    code = Busy(RuntimeError("The task is busy"))
    monkeypatch.setattr(engine_kept_line, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_kept_line, "REFUSED_MOVE_WAITS", (0, 0, 0))
    receipt = await _click(client, ask_id, ANSWER)
    assert code.taken == []
    if meanwhile == "dismiss":
        assert (receipt.status_code, receipt.json()["state"]) == (200, "withdrawn")
    else:
        assert (receipt.status_code, receipt.json()) == (409, {"reason": "agent_stopped"})
        assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT


async def test_an_agent_whose_folder_moved_on_says_so_until_it_has_the_folder_back(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Review's start takes the branch's folder from the idle Build, which stops Build."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        build = await _writer(client, factory_home, service, body, role="build")
        ask_id = await asyncio.to_thread(_keep_question, db_uri=factory_home.db_uri, session_id=build)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            item_id = last_launch_state_in_transaction(session=db, session_id=build)[0].work_item_id
        await _gate(client, item_id)
        card, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks if ask.kind == "next_agent"]
        review = str(uuid4())
        assert (await _answer(client, card, "start", pick=ENGINE)).status_code == 200
        assert (await prepare(client, card, review, build)).status_code == 200
        assert (await start_engine(client, card, review)).status_code == 200
        await asyncio.to_thread(wait_for_status, service, review, SessionStatus.completed, timeout=20)
        await asyncio.to_thread(_lets_folder_go, db_uri=factory_home.db_uri, session_id=review)
        refused = await _click(client, ask_id, ANSWER)
        assert (refused.status_code, refused.json()) == (409, {"reason": "folder_moved"})
        back = await client.post("/api/v1/factory/worktrees/reacquire", headers=WINDOW,
                                 json={"session_id": build, "expected_holder_session_id": review})
        assert back.status_code == 200, back.text
        # Taking the folder back starts no turn, so the agent still waits for the user's message.
        again = await _click(client, ask_id, ANSWER)
        assert (again.status_code, again.json()) == (409, {"reason": "agent_stopped"})
        assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT and _line(engine.prompts) == []


def _lets_folder_go(*, db_uri: str, session_id: str, timeout: float = 20) -> None:
    """Wait until the holder can give its folder back: its Factory projection can read idle after its task completes."""
    deadline = time.monotonic() + timeout
    while True:
        with read_transaction(db_uri=db_uri) as db:
            projection = branch_worktrees._projection(db, session_id)
        state = projection.state if projection is not None else None
        if state in branch_worktrees._TRANSFERABLE and not engine_branch_busy(db_uri=db_uri, session_id=session_id):
            return
        assert time.monotonic() < deadline, f"{session_id} still holds its folder as {state}"
        time.sleep(0.01)


def _ended(**_):
    raise OSError("Cowork ended")


@pytest.mark.parametrize(("click", "queued"), [(ANSWER, True), (ASK_AGAIN, True), (ANSWER, False)])
async def test_a_cowork_that_ended_before_the_card_closed_answers_it_only_when_the_line_is_queued(
    kept, factory_home, monkeypatch, click, queued,
):
    client, session_id, ask_id, _, _ = kept
    code = _Code()
    code.queue_turn = lambda session_id, prompt, *args, **kwargs: code.taken.append(prompt)
    code.get_session = lambda _: SimpleNamespace(queued_instructions=[
        QueuedInstruction(id="line", prompt=prompt) for prompt in (code.taken if queued else ["Check the parser."])
    ])
    monkeypatch.setattr(engine_kept_line, "desktop_code_service", lambda **_: code)
    with monkeypatch.context() as patch:
        # Cowork ends after Code took the line and before the card closed.
        patch.setattr(engine_kept_line, "_settle", _ended)
        with pytest.raises(OSError, match="Cowork ended"):
            await _click(client, ask_id, click)
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id)[1] is not None and len(code.taken) == 1
    await asyncio.to_thread(get_ask_broker(db_uri=factory_home.db_uri).recover)
    card = _card(db_uri=factory_home.db_uri, ask_id=ask_id)
    assert card[0] == "answered" if queued else card == UNSENT


async def test_no_key_and_an_unexpected_error_leave_the_card_open(kept, factory_home, monkeypatch):
    client, _, ask_id, _, engine = kept
    with monkeypatch.context() as patch:
        patch.setattr(engine_kept_line, "desktop_credentials", lambda: replace(CREDS, minds_api_key=""))
        refused = await _click(client, ask_id, ANSWER)
    assert (refused.status_code, refused.json()) == (409, {"reason": "line_not_sent"})
    monkeypatch.setattr(engine_kept_line, "desktop_code_service", lambda **_: _Code(TypeError("bug")))
    with pytest.raises(TypeError):
        await _click(client, ask_id, ANSWER)
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT and _line(engine.prompts) == []


async def test_a_dismiss_while_the_line_goes_keeps_its_close(kept, factory_home, monkeypatch):
    client, _, ask_id, _, _ = kept

    class Dismissing(_Code):
        def submit_turn(self, session_id, prompt, credentials, attachments=(), *, factory_input=None):
            get_ask_broker(db_uri=factory_home.db_uri).answer(ask_id=ask_id, body={"decision": "dismiss"},
                                                              owner_for_mcp=lambda: owner)
            super().submit_turn(session_id, prompt, credentials)

    with read_transaction(db_uri=factory_home.db_uri) as db:
        owner = db.get(AskRow, ask_id).user_id
    monkeypatch.setattr(engine_kept_line, "desktop_code_service", lambda **_: Dismissing())
    receipt = await _click(client, ask_id, ANSWER)
    assert (receipt.status_code, receipt.json()["state"]) == (200, "withdrawn")


@pytest.mark.parametrize("click", [
    {"decision": "answer"}, {"decision": "answer", "answers": []},
    {"decision": "answer", "answers": [{"index": 0, "values": ["part c"]}]},
    {"decision": "answer", "answers": [{"index": 3, "text": "part b"}]}, {**ASK_AGAIN, "answers": []},
])
async def test_an_answer_the_question_refuses_sends_nothing(kept, factory_home, click):
    client, _, ask_id, _, engine = kept
    assert (await _click(client, ask_id, click)).status_code == 422
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT and _line(engine.prompts) == []


async def test_another_accounts_click_finds_no_card(kept, factory_home, monkeypatch):
    client, _, ask_id, _, engine = kept
    from cowork.factory import ask_routes

    monkeypatch.setattr(ask_routes, "start_owner", lambda **_: "someone-else")
    assert (await _click(client, ask_id, ANSWER)).status_code == 404
    assert _card(db_uri=factory_home.db_uri, ask_id=ask_id) == UNSENT and _line(engine.prompts) == []
