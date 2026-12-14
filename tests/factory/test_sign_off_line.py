"""A Sign off sends its agent a fixed line when the agent's own work goes on after its sign-off.

Review goes on to Ask for reviews and PR review to Post, and Build and Debug to their draft PR requests once
``pr_create_draft`` is offered to them. Their Sign off opens no next agent, so the answer marks the hand-off's
``continue_line``, and Cowork sends the agent ``SIGN_OFF_LINE`` as the person's input: through desktop main's send
queue into a hosted tab, or as a Code turn for a Codex engine agent. Send back, and a Sign off that offers the next
agent, send nothing. Each Sign off sends one line.
"""

import asyncio
import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import get_args
from uuid import uuid4

import pytest

from cowork.coding.contracts import SessionStatus
from cowork.factory import ask_routes, mcp_tools
from cowork.factory.ask_records import Handoff, Harness
from cowork.factory.handoffs import flow_agents, sign_off_successor
from cowork.factory.models import AskRow
from cowork.factory.send_record_contracts import SIGN_OFF_LINE
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.sign_off_line import send_due_sign_off_lines, send_engine_line
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItem, WorkKind
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_engine_plan_go, test_handoff_answers
from tests.factory.test_engine_plan_go import _writer
from tests.factory.test_handoff_answers import _answer, _gate, _only_card, _start_item
from tests.factory.test_handoff_engine_roles import _parser_repository
from tests.factory.test_send_records import OTHER_RECORD, RECORD, _put, _queued, _record, store, writer  # noqa: F401
from tests.factory.tray_setup import OWNER, PROJECT, WRITER
from tests.support.coding.service_fakes import CREDS, wait_for_status

api = test_handoff_answers.api
body = test_handoff_answers.body
local_engine = test_engine_plan_go.local_engine


class _DraftPrTool:
    """``pr_create_draft`` as the sidecar offers it to Build and Debug."""

    def offered_to(self, *, flow_agent, harness, work_item_id) -> bool:
        return flow_agent in ("build", "debug")

    def allows(self, scope) -> bool:
        return self.offered_to(flow_agent=scope.flow_agent, harness=scope.harness, work_item_id=scope.work_item_id)


def _item(kind: WorkKind) -> WorkItem:
    now = datetime.now(UTC)
    return WorkItem(id=str(uuid4()), owner_user_id=OWNER, project_id=PROJECT, title="Retry the sync job",
                    work_kind=kind, state="in_progress", created_at=now, updated_at=now)


_CELLS = [
    (kind, agent, harness, draft_pr)
    for kind in get_args(WorkKind) for agent in flow_agents(kind) if agent != "answer"
    for harness in get_args(Harness) for draft_pr in (False, True)
]


@pytest.mark.parametrize(("kind", "agent", "harness", "draft_pr"), _CELLS)
def test_only_an_agent_whose_work_goes_on_after_its_sign_off_gets_the_line(monkeypatch, kind, agent, harness, draft_pr):
    """Both ways: Review and PR review always get the line; Build and Debug only once a draft PR tool is offered to
    them; Start work never, since its Sign off always offers the next agent."""
    if draft_pr:
        monkeypatch.setitem(mcp_tools.TOOLS, "pr_create_draft", _DraftPrTool())
    else:
        monkeypatch.delitem(mcp_tools.TOOLS, "pr_create_draft", raising=False)
    expected = agent in ("review", "pr_review") or (draft_pr and agent in ("build", "debug"))
    assert (sign_off_successor(item=_item(kind), flow_agent=agent, harness=harness) is None) is expected


async def test_signing_off_a_pr_review_asks_for_its_line_and_send_back_never_does(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "pr_review")
        await _gate(client, item_id, "sign_off")
        sign_off = _only_card(factory_home)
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
    api, body, factory_home, kind, role, tmp_path, add_work_item_project_resources,
):
    """A Build or Debug Sign off with no draft PR tool offers Review, and a Review's Send back offers a redo, so
    neither sends the line."""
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


async def _engine_review_signed_off(client, factory_home, service, body):
    """A Codex · MindsHub Review, idle with its sign-off open: its session id and the sign-off's card."""
    session_id = await _writer(client, factory_home, service, body, role="review")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        launch, _ = last_launch_state_in_transaction(session=db, session_id=session_id)
    await _gate(client, launch.work_item_id, "sign_off")
    card, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks if ask.kind == "sign_off"]
    return session_id, card


def _line_turns(service, engine, session_id, count):
    """Wait until Code ran ``count`` turns that carry the line."""
    deadline = time.monotonic() + 20
    while engine.prompts.count(SIGN_OFF_LINE) < count:
        assert time.monotonic() < deadline, engine.prompts
        time.sleep(0.05)
    wait_for_status(service, session_id, SessionStatus.completed, timeout=20)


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
        await asyncio.to_thread(_line_turns, service, engine, session_id, 1)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]
    # The line is sent once: a later sweep finds nothing due.
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == [SIGN_OFF_LINE]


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
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(AskRow, card.ask_id).go_used_at is None
    await asyncio.to_thread(send_due_sign_off_lines, db_uri=factory_home.db_uri)
    await asyncio.to_thread(_line_turns, service, engine, session_id, 1)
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

        def submit_turn(self, session_id, prompt, credentials):
            raise RuntimeError("engine closed")

        def queue_turn(self, session_id, prompt):
            raise RuntimeError("engine closed")

    with pytest.raises(RuntimeError):
        send_engine_line(db_uri=factory_home.db_uri, ask_id=card.ask_id, service=Refusing(), credentials=CREDS)
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(AskRow, card.ask_id).go_used_at is None
