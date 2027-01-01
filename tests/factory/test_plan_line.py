"""The answer to a Codex tab writer's plan types one fixed line into its tab (``cowork.factory.plan_line``).

A Codex tab never shows its own plan ask, so Approve build plan and Keep planning in the Inbox each carry a line that
the window types through desktop main's send queue, box ``plan_delivery``: the approval sends the agent on, and Keep
planning names the note the agent reads in ``plan_review``. The line never joins a running turn, goes once per answer,
goes stale when a revised plan, a turn typed in the tab or another conversation follows the answer, waits behind the
turn of a chat message that typed after the answer, and Continue carries it again when it never reached the agent.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cowork.factory.contract import CONTINUE_NOT_DUE, FACTORY_SEND_RECORD_PATH, SESSION_CONTINUE_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import TurnStarted, TurnStartedData
from cowork.factory.handoffs import read_gate_decisions
from cowork.factory.models import AskRow, FactoryHostedTab, FactorySendRecordRow
from cowork.factory.send_record_contracts import KEEP_PLANNING_LINE, PLAN_APPROVED_LINE, SendRecordWrite
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.both_ways_sign_off import MAIN
from tests.factory.engine_plan_steps import PLAN, approve_plan
from tests.factory.test_codex_tab import CODEX_CONVERSATION
from tests.factory.test_codex_tab_handoffs import (  # noqa: F401 - api, body, parser_checkout and store are fixtures
    HostedWriter,
    api,
    approved_plan_seq,
    body,
    codex_hook,
    hosted_codex_writer,
    item_of,
    move_tab,
    parser_checkout,
    report_plan,
    store,
)
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START

NOTE = "Cover the empty file too."
CHAT = "Before you start, run the tests and tell me which ones fail."


async def keep_planning(client, plan: AskRow, note: str | None = NOTE, **fields):
    """The person's Keep planning on the plan's card, with ``note``."""
    return await client.post(f"/api/v1/factory/asks/{plan.ask_id}/answer", headers=START,
                             json={"decision": "send_back", "opened_seq": plan.opened_seq,
                                   **({"note": note} if note is not None else {}), **fields})


def _record_path(record_id: str) -> str:
    return FACTORY_SEND_RECORD_PATH.replace("{record_id}", record_id)


def _new_record() -> str:
    return f"rec_{uuid4().hex}"


async def put_line(client, writer: HostedWriter, plan: AskRow, *, text: str = PLAN_APPROVED_LINE,
                   record_id: str | None = None, turn: str = "idle", box: str | None = None, send_now: bool = False):
    """Desktop main's ``queued`` write of the plan's line, its create or a release check, with its screen read."""
    return await client.put(_record_path(record_id or _new_record()), headers=MAIN, json={
        "state": "queued", "session_id": writer.session_id, "box": "plan_delivery", "text": text,
        "ask_id": plan.ask_id, "screen": {"session_id": writer.session_id, "turn": turn, "box": box},
        "send_now": send_now,
    })


def turn_starts(writer: HostedWriter, *, index: int = 1) -> None:
    """A turn of the writer starts, as its hook reports one."""
    append_event(db_uri=writer.db_uri, event=TurnStarted(
        user_id=OWNER, project_id=writer.project_id, session_id=writer.session_id, work_item_id=writer.item_id,
        harness="codex_tab", source="hook", data=TurnStartedData(turn_index=index, opened_by="user"),
    ))


def row(writer: HostedWriter, plan: AskRow) -> AskRow:
    with read_transaction(db_uri=writer.db_uri) as db:
        return db.get_one(AskRow, plan.ask_id)


def record(writer: HostedWriter, record_id: str) -> FactorySendRecordRow:
    with read_transaction(db_uri=writer.db_uri) as db:
        return db.get_one(FactorySendRecordRow, record_id)


def test_a_plan_delivery_carries_its_ask_and_one_of_its_fixed_lines():
    base = {"state": "queued", "session_id": "s", "box": "plan_delivery", "ask_id": "a"}
    for text in (PLAN_APPROVED_LINE, KEEP_PLANNING_LINE):
        SendRecordWrite.model_validate({**base, "text": text})
    for refused in ({**base, "text": "Go on."}, {**base, "text": NOTE},
                    {**base, "ask_id": None, "text": PLAN_APPROVED_LINE},
                    {**base, "box": "chat_view", "text": PLAN_APPROVED_LINE}):
        with pytest.raises(ValueError):
            SendRecordWrite.model_validate(refused)


@pytest.mark.parametrize("role", ["build", "debug", "review"])
async def test_approving_a_codex_tabs_plan_asks_for_its_line_and_types_it_once(
    api, body, factory_home, parser_checkout, role,
):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home, role=role)
        plan = report_plan(writer)
        approved = await approve_plan(client, plan)
        assert approved.status_code == 200, approved.text
        assert approved.json()["continue_line"] is True
        assert approved_plan_seq(writer) == plan.opened_seq
        assert row(writer, plan).handoff["continue_line"] is True
        # Keep planning's line is not this answer's.
        refused = await put_line(client, writer, plan, text=KEEP_PLANNING_LINE)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
        sent = await put_line(client, writer, plan)
        assert sent.status_code == 200, sent.text
        assert sent.json()["delivered"] == "to_type"
        # One answer types one line.
        again = await put_line(client, writer, plan)
        assert (again.status_code, again.json()["detail"]) == (409, "send_record_closed")


async def test_keep_planning_on_a_codex_tabs_plan_keeps_the_note_for_the_agent_and_asks_for_its_line(
    api, body, factory_home, parser_checkout,
):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        # The note comes with Keep planning, and only with it.
        assert (await keep_planning(client, plan, note=None)).status_code == 422
        assert (await client.post(f"/api/v1/factory/asks/{plan.ask_id}/answer", headers=START, json={
            "decision": "approve_review_edits", "opened_seq": plan.opened_seq, "note": NOTE})).status_code == 422
        # Auto never keeps a plan in planning.
        assert (await keep_planning(client, plan, by_auto=True)).status_code == 422
        sent_back = await keep_planning(client, plan)
        assert sent_back.status_code == 200, sent_back.text
        assert sent_back.json()["continue_line"] is True
        answered = row(writer, plan)
        assert (answered.state, answered.decision, answered.handoff["note"]) == ("answered", "send_back", NOTE)
        # Keep planning grants no write setting, and the agent reads the note beside the decision.
        assert approved_plan_seq(writer) is None
        decisions = read_gate_decisions(db_uri=writer.db_uri, item=item_of(factory_home, writer.item_id),
                                        session_id=writer.session_id)
        assert decisions["plan_review"]["decision"] == "send_back"
        assert decisions["plan_review"]["note"] == NOTE
        refused = await put_line(client, writer, plan)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
        assert (await put_line(client, writer, plan, text=KEEP_PLANNING_LINE)).status_code == 200
        # The revised plan opens a new ask, which the person answers as any other.
        revised = report_plan(writer, PLAN + " and the empty file")
        assert (revised.ask_id != plan.ask_id, revised.state) == (True, "open")
        assert (await approve_plan(client, revised)).status_code == 200
        assert approved_plan_seq(writer) == revised.opened_seq


async def test_an_approved_plans_decisions_carry_no_note(api, body, factory_home, parser_checkout):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        assert (await approve_plan(client, plan)).status_code == 200
        decisions = read_gate_decisions(db_uri=writer.db_uri, item=item_of(factory_home, writer.item_id),
                                        session_id=writer.session_id)
        assert "note" not in decisions["plan_review"]


@pytest.mark.parametrize("box", [None, "clear", "text"])
@pytest.mark.parametrize("send_now", [False, True])
async def test_a_plans_line_never_joins_a_running_turn(api, body, factory_home, parser_checkout, send_now, box):
    """A chat message joins a running turn, as the design says. The approval's line waits for the turn to end, Send
    now or not, and even while the screen reads an input box with nothing over it, clear or holding a draft."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        assert (await approve_plan(client, plan)).status_code == 200
        record_id = _new_record()
        held = await put_line(client, writer, plan, record_id=record_id, turn="working", box=box, send_now=send_now)
        assert held.status_code == 200, held.text
        answer = held.json()
        assert (answer["delivered"], answer["record"]["state"], answer["record"]["reason"]) == (
            "queued", "queued", "writer_working")
        # The turn ends with no new one: desktop main's release check types the line.
        released = await put_line(client, writer, plan, record_id=record_id)
        assert released.status_code == 200, released.text
        assert released.json()["delivered"] == "to_type"


async def test_a_chat_message_that_types_after_the_approval_holds_the_line_until_its_turn_ends(
    api, body, factory_home, parser_checkout,
):
    """The person sends a chat message while the plan waits on them, then approves the plan. The answer releases the
    message, which types first, and its turn starts after the answer. That turn carries no answer, so the line waits
    for it to end and types then."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        chat = _new_record()
        chat_queued = {
            "state": "queued", "session_id": writer.session_id, "box": "chat_view", "text": CHAT,
            "screen": {"session_id": writer.session_id, "turn": "idle"},
        }
        held_chat = await client.put(_record_path(chat), headers=MAIN, json=chat_queued)
        assert (held_chat.json()["delivered"], held_chat.json()["record"]["reason"]) == ("queued", "needs_you")
        assert (await approve_plan(client, plan)).status_code == 200
        line = _new_record()
        assert (await put_line(client, writer, plan, record_id=line)).json()["delivered"] == "to_type"
        released_chat = await client.put(_record_path(chat), headers=MAIN, json=chat_queued)
        assert released_chat.json()["delivered"] == "to_type", released_chat.text
        # Desktop main types the chat message first, and its prompt starts the writer's turn.
        written = await client.put(_record_path(chat), headers=MAIN, json={
            "state": "written", "session_id": writer.session_id, "box": "chat_view",
            "entered_at": datetime.now(UTC).isoformat(),
        })
        assert written.status_code == 200, written.text
        codex_hook(writer, "UserPromptSubmit", CODEX_CONVERSATION, turn_id="turn-chat", prompt=CHAT)
        assert record(writer, chat).reading_turn_index is not None
        held = await put_line(client, writer, plan, record_id=line, turn="working")
        assert held.status_code == 200, held.text
        assert (held.json()["delivered"], held.json()["record"]["reason"]) == ("queued", "writer_working")
        # The chat message's turn ends: desktop main's release check types the line.
        released = await put_line(client, writer, plan, record_id=line)
        assert released.json()["delivered"] == "to_type", released.text


@pytest.mark.parametrize("change", ["turn", "revised", "conversation"])
async def test_a_plans_line_goes_stale_after_a_turn_a_revised_plan_or_another_conversation(
    api, body, factory_home, parser_checkout, change,
):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        assert (await approve_plan(client, plan)).status_code == 200
        record_id = _new_record()
        assert (await put_line(client, writer, plan, record_id=record_id, turn="working")).status_code == 200
        if change == "turn":
            # The person typed in the tab, or the agent went on by itself.
            turn_starts(writer)
        elif change == "revised":
            report_plan(writer, PLAN + " in the parser")
        else:
            move_tab(writer, "another-conversation")
        # Desktop main's release check finds the line stale: the sidecar removes the record, which leaves the queue.
        dropped = await put_line(client, writer, plan, record_id=record_id)
        assert dropped.status_code == 200, dropped.text
        assert dropped.json()["delivered"] is None
        stored = record(writer, record_id)
        assert (stored.state, stored.reason, stored.text) == ("removed", "not_due", None)
        # A new send claims nothing, and Continue has nothing to carry.
        refused = await put_line(client, writer, plan)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
        path = SESSION_CONTINUE_PATH.format(session_id=writer.session_id)
        assert (await client.get(path, headers=START)).json()["due"] is False
        assert (await client.post(path, headers=START)).json()["detail"] == CONTINUE_NOT_DUE


async def test_continue_carries_a_plans_line_a_quit_left_unsent_once_more(api, body, factory_home, parser_checkout):
    """Cowork quits before it types the approval's line: the restart closes the queued record unsent and types
    nothing on its own. Continue names the line, re-arms it, and the window's next send claims it once."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        assert (await keep_planning(client, plan)).status_code == 200
        record_id = _new_record()
        assert (await put_line(client, writer, plan, text=KEEP_PLANNING_LINE, record_id=record_id,
                               turn="working")).status_code == 200
        path = SESSION_CONTINUE_PATH.format(session_id=writer.session_id)
        # While the line waits in the queue, Continue would send it twice.
        assert (await client.post(path, headers=START)).json()["detail"] == "continue_on_its_way"
        removed = await client.put(_record_path(record_id), headers=MAIN, json={
            "state": "removed", "session_id": writer.session_id, "box": "plan_delivery", "reason": "restarted"})
        assert removed.status_code == 200, removed.text
        assert row(writer, plan).go_used_at is not None
        assert (await client.get(path, headers=START)).json() == {
            "due": True, "ask_id": plan.ask_id, "line": "keep_planning"}
        sent = await client.post(path, headers=START)
        assert sent.status_code == 200, sent.text
        assert sent.json() == {"delivery": "window", "ask_id": plan.ask_id, "line": "keep_planning"}
        assert row(writer, plan).go_used_at is None
        assert (await put_line(client, writer, plan, text=KEEP_PLANNING_LINE)).status_code == 200
        assert (await put_line(client, writer, plan, text=KEEP_PLANNING_LINE)).status_code == 409


async def test_keep_planning_reaches_only_a_codex_tabs_plan_on_this_route(api, body, factory_home, parser_checkout):
    """A Codex · MindsHub writer's plan takes only the approval, which starts its build turn."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        with write_transaction(db_uri=writer.db_uri) as db:
            db.get_one(AskRow, plan.ask_id).harness = "codex_engine"
        assert (await keep_planning(client, plan)).status_code == 422
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get_one(AskRow, plan.ask_id).state == "open"
            assert db.get_one(FactoryHostedTab, writer.session_id).approved_plan_seq is None
