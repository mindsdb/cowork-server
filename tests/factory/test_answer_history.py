"""The answer history: a work item's or an agent's closed asks, newest first, through the Factory API."""

from datetime import UTC, datetime, timedelta

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.contract import FACTORY_ANSWERS_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import write_transaction
from tests.factory import test_start_box
from tests.factory.test_ask_http import CountingHold
from tests.factory.test_handoff_answers import _answer, _launch, _only_card, _start_item, _submit_draft
from tests.factory.test_launch_go import BEARER, OWNER
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body

AGENT = "agent-q"
FREE_TEXT = "Run the unit suite, then the slow one"


async def _history(client, **params):
    response = await client.get(FACTORY_ANSWERS_PATH, headers=BEARER, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _question(ask_id: str, *, session_id: str = AGENT, expiring: bool = False) -> Ask:
    return Ask(
        ask_id=ask_id, kind="question", summary=f"Question {ask_id}", questions=[AskQuestion(text="Which suite?")],
        session_id=session_id, harness="claude_code", answerable_in=["inbox"],
        expires_at=datetime.now(UTC) + timedelta(minutes=5) if expiring else None,
        expiry_effect="no_answer" if expiring else None,
    )


def _open(db_uri: str, ask: Ask, *, owner: str = OWNER) -> None:
    get_ask_broker(db_uri=db_uri).open(ask=ask, hold=CountingHold(), user_id=owner, project_id="project", source="mcp")


def _closed_event_at(db_uri: str, *, kind: str, ask_id: str) -> datetime:
    event, = [row for row in events_after(db_uri=db_uri, after=0) if row.kind == kind and row.data["ask_id"] == ask_id]
    return event.at


async def test_a_work_items_history_lists_its_closed_asks_newest_first(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "docs")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Write a guide")
        note = "Name the audience in the first line."
        assert (await _answer(client, draft, "send_back", note=note)).status_code == 200
        redo = _only_card(factory_home)
        assert (await _answer(client, redo, "start", pick=PICK)).status_code == 200
        second = await _launch(client, redo.ask_id)
        updated = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        revised = _submit_draft(db_uri=db_uri, item=updated, sid=second, draft="For admins: write a guide")
        assert (await _answer(client, revised, "sign_off")).status_code == 200
        successor = _only_card(factory_home)
        assert (await _answer(client, successor, "not_now")).status_code == 200
        # A new hand-off after Not now stays open, so the history never lists it.
        reopened = await client.post(f"/api/v1/factory/work-items/{item_id}/gate", headers=START)
        assert reopened.status_code == 201, reopened.text
        still_open = {ask.ask_id for ask in read_factory_state(db_uri=db_uri).open_asks if ask.work_item_id == item_id}
        assert reopened.json()["gate_ask_id"] in still_open

        page = await _history(client, work_item_id=item_id)
        by_agent = await _history(client, session_id=first)

    asks = page["asks"]
    assert page["next_before"] is None
    assert not still_open & {ask["ask_id"] for ask in asks}
    assert all(ask["state"] != "open" and ask["work_item_id"] == item_id for ask in asks)
    seqs = [ask["opened_seq"] for ask in asks]
    assert seqs == sorted(seqs, reverse=True) and len(set(seqs)) == len(seqs)
    by_id = {ask["ask_id"]: ask for ask in asks}
    assert {draft.ask_id, redo.ask_id, revised.ask_id, successor.ask_id} <= set(by_id)
    assert all(ask["closed_at"] == ask["answered_at"] for ask in asks if ask["state"] == "answered")

    sent_back, signed_off = by_id[draft.ask_id], by_id[revised.ask_id]
    assert (sent_back["decision"], sent_back["handoff"]["note"]) == ("send_back", note)
    assert signed_off["decision"] == "sign_off" and "note" not in signed_off["handoff"]
    assert sent_back["agent_name"] and signed_off["agent_name"]
    assert (sent_back["session_id"], signed_off["session_id"]) == (first, second)

    started, held = by_id[redo.ask_id], by_id[successor.ask_id]
    assert started["decision"] == "start" and started["go_pick"]["flow_agent"] == redo.proposal.flow_agent
    assert started["go_pick"]["model"] == PICK["model"] and started["go_pick"]["harness"] == "claude_code"
    assert held["decision"] == "not_now" and held["go_pick"] is None

    assert by_agent["asks"] == [ask for ask in asks if ask["session_id"] == first]
    assert draft.ask_id in {ask["ask_id"] for ask in by_agent["asks"]}


async def test_an_agents_history_lists_only_the_owners_closed_asks_with_their_close(api, factory_home):
    db_uri = factory_home.db_uri
    broker = get_ask_broker(db_uri=db_uri)
    for ask_id in ("typed", "in-tab", "withdrawn", "revised", "still-open"):
        _open(db_uri, _question(ask_id))
    _open(db_uri, _question("expired", expiring=True))
    _open(db_uri, _question("elsewhere", session_id="other-agent"))
    _open(db_uri, _question("not-mine"), owner="someone-else")
    async with api as client:
        typed = await client.post("/api/v1/factory/asks/typed/answer", headers=START,
                                  json={"answers": [{"index": 0, "text": FREE_TEXT}]})
        assert typed.status_code == 200, typed.text
        broker.confirm(ask_id="typed")
        broker.answered_in_tab(ask_id="in-tab")
        broker.withdraw(ask_id="withdrawn", reason="Agent withdrew the question")
        broker.withdraw(ask_id="revised", reason="Report revised")
        broker.expire(ask_id="expired")
        broker.withdraw(ask_id="elsewhere", reason="Agent ended")
        broker.withdraw(ask_id="not-mine", reason="Agent ended")
        response = await client.get(FACTORY_ANSWERS_PATH, headers=BEARER, params={"session_id": AGENT})
        page = response.json()

    assert response.status_code == 200, response.text
    assert FREE_TEXT not in response.text
    asks = {ask["ask_id"]: ask for ask in page["asks"]}
    # Newest opening first: the asks opened in this order.
    assert list(asks) == ["expired", "revised", "withdrawn", "in-tab", "typed"]
    assert page["next_before"] is None
    assert (asks["typed"]["answer_chars"], asks["typed"].get("answer_text")) == (len(FREE_TEXT), None)
    assert asks["typed"]["closed_at"] == asks["typed"]["answered_at"]
    assert asks["in-tab"]["state"] == "answered_in_tab"
    assert asks["in-tab"]["closed_at"] == asks["in-tab"]["answered_at"]
    for ask_id, kind in (("withdrawn", "ask.withdrawn"), ("revised", "ask.withdrawn"), ("expired", "ask.expired")):
        closed = datetime.fromisoformat(asks[ask_id]["closed_at"])
        assert closed == _closed_event_at(db_uri, kind=kind, ask_id=ask_id)
    assert asks["withdrawn"]["withdrawal_reason"] == "Agent withdrew the question"
    assert "withdrawal_reason" not in asks["revised"]
    assert all(ask.get("go_pick") is None and ask["queue_blocked"] is False for ask in asks.values())


async def test_the_cursor_pages_the_history_and_leaves_out_asks_without_an_opening_seq(api, factory_home):
    db_uri = factory_home.db_uri
    broker = get_ask_broker(db_uri=db_uri)
    names = [f"q{index}" for index in range(5)]
    for ask_id in names:
        _open(db_uri, _question(ask_id))
        broker.withdraw(ask_id=ask_id, reason="Agent ended")
    with write_transaction(db_uri=db_uri) as session:
        # An ask stored before asks kept their opening's seq.
        session.get(AskRow, "q0").opened_seq = 0
    async with api as client:
        first = await _history(client, session_id=AGENT, limit=2)
        second = await _history(client, session_id=AGENT, limit=2, before=first["next_before"])
        last = await _history(client, session_id=AGENT, limit=2, before=second["next_before"])

    assert [ask["ask_id"] for ask in first["asks"]] == ["q4", "q3"]
    assert first["next_before"] == first["asks"][-1]["opened_seq"]
    assert [ask["ask_id"] for ask in second["asks"]] == ["q2", "q1"]
    assert second["next_before"] == second["asks"][-1]["opened_seq"]
    assert (last["asks"], last["next_before"]) == ([], None)


async def test_the_history_needs_exactly_one_subject_and_a_bounded_page(api, factory_home):
    async with api as client:
        refused = [
            {}, {"work_item_id": "wi", "session_id": AGENT}, {"session_id": AGENT, "limit": 0},
            {"session_id": AGENT, "limit": 201}, {"session_id": AGENT, "before": 0},
        ]
        for params in refused:
            response = await client.get(FACTORY_ANSWERS_PATH, headers=BEARER, params=params)
            assert response.status_code == 422, params
        assert (await client.get(FACTORY_ANSWERS_PATH, params={"session_id": AGENT})).status_code == 401


async def test_the_history_is_empty_with_no_owner_signed_in(api, factory_home, monkeypatch):
    _open(factory_home.db_uri, _question("asked"))
    get_ask_broker(db_uri=factory_home.db_uri).withdraw(ask_id="asked", reason="Agent ended")
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    async with api as client:
        assert await _history(client, session_id=AGENT) == {"asks": [], "next_before": None}


async def test_a_work_items_history_lists_its_agents_asks_that_name_no_work_item(api, body, factory_home):
    """A Claude Code permission or an MCP question carries its agent's session alone; the work item's member row
    ties it to the work item, as the Inbox does."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "docs")
        _open(db_uri, _question("agent-own", session_id=first))
        _open(db_uri, _question("unrelated", session_id="agent-elsewhere"))
        broker = get_ask_broker(db_uri=db_uri)
        broker.withdraw(ask_id="agent-own", reason="Agent ended")
        broker.withdraw(ask_id="unrelated", reason="Agent ended")
        page = await _history(client, work_item_id=item_id)

    listed = {ask["ask_id"]: ask for ask in page["asks"]}
    assert "agent-own" in listed and "unrelated" not in listed
    assert listed["agent-own"].get("work_item_id") is None
