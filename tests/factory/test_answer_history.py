"""The answer history: a work item's or an agent's closed asks, newest first, through the Factory API."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlmodel import select

from cowork.factory.ask_broker import _scope, event_session_id, get_ask_broker, reopen_launch_ask
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.contract import FACTORY_ANSWERS_PATH, FACTORY_TRAY_RESOLVE_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import AskRow
from cowork.factory.schemas import AnswerCursor
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_reopen import REOPEN_DECISION
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box, test_tray_reopen as tray
from tests.factory.test_ask_http import CountingHold
from tests.factory.test_findings_asks import PAGES, WINDOW, answer, open_by_key, page, questions
from tests.factory.test_handoff_answers import _answer, _launch, _only_card, _start_item, _submit_draft
from tests.factory.test_launch_go import ASK, BEARER, OWNER
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body
tray_store = tray.store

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
    closes = [datetime.fromisoformat(ask["closed_at"]) for ask in asks]
    assert closes == sorted(closes, reverse=True)
    assert len({ask["opened_seq"] for ask in asks}) == len(asks)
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
    # Newest close first: the asks closed in this order.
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


async def test_answered_and_withdrawn_reopen_asks_stay_out_of_both_histories(api, tray_store):
    async with api as client:
        agent, page_id, first = await tray.proposed_send(client=client, store=tray_store)
        note = await tray.add_note(client=client, page_id=page_id)
        second = await tray.send_notes(client=client, page_id=page_id, notes=[note])
        assert second.status_code == 200, second.text
        answered = first["reopen"]["ask_id"]
        withdrawn = second.json()["reopen"]["ask_id"]
        recorded = await tray.give_go(client=client, store=tray_store, ask_id=answered)
        assert recorded.status_code == 200, recorded.text
        path = FACTORY_TRAY_RESOLVE_PATH.format(send_id=second.json()["send_id"])
        resolved = await client.post(path, headers=tray.TRAY)
        assert resolved.status_code == 200, resolved.text
        with read_transaction(db_uri=tray_store.db_uri) as db:
            ask = db.get(AskRow, answered)
            assert (ask.state, ask.decision) == ("answered", REOPEN_DECISION)
            assert db.get(AskRow, withdrawn).state == "withdrawn"

        by_writer = await _history(client, session_id=agent.session_id)
        by_item = await _history(client, work_item_id=tray_store.work_item_id)
        for page in (by_writer, by_item):
            assert {answered, withdrawn}.isdisjoint(ask["ask_id"] for ask in page["asks"])
        # Hidden closes cannot push the original Start off a one-row page.
        newest = await _history(client, work_item_id=tray_store.work_item_id, limit=1)
        assert [ask["ask_id"] for ask in newest["asks"]] == [ASK]


async def test_a_reopened_card_leaves_the_history_until_it_closes_again(api, body, factory_home):
    """A launch that fails reopens the card the user clicked Start on: it is open again, so the history leaves it
    out, and its next close lists it once, at that close."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "docs")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Write a guide")
        assert (await _answer(client, draft, "send_back", note="Shorter.")).status_code == 200
        redo = _only_card(factory_home)
        assert (await _answer(client, redo, "start", pick=PICK)).status_code == 200
        started = await _history(client, work_item_id=item_id)
        with write_transaction(db_uri=db_uri) as session:
            reopen_launch_ask(session=session, row=session.get(AskRow, redo.ask_id), reason="permission_changed")
        reopened = await _history(client, work_item_id=item_id)
        with read_transaction(db_uri=db_uri) as session:
            assert session.get(AskRow, redo.ask_id).closed_at is None
        assert (await _answer(client, _only_card(factory_home), "not_now")).status_code == 200
        closed = await _history(client, work_item_id=item_id)

    def listed(page):
        return [ask for ask in page["asks"] if ask["ask_id"] in {redo.ask_id, draft.ask_id}]

    assert [ask["ask_id"] for ask in listed(started)] == [redo.ask_id, draft.ask_id]
    assert [ask["ask_id"] for ask in listed(reopened)] == [draft.ask_id]
    held, sent_back = listed(closed)
    assert (held["ask_id"], held["decision"], sent_back["ask_id"]) == (redo.ask_id, "not_now", draft.ask_id)
    assert closed["asks"][0] == held
    assert datetime.fromisoformat(held["closed_at"]) > datetime.fromisoformat(listed(started)[0]["closed_at"])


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
    assert first["next_before"] == _cursor_after(first["asks"][-1])
    assert [ask["ask_id"] for ask in second["asks"]] == ["q2", "q1"]
    assert second["next_before"] == _cursor_after(second["asks"][-1])
    assert (last["asks"], last["next_before"]) == ([], None)


def _cursor_after(ask: dict) -> str:
    return AnswerCursor(closed_at=datetime.fromisoformat(ask["closed_at"]), opened_seq=ask["opened_seq"]).encode()


async def test_an_ask_that_stayed_open_lists_by_its_close_across_pages(api, factory_home):
    """A rule proposal or any ask that waits long closes after later asks: the first page holds it first, and the
    next page never lists it again."""
    db_uri = factory_home.db_uri
    broker = get_ask_broker(db_uri=db_uri)
    _open(db_uri, _question("long"))
    for ask_id in ("q1", "q2", "q3"):
        _open(db_uri, _question(ask_id))
        broker.withdraw(ask_id=ask_id, reason="Agent ended")
    broker.withdraw(ask_id="long", reason="Agent ended")
    async with api as client:
        first = await _history(client, session_id=AGENT, limit=2)
        second = await _history(client, session_id=AGENT, limit=2, before=first["next_before"])

    assert [ask["ask_id"] for ask in first["asks"]] == ["long", "q3"]
    assert [ask["ask_id"] for ask in second["asks"]] == ["q2", "q1"]
    assert second["next_before"] == _cursor_after(second["asks"][-1])


def test_the_cursor_round_trips_and_refuses_what_no_page_gave():
    cursor = AnswerCursor(closed_at=datetime(2026, 12, 13, 10, 0, 0, 123456, tzinfo=UTC), opened_seq=4211)
    assert AnswerCursor.decode(cursor.encode()) == cursor
    for value in ("0", "abc", "1_0", "1_9223372036854775808", "99999999999999999999_1", "-1_2", "1_2_3", "١_٢"):
        try:
            AnswerCursor.decode(value)
        except ValueError:
            continue
        raise AssertionError(value)


async def test_the_history_needs_exactly_one_subject_and_a_bounded_page(api, factory_home):
    async with api as client:
        refused = [
            {}, {"work_item_id": "wi", "session_id": AGENT}, {"session_id": AGENT, "limit": 0},
            {"session_id": AGENT, "limit": 201}, {"session_id": AGENT, "before": 0},
            {"session_id": AGENT, "before": "1_9223372036854775808"},
            {"session_id": AGENT, "before": "99999999999999999999_1"},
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


def test_a_library_questions_history_keeps_its_typed_answer_out_and_its_close(
    factory_home, write_report, library_api, handoff_held,
):
    """A Library page question that the user answers in the Inbox keeps its words on the page alone; the history
    sends their length. One its page drops closes through an event that carries no session, since no harness
    holds the question, and keeps its close time all the same."""
    typed = "Ship both together, after the slow suite."
    written = write_report(title="Release plan", markdown=page(*questions(3)))
    by_key = open_by_key(factory_home, written.page_id)
    answered, edited, dropped = (by_key[key] for key in ("q1", "q2", "q3"))
    page_reply = "Run them separately."
    answer_line = f"  **Answer (user):** {page_reply}"
    saved = library_api.post(f"{PAGES}/{written.page_id}/versions", headers=WINDOW, json={
        "base_version": written.version,
        "body_markdown": page(*questions(2), answer_line, questions(3)[2]),
        "save_id": str(uuid4()),
    })
    assert saved.status_code == 201, saved.text
    write_report(markdown=page(*questions(2), answer_line), page_id=written.page_id, base_version=saved.json()["version"])
    assert answer(library_api, answered.ask_id, typed).status_code == 200

    for params in ({"work_item_id": "wi_12"}, {"session_id": "start-12"}):
        response = library_api.get(FACTORY_ANSWERS_PATH, params=params)
        assert response.status_code == 200, response.text
        assert typed not in response.text and page_reply not in response.text
        listed = {ask["ask_id"]: ask for ask in response.json()["asks"]}
        assert list(listed) == [answered.ask_id, dropped.ask_id, edited.ask_id]
        assert listed[edited.ask_id]["state"] == listed[dropped.ask_id]["state"] == "withdrawn"
        assert listed[edited.ask_id].get("withdrawal_reason") == "answered on the page"
        assert "withdrawal_reason" not in listed[dropped.ask_id]
        typed_answer = listed[answered.ask_id]
        assert (typed_answer["answer_chars"], typed_answer.get("answer_text")) == (len(typed), None)
        assert {ask["page_title"] for ask in listed.values()} == {"Release plan"}
        closed = datetime.fromisoformat(listed[dropped.ask_id]["closed_at"])
        assert closed == _closed_event_at(factory_home.db_uri, kind="ask.withdrawn", ask_id=dropped.ask_id)


def test_the_event_session_expression_reads_as_scope_writes(factory_home, write_report):
    """``event_session_id`` is ``_scope``'s session in SQL: none for a Library question no harness holds."""
    write_report(markdown=page(*questions(1)))
    _open(factory_home.db_uri, _question("mcp"))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(AskRow, event_session_id())).all()
    assert {row.kind for row, _ in rows} == {"question"} and len(rows) == 2
    assert {row.page_id is not None for row, _ in rows} == {True, False}
    for row, session_id in rows:
        assert session_id == _scope(row=row)["session_id"]
