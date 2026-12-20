"""End agent on a General work item's Answer closes the work item once Answer has written its answer
(``work_item_lifecycle.close_answered``), through the routes desktop calls.

Each test builds its work item through the Start box, Plan's go and sign-off, and Answer's start and go, with the desk
of both_ways_next_agent.py. Plan then sits Idle after a turn its hooks report, as it does once it has signed off."""

from datetime import timedelta

import pytest
from sqlmodel import select

from cowork.factory.event_stream import append_event
from cowork.factory.events import TurnEnded, TurnStarted, WaitingUser
from cowork.factory.inbox_new import read_unread
from cowork.factory.lifecycle_receipt import read_receipt
from cowork.factory.models import AskRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_close_ends import ending_agents
from cowork.factory.work_item_lifecycle import close_answered
from cowork.factory.write_path import read_transaction
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SESSION_CLOSE_CHECK_PATH
from tests.factory.both_ways_next_agent import (  # noqa: F401 - api and desk are fixtures
    CODEX, NEXT_AGENT_PATH, Desk, Item, _answer, _codex_go, _draft, _end_agent, _go, _handed_off, _open_handoff, _start,
    _step_done, api, desk,
)
from tests.factory.test_launch_go import BEARER
from tests.factory.test_start_box import START

ANSWER = "caf- is the prefix, from line 12 of the parser."
#: The New line Answer's closing note sets: "Answer is done".
ANSWER_DONE = ("ask.next_agent_final", {"agent": "answer"})


def _agent(desk: Desk, session_id: str) -> FactorySessionRow:
    with read_transaction(db_uri=desk.db_uri) as db:
        return db.get(FactorySessionRow, session_id)


def _state(desk: Desk, session_id: str) -> str:
    return SessionProjection.model_validate(_agent(desk, session_id).projection).state


def _item(desk: Desk, item: Item) -> FactoryWorkItemRow:
    with read_transaction(db_uri=desk.db_uri) as db:
        return db.get(FactoryWorkItemRow, item.item_id)


def _open_asks(desk: Desk, item: Item) -> list[AskRow]:
    with read_transaction(db_uri=desk.db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.work_item_id == item.item_id, AskRow.state == "open")).all())


def _unread(desk: Desk, item: Item) -> list[tuple[str, dict]]:
    owner = _agent(desk, item.sessions[0]).user_id
    with read_transaction(db_uri=desk.db_uri) as db:
        return [(entry.unread_reason, entry.unread_params.model_dump(exclude_defaults=True))
                for entry in read_unread(session=db, user_id=owner) if entry.entry_key == item.item_id]


def _hook(desk: Desk, item: Item, session_id: str, event) -> None:
    agent = _agent(desk, session_id)
    append_event(db_uri=desk.db_uri, event=event(
        user_id=agent.user_id, project_id=agent.project_id, work_item_id=item.item_id, session_id=session_id,
        harness=agent.projection["harness"], source="hook",
    ))


def _turn(desk: Desk, item: Item, session_id: str, *, ends: bool = True) -> None:
    """A turn of the agent's, as its hooks report it: the agent sits Idle after it, or works while ``ends`` is
    False."""
    _hook(desk, item, session_id, lambda **envelope: TurnStarted(**envelope, data={"turn_index": 1, "opened_by": "user"}))
    if ends:
        _hook(desk, item, session_id, lambda **envelope: TurnEnded(**envelope, data={"turn_index": 1, "reason": "stop"}))


def _waits(desk: Desk, item: Item, session_id: str) -> None:
    """The agent's wait a minute after it went Idle, while the person looks elsewhere (``inbox_watch``)."""
    _hook(desk, item, session_id, lambda **envelope: WaitingUser(**envelope, data={"marked_new": True}))


async def _answering(desk: Desk, *, codex: bool = False) -> Item:
    """A General work item whose Plan signed off and sits Idle, and whose Answer the person started."""
    item, card = await _draft(desk=desk, work_kind="general")
    item.launched(flow_agent="start_work", agent=await _go(desk=desk, item=item, ask=card, tools="flags"))
    ask = await _handed_off(desk=desk, item=item)
    assert ask.proposal["flow_agent"] == "answer"
    plan = item.sessions[0]
    _turn(desk, item, plan)
    if codex:
        await _answer(desk=desk, ask_id=ask.ask_id, decision="start", pick=CODEX)
        item.launched(flow_agent="answer", agent=await _codex_go(desk=desk, item=item, ask=ask))
    else:
        await _start(desk=desk, item=item, ask=ask)
        item.launched(flow_agent="answer", agent=await _go(desk=desk, item=item, ask=ask, tools="flags"))
    assert _state(desk, plan) == "idle"
    return item


@pytest.mark.parametrize("codex", [False, True], ids=["claude_code", "codex_tab"])
async def test_end_on_answer_closes_the_question_and_ends_the_signed_off_plan(desk, codex, caplog):
    item = await _answering(desk, codex=codex)
    plan, answer = item.sessions
    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)
    _waits(desk, item, plan)
    assert _item(desk, item).state == "in_progress"

    await _end_agent(desk=desk, session_id=answer)

    closed = _item(desk, item)
    assert (closed.state, closed.closed_reason) == ("done", "done")
    # Plan's process runs, so the close leaves its end to desktop main and the sidecar tries none.
    assert "factory_answer_end_left_work_item_open" not in [record.getMessage() for record in caplog.records]
    receipt = read_receipt(stored=closed.lifecycle_receipt)
    assert receipt.finished == {plan: _agent(desk, plan).projection["launch_seq"]}
    assert receipt.launches == {}
    assert _open_asks(desk, item) == []
    assert _unread(desk, item) == [ANSWER_DONE]
    # No window shows an Undo toast for this close, so it keeps no Undo, and Plan's tab ends as a confirmed Close
    # ends an agent, at the close itself.
    assert closed.undo_token is None
    owner = _agent(desk, plan).user_id
    with read_transaction(db_uri=desk.db_uri) as db:
        assert ending_agents(session=db, owner=owner, at=receipt.closed_at - timedelta(seconds=1))[0] == []
        due, _ = ending_agents(session=db, owner=owner, at=receipt.closed_at)
    assert [agent.session_id for agent in due] == [plan]
    # Answer's End, sent again, finds the work item Done and closes nothing more.
    close_answered(db_uri=desk.db_uri, owner=owner, work_item_id=item.item_id, session_id=answer)
    assert _item(desk, item).lifecycle_receipt == closed.lifecycle_receipt


async def test_a_finished_agent_that_works_again_after_the_close_waits_for_the_person(desk):
    """The close ends Plan only while Plan sits Idle. A turn the person starts in Plan's tab after the close holds
    the end, as any agent the person keeps running does."""
    item = await _answering(desk)
    plan, answer = item.sessions
    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)
    await _end_agent(desk=desk, session_id=answer)
    closed = _item(desk, item)
    assert closed.state == "done"

    _turn(desk, item, plan, ends=False)

    at = read_receipt(stored=closed.lifecycle_receipt).closed_at + timedelta(seconds=1)
    with read_transaction(db_uri=desk.db_uri) as db:
        assert ending_agents(session=db, owner=_agent(desk, plan).user_id, at=at)[0] == []


async def test_plans_wait_after_answer_starts_marks_nothing(desk):
    item = await _answering(desk)
    plan, answer = item.sessions
    # Plan's hand-off still names Answer's start, unread.
    before = _unread(desk, item)
    assert before == [("ask.next_agent", {"agent": "start_work", "other_agent": "answer"})]

    _waits(desk, item, plan)
    assert _unread(desk, item) == before
    # Answer's own wait, before it wrote its answer, names Answer.
    _turn(desk, item, answer)
    _waits(desk, item, answer)
    assert _unread(desk, item) == [("waiting", {"agent": "answer"})]

    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)
    await _end_agent(desk=desk, session_id=answer)

    assert _item(desk, item).state == "done"
    assert _unread(desk, item) == [ANSWER_DONE]
    # A wait on a closed work item marks nothing either.
    _waits(desk, item, plan)
    assert _unread(desk, item) == [ANSWER_DONE]


async def test_the_persons_close_reads_a_line_that_says_an_agent_waits(desk):
    item = await _answering(desk)
    plan, answer = item.sessions
    _turn(desk, item, answer)
    _waits(desk, item, answer)
    assert _unread(desk, item) == [("waiting", {"agent": "answer"})]
    path = f"{FACTORY_WORK_ITEMS_PATH}/{item.item_id}/done"

    # Close lists Plan and Answer, which sit Idle, and Close anyway closes the work item.
    checked = await desk.client.post(path, headers=START, json={})
    assert checked.status_code == 200, checked.text
    assert sorted(agent["session_id"] for agent in checked.json()["running_agents"]) == sorted([plan, answer])
    closed = await desk.client.post(path, headers=START, json={
        "confirm": True, "confirmation_token": checked.json()["confirmation_token"],
    })
    assert closed.status_code == 200, closed.text

    assert _item(desk, item).state == "done"
    assert _unread(desk, item) == []


async def _closes_question(desk: Desk, session_id: str) -> bool:
    """What End agent's confirm reads before the person ends the agent."""
    check = await desk.client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)
    assert check.status_code == 200, check.text
    return check.json()["closes_question"]


async def test_the_close_check_says_the_end_closes_the_question_once_answer_has_answered(desk):
    item = await _answering(desk)
    plan, answer = item.sessions
    assert (await _closes_question(desk, plan), await _closes_question(desk, answer)) == (False, False)

    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)

    assert (await _closes_question(desk, plan), await _closes_question(desk, answer)) == (False, True)
    await _end_agent(desk=desk, session_id=answer)
    assert await _closes_question(desk, answer) is False


async def test_end_on_plan_leaves_the_work_item_open(desk):
    item = await _answering(desk)
    plan, answer = item.sessions
    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)

    await _end_agent(desk=desk, session_id=plan)

    assert _item(desk, item).state == "in_progress"
    assert _state(desk, answer) != "done"


async def test_end_on_answer_before_its_answer_leaves_the_work_item_open_with_the_ended_card(desk):
    item = await _answering(desk)
    _, answer = item.sessions

    await _end_agent(desk=desk, session_id=answer)

    assert _item(desk, item).state == "in_progress"
    assert [row.handoff["kind"] for row in _open_asks(desk, item)] == ["ended"]


async def test_end_on_answer_while_plan_works_leaves_the_work_item_open(desk):
    item = await _answering(desk)
    plan, answer = item.sessions
    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)
    _turn(desk, item, plan, ends=False)

    await _end_agent(desk=desk, session_id=answer)

    opened = _item(desk, item)
    assert (opened.state, opened.lifecycle_receipt) == ("in_progress", None)
    assert _state(desk, answer) == "done"


async def test_a_repeated_end_on_an_answer_that_run_again_replaced_leaves_the_work_item_open(desk):
    """End on Answer while Plan works leaves the work item open. Once Plan is Idle again, the person runs Answer again,
    and the End of the first Answer, sent again, closes nothing: that Answer no longer runs the work item's step."""
    item = await _answering(desk)
    plan, first = item.sessions
    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)
    _turn(desk, item, plan, ends=False)
    await _end_agent(desk=desk, session_id=first)
    assert _item(desk, item).state == "in_progress"
    _hook(desk, item, plan, lambda **envelope: TurnEnded(**envelope, data={"turn_index": 1, "reason": "stop"}))
    ran = await desk.client.post(NEXT_AGENT_PATH.format(work_item_id=item.item_id), headers=START,
                                 json={"flow_agent": "answer"})
    assert ran.status_code in (200, 201), ran.text
    ask = _open_handoff(desk=desk, item_id=item.item_id, kind="next")
    await _start(desk=desk, item=item, ask=ask)
    item.launched(flow_agent="answer", agent=await _go(desk=desk, item=item, ask=ask, tools="flags"))
    _turn(desk, item, item.sessions[-1])

    await _end_agent(desk=desk, session_id=first)

    assert _item(desk, item).state == "in_progress"


async def test_a_close_that_fails_leaves_the_end_and_logs_it(desk, monkeypatch, caplog):
    from cowork.factory import work_item_lifecycle

    def fails(**_):
        raise OSError("disk unavailable")

    monkeypatch.setattr(work_item_lifecycle, "close_answered", fails)
    item = await _answering(desk)
    _, answer = item.sessions
    await _step_done(desk=desk, item=item, summary=ANSWER, next=None)

    await _end_agent(desk=desk, session_id=answer)

    assert (_state(desk, answer), _item(desk, item).state) == ("done", "in_progress")
    logged = [record for record in caplog.records
              if record.name == "cowork.factory.session_end" and record.levelname == "WARNING"
              and record.getMessage() == "factory_answer_end_left_work_item_open"]
    assert [(record.work_item_id, record.error) for record in logged] == [(item.item_id, "OSError")]
