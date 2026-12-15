"""``ask_user``'s suggested option: the card marks it, and on a work item in Auto, Auto answers with it."""

import asyncio
from typing import Any

import pytest

from cowork.factory.ask_records import AutoAnswer
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory import test_start_box
from tests.factory.test_auto_mode import _card, _edit, _item, _log, _offer, _row, _set_mode
from tests.factory.test_factory_mcp import caller  # noqa: F401 - the agent's MCP fixture.
from tests.factory.test_handoffs import running
from tests.factory.test_mcp_questions import call, cancel, rows, wait_for_open
from tests.factory.test_start_box import START

api = test_start_box.api

QUESTION = {"question": "Which side wins?", "options": ["part a", "part b"], "suggested": "part b"}


def _answer_body(*, by_auto: bool, **item: Any) -> dict[str, Any]:
    return {"answers": [{"index": 0, **item}], **({"by_auto": True} if by_auto else {})}


async def _answer(client, ask_id: str, body: dict[str, Any]):
    return await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json=body)


async def _asked(caller, project, web, *, mode: str = "auto", arguments=QUESTION):
    """Answer, on Codex · MindsHub on a General work item in ``mode``, calls ``ask_user`` with ``arguments``: the
    held call and its open ask."""
    item, scope, _, token, client = running(caller, project, role="answer", kind="general")
    if mode == "auto":
        await _set_mode(web, item.id, "auto")
    task = asyncio.create_task(call(client, token, arguments=arguments))
    ask, = await wait_for_open(scope)
    return item, scope, token, client, task, ask


async def _withdrawn(client, token, task) -> None:
    await cancel(client, token)
    assert await task == "no_answer"


async def test_a_suggested_option_reaches_the_card_and_a_click_answers_in_the_inbox(
    caller, factory_work_item_project, api,
):
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web, mode="manual")
        card = _card(scope, ask.ask_id)
        question, = card.questions
        assert ([option.label for option in question.options], question.suggested) == (["part a", "part b"], "part b")
        assert card.auto is None
        clicked = await _answer(web, ask.ask_id, _answer_body(by_auto=False, values=["part a"]))
        assert clicked.status_code == 200, clicked.text
    assert await task == {"answer": "part a", "answered_in": "inbox"}
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(AskRow, ask.ask_id).answered_in == "inbox"


@pytest.mark.parametrize("arguments", [
    {**QUESTION, "suggested": "part c"},
    {**QUESTION, "suggested": "Part b"},
    {"question": "Which side wins?", "suggested": "part b"},
], ids=["an option it lacks", "an option in other case", "no options"])
async def test_a_suggestion_that_is_none_of_the_options_is_refused_and_opens_no_ask(
    caller, factory_work_item_project, arguments,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="answer", kind="general")
    assert await call(client, token, arguments=arguments) == "invalid_argument"
    assert rows(scope) == []


def _multi_select(on: bool):
    def change(row: AskRow, item) -> None:
        row.questions = [{**question, "multi_select": on} for question in row.questions]
    return change


def _without_suggested(row: AskRow, item) -> None:
    row.questions = [{name: value for name, value in question.items() if name != "suggested"}
                     for question in row.questions]


def _two_questions(row: AskRow, item) -> None:
    row.questions = [*row.questions, {"text": "And which test?", "options": [{"label": "unit"}, {"label": "e2e"}],
                                      "suggested": "unit"}]


#: Each row is one way the same open question could stand instead, and whether Auto answers it with its
#: suggested option. Before the suggested option existed Auto answered no question.
QUESTION_CASES: list[tuple[str, Any, bool]] = [
    ("as ask_user opened it", None, True),
    ("it names no suggested option", _without_suggested, False),
    ("one ask holds two questions", _two_questions, False),
    ("Claude Code's own AskUserQuestion hook asked it", _row(source="hook"), False),
    ("the question is secret", _row(secret=True), False),
    ("the work item is in Manual", _item(mode="manual"), False),
    ("the agent runs on the user's own ChatGPT sign-in", _row(harness="codex_tab"), False),
]


@pytest.mark.parametrize(("case", "change", "answers"), QUESTION_CASES, ids=[case for case, _, _ in QUESTION_CASES])
async def test_auto_answers_only_the_one_ask_user_question_that_suggests_an_option(
    caller, factory_work_item_project, api, factory_home, case, change, answers,
):
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web)
        try:
            if change is not None:
                _edit(factory_home, ask.ask_id, change)
            offered = _offer(factory_home, ask.ask_id)
            assert offered == (AutoAnswer(decision="answer", option="part b") if answers else None)
            assert _card(factory_home, ask.ask_id).auto == offered
        finally:
            await _withdrawn(client, token, task)


async def test_the_window_sends_autos_answer_and_the_route_checks_it(
    caller, factory_work_item_project, api, factory_home,
):
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web)

        def still_open() -> None:
            with read_transaction(db_uri=scope.db_uri) as db:
                row = db.get(AskRow, ask.ask_id)
                assert (row.state, row.sent_at, row.answered_in) == ("open", None, None)
            assert not task.done()

        # ask_user's question takes one option, so two values are no answer at all, Auto's or a click's.
        both = await _answer(web, ask.ask_id, _answer_body(by_auto=True, values=["part a", "part b"]))
        assert both.status_code == 422, both.text
        still_open()
        for refused in ({"values": ["part a"]}, {"text": "part b"}):
            declined = await _answer(web, ask.ask_id, _answer_body(by_auto=True, **refused))
            assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"}), refused
            still_open()
        # On a question that takes several options, two values are an answer, but never Auto's.
        _edit(factory_home, ask.ask_id, _multi_select(True))
        declined = await _answer(web, ask.ask_id, _answer_body(by_auto=True, values=["part a", "part b"]))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        still_open()
        _edit(factory_home, ask.ask_id, _multi_select(False))
        assert _log(factory_home, item.id) == []

        answered = await _answer(web, ask.ask_id, _answer_body(by_auto=True, values=["part b"]))
        assert answered.status_code == 200, answered.text
    assert await task == {"answer": "part b", "answered_in": "auto"}
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(AskRow, ask.ask_id).answered_in == "auto"
    assert _log(factory_home, item.id) == [
        'Answered Answer\'s question "Which side wins?" with its suggested option, "part b".',
    ]
