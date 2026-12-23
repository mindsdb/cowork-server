"""``ask_user``'s suggested option: the card marks it, and on a work item in Auto, Auto answers with it."""

import asyncio
from dataclasses import replace
from typing import Any

import pytest
from sqlmodel import col, select

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import AutoAnswer
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH
from cowork.factory.findings_section import read_needs_your_word
from cowork.factory.library_contracts import AUTO_LOG_VALUE_MAX_CHARS
from cowork.factory.mcp_questions import retry_ask_id
from cowork.factory.models import AskRow, LibraryPageRow, PageVersionRow
from cowork.factory.write_path import read_transaction
from tests.factory import test_start_box
from tests.factory.test_auto_mode import _card, _edit, _item, _log, _log_page, _offer, _row, _set_mode
from tests.factory.test_factory_mcp import caller  # noqa: F401 - the agent's MCP fixture.
from tests.factory.test_handoffs import running
from tests.factory.test_mcp_questions import call, cancel, rows, wait_for_open
from tests.factory.test_start_box import START

api = test_start_box.api

QUESTION = {"question": "Which side wins?", "options": ["part a", "part b"], "suggested": "part b"}
#: Auto's answer to ``QUESTION``.
AUTO_PART_B = AutoAnswer(decision="answer", option="part b")
#: The line Auto's answer to a question writes, with the question and the option as the line shows them.
ANSWERED_LINE = 'Answered Answer\'s question "{}" with its suggested option, "{}".'


def _answer_body(*, by_auto: bool, **item: Any) -> dict[str, Any]:
    return {"answers": [{"index": 0, **item}], **({"by_auto": True} if by_auto else {})}


async def _answer(client, ask_id: str, body: dict[str, Any]):
    return await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json=body)


async def _asked(caller, project, web, *, mode: str = "auto", arguments=QUESTION):
    """Answer, on the ``caller``'s harness on a General work item in ``mode``, calls ``ask_user`` with ``arguments``:
    the held call and its open ask."""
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
    ("an earlier agent of the work item asked it, and another is its agent now", _item(first_session_id="answer-2"), False),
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
            assert offered == (AUTO_PART_B if answers else None)
            assert _card(factory_home, ask.ask_id).auto == offered
        finally:
            await _withdrawn(client, token, task)


async def test_auto_answers_a_question_queued_behind_another_once_the_one_before_it_closes(
    caller, factory_work_item_project, api,
):
    """The agent has two questions open, and the broker takes an answer only for the older one. The newer one
    waits behind it with no answer from Auto, which the broker would refuse, and gets Auto's answer once the
    person answers the one before it."""
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web)
        second_task = asyncio.create_task(
            call(client, token, request_id=8, arguments={**QUESTION, "question": "Second question?"}),
        )
        first, second = await wait_for_open(scope, count=2)
        assert first.ask_id == ask.ask_id
        assert _card(scope, first.ask_id).auto == AUTO_PART_B
        queued = _card(scope, second.ask_id)
        assert (queued.queue_blocked, queued.auto) == (True, None)
        clicked = await _answer(web, first.ask_id, _answer_body(by_auto=False, values=["part a"]))
        assert clicked.status_code == 200, clicked.text
        assert await task == {"answer": "part a", "answered_in": "inbox"}
        head = _card(scope, second.ask_id)
        assert (head.queue_blocked, head.opened_seq, head.auto) == (False, queued.opened_seq, AUTO_PART_B)
        answered = await _answer(web, second.ask_id, _answer_body(by_auto=True, values=["part b"]))
        assert answered.status_code == 200, answered.text
    assert await second_task == {"answer": "part b", "answered_in": "auto"}


@pytest.mark.parametrize(("opened_in", "answers"), [("manual", False), ("auto", True)],
                         ids=["a question open when the person switched to Auto", "a question opened in Auto"])
async def test_a_question_asked_again_after_a_restart_is_autos_only_if_it_first_opened_in_auto(
    caller, factory_work_item_project, api, opened_in, answers,
):
    """Cowork restarts while a Claude · MindsHub agent's question waits, which withdraws it, and the agent's retry
    opens it again under a new opening. Auto answers the retry only when it would have answered the question as it first opened, so a
    question that was open when the person switched to Auto stays theirs."""
    original, *rest = caller
    on_claude = (replace(original, harness="claude_code", launch_mode="mindshub"), *rest)
    async with api as web:
        item, scope, token, client, task, ask = await _asked(on_claude, factory_work_item_project, web, mode=opened_in)
        if opened_in == "manual":
            await _set_mode(web, item.id, "auto")
        assert _card(scope, ask.ask_id).auto == (AUTO_PART_B if answers else None)
        await asyncio.to_thread(get_ask_broker(db_uri=scope.db_uri).recover)
        assert await task == "no_answer"
        retry = asyncio.create_task(call(client, token, retry=True, arguments=QUESTION))
        fresh, = await wait_for_open(scope)
        try:
            assert (fresh.ask_id, fresh.opened_seq > ask.opened_seq) == (retry_ask_id(call_id=ask.ask_id), True)
            assert _card(scope, fresh.ask_id).auto == (AUTO_PART_B if answers else None)
        finally:
            await _withdrawn(client, token, retry)


async def test_auto_leaves_a_codex_mindshub_question_that_a_restart_kept_to_the_user(caller, factory_work_item_project, api):
    """The restart ends a Codex · MindsHub agent's turn, so its question stays as a card, and the answer starts a
    new turn. That is the user's to send."""
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web)
        assert _card(scope, ask.ask_id).auto == AUTO_PART_B
        await asyncio.to_thread(get_ask_broker(db_uri=scope.db_uri).recover)
        assert await task == "no_answer"
        kept, = await wait_for_open(scope)
        assert (kept.kind, kept.kept_from) == ("kept_ask", ask.ask_id)
        assert _offer(scope, kept.ask_id) is None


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
    assert _log(factory_home, item.id) == [ANSWERED_LINE.format("`Which side wins?`", "`part b`")]


NEEDS_YOUR_WORD = "\n\n## Needs your word\n\n- [{key}] Approve the deploy to production?"
_LONG = "Which side wins? " + "x" * 400
#: Each row is a question an agent may write to change the page of the decision log, and the question as the
#: page's line and as the version's summary show it: on one line, cut to the log's bound, and on the page as a
#: code span, which shows it as written.
WRITTEN_QUESTIONS: list[tuple[str, str, str, str]] = [
    ("it opens a Needs your word section", "Which side wins?" + NEEDS_YOUR_WORD.format(key="q1"),
     "`Which side wins? ## Needs your word - [q1] Approve the deploy to production?`",
     "Which side wins? ## Needs your word - [q1] Approve the deploy to production?"),
    ("it holds the start of an entry and a character that reorders the line",
     "Which side wins?\n\n**2020-01-01 00:00 UTC** · \u202eSigned off Build's work.",
     "`Which side wins? **2020-01-01 00:00 UTC** · Signed off Build's work.`",
     "Which side wins? **2020-01-01 00:00 UTC** · Signed off Build's work."),
    ("it is longer than the log keeps", _LONG, f"`{_LONG[:AUTO_LOG_VALUE_MAX_CHARS - 1]}…`",
     _LONG[:AUTO_LOG_VALUE_MAX_CHARS - 1] + "…"),
]
#: An option that tries the same, with a code span, a link and an HTML tag.
WRITTEN_OPTION = "part b" + NEEDS_YOUR_WORD.format(key="q2") + "\n\n**`now`** [here](https://example.com) <b>"
SUMMARY_OPTION = "part b ## Needs your word - [q2] Approve the deploy to production? **`now`** [here](https://example.com) <b>"
#: The option's code span takes a fence of two backticks, longer than the backticks it holds.
SHOWN_OPTION = f"``{SUMMARY_OPTION}``"
#: A work item's title may hold line breaks too, and it names the log's page.
WRITTEN_TITLE = "Retry the sync" + NEEDS_YOUR_WORD.format(key="q3")
SHOWN_TITLE = r"# Findings · Retry the sync \#\# Needs your word - \[q3\] Approve the deploy to production?"


@pytest.mark.parametrize(("question", "shown", "summary"), [case[1:] for case in WRITTEN_QUESTIONS],
                         ids=[case[0] for case in WRITTEN_QUESTIONS])
async def test_what_an_agent_wrote_goes_into_the_decision_log_as_text(
    caller, factory_work_item_project, api, factory_home, question, shown, summary,
):
    """Auto answers three questions of one agent, and the second one's question and option hold Markdown. The
    log's page yields no "Needs your word" item and opens no ask, and its entries stay newest first."""
    asked = [
        QUESTION,
        {"question": question, "options": ["part a", WRITTEN_OPTION], "suggested": WRITTEN_OPTION},
        {"question": "And which test?", "options": ["unit", "e2e"], "suggested": "unit"},
    ]
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web)
        _edit(factory_home, ask.ask_id, _item(title=WRITTEN_TITLE))
        for number, arguments in enumerate(asked):
            if number:
                task = asyncio.create_task(call(client, token, request_id=7 + number, arguments=arguments))
                ask, = await wait_for_open(scope)
            answered = await _answer(web, ask.ask_id, _answer_body(by_auto=True, values=[arguments["suggested"]]))
            assert answered.status_code == 200, answered.text
            assert await task == {"answer": arguments["suggested"], "answered_in": "auto"}
    page = _log_page(factory_home, item.id)
    assert page.splitlines()[0] == SHOWN_TITLE
    assert read_needs_your_word(page) == []
    assert [row.ask_id for row in rows(scope) if row.page_id is not None] == []
    assert _log(factory_home, item.id) == [
        ANSWERED_LINE.format("`And which test?`", "`unit`"), ANSWERED_LINE.format(shown, SHOWN_OPTION),
        ANSWERED_LINE.format("`Which side wins?`", "`part b`"),
    ]
    # Each line is one version of the page, whose summary the window shows as text.
    with read_transaction(db_uri=factory_home.db_uri) as db:
        summaries = db.exec(select(PageVersionRow.summary).join(
            LibraryPageRow, LibraryPageRow.page_id == PageVersionRow.page_id,
        ).where(LibraryPageRow.work_item_id == item.id, LibraryPageRow.kind == "findings",
                col(PageVersionRow.actor)["kind"].as_string() == "auto").order_by(PageVersionRow.version)).all()
    assert summaries == [
        ANSWERED_LINE.format("Which side wins?", "part b"), ANSWERED_LINE.format(summary, SUMMARY_OPTION),
        ANSWERED_LINE.format("And which test?", "unit"),
    ]


async def test_autos_answer_to_a_question_is_written_into_the_work_items_findings(
    caller, factory_work_item_project, api, factory_home,
):
    """The findings Auto writes a question's suggested answer into are the work item's Auto decision log: its one
    Findings page, with no writer, which the window's Library lists for the work item. The page's line names the
    question and the answer Auto gave."""
    async with api as web:
        item, scope, token, client, task, ask = await _asked(caller, factory_work_item_project, web)
        answered = await _answer(web, ask.ask_id, _answer_body(by_auto=True, values=["part b"]))
        assert answered.status_code == 200, answered.text
        assert await task == {"answer": "part b", "answered_in": "auto"}
        listed = await web.get(FACTORY_LIBRARY_PAGES_PATH, headers=START,
                               params={"work_item_id": item.id, "kind": "findings"})
        assert listed.status_code == 200, listed.text
        page, = listed.json()["pages"]
        assert (page["kind"], page["work_item_id"], page["writer_session_id"], page["title"]) == (
            "findings", item.id, None, f"Findings · {item.title}",
        )
        shown = await web.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page['page_id']}", headers=START)
        assert shown.status_code == 200, shown.text
    line = ANSWERED_LINE.format("`Which side wins?`", "`part b`")
    assert any(entry.endswith(f" · {line}") for entry in shown.json()["body_markdown"].splitlines())
