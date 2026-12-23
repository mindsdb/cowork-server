"""Both ways for kept cards (both_ways_kept_asks.py). The base runs come from the fixture below, which the same module
captured in an export of 72d0a6e1d, the factory-m0 commit this branch merged last, where no ask is kept. The head
runs here.

Must hold: when a restart, a quit or the ten-minute limit cuts off a plan, an ``ask_user`` or AskUserQuestion
question, a Codex tab's question, a Codex engine agent's question, or a draft PR or Linear request, the base leaves nothing to answer. The head leaves
exactly one kept card per cut ask, never two, with the cut it names and the actions its original allows. An answer
the agent never confirmed keeps a card with Ask again and Dismiss only.

Must stay free: every other run leaves the base's asks in the Inbox and no kept card. These runs cover the user's own
ends (Esc, End agent, /exit, /clear, Stop, a Drop and a Done through the close's ends), answers in time, in the tab or
to a retry, the asks a kept card never shows (a Library page's question, a secret, a subagent's dialog, a
sign-off, a permission prompt, the sub-issues' card), and what follows a kept card: a Reopen, a
new plan, a Dismiss, and a second crash or quit.

Changed: a must-hold case changes only by its kept cards, and at an ``ask_user`` timeout by the call's result, which
tells the agent that the question stays in the Inbox. Three free cases change a line and open no card: a Dismiss finds
the kept card the head opened, and an Esc on a draft PR call withdraws its request as "Request canceled", not "Hold
lost", and a Done over a restored agent at rest sends no Stop.

The set drops no case, since the base expresses each one. Three steps run as approximations:

- The agent's own withdrawal runs as ``esc_ask_user``: the MCP client cancels the agent's call, which the base and the
  head both close as answered in the tab. A Claude Code agent has no other way to withdraw its own ask. No card
  keeps an ask closed as "Agent withdrew the question" or "Agent withdrew the request".
- A draft PR or Linear request in the store's world opens through the ask broker with its producer's fields, since the
  go check's agent has no repositories or Linear connection. The draft PR world's three cases make the real
  ``pr_create_draft`` call.
- The base's exit receipt has no ``hung_up_at``, so a base quit posts the receipt without it.

The numbers, over 47 cases (19 must hold, 28 must stay free):

- Catches: the head adds 21 kept cards in the 19 must-hold cases, one per cut ask, and the base leaves none. No case
  shows two cards for one ask.
- New flags: none in the 28 free cases, 0 per 100 cases. The first run of this set flagged 2 (4.3 per 100):
  the restore's look-back kept every keepable close since the agent's last turn started, so it also kept a question
  that the MCP bridge's disconnect closed while Cowork ran. ``mcp_reconnect_then_crash`` and
  ``mcp_reconnect_then_quit`` showed it (the user reconnects Cowork's MCP server in the tab while the agent's
  question waits, the turn ends, and Cowork crashes or quits before the next prompt). The look-back now starts after
  that turn's own end (``keep_relaunch_closes_in_transaction``), and both cases leave no card.
- Changed cases, one line each:

  - plan_quit_restore: the quit withdrew the plan as "Agent interrupted". The head keeps it as one quit card with Ask
    again and Dismiss.
  - question_crash_restore: ``recover()`` withdrew the question as "Cowork restarted". The head keeps it as one
    restart card with Answer, Ask again and Dismiss.
  - dialog_quit: the quit withdrew the AskUserQuestion dialog. The head keeps it as one quit card with Answer.
  - draft_pr_quit: the quit withdrew the draft PR request. The head keeps it as one quit card with Ask again and
    Dismiss.
  - linear_crash_restore: ``recover()`` withdrew the Linear request. The head keeps it as one restart card.
  - question_deadline: the question expired at ten minutes. The head keeps it as one timeout card with Answer, and
    the call's result tells the agent that the question stays in the Inbox.
  - engine_deadline: a Codex engine agent's question expired. The head keeps it as question_deadline's.
  - draft_pr_deadline: the draft PR request expired. The head keeps it as one timeout card.
  - linear_deadline: the Linear request expired. The head keeps it as one timeout card.
  - resume_after_nonzero_exit: Claude Code exited with code 1 with a plan open, and the user resumed it. The head
    keeps the plan as one restart card.
  - unconfirmed_answer_quit: the quit cut off an Inbox answer that the agent never confirmed. The head keeps it as one
    quit card with Ask again and Dismiss only.
  - two_asks_quit: one quit cut a question and a draft PR request. The head keeps one card for each.
  - quit_twice: a second quit after the restore, before any click, leaves the plan's one quit card.
  - codex_tab_question_quit: the quit cut a Codex tab agent's question. The head keeps it as one quit card with
    Answer.
  - two_agents_quit: one quit cut a plan and another agent's question. The head keeps one card for each.
  - unanswered_retry_quit: a sidecar restart closed the question and the bridge's retry asked again, and the quit cut
    the retry. The head keeps only the retry, as one quit card.
  - crash_twice: a second crash after the restore, before any click, leaves the plan's one restart card.
  - draft_pr_call_quit: the quit cut a real ``pr_create_draft`` call's request. The head keeps it as one quit card.
  - draft_pr_call_deadline: a real call's request expired. The head keeps it as one timeout card.
  - dismiss_then_restore: the Dismiss finds the head's one kept card, so its result reads "dismissed 1". The second
    crash and restore bring nothing back at either commit.
  - esc_draft_pr_call: the Esc withdraws the request as "Request canceled" at the head and "Hold lost" at the base.
    Neither leaves a card.
  - done_after_restore: the restored agent is at rest, so the close ends it without the Stop the base sends first.
"""

from pathlib import Path

import pytest

from tests.factory import draft_pr_world
from tests.factory.both_ways_kept_asks import (
    ALL_CASES, CASES, DRAFT_PR_CASES, FREE, MUST_HOLD, InboxAsk, KeptRun, KeptRuns, run_case, run_draft_pr_case,
)
from tests.factory.test_launch_go import store  # noqa: F401 - the store world's fixture

world = draft_pr_world.world

BASE_COMMIT = "72d0a6e1d56ab6bd249be20dcd38b7762192b82d"
BASE = KeptRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / f"kept_asks_both_ways_{BASE_COMMIT[:9]}.json").read_text(encoding="utf-8"),
)
TIMEOUT_RESULT = (
    "ask_user: no_answer: the user didn't answer in time. The question stays in the user's Inbox, and the"
    " user's answer may come later as a message from Cowork. Don't ask the same question again."
)


def _kept(of: str, cut: str, *, answer: bool = False) -> InboxAsk:
    """The kept card of the case's ask ``of``: a question offers Answer, and a plan or a request doesn't."""
    actions = ["answer", "ask_again", "dismiss"] if answer else ["ask_again", "dismiss"]
    return InboxAsk(kind="kept_ask", of=of, state="open", answerable=True, cut=cut, actions=actions)


#: The kept cards each must-hold case leaves at the head, where the base leaves none.
KEPT = {
    "plan_quit_restore": [_kept("plan", "quit")],
    "question_crash_restore": [_kept("question", "restart", answer=True)],
    "dialog_quit": [_kept("dialog", "quit", answer=True)],
    "draft_pr_quit": [_kept("draft_pr", "quit")],
    "linear_crash_restore": [_kept("linear", "restart")],
    "question_deadline": [_kept("question", "timeout", answer=True)],
    "engine_deadline": [_kept("question", "timeout", answer=True)],
    "draft_pr_deadline": [_kept("draft_pr", "timeout")],
    "linear_deadline": [_kept("linear", "timeout")],
    "resume_after_nonzero_exit": [_kept("plan", "restart")],
    # The agent never confirmed the Inbox's answer, so the card can't offer it again.
    "unconfirmed_answer_quit": [_kept("question", "quit")],
    "two_asks_quit": [_kept("question", "quit", answer=True), _kept("draft_pr", "quit")],
    "quit_twice": [_kept("plan", "quit")],
    "draft_pr_call_quit": [_kept("draft_pr", "quit")],
    "draft_pr_call_deadline": [_kept("draft_pr", "timeout")],
    "codex_tab_question_quit": [_kept("question", "quit", answer=True)],
    "two_agents_quit": [_kept("plan", "quit"), _kept("question", "quit", answer=True)],
    "unanswered_retry_quit": [_kept("retry", "quit", answer=True)],
    "crash_twice": [_kept("plan", "restart")],
}
#: The free cases that flagged a kept card at the first run: a question that the MCP bridge's disconnect closed
#: before the crash or the quit, in a turn that ended after it.
MCP_RECONNECTS = ("mcp_reconnect_then_crash", "mcp_reconnect_then_quit")
#: The free cases whose other records change at the head, though neither leaves a card.
DISMISSED = "dismiss_then_restore"
ESC = "esc_draft_pr_call"
AT_REST = "done_after_restore"


def _expected(case: str) -> KeptRun:
    """What the head must leave: the base's run, with each must-hold case's kept cards and each declared change."""
    base = BASE.case(case)
    expected = base.model_copy(deep=True)
    expected.inbox = base.inbox + KEPT.get(case, [])
    if case in ("question_deadline", "engine_deadline"):
        expected.results = [TIMEOUT_RESULT if line == "ask_user: no_answer" else line for line in base.results]
    if case == DISMISSED:
        expected.results = ["dismissed 1 kept cards" if line == "dismissed 0 kept cards" else line
                            for line in base.results]
    if case == AT_REST:
        expected.results = [line for line in base.results if line != "Stop: 200"]
    if case == ESC:
        for ask in expected.asks:
            ask.reasons = ["Request canceled" if reason == "Hold lost" else reason for reason in ask.reasons]
    return expected


def _kept_cards(run: KeptRun) -> list[InboxAsk]:
    return [ask for ask in run.inbox if ask.kind == "kept_ask"]


def test_every_case_ran_at_the_base_and_none_kept_an_ask():
    assert BASE.commit == BASE_COMMIT
    assert [run.case for run in BASE.runs] == ALL_CASES
    assert not any(ask.kind == "kept_ask" or ask.cut is not None for run in BASE.runs for ask in run.inbox)
    assert set(KEPT) == set(MUST_HOLD) and set(MCP_RECONNECTS) <= set(FREE)
    assert set(MUST_HOLD) | set(FREE) == set(ALL_CASES) and not set(MUST_HOLD) & set(FREE)


def test_the_numbers_the_docstring_gives():
    assert (len(ALL_CASES), len(MUST_HOLD), len(FREE)) == (47, 19, 28)
    # The base leaves nothing to answer in any must-hold case.
    assert all(BASE.case(case).inbox == [] for case in MUST_HOLD)
    # Each cut ask gets one card, and no ask gets two.
    catches = [card for cards in KEPT.values() for card in cards]
    assert len(catches) == 21
    assert all(len({card.of for card in cards}) == len(cards) for cards in KEPT.values())
    # Each kept card keeps one of its case's asks that the base shows closed.
    for case, cards in KEPT.items():
        closed = {ask.name for ask in BASE.case(case).asks if ask.state in ("withdrawn", "expired")}
        assert {card.of for card in cards} <= closed, case
    changed = [case for case in ALL_CASES if _expected(case) != BASE.case(case)]
    assert changed == [case for case in ALL_CASES if case in KEPT or case in (DISMISSED, ESC, AT_REST)]
    assert len(changed) == 22


def _check(case: str, head: KeptRun) -> None:
    base = BASE.case(case)
    print(f"{case}: base {base.model_dump(exclude={'case'})}\n{case}: head {head.model_dump(exclude={'case'})}")
    if case in FREE:
        assert _kept_cards(head) == [], "a kept card where none should be"
    else:
        cards = _kept_cards(head)
        assert len({card.of for card in cards}) == len(cards), "two cards for one cut ask"
    assert head == _expected(case)


@pytest.mark.parametrize("case", CASES)
async def test_each_case_against_the_base(store, monkeypatch, case):  # noqa: F811
    _check(case, await run_case(store, case, monkeypatch))


@pytest.mark.parametrize("case", DRAFT_PR_CASES)
async def test_each_draft_pr_case_against_the_base(world, monkeypatch, tmp_path, case):
    _check(case, await run_draft_pr_case(world, case, monkeypatch, tmp_path))
