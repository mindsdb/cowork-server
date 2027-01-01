"""Both ways for ``pr_create_draft`` (both_ways_draft_prs.py). The base runs come from the fixture below, which the
same module captured in an export of 4bc96d13e, the factory-m0 commit this branch merged last, where no agent can call
the tool. The head runs here.

Each call shows exactly one draft PR ask, each Allow once in the window pushes once, and nothing pushes without one:
not a deny, not Yes at the tab's own prompt, not a refused caller or argument, not a restart. The free cases leave the
same cards as the base.

The numbers, over 21 cases with 16 calls of the tool:

- Catches: the base serves none of the 12 must-hold cases, because every call there gets the JSON-RPC error "Unknown
  tool". At the head, a push follows a window allow in 7 of them, and in none of the others.
- New flags: 0 per 100 calls. No call shows more than one draft PR card. In the four Claude Code tab cases, the base
  showed one permission card per call, and the head shows the draft PR card in its place. build_sign_off shows the
  base's two hand-off cards and its call's one draft PR card. ask_user_expires shows the kept card of its question.
  All 7 free cases leave the base's cards.
- Changed cases, one line each:

  - build_allow: one ask, and its allow pushes alpha and opens draft PR #100.
  - build_deny: one ask, and its deny returns ask_denied with no push.
  - repeat_call: each call asks once, and the second allow pushes again and returns the PR the first one opened.
  - review_after_build: Review's call asks once, pushes again and returns the PR that Build opened.
  - closed_pr: a closed PR on the branch doesn't count, so the allow opens #101.
  - wrong_caller: Start work's call gets wrong_agent before any ask.
  - private_name: a body that names the private acme/beta gets invalid_argument before any ask.
  - push_failed_in_one_of_two: alpha's call pushes, and beta's call asks and then gets push_failed, because its
    worktree's branch has no commit.
  - terminal_allow_only: the base's card closed in the tab. At the head, Yes at the tab's prompt doesn't count, so the
    call's ask expires and returns no_answer with no push.
  - tab_restart_with_ask_open: the base's card closed in the tab. At the head, the restart withdraws the call's ask,
    and the call returns no_answer with no push.
  - tab_window_allow: the window couldn't answer the base's card (hold_lost). At the head, the window's allow on the
    hook's card is the call's one ask, and it pushes once.
  - subagent_window_allow: the same as tab_window_allow, for a subagent's PermissionRequest.
  - build_sign_off: the base's Sign off offers Review, and desktop main's create of the Sign off line's record for
    Build's tab gets send_record_closed. At the head, the Sign off offers no agent and the line's record is queued for
    Build's tab. Build's call then asks once and pushes, and Build's hand-off offers Review.
  - ask_user_expires: it calls no draft PR tool. The base's expired question left nothing. At the head, a Codex engine
    agent's question stays as a kept card, and the call's result says so.
"""

from pathlib import Path

import pytest

from cowork.factory.mcp_questions import ASK_USER_TIMEOUT_TEXT
from tests.factory import draft_pr_world
from tests.factory.both_ways_draft_prs import CASES, FREE, AskSeen, CaseRun, DraftPrRuns, run_case

world = draft_pr_world.world

BASE_COMMIT = "4bc96d13e62633f7b3db109b6874c28ef90330e4"
BASE = DraftPrRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "draft_prs_both_ways_4bc96d13e.json").read_text(encoding="utf-8"),
)
PR = "acme/alpha#100 draft"
WINDOW = ["inbox", "tab"]
ALLOWED = AskSeen(kind="reaches_people", source="mcp", state="answered", decision="allow_once", answerable_in=WINDOW)
#: The window's allow on the draft PR ask a Claude Code tab's hook opened, which the call acts on.
HOOK_ALLOWED = ALLOWED.model_copy(update={"source": "hook"})
UNANSWERED = AskSeen(kind="reaches_people", source="mcp", state="expired", decision=None, answerable_in=WINDOW)
#: The kept card a call's deadline leaves in the Inbox for the ask it expired.
KEPT_ASK = AskSeen(kind="kept_ask", source="sidecar", state="open", decision=None, answerable_in=["inbox"])


def _run(case: str, results: list[str], asks: list[AskSeen], *, calls=1, pushes=0, pushed=(), posts=0) -> CaseRun:
    return CaseRun(case=case, results=results, calls=calls, asks=asks, pushes=pushes, pushed=list(pushed), posts=posts)


HEAD = {run.case: run for run in (
    _run("build_allow", [PR], [ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    _run("build_deny", ["ask_denied"], [ALLOWED.model_copy(update={"decision": "deny"})]),
    # The second call pushes the same branch again and returns the PR the first opened.
    _run("repeat_call", [PR, PR], [ALLOWED, ALLOWED], calls=2, pushes=2, pushed=["alpha"], posts=1),
    _run("review_after_build", [PR, PR], [ALLOWED, ALLOWED], calls=2, pushes=2, pushed=["alpha"], posts=1),
    _run("closed_pr", ["acme/alpha#101 draft"], [ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    _run("wrong_caller", ["wrong_agent"], []),
    _run("private_name", ["invalid_argument: a public PR's title and body can't name the private repository acme/beta"], []),
    _run("push_failed_in_one_of_two", [PR, "push_failed: work/feature has no commit in your worktree"],
         [ALLOWED, ALLOWED], calls=2, pushes=1, pushed=["alpha"], posts=1),
    # Yes at the tab's prompt lets the call through, and the call's ask closes unanswered.
    _run("terminal_allow_only", ["no_answer"], [UNANSWERED, KEPT_ASK]),
    _run("tab_restart_with_ask_open", ["no_answer"], [UNANSWERED.model_copy(update={"state": "withdrawn"})]),
    # The call acts on the window's answer to the ask the tab's hook opened, and opens none of its own.
    _run("tab_window_allow", [PR], [HOOK_ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    _run("subagent_window_allow", [PR], [HOOK_ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    _run("build_sign_off", ["ok", "Sign off offers none", "Sign off line: queued", PR, "ok", "the hand-off offers review"], [
        AskSeen(kind="sign_off", source="sidecar", state="answered", decision="sign_off", answerable_in=WINDOW),
        ALLOWED,
        AskSeen(kind="next_agent", source="sidecar", state="open", decision=None, answerable_in=WINDOW),
    ], pushes=1, pushed=["alpha"], posts=1),
    _run("ask_user_expires", [ASK_USER_TIMEOUT_TEXT], [UNANSWERED.model_copy(update={"kind": "question"}), KEPT_ASK], calls=0),
)}
#: The changed cases that aren't a catch: Build's Sign off, which the tool's hand-off changes, and an ``ask_user``
#: question's deadline, which keeps the question as a card.
HAND_OFF = "build_sign_off"
QUESTION_EXPIRES = "ask_user_expires"
MUST_HOLD = [case for case in HEAD if case not in (HAND_OFF, QUESTION_EXPIRES)]


def _draft_pr_asks(run: CaseRun) -> list[AskSeen]:
    return [ask for ask in run.asks if ask.kind == "reaches_people"]


def test_every_case_ran_at_the_base_and_none_pushed_there():
    assert BASE.commit == BASE_COMMIT
    assert [run.case for run in BASE.runs] == list(CASES)
    assert all((run.pushes, run.pushed, run.posts) == (0, [], 0) for run in BASE.runs)
    assert set(HEAD) | set(FREE) == set(CASES) and not set(HEAD) & set(FREE)


def test_the_numbers_the_docstring_gives():
    assert (len(CASES), sum(run.calls for run in HEAD.values())) == (21, 16)
    # The base has no tool, so it serves none of the must-hold cases' calls.
    assert len(MUST_HOLD) == 12
    assert all(BASE.case(case).results.count("error: Unknown tool") == BASE.case(case).calls for case in MUST_HOLD)
    assert len([case for case in MUST_HOLD if HEAD[case].pushes]) == 7
    # No call shows more than one draft PR card, and no case shows another card the base didn't, but the kept card
    # that a call's deadline leaves.
    assert all(len(_draft_pr_asks(run)) <= run.calls for run in HEAD.values())
    assert [case for case, run in HEAD.items() if KEPT_ASK in run.asks] == ["terminal_allow_only", QUESTION_EXPIRES]
    tab_cases = [case for case in MUST_HOLD if BASE.case(case).asks]
    assert len(tab_cases) == 4
    assert all(len(BASE.case(case).asks) == len(_draft_pr_asks(HEAD[case])) == BASE.case(case).calls
               for case in tab_cases)
    assert [ask.kind for ask in HEAD[HAND_OFF].asks if ask.kind != "reaches_people"] == [
        ask.kind for ask in BASE.case(HAND_OFF).asks
    ]
    # Build's Sign off queues the line for its tab only at the head.
    assert "Sign off line: send_record_closed" in BASE.case(HAND_OFF).results
    assert "Sign off line: queued" in HEAD[HAND_OFF].results
    assert len(FREE) == 7


@pytest.mark.parametrize("case", list(CASES))
async def test_each_case_against_the_base(world, monkeypatch, case):
    head = await run_case(world, case, monkeypatch)
    base = BASE.case(case)
    print(f"{case}: base {base.model_dump(exclude={'case'})}\n{case}: head {head.model_dump(exclude={'case'})}")
    if case in FREE:
        assert head == base
    else:
        assert head == HEAD[case]
        draft_pr_asks = _draft_pr_asks(head)
        allows = sum(ask.decision == "allow_once" and ask.state == "answered" for ask in draft_pr_asks)
        # Exactly one ask per call, unless the tool refused the call before any ask.
        assert len(draft_pr_asks) in (head.calls, 0)
        assert head.pushes <= allows
