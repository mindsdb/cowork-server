"""Both ways for ``pr_create_draft`` (both_ways_draft_prs.py). The base runs come from the fixture below, which the
same module captured in an export of 09303061e, the factory-m0 commit this branch starts from, where no agent can call
the tool. The head runs here.

Each call shows exactly one ask, each Allow once in the window pushes once, and nothing pushes without one: not a deny,
not Yes at the tab's own prompt, not a refused caller or argument. The free cases leave the same cards as the base.
"""

from pathlib import Path

import pytest

from tests.factory import draft_pr_world
from tests.factory.both_ways_draft_prs import CASES, FREE, AskSeen, CaseRun, DraftPrRuns, run_case

world = draft_pr_world.world

BASE = DraftPrRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "draft_prs_both_ways_09303061e.json").read_text(encoding="utf-8"),
)
PR = "acme/alpha#100 draft"
ALLOWED = AskSeen(kind="reaches_people", source="mcp", state="answered", decision="allow_once")


def _run(case: str, results: list[str], asks: list[AskSeen], *, pushes=0, pushed=(), posts=0) -> CaseRun:
    return CaseRun(case=case, results=results, asks=asks, pushes=pushes, pushed=list(pushed), posts=posts)


HEAD = {run.case: run for run in (
    _run("build_allow", [PR], [ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    _run("build_deny", ["ask_denied"], [ALLOWED.model_copy(update={"decision": "deny"})]),
    # The second call pushes the same branch again and returns the PR the first opened.
    _run("repeat_call", [PR, PR], [ALLOWED, ALLOWED], pushes=2, pushed=["alpha"], posts=1),
    _run("review_after_build", [PR, PR], [ALLOWED, ALLOWED], pushes=2, pushed=["alpha"], posts=1),
    _run("closed_pr", ["acme/alpha#101 draft"], [ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    _run("wrong_caller", ["wrong_agent"], []),
    _run("private_name", ["invalid_argument: a public PR's title and body can't name the private repository acme/beta"], []),
    _run("push_failed_in_one_of_two", [PR, "push_failed: work/feature has no commit in your worktree"],
         [ALLOWED, ALLOWED], pushes=1, pushed=["alpha"], posts=1),
    # Yes at the tab's prompt lets the call through, and the call's ask closes unanswered.
    _run("terminal_allow_only", ["no_answer"],
         [AskSeen(kind="reaches_people", source="mcp", state="expired", decision=None)]),
    # The call acts on the window's answer to the ask the tab's hook opened, and opens none of its own.
    _run("tab_window_allow", [PR], [ALLOWED.model_copy(update={"source": "hook"})], pushes=1, pushed=["alpha"], posts=1),
)}


def test_every_case_ran_at_the_base_and_none_pushed_there():
    assert [run.case for run in BASE.runs] == list(CASES)
    assert all((run.pushes, run.pushed, run.posts) == (0, [], 0) for run in BASE.runs)
    assert set(HEAD) | set(FREE) == set(CASES)


@pytest.mark.parametrize("case", list(CASES))
async def test_each_case_against_the_base(world, monkeypatch, case):
    head = await run_case(world, case, monkeypatch)
    base = BASE.case(case)
    print(f"{case}: base {base.model_dump(exclude={'case'})}\n{case}: head {head.model_dump(exclude={'case'})}")
    if case in FREE:
        assert head == base
    else:
        assert head == HEAD[case]
        calls = len(head.results)
        allows = sum(ask.decision == "allow_once" and ask.state == "answered" for ask in head.asks)
        # Exactly one ask per call, unless the tool refused the call before any ask.
        assert len(head.asks) in (calls, 0)
        assert head.pushes <= allows
