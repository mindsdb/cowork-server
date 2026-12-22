"""Both ways for an agent's ``ask_user`` questions (both_ways_held_questions.py). The base runs come from the fixture
below, which the same module captured in an export of 08fd3765f, where a held question's ten minutes run while the
user can't answer it, and a Codex engine agent's question keeps no card. The head runs here.

Must hold (``CAUGHT``): the user can answer a question for ten full minutes once no older ask holds it, and a Codex
engine agent's question that expires or that a crash cuts leaves one kept card.

Must stay free (``FREE``): every other run ends as at the base. A question that nothing holds keeps its ten minutes, a
running clock never restarts, a tab that an older Cowork launched keeps today's clock, an ask that closes in time or
by the user's own End agent or the agent's own cancel leaves no card, and an engine agent's draft PR and Linear
requests keep none.

The numbers, over 24 cases:

- Catches: the base fails the user in all 12 ``CAUGHT`` cases, and the head in none.
- New flags: none in the 12 ``FREE`` cases.
- ``held_for_a_day`` is caught by what its question does within the day. At the limit both commits keep one card.
"""

from pathlib import Path

import pytest

from tests.factory.both_ways_held_questions import CASES, HeldRun, HeldRuns, run_case
from tests.factory.test_launch_go import store  # noqa: F401 - the store world's fixture

BASE_COMMIT = "08fd3765f18f11e1ebacb1ca72f56eabf7f3a361"
BASE = HeldRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / f"held_questions_both_ways_{BASE_COMMIT[:9]}.json").read_text(encoding="utf-8"),
)
KEPT = "question's call: no answer, and it stays in the Inbox"
ANSWERED = ["answer question: open", "question's call: answered"]
FIRST_ANSWERED = ["answer first: open", "first's call: answered"]
HELD_BY_A_QUESTION = [*FIRST_ANSWERED, "question: open, 10 minutes left", "question: open, 2 minutes left", *ANSWERED]
HELD_BY_A_REQUEST = ["draft_pr: expired", "question: open, 10 minutes left", "question: open, 5 minutes left", *ANSWERED]
#: What the head leaves in each case where the base fails the user: the steps, and the kept cards.
CAUGHT: dict[str, tuple[list[str], list[str]]] = {
    "expires_codex_engine": ([KEPT], ["question"]),
    "crash_codex_engine": (["crash", "question: withdrawn"], ["question"]),
    "held_by_a_question_claude_code": (HELD_BY_A_QUESTION, []),
    "held_by_a_question_codex_tab": (HELD_BY_A_QUESTION, []),
    "held_by_a_question_codex_engine": (HELD_BY_A_QUESTION, []),
    # A hosted tab's expired request keeps its own card, as at the base.
    "held_by_an_expiring_request_codex_tab": (HELD_BY_A_REQUEST, ["draft_pr"]),
    "held_by_an_expiring_request_codex_engine": (HELD_BY_A_REQUEST, []),
    "held_for_hours_by_a_sign_off": (
        ["question: open, its time not started", "question: open, 10 minutes left", *ANSWERED], []),
    "released_and_left": ([*FIRST_ANSWERED, KEPT], ["question"]),
    "held_for_a_day": (
        ["question: open, its time not started", KEPT, "sign_off: open, its time not started"], ["question"]),
    "three_in_line": ([
        *FIRST_ANSWERED, "second: open, 10 minutes left", "third: open, its time not started",
        "answer second: open", "second's call: answered", "third: open, 10 minutes left",
        "answer third: open", "third's call: answered",
    ], []),
    "restart_while_held": (
        ["crash", "retry: open, its time not started", "answer retry: open", "retry's call: answered"], []),
}
FREE = tuple(case for case in CASES if case not in CAUGHT)


def test_the_numbers_the_docstring_gives():
    assert BASE.commit == BASE_COMMIT
    assert [run.case for run in BASE.runs] == list(CASES)
    assert (len(CASES), len(CAUGHT), len(FREE)) == (24, 12, 12)
    assert all(BASE.case(case) != HeldRun(case=case, steps=steps, cards=cards)
               for case, (steps, cards) in CAUGHT.items())


@pytest.mark.parametrize("case", CASES)
async def test_each_case_against_the_base(store, monkeypatch, case):  # noqa: F811
    base = BASE.case(case)
    head = await run_case(store, case, monkeypatch)
    print(f"base {base.model_dump_json()}\nhead {head.model_dump_json()}")
    if case in CAUGHT:
        steps, cards = CAUGHT[case]
        assert head == HeldRun(case=case, steps=steps, cards=cards)
    else:
        assert head == base
