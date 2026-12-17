"""Both ways for a ``pr_create_draft`` call whose fields don't fit the tool (both_ways_draft_pr_fields.py). The base runs
come from the fixture below, which the same module captured in an export of bdfbdd466, the factory-m0 commit this
branch starts from. The head runs here.

The numbers, over 13 cases:

- Catches: 7 must-hold cases. In the four Claude Code tab cases, the base's hook gave no decision and left the call's
  ask in the Terminal, where it stayed open after the agent's retry opened the card. The head's hook denies the call
  with a refusal that names the field, opens no ask, and the retry's card is the only one. A Codex tab's hook gave no
  decision at the base, so Codex's own prompt asked; the head denies it the same way. A call no hook sees got a bare
  invalid_argument at the base, and the head names the field.
- New flags: 0. The 6 free cases leave the base's hook decision, cards, results and pushes: a well-formed call in each
  of the three paths, one with no merge_after, a misnamed call on a Claude Code release the Inbox doesn't answer, and a
  misnamed call from an agent the tool refuses.
"""

from pathlib import Path

import pytest

from tests.factory import draft_pr_world
from tests.factory.both_ways_draft_pr_fields import CASES, FREE, CaseRun, FieldRuns, Step, run_case

world = draft_pr_world.world

BASE_COMMIT = "bdfbdd466922a035c1d79b64746661794092e040"
BASE = FieldRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "draft_pr_fields_both_ways_bdfbdd466.json").read_text(encoding="utf-8"),
)
TAKES = " pr_create_draft takes repo, head, base, title, body and merge_after (optional)."
PR = "acme/alpha#100 draft"
CARD = "reaches_people open inbox+tab"
TERMINAL = "reaches_people open tab"
MISNAMED = f"invalid_argument: head is missing; no field branch (use head).{TAKES}"


def _denied_then_card(message: str) -> list[Step]:
    return [Step(hook="deny", message=message, asks=[]), Step(hook="held", asks=[CARD])]


HEAD = {run.case: run for run in (
    CaseRun(case="claude_branch_for_head", steps=_denied_then_card(MISNAMED), result=PR, pushes=1),
    CaseRun(case="claude_missing_title", steps=_denied_then_card(f"invalid_argument: title is missing.{TAKES}"),
            result=PR, pushes=1),
    CaseRun(case="claude_extra_field", steps=_denied_then_card(f"invalid_argument: no field draft.{TAKES}"),
            result=PR, pushes=1),
    CaseRun(case="claude_title_too_long", steps=_denied_then_card(
        f"invalid_argument: title: String should have at most 256 characters.{TAKES}"), result=PR, pushes=1),
    CaseRun(case="codex_branch_for_head", steps=[Step(hook="deny", message=MISNAMED, asks=[])]),
    CaseRun(case="engine_branch_for_head", steps=[], result=MISNAMED),
    CaseRun(case="engine_missing_body", steps=[], result=f"invalid_argument: body is missing.{TAKES}"),
)}
CLAUDE_TAB = [case for case in HEAD if case.startswith("claude_")]


def test_every_case_ran_at_the_base():
    assert BASE.commit == BASE_COMMIT
    assert [run.case for run in BASE.runs] == list(CASES)
    assert set(HEAD) | set(FREE) == set(CASES) and not set(HEAD) & set(FREE)


def test_the_numbers_the_docstring_gives():
    assert (len(CASES), len(HEAD), len(FREE)) == (13, 7, 6)
    # At the base, each Claude Code tab case left the call's ask in the Terminal, still open beside the retry's card.
    for case in CLAUDE_TAB:
        first, retry = BASE.case(case).steps
        assert (first.hook, first.asks, retry.asks) == ("none", [TERMINAL], [TERMINAL, CARD])
    assert BASE.case("codex_branch_for_head").steps == [Step(hook="none", asks=[])]
    assert [BASE.case(case).result for case in ("engine_branch_for_head", "engine_missing_body")] == [
        "invalid_argument", "invalid_argument",
    ]
    # At the head, no must-hold case opens a Terminal ask, and each refusal names a field the tool takes.
    assert all(TERMINAL not in step.asks for run in HEAD.values() for step in run.steps)
    assert all(TAKES in (run.steps[0].message if run.steps else run.result) for run in HEAD.values())


@pytest.mark.parametrize("case", list(CASES))
async def test_each_case_against_the_base(world, case):
    head = await run_case(world, case)
    base = BASE.case(case)
    print(f"{case}: base {base.model_dump(exclude={'case'})}\n{case}: head {head.model_dump(exclude={'case'})}")
    assert head == (base if case in FREE else HEAD[case])
