"""Both ways for a last agent's closing note: what each end of a flow agent left the person at 2b9e9f349, beside what
the head leaves, cell by cell (both_ways_final_note.py).

The base column comes from ``FIXTURE``, which the same module captured in an export of 2b9e9f349, the factory-m0
commit the branch last merged. There every closing note stays an open ask that nothing can answer, and a Review that
skipped its last step's report stays at Sign-off. The bar:

- Must clear: each closing note written after the person's Sign off, or by Answer, leaves no open ask, and the agent
  reads its last step. The agent's end after it opens no ended card, and the same note twice records one.
- Must stay: a hand-off to a next agent keeps its Next agent ask, as Plan's Sign off and Build's and Debug's
  hand-offs open it, an open sign-off keeps waiting, an agent that ends without a hand-off keeps its
  ended card, and a hand-off the person opened by hand keeps waiting for the agent's note.
- New refusals: a Review or PR review note with no Sign off is refused as ``sign_off_required``. At the base that note
  waited in Needs you, so the work looked finished though the person never signed it off. Each is in ``EXPLAINED``.

Every changed cell names its reason in ``EXPLAINED``, every reason there names a changed cell, and every must-stay
cell is as it was. No measured rates exist for these ends, so the counts weigh every cell the same.
"""

from pathlib import Path

from tests.factory.both_ways_final_note import (  # noqa: F401 - api and caller are fixtures
    CellOutcome,
    CellOutcomes,
    api,
    caller,
    run_cells,
)

BASE_COMMIT = "2b9e9f3492a83b8927edf7a8c7061dc244d1ac3a"
FIXTURE = Path(__file__).parent / "fixtures" / f"final_note_both_ways_{BASE_COMMIT[:9]}.json"
BASE = CellOutcomes.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
#: The head column, captured at the pushed commit after the last change to the rule. A later change to the rule
#: captures a new one beside it.
HEAD_COMMIT = "b7f890ab94d02adda81b71c517dead6b25deae71"
HEAD = CellOutcomes.model_validate_json(
    (Path(__file__).parent / "fixtures" / f"final_note_both_ways_{HEAD_COMMIT[:9]}.json").read_text(encoding="utf-8"),
)

CLEARS = "the closing note closes as it opens, so nothing waits in Needs you"
STEP = "Review's last step is Sign-off, where the closing note after Sign off leaves it"
REFUSED = "a note with no Sign off is refused as sign_off_required, so it can't read as finished work"

#: Each changed cell, what the head leaves, and why.
EXPLAINED: dict[str, tuple[CellOutcome, str]] = {
    "Review (feature): Sign off, Ask for reviews, closing note": (
        CellOutcome(cell="", result="ok", open=[], agent_step="sign_off", ended_card=False), f"{CLEARS}; {STEP}, and the report of its old last step is refused"),
    "Review (small fix): Sign off, closing note with no Ask for reviews report": (
        CellOutcome(cell="", result="ok", open=[], agent_step="sign_off", ended_card=False), f"{CLEARS}; {STEP}"),
    "PR review: Sign off, Post, closing note": (
        CellOutcome(cell="", result="ok", open=[], agent_step="post", ended_card=False), CLEARS),
    "Answer (General): closing note": (
        CellOutcome(cell="", result="ok", open=[], agent_step="answer", ended_card=False), CLEARS),
    "Review: closing note, then End agent": (
        CellOutcome(cell="", result="ok", open=[], agent_step="sign_off", ended_card=False),
        f"{CLEARS}; {STEP}; the end after it still opens no ended card"),
    "Review: the person hands off by hand, then the note": (
        CellOutcome(cell="", result="ok", open=[], agent_step="sign_off", ended_card=False),
        f"the note fills the person's hand-off and closes it; {STEP}"),
    "Review: the same closing note twice": (
        CellOutcome(cell="", result="ok", open=[], agent_step="sign_off", ended_card=False),
        f"{CLEARS}; {STEP}; the retry returns the note on record"),
    "Review: closing note with no sign-off": (
        CellOutcome(cell="", result="sign_off_required", open=[], agent_step=None, ended_card=False), REFUSED),
    "Review: closing note after Send back": (
        CellOutcome(cell="", result="sign_off_required", open=[], agent_step="sign_off", ended_card=False), REFUSED),
    "PR review: closing note with no sign-off": (
        CellOutcome(cell="", result="sign_off_required", open=[], agent_step=None, ended_card=False), REFUSED),
}

MUST_STAY = (
    "Build hands off to Review", "Debug hands off to Review", "Build ends without a hand-off",
    "Review: the person hands off by hand before the note", "Build's sign-off waits for the person",
    "Plan signed off offers Build",
)


async def test_the_head_against_the_base(caller, factory_work_item_project, api):
    head = await run_cells(caller, factory_work_item_project, api)
    base = {outcome.cell: outcome for outcome in BASE.outcomes}
    assert [outcome.cell for outcome in head] == list(base)
    assert head == HEAD.outcomes, "the rule changed since the recorded head column: capture it again at the new commit"
    changed = {outcome.cell for outcome in head if outcome != base[outcome.cell]}
    assert changed == set(EXPLAINED)
    for outcome in head:
        if outcome.cell in EXPLAINED:
            expected, _ = EXPLAINED[outcome.cell]
            assert outcome == expected.model_copy(update={"cell": outcome.cell})
    assert not changed & set(MUST_STAY)
    # The head leaves no closing note open anywhere, and the base left one in every note cell.
    assert not any("/final/" in ask for outcome in head if outcome.cell not in MUST_STAY for ask in outcome.open)
    assert all(any("/final/" in ask for ask in base[cell].open) for cell in EXPLAINED)
