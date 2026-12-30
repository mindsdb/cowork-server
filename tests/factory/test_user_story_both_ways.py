"""Both ways for the User story's and the Findings' refusals: what each case did at c1a184744, beside what the head
does (both_ways_user_story.py).

The base column comes from ``BASE_FIXTURE``, which the same module captured in an export of c1a184744, the factory-m0
commit the branch started from. There every agent of the flow appended to the work item's description with
``work_item_note_append``, and Plan's sign-off appended its draft below the user's text. The bar:

- Must work: each case is ``done``, on its first call or click. ``WRONG`` lists the cases that aren't, and
  ``SECOND_CALL`` the ones that one refusal stopped on their way.
- Must be refused: each case is ``refused`` with words that say why, and what the refusal tells its reader to do next
  works. ``BARE`` lists the calls whose refusal is a code alone.
- Changed: every case whose result differs from the base's is in ``CHANGED`` with its reason, and no other case
  differs.

The cases are written for this table, since no measured rates of these calls exist, so a count weighs each case the
same. Codex · MindsHub isn't in it: its go needs a Code service, and its agents call the same tools as a Codex tab's.

A head column captured beside the base's holds this run to its results too (``HEAD_COLUMNS``).
"""

from pathlib import Path
from typing import NamedTuple

import pytest

from tests.factory.both_ways_user_story import (  # noqa: F401 - the last four are fixtures
    CASES,
    CELLS,
    NOT_OFFERED,
    Case,
    Outcome,
    Outcomes,
    Result,
    api,
    caller,
    desk_of,
    linear_project,
)

FIXTURES = Path(__file__).parent / "fixtures"
BASE_COMMIT = "c1a184744a110c7afb9f69126d52ec9e3ea56cb5"
BASE_FIXTURE = FIXTURES / f"user_story_both_ways_{BASE_COMMIT[:9]}.json"
BASE = Outcomes.model_validate_json(BASE_FIXTURE.read_text(encoding="utf-8"))
#: The columns captured at a commit of the head, if any.
HEAD_COLUMNS = [Outcomes.model_validate_json(path.read_text(encoding="utf-8"))
                for path in sorted(FIXTURES.glob("user_story_both_ways_*.json")) if path != BASE_FIXTURE]


class Changed(NamedTuple):
    """A case's result at the base and at the head, and why they differ."""

    base: Result
    head: Result
    why: str


_SECOND_COPY = "the base appended a second State or checkbox below the plan, and the first one stayed as it was"
_ANY_AGENT = "the base let every agent of the flow append to the story"

CHANGED: dict[str, Changed] = {
    **{case: Changed("elsewhere", "done", _SECOND_COPY) for case in (
        "state_set", "criterion_checked", "criterion_unchecked", "state_on_a_story_the_user_rewrote",
        "checkboxes_as_linear_saves_them", "state_with_a_code_block_in_a_list", "state_replaced_after_a_code_block",
        "state_of_the_next_stage", "state_by_debug", "state_by_answer", "state_that_names_a_setting",
        "state_with_a_smaller_heading", "state_with_a_heading_in_a_code_block", "state_on_a_long_story",
        "state_by_the_build_that_owns_a_split", "state_after_an_edit_of_the_file", "criterion_that_begins_another",
        "criterion_quoted_as_it_reads", "agent_resumed_after_a_restart",
    )},
    "state_that_names_a_tokens_lifetime": Changed(
        "elsewhere", "refused", "a setting whose name holds TOKEN reads as a credential, which the base never checked"),
    "question_added_beside_an_answer": Changed(
        "refused", "done", "a second Needs your word section joins the first, and the base refused the save"),
    "coordinator_adds_before_the_draft": Changed(
        "done", "lost", "the signed plan replaces the page, and the base kept the page above it"),
    "coordinator_adds_after_the_draft": Changed(
        "done", "refused", "the signed plan replaces the page, so the first click shows the change it would replace; the"
                           " base kept the page above the plan"),
    "ticket_created_edited": Changed(
        "elsewhere", "done", "the user's edit on the card is the story's next version too; at the base only Linear"
                             " got it"),
    "stage_agent_adds_notes": Changed("done", "refused", _ANY_AGENT),
    "heading_inside_state": Changed("done", "refused", _ANY_AGENT),
    "criterion_unknown": Changed("done", "refused", "the base took any line, so it added a criterion nobody signed"),
    "criterion_ambiguous": Changed("done", "refused", "the base took any line, so it added a checkbox nobody signed"),
    "credential_in_state": Changed("done", "refused", "the base's append never checked for a credential"),
    "state_too_long": Changed("done", "refused", "the base's append took any length"),
    "plan_updates_state": Changed("done", "refused", _ANY_AGENT),
    "build_part_updates_state": Changed("done", "refused", _ANY_AGENT),
    "earlier_attempt_updates_state": Changed("done", "refused", _ANY_AGENT),
    "window_save_older_than_the_signed_plan": Changed(
        "lost", "refused", "the base saved the older text over the signed plan"),
    "ticket_whose_story_moved": Changed(
        "lost", "refused", "the base created the ticket from the text its card opened with, without the user's edit"),
    **{case: Changed("done", "refused", "the signed plan replaces the page, so the first click shows the edit it would"
                                        " replace; the base kept the edit above the plan")
       for case in ("sign_off_over_an_edit", "sign_off_over_an_edit_after_a_restart",
                    "sign_off_over_an_edit_of_the_file")},
}

#: The cases that must work and don't, with what the person sees.
WRONG: dict[str, str] = {
    "state_that_names_a_tokens_lifetime":
        "`SYNC_TOKEN_TTL=600` is refused as credential-shaped text. The agent saves the State once it words the line"
        " without a value after the name.",
    "coordinator_adds_before_the_draft":
        "The line the user asked the coordinator to add stays only in an older version, which the sign-off's card names.",
    "coordinator_adds_after_the_draft":
        "The same, when Plan's draft already waited and Plan never saw the line. The first Sign off is refused, and the"
        " card then names the version.",
}
#: The cases that work after one refusal, with the words it holds.
SECOND_CALL: dict[str, str] = {}
#: The calls whose refusal is a code alone.
BARE = {"another_work_items_story": "invalid_argument"}


def _cell(outcome: Outcome) -> tuple[str, str | None]:
    return outcome.case, outcome.harness


BY_CELL = {_cell(outcome): outcome for outcome in BASE.outcomes}


def test_the_base_column_holds_every_cell_and_the_labels_name_real_cases():
    assert BASE.commit == BASE_COMMIT
    assert [(case.id, harness if case.by_harness else None) for case, harness, _ in CELLS] == [
        _cell(outcome) for outcome in BASE.outcomes]
    ids = {case.id: case for case in CASES}
    assert len(ids) == len(CASES)
    assert set(CHANGED) | set(WRONG) | set(SECOND_CALL) | set(BARE) <= set(ids)
    assert all(ids[case].must == "work" for case in [*WRONG, *SECOND_CALL])


def _refusals(outcome: Outcome) -> list[str]:
    return [attempt.said for attempt in outcome.attempts if attempt.said is not None]


@pytest.mark.parametrize(("case", "harness"), [pytest.param(case, harness, id=cell) for case, harness, cell in CELLS])
async def test_the_head_against_the_base(desk_of, case: Case, harness):  # noqa: F811
    now = await desk_of(case, harness)
    base = BY_CELL[_cell(now)]
    expected = CHANGED.get(case.id, Changed(base.result, base.result, ""))
    assert (base.result, now.result) == (expected.base, expected.head), now

    if case.must == "work":
        assert (now.result == "done") is (case.id not in WRONG), now
        if now.result == "done":
            assert [said.split(":")[0] for said in _refusals(now)] == (
                [SECOND_CALL[case.id]] if case.id in SECOND_CALL else []), now
    else:
        assert now.result == "refused", now
        bare = [said for said in _refusals(now) if said != NOT_OFFERED and " " not in said]
        assert bare == ([BARE[case.id]] if case.id in BARE else []), now
    if now.result == "refused":
        # The refusal's own advice leads somewhere.
        assert now.way_on_worked is (None if case.way_on is None else True), now

    for column in HEAD_COLUMNS:
        captured, = (outcome for outcome in column.outcomes if _cell(outcome) == _cell(now))
        assert (captured.result, captured.way_on_worked) == (now.result, now.way_on_worked), column.commit
