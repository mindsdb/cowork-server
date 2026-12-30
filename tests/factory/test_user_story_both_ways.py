"""Both ways for the User story's and the Findings' refusals: what each case did at c1a184744, beside what the head
does (both_ways_user_story.py).

The base column comes from ``BASE_FIXTURE``, which the same module captured in an export of c1a184744, the factory-m0
commit the branch started from. There every agent of the flow appended to the work item's description with
``work_item_note_append``, and Plan's sign-off appended its draft below the user's text. The bar:

- Must work: each case is ``done`` with no refusal on the way.
- Must be refused: each case is ``refused``.
- Must say why: either will do.
- ``WRONG`` lists the cases that miss that bar, with what the person sees. ``REPLACED`` lists the sign-offs whose plan
  takes other text off the page, which is what a sign-off does here: the signed plan becomes the whole User story.
- ``FAULTS`` lists the cases where the head loses a text that the base kept, and no rule says that it should. Each is a
  strict expected failure, so it shows in every run, and the fix takes it off the list.
- Each refusal says why. ``SAYS`` holds words that some of them must name, and ``BARE`` the calls whose refusal is a
  code alone. What a refusal tells its reader to do next works.
- A text that a save passes over, or that a sign-off replaces, is in a version that the answer or the card names
  (``NAMED``).
- Changed: every case whose result differs from the base's is in ``CHANGED`` with its reason, or in ``FAULTS``, and no
  other case differs.

The cases are written for this table, since no measured rates of these calls exist, so a count weighs each case the
same.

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
    Must,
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

#: The results that each label allows.
ALLOWED: dict[Must, set[Result]] = {"work": {"done"}, "refuse": {"refused"}, "say why": {"done", "refused"}}


class Changed(NamedTuple):
    """A case's result at the base and at the head, and why they differ."""

    base: Result
    head: Result
    why: str


_SECOND_CHECKBOX = "the base appended a ticked copy of the criterion, and the plan's own checkbox stayed as it was"
_SECOND_STATE = "the base appended a second State with text, and the first one stayed as it was"
_ANY_AGENT = "the base let every agent of the flow append to the story"
_CREDENTIAL = "text after a name such as token reads as a credential, which the base's append never checked"
_WHOLE_STORY = "the signed plan becomes the whole User story, and the base kept the user's text above it"
_CARD_FIRST = ("the signed plan replaces the page, so the first click shows the change it would replace; the base kept"
               " the page above the plan")

#: The sign-offs after which each text the case follows is in an older version alone, and the plan is the page.
REPLACED = ("sign_off_with_no_edit", "sign_off_on_a_card_that_shows_the_edit", "sign_off_with_stop_here",
            "sign_off_of_a_second_draft", "sign_off_of_a_revised_plan", "coordinator_adds_before_the_draft")

CHANGED: dict[str, Changed] = {
    **{case: Changed("elsewhere", "done", _SECOND_CHECKBOX) for case in (
        "criterion_checked", "state_and_a_wrapped_criterion", "criterion_unchecked", "checkboxes_as_linear_saves_them",
        "state_by_debug", "state_on_a_long_story", "criterion_that_begins_another", "criterion_quoted_as_it_reads",
        "criterion_with_its_checkbox", "criterion_with_straight_quotes", "criterion_without_bold",
        "criterion_cut_with_dots", "criterion_in_lower_case", "coordinator_adds_a_criterion",
        "coordinator_adds_a_criterion_with_a_heading", "user_criterion_under_state_checked",
    )},
    **{case: Changed("elsewhere", "done", _SECOND_STATE) for case in (
        "state_replaced_after_a_code_block", "state_of_the_next_stage",
    )},
    **{case: Changed("elsewhere", "done", f"{_SECOND_CHECKBOX}, and so did its State section") for case in (
        "state_on_a_story_the_user_rewrote", "level_three_headings",
    )},
    "state_with_a_code_block_in_a_list": Changed(
        "elsewhere", "done", "the base's append closed the code block a second time, with a stray line of backticks"),
    **{case: Changed("done", "refused", _CREDENTIAL) for case in (
        "state_that_names_a_tokens_lifetime", "state_that_waits_on_a_token", "coordinator_notes_that_name_a_token",
    )},
    "state_with_a_rule": Changed(
        "done", "refused", "the line above the rule reads as a heading, which would end the State section"),
    "state_on_a_done_item": Changed("done", "refused", "the story of a closed work item takes no update"),
    "criteria_without_boxes": Changed(
        "elsewhere", "refused", "the story has no checkbox to tick, where the base appended one, and a call is all or"
                                " nothing"),
    "state_beside_a_criterion_in_other_words": Changed(
        "elsewhere", "refused", "no checkbox has those words, where the base appended one, and a call is all or"
                                " nothing"),
    "question_under_a_used_key": Changed(
        "elsewhere", "refused", "the base saved the question under a key whose first question alone the user is asked"),
    "question_added_beside_an_answer": Changed(
        "refused", "done", "a second Needs your word section joins the first, and the base refused the save"),
    **{case: Changed("done", "lost", _WHOLE_STORY) for case in REPLACED},
    "ticket_created_edited": Changed(
        "elsewhere", "done", "the user's edit on the card is the story's next version too; at the base only Linear"
                             " got it"),
    **{case: Changed("done", "refused", _ANY_AGENT) for case in (
        "stage_agent_adds_notes", "stage_agent_adds_what_the_user_asked", "heading_inside_state", "plan_updates_state",
        "build_part_updates_state", "earlier_attempt_updates_state", "state_after_the_next_stage_started",
    )},
    **{case: Changed("done", "refused", "the base took any line, so it added a criterion that nobody signed off")
       for case in ("criterion_unknown", "criterion_ambiguous", "criterion_cut_to_fit_two")},
    **{case: Changed("done", "refused", "the base appended a ticked copy of the criterion as it read before the user's edit")
       for case in ("criterion_the_user_made_stricter", "criterion_the_user_added_a_sentence_to")},
    "credential_in_state": Changed("done", "refused", "the base's append never checked for a credential"),
    "state_too_long": Changed("done", "refused", "the base's append took any length"),
    "window_save_older_than_the_signed_plan": Changed(
        "lost", "refused", "the base saved the older text over the signed plan"),
    "ticket_whose_story_moved": Changed(
        "lost", "refused", "the base created the ticket from the text its card opened with, without the user's edit"),
    **{case: Changed("done", "refused", _CARD_FIRST) for case in (
        "coordinator_adds_after_the_draft", "sign_off_over_an_edit", "sign_off_over_an_edit_after_a_restart",
        "sign_off_over_an_edit_of_the_file",
    )},
}

_REWORDED = " is refused as credential-shaped text. Once the line is worded without a value after the name, it saves."
_RETYPED = ("The whole save is refused at both commits, since Plan's section isn't as it was. It saves once the agent"
            " sends that section as it read it.")

#: The cases that miss their label's bar, with what the person sees.
WRONG: dict[str, str] = {
    "state_that_names_a_tokens_lifetime": f"`SYNC_TOKEN_TTL=600`{_REWORDED}",
    "state_that_waits_on_a_token": f'"Waiting on the token: the user makes it in Linear."{_REWORDED}',
    "coordinator_notes_that_name_a_token": f'"Auth token: the user makes it in Linear, so ask first."{_REWORDED}',
    "criteria_without_boxes":
        "State isn't saved either, since the call also ticks a criterion that has no checkbox. Sent alone, it saves.",
    "window_save_from_an_editor_older_than_state":
        "Build's State and its check are in an older version alone, at both commits. The save's answer names it.",
    "findings_without_trailing_spaces": _RETYPED,
    "findings_with_plain_quotes": _RETYPED,
}
#: The cases where the head loses a text that the base kept, with what the person sees. There is none now.
FAULTS: dict[str, str] = {}

_KEEP_PLAN = "Keep ## Plan as it is and write only under ## Build."
#: Words that every refusal of a case holds, where they decide what its reader does next.
SAYS: dict[str, str] = {
    "state_that_names_a_tokens_lifetime": "State, line 1: credential-shaped text after `SYNC_TOKEN_TTL`",
    "state_that_waits_on_a_token": "State, line 1: credential-shaped text after `token`",
    "coordinator_notes_that_name_a_token": "The notes, line 1: credential-shaped text after `token`",
    "state_with_a_rule": 'State holds a line of text right above "---"',
    "state_on_a_done_item": "The work item is done",
    "criteria_without_boxes": "Send state alone",
    "state_beside_a_criterion_in_other_words": "State wasn't saved either.",
    "question_under_a_used_key": "Give each question a key of its own",
    "question_under_a_used_key_in_a_second_section": "Give each question a key of its own",
    "criterion_the_user_made_stricter": "It shows the error in the run's log and in the window.",
    "criterion_the_user_added_a_sentence_to": "It shows the error in the run's log. It names the file too.",
    "stage_agent_adds_what_the_user_asked": "tell them to type it on the page or to ask the coordinator.",
    "stage_agent_adds_notes": "Record anything else in your section of the Findings",
    "state_after_the_next_stage_started": "Record your work in your section of the Findings",
    "stage_changes_another_stages_section": _KEEP_PLAN,
    "findings_that_strike_plans_line": _KEEP_PLAN,
    "findings_without_trailing_spaces": _KEEP_PLAN,
    "findings_with_plain_quotes": _KEEP_PLAN,
}
#: The version that the case's last answer names, or the card of its last Sign off.
NAMED = {
    "window_save_from_an_editor_older_than_state": 3,
    "sign_off_on_a_card_that_shows_the_edit": 2,
    "coordinator_adds_before_the_draft": 2,
    "coordinator_adds_after_the_draft": 2,
    "sign_off_over_an_edit": 2,
    "sign_off_over_an_edit_after_a_restart": 2,
    "sign_off_over_an_edit_of_the_file": 2,
}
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
    assert {*CHANGED, *WRONG, *FAULTS, *SAYS, *NAMED, *BARE} <= set(ids)
    assert not set(FAULTS) & {*CHANGED, *WRONG} and not set(REPLACED) & set(WRONG)


@pytest.mark.parametrize(("case", "harness"), [
    pytest.param(case, harness, id=cell,
                 marks=pytest.mark.xfail(strict=True, reason=FAULTS[case.id]) if case.id in FAULTS else ())
    for case, harness, cell in CELLS
])
async def test_the_head_against_the_base(desk_of, case: Case, harness):  # noqa: F811
    now = await desk_of(case, harness)
    base = BY_CELL[_cell(now)]
    expected = CHANGED.get(case.id, Changed(base.result, base.result, ""))
    assert (base.result, now.result) == (expected.base, expected.head), now
    assert (now.result in ALLOWED[case.must]) is (case.id not in WRONG and case.id not in REPLACED), now

    if case.id in REPLACED:
        assert now.held and all(places == ["an older version"] for places in now.texts.values()), now
    refusals = [attempt.said for attempt in now.attempts if attempt.said not in (None, NOT_OFFERED)]
    if now.result == "refused":
        assert [said for said in refusals if " " not in said] == ([BARE[case.id]] if case.id in BARE else []), now
        assert all(SAYS.get(case.id, "") in said for said in refusals), now
        # The refusal's own advice leads somewhere.
        assert now.way_on_worked is (None if case.way_on is None else True), now
    else:
        assert not refusals, now
    assert (now.way_on or now.attempts)[-1].names == NAMED.get(case.id), now

    for column in HEAD_COLUMNS:
        captured, = (outcome for outcome in column.outcomes if _cell(outcome) == _cell(now))
        assert (captured.result, captured.way_on_worked) == (now.result, now.way_on_worked), column.commit
