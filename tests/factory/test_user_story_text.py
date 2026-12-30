"""The User story's State section and acceptance checkboxes, changed as text: only the named part changes, and a
refused update changes nothing."""

import time

import pytest

from cowork.factory.user_story import StoryVersion
from cowork.factory.user_story_text import (
    AcceptanceCheck, StoryUpdateRefused, kept_user_text, users_state_lines, with_added_text, with_update,
)

STORY = """# Retry the sync

The sync stops at the first error.

- [ ] Not a criterion

## Acceptance criteria

- [ ] It retries three times.
- [x] It shows the error.

## How to test

- [ ] It retries three times.

## State

Nothing started.
"""


def check(criterion, met=True):
    return AcceptanceCheck(criterion=criterion, met=met)


def refusal(markdown, *, state=None, checks=()):
    with pytest.raises(StoryUpdateRefused) as refused:
        with_update(markdown=markdown, state=state, checks=checks)
    return refused.value


def test_state_replaces_its_own_body_and_nothing_else():
    updated = with_update(markdown=STORY, state="\n\nCode is done. [The PR](https://example.com/1) waits.\n\n", checks=[])
    assert updated == STORY.replace("Nothing started.", "Code is done. [The PR](https://example.com/1) waits.")
    middle = STORY + "\n## Links\n\nA link.\n"
    assert with_update(markdown=middle, state="Code is done.", checks=[]) == middle.replace("Nothing started.", "Code is done.")
    assert with_update(markdown=STORY, state="Nothing started.", checks=[]) == STORY


def by_agent(state, *, signed=False):
    return StoryVersion(markdown=f"# Plan\n\n## State\n\n{state}\n", by_user=False, signed=signed)


def by_user(state):
    return by_agent(state)._replace(by_user=True)


def after(state, *versions):
    """The State section below an agent's update to ``state`` of a page whose history is ``versions``."""
    lines = users_state_lines(versions)
    page = versions[-1].markdown
    updated = with_update(markdown=page, state=state, checks=[], user_lines=lines)
    kept = kept_user_text(markdown=page, state=state, user_lines=lines)
    assert updated.rstrip() == "# Plan\n\n## State\n\n" + "\n\n".join(part for part in (state, kept) if part)
    return kept


SIGNED = by_agent("Nothing started.", signed=True)


@pytest.mark.parametrize(("typed", "kept"), [
    ("Nothing started.\n\nMy note.", "My note."),
    ("My note.\n\nNothing started.\n\nAnother one.", "My note.\n\nAnother one."),
    ("Nothing started.\nMy note\nover two lines.", "My note\nover two lines."),
    ("Nothing started.\n\n  My note.", "My note."),
    ("Nothing started.\n\n---\n\nMy note.", "My note."),
    ("Nothing started.\n\n```sh\npytest -q\n\n# Then\n```\n\nAnd this.", "```sh\npytest -q\n\n# Then\n```\n\nAnd this."),
    ("Nothing started.\n\n```sh\npytest -q", "```sh\npytest -q\n```"),
    ("Nothing started.\n\n- ```sh\n  pytest -q\n  ```\n- Passed", "- ```sh\n  pytest -q\n  ```\n- Passed"),
    ("Nothing started.\n\n    pytest -q\n\n    npm test", "    pytest -q\n\n    npm test"),
    ("Nothing started.\n\n> Quoted\n> twice", "> Quoted\n> twice"),
    ("Nothing started.\n\n<!-- later", "<!-- later\n-->"), ("Nothing started.\n\n<pre>\npytest", "<pre>\npytest\n</pre>"),
    ("Nothing started.\n\n| Region | Runs |\n| --- | --- |\n| us | yes |", "| Region | Runs |\n| --- | --- |\n| us | yes |"),
    ("Nothing started.\n\n#### Mine\n\nA line.", "#### Mine\n\nA line."),
    ("Nothing started.\n\n[1]: https://example.com", "[1]: https://example.com"), ("Nothing started.\n\n👍", "👍"),
    ("Nothing started.\n\n---", None), ("Nothing started.\n\n\n", None), ("", None),
], ids=[
    "a note below", "a note above and one below", "a note right under", "an indented note", "a note below a line of dashes",
    "a code block", "an open code block", "a code block in a list", "an indented code block", "a quote", "an open comment",
    "an open pre", "a table", "a small heading", "a link's address", "an emoji", "a line of dashes", "blank lines", "nothing",
])
def test_what_the_user_types_under_state_stays_whole_below_the_new_text(typed, kept):
    assert after("Built.", SIGNED, by_user(typed)) == kept
    if kept is not None:
        # Every later update keeps it again, and nothing of an earlier State with it.
        assert after("Shipped.", SIGNED, by_user(typed), by_agent(f"Built.\n\n{kept}")) == kept


def test_the_users_line_takes_the_list_item_the_quote_or_the_code_block_around_it():
    listed = "- The PR waits.\n- Which region?\n  - us-east-1\n\n1. Ran\n2. Passed"
    versions = (SIGNED, by_agent(listed.replace("\n  - us-east-1", "")), by_user(listed))
    assert after("Built.", *versions) == "- Which region?\n  - us-east-1"
    fenced = by_agent("```sh\npytest\n```\n\n> A finding")
    assert after("Built.", SIGNED, fenced, by_user("```sh\npytest\nnpm test\n```\n\n> A finding\n> Fixed?")) == (
        "```sh\npytest\nnpm test\n```\n\n> A finding\n> Fixed?")


def test_state_text_that_repeats_the_users_line_holds_it_once():
    typed = by_user("Nothing started.\n\nUse the old command.\n\nAnd test it.")
    assert after("Built.\n\nUse the old command.", SIGNED, typed) == "And test it."
    # The line is still the user's, so an update that leaves it out keeps it.
    repeated = by_agent("Built.\n\nUse the old command.\n\nAnd test it.")
    assert after("Shipped.", SIGNED, typed, repeated) == "Use the old command.\n\nAnd test it."


def test_a_line_that_an_agent_wrote_first_is_the_agents_whoever_saves_it_again():
    built = by_agent("Built.")
    assert after("Shipped.", SIGNED, built, by_user("Nothing started.\n\nBuilt.")) is None
    # A mark on a line of its own is nobody's text, so the user's fence never makes an agent's block theirs.
    typed, later = by_user("Built.\n\n```\nmine\n```"), by_agent("Built.\n\n```\npytest\n```\n\n```\nmine\n```")
    assert after("Shipped.", SIGNED, built, typed, later) == "```\nmine\n```"
    # The signed plan's State is Plan's text, the user's earlier words in it included.
    assert after("Built.", by_user("From my request."), by_agent("From my request.", signed=True)) is None
    # A line the user took off is nobody's, so an agent that writes it later owns it.
    assert after("Built.", SIGNED, by_user("Retry it."), by_user("Nothing started."), by_agent("Retry it.")) is None


def test_a_long_line_of_marks_is_read_at_once():
    long = "- " * 100_000 + "mine"
    started = time.perf_counter()
    assert users_state_lines([SIGNED, by_user(long)]) == {long}
    assert time.perf_counter() - started < 5


def test_the_users_text_keeps_the_pages_line_ends_and_its_place_above_the_next_section():
    page = "# Plan\r\n\r\n## State\r\n\r\nOld.\r\n\r\nMine\r\nand mine.\r\n\r\n## Links\r\n"
    assert with_update(markdown=page, state="New.", checks=[], user_lines={"Mine", "and mine."}) == page.replace("Old.", "New.")
    assert kept_user_text(markdown=page, state=None, user_lines={"Mine", "and mine."}) == "Mine\nand mine."
    assert kept_user_text(markdown="# Plan\n", state=None, user_lines={"Mine"}) is None


@pytest.mark.parametrize("bullet", ["-", "*", "+", "1.", "2)", "  -", "\t*"])
def test_a_check_changes_one_character_whatever_marks_the_list(bullet):
    page = f"## Acceptance criteria\n\n{bullet} [ ] It retries.\n{bullet} [X] It shows the error.\n"
    assert with_update(markdown=page, state=None, checks=[check("It retries.")]) == page.replace("[ ]", "[x]")
    assert with_update(markdown=page, state=None, checks=[check("It shows the error.", False)]) == page.replace("[X]", "[ ]")
    # A checkbox that already says so keeps its own mark, so the page is unchanged.
    assert with_update(markdown=page, state=None, checks=[check("It shows the error."), check("It retries.", False)]) == page


def test_only_the_acceptance_criteria_are_checked():
    updated = with_update(markdown=STORY, state=None, checks=[check("It retries three times.")])
    assert updated == STORY.replace("- [ ] It retries", "- [x] It retries", 1)
    refused = refusal(STORY, checks=[check("Not a criterion")])
    assert str(refused) == "criterion_not_found"
    assert '"It retries three times."; "It shows the error."' in refused.hint
    fenced = "## Acceptance criteria\n\n```\n- [ ] An example\n```\n\n- [ ] The real one\n"
    assert str(refusal(fenced, checks=[check("An example")])) == "criterion_not_found"


def test_a_check_matches_the_whole_text_first_and_else_one_beginning():
    page = "## Acceptance criteria\n\n- [ ] It retries\n- [ ] It retries   three times, then\n  shows the error\n- [ ] It logs\n"
    assert with_update(markdown=page, state=None, checks=[check("It retries")]) == page.replace("[ ]", "[x]", 1)
    for text in ("It retries three times, then shows the error", " It  retries three", "It retries three times, then"):
        assert with_update(markdown=page, state=None, checks=[check(text)]) == page.replace(
            "[ ] It retries   three", "[x] It retries   three")
    refused = refusal(page, checks=[check("It")])
    assert str(refused) == "criterion_ambiguous" and '"It retries three times, then shows the error"' in refused.hint
    assert str(refusal(page, checks=[check("retries")])) == "criterion_not_found"
    assert str(refusal(page, checks=[check("  ")])) == "criterion_not_found"


def test_criteria_that_read_the_same_are_never_guessed():
    page = "## Acceptance criteria\n\n- [ ] It works\n- [ ] It works\n"
    refused = refusal(page, checks=[check("It works")])
    assert str(refused) == "criterion_ambiguous" and refused.hint.startswith('2 acceptance checkboxes match "It works"')


@pytest.mark.parametrize(("written", "sent"), [
    ("It retries three times.", "- [ ] It retries three times."), ("It retries three times.", "* [x] It retries three times"),
    ("It retries three times.", "2. It retries three times."), ("It retries three times.", "It retries three times"),
    ("It retries three times", "It retries three times."), ("It retries three times.", "it retries THREE times."),
    ("It's “done” – at last.", "It's \"done\" - at last."), ("It's \"done\" -- at last.", "It’s “done” — at last."),
    ("Run `sync --all` **twice**.", "Run sync --all twice."), ("Run sync --all twice.", "Run `sync --all` *twice*."),
    ("It retries three times.", "It retries three..."), ("It retries three times.", "It retries **three**…"),
    ("It retries three times.", "It retries three times..."), ("- [ ] It retries.", "It retries."), ("Straße", "STRASSE"),
], ids=[
    "a copied checkbox", "a copied ticked one", "a copied number", "no full stop", "a full stop", "case",
    "straight marks", "curly marks", "marks left out", "marks added", "three dots", "an ellipsis", "dots after it all",
    "a box twice on the page", "a folded letter",
])
def test_a_criterion_is_found_when_only_its_marks_differ(written, sent):
    page = f"## Acceptance criteria\n\n- [ ] {written}\n- [ ] Another one\n"
    assert with_update(markdown=page, state=None, checks=[check(sent)]) == page.replace("- [ ] ", "- [x] ", 1)


def test_a_criterion_whose_marks_differ_is_never_guessed():
    page = "## Acceptance criteria\n\n- [ ] It works.\n- [ ] It works offline\n- [ ] `It` logs\n- [ ] *It* logs\n"
    # The whole text wins over a beginning, with its marks and without them.
    for sent in ("It works", "it works", "- [ ] It works"):
        assert with_update(markdown=page, state=None, checks=[check(sent)]) == page.replace("[ ]", "[x]", 1)
    for sent in ("It works...", "It logs", "it"):
        assert str(refusal(page, checks=[check(sent)])) == "criterion_ambiguous"
    for sent in ("...", "- [ ]", "**", "It fails", "works"):
        assert str(refusal(page, checks=[check(sent)])) == "criterion_not_found"


def test_a_refused_check_says_that_state_was_not_saved_either():
    for page, checks in ((STORY, [check("It sings.")]), (STORY, [check("It")]), ("# Plan\n", [check("It sings.")])):
        assert refusal(page, checks=checks).hint.endswith("Nothing changed.")
        assert refusal(page, state="Done.", checks=checks).hint.endswith("Nothing changed. State wasn't saved either.")


def test_one_refused_check_refuses_the_whole_update():
    refused = refusal(STORY, state="Code is done.", checks=[check("It retries three times."), check("It sings.")])
    assert str(refused) == "criterion_not_found"
    refused = refusal(STORY, checks=[check("It retries three times."), check("It retries", False)])
    assert str(refused) == "invalid_argument" and "disagree" in refused.hint
    assert str(refusal(STORY, state="## Done", checks=[check("It retries three times.")])) == "invalid_argument"


@pytest.mark.parametrize("fold", [">>> The full plan", "+++ The full plan", "<details>", "  <DETAILS open>"])
def test_state_ends_at_a_fold_so_what_the_fold_holds_stays(fold):
    page = f"{STORY}\n{fold}\n\nSix steps.\n"
    assert with_update(markdown=page, state="Done.", checks=[]) == page.replace("Nothing started.", "Done.")
    # A fold in a fenced example is State's own text.
    example = f"{STORY}\n```\n{fold}\n```\n\n## Links\n"
    assert with_update(markdown=example, state="Done.", checks=[]) == f"{STORY}\n## Links\n".replace("Nothing started.", "Done.")


@pytest.mark.parametrize("heading", ["# Notes", "## Notes", "Notes\n=====", "Notes\n---"])
def test_state_ends_at_the_next_heading_however_it_is_written(heading):
    page = f"{STORY}\n{heading}\n\nThe user's own notes.\n"
    assert with_update(markdown=page, state="Done.", checks=[]) == page.replace("Nothing started.", "Done.")
    assert with_update(markdown=page, state="### Now\n\nDone.\n\n---", checks=[]) == page.replace(
        "Nothing started.", "### Now\n\nDone.\n\n---")


@pytest.mark.parametrize("state", [
    "# Done", "Done.\n\n## Next", "Done\n====", "Next\n---", "- One\n\n  ## Next", ">>> More\n\nText", "+++ More", "<details>\nText",
    "---\n# Done\n---",
])
def test_state_takes_no_heading_and_no_fold(state):
    refused = refusal(STORY, state=state)
    assert str(refused) == "invalid_argument" and refused.hint.startswith("State holds a ")


@pytest.mark.parametrize("heading", ["# State", "## State", "### **State:**", "#### state ##", "State\n---", "\n\n## State"])
def test_states_own_heading_is_dropped(heading):
    assert with_update(markdown=STORY, state=f"{heading}\n\nDone.", checks=[]) == STORY.replace("Nothing started.", "Done.")
    assert kept_user_text(markdown=f"{STORY}\nMine.\n", state=f"{heading}\nMine.", user_lines={"Mine."}) is None
    assert "holds no text" in refusal(STORY, state=heading).hint


def test_only_a_first_heading_that_reads_state_is_dropped():
    for state in ("Done.\n\n## State", "## State of the work\n\nDone.", "## State\n\n## State\n\nDone."):
        assert refusal(STORY, state=state).hint.startswith("State holds a level 1 or 2 heading")
    assert "\nState\n\nDone.\n" in with_update(markdown=STORY, state="State\n\nDone.", checks=[])


@pytest.mark.parametrize("line", ["---", "===", "-"])
def test_text_right_above_a_line_of_dashes_is_refused_with_the_rule_named(line):
    refused = refusal(STORY, state=f"The tests pass.\n{line}\nReview is next.")
    assert refused.agent_text() == (
        f'invalid_argument: State holds a line of text right above "{line}", which Markdown reads as a level'
        f' {1 if line == "===" else 2} heading. Leave a blank line between them.')
    fixed = f"The tests pass.\n\n---\nReview is next."
    assert with_update(markdown=STORY, state=fixed, checks=[]) == STORY.replace("Nothing started.", fixed)


def test_state_may_quote_a_heading_in_a_fence():
    text = "The page starts with:\n\n```\n## Setup\n```"
    assert with_update(markdown=STORY, state=text, checks=[]) == STORY.replace("Nothing started.", text)


@pytest.mark.parametrize(("state", "stored"), [
    ("Output:\n\n```\nok", "Output:\n\n```\nok\n```"), ("~~~~\nok\n", "~~~~\nok\n~~~~"), ("<!-- later", "<!-- later\n-->"),
])
def test_a_fence_or_a_comment_state_leaves_open_is_closed(state, stored):
    page = STORY + "\n## Links\n\nA link.\n"
    updated = with_update(markdown=page, state=state, checks=[])
    assert updated == page.replace("Nothing started.", stored)
    assert with_update(markdown=updated, state="Done.", checks=[]) == page.replace("Nothing started.", "Done.")


#: A page whose State has a fold and two sections below it, which no text above them may take.
FULL_STORY = f"{STORY}\n>>> The full plan\n\nSix steps.\n\n## Links\n\nA link.\n\nMy own notes\n---\n\nKeep this.\n"
LEFT_OPEN = "invalid_argument: A code block or an HTML block is left open"

in_a_list = pytest.mark.parametrize("text", [
    "Built. The run:\n\n- ```sh\n  pytest -q\n  ```\n- 3 passed", "1. ```\n   pytest\n   ```", "- ~~~\n  pytest\n  ~~~",
    "- One\n  - ```\n    pytest\n    ```", "- Ran:\n  ```\n  pytest", "2) ~~~ sh\n   pytest", "- <pre>\n  pytest", "- <!-- later",
    "<pre>\npytest\n</pre>",
], ids=[
    "a bullets line", "a numbered items line", "tildes", "a nested bullets line", "left open in an item",
    "tildes left open in an item", "a pre left open in an item", "a comment left open in an item", "a closed pre",
])


@in_a_list
def test_a_block_that_ends_with_its_list_item_saves_as_sent_and_hides_nothing_below(text):
    updated = with_update(markdown=FULL_STORY, state=text, checks=[])
    assert updated == FULL_STORY.replace("Nothing started.", text)
    assert with_update(markdown=updated, state="Done.", checks=[]) == FULL_STORY.replace("Nothing started.", "Done.")

    added = with_added_text(markdown=FULL_STORY, text=text)
    assert added == FULL_STORY.replace("## State", f"{text}\n\n## State")
    assert with_update(markdown=added, state="Done.", checks=[]) == added.replace("Nothing started.", "Done.")


@pytest.mark.parametrize("text", ["<pre>\npytest", "Ran:\n\n<script>\nrun()", "<![CDATA[\nx"])
def test_a_block_that_no_line_of_coworks_closes_is_refused(text):
    refused = refusal(FULL_STORY, state=text)
    assert refused.agent_text().startswith(LEFT_OPEN) and "put the text in the Findings" in refused.hint
    with pytest.raises(StoryUpdateRefused) as refused:
        with_added_text(markdown=FULL_STORY, text=text)
    assert refused.value.agent_text().startswith(LEFT_OPEN)


def test_a_text_that_would_change_a_heading_outside_it_is_refused_and_names_it():
    # An HTML block runs to the next blank line, so one stands between State and what follows it.
    assert with_update(markdown="## State\nOld.\n## Links\n", state="<div>\nDone.", checks=[]) == (
        "## State\n<div>\nDone.\n\n## Links\n")
    # A list takes in an indented heading below it.
    refused = refusal("## State\n\nOld.\n\n  ## Links\n", state="- Done.")
    assert refused.agent_text() == (
        'invalid_argument: The text would change the heading "## Links", which stands outside it on the page. Start and'
        " end the text with a line of plain text, or put it in the Findings.")
    # At the top of a page, a line of dashes opens front matter, which runs to the page's next such line.
    page = "## State\n\nOld.\n\n---\n\n## Links\n"
    with pytest.raises(StoryUpdateRefused) as refused:
        with_added_text(markdown=page, text="---\nThe user adds this.")
    assert refused.value.agent_text().startswith('invalid_argument: The text would change the heading "## State"')
    # A block the page itself leaves open would hold the State section Cowork adds below it.
    assert refusal("# Plan\n\n<pre>\nSix steps.\n", state="Done.").agent_text().startswith(LEFT_OPEN)


@pytest.mark.parametrize("level", ["#", "##", "###"])
def test_a_section_is_found_at_each_level_and_ends_at_the_next_heading_of_its_own_level(level):
    page = f"{level} Acceptance criteria\n\n- [ ] It retries.\n\n#### Later\n\n- [ ] It logs.\n\n{level} State\n\nOld.\n\n"
    page += f"#### Then\n\nMore of it.\n\n{level} Links\n\nA link.\n"
    updated = with_update(markdown=page, state="Done.", checks=[check("It retries."), check("It logs.")])
    assert updated == page.replace("[ ]", "[x]").replace("Old.\n\n#### Then\n\nMore of it.", "Done.")
    assert with_added_text(markdown=page, text="A line.") == page.replace(f"{level} State", f"A line.\n\n{level} State")


def test_smaller_headings_are_part_of_their_section():
    page = ("## Acceptance criteria\n\n### Must\n\n- [ ] It retries.\n\n### Should\n\n- [ ] It logs.\n\n"
            "## State\n\n### Now\n\nOld.\n\n### Next\n\nMore of it.\n\n## Links\n")
    updated = with_update(markdown=page, state="Done.", checks=[check("It logs.")])
    assert updated == page.replace("[ ] It logs", "[x] It logs").replace("### Now\n\nOld.\n\n### Next\n\nMore of it.", "Done.")


def test_a_smaller_state_heading_ends_at_every_larger_one_and_takes_none():
    page = "## Notes\n\n### State\n\nOld.\n\n## Links\n\nA link.\n"
    assert with_update(markdown=page, state="Done.\n\n#### Next", checks=[]) == page.replace("Old.", "Done.\n\n#### Next")
    refused = refusal(page, state="Done.\n\n### Next")
    assert refused.hint == "State holds a level 1 to 3 heading. Send the section's text without one."
    assert "level 1 or 2 heading" in refusal(STORY, state="## Next").hint
    # A section below State stays, though State's own heading is larger.
    larger = "# State\n\nOld.\n\n## Links\n\nA link.\n"
    assert with_update(markdown=larger, state="Done.", checks=[]) == larger.replace("Old.", "Done.")
    # A level 2 heading is the section, whatever a smaller one of that name above it holds.
    both = "## Design\n\n### State\n\nIt keeps the cursor.\n\n## State\n\nOld.\n"
    assert with_update(markdown=both, state="Done.", checks=[]) == both.replace("Old.", "Done.")


@pytest.mark.parametrize("opened", ["```sh\npytest -q", "~~~\nok", "<!-- later", "<pre>\nok", "Ran:\n\n```"])
@pytest.mark.parametrize("below", ["## Links\n\nA link.\n", "# Links\n", "My links\n---\n", ">>> The plan\n\nSix steps.\n"])
def test_a_block_that_the_pages_state_leaves_open_costs_nothing_below_it(opened, below):
    page = f"# Plan\n\n## State\n\n{opened}\n\n{below}"
    assert with_update(markdown=page, state="Done.", checks=[]) == f"# Plan\n\n## State\n\nDone.\n\n{below}"
    typed = users_state_lines([SIGNED, StoryVersion(markdown=page, by_user=True, signed=False)])
    updated = with_update(markdown=page, state="Done.", checks=[], user_lines=typed)
    assert updated.endswith(f"\n\n{below}")
    assert with_update(markdown=updated, state="Shipped.", checks=[]) == f"# Plan\n\n## State\n\nShipped.\n\n{below}"


def test_a_small_heading_ends_an_open_block_too():
    page = "## State\n\n```sh\npytest -q\n\n### Links\n\n## More\n"
    assert with_update(markdown=page, state="Done.", checks=[]) == "## State\n\nDone.\n\n### Links\n\n## More\n"


def test_a_list_nested_deeper_than_the_parser_reads_costs_nothing_below_it():
    deep = "- " * 30 + "mine"
    page = f"## State\n\n{deep}\n\n## Links\n"
    assert with_update(markdown=page, state="Done.", checks=[]) == "## State\n\nDone.\n\n## Links\n"
    assert kept_user_text(markdown=page, state="Done.", user_lines={deep}) == deep
    assert refusal(page, state=deep).agent_text().startswith(LEFT_OPEN)


def test_a_block_that_the_pages_state_leaves_open_ends_with_the_page_when_no_section_follows():
    page = "## State\n\n```sh\npytest -q\n\n#!/bin/sh\n"
    assert with_update(markdown=page, state="Done.", checks=[]) == "## State\n\nDone.\n"


def test_a_checkbox_below_a_fence_in_a_list_is_found_and_one_in_the_fence_is_not():
    page = "## Acceptance criteria\n\n- ```\n  - [ ] An example\n  ```\n- [ ] The real one\n"
    assert with_update(markdown=page, state=None, checks=[check("The real one")]) == page.replace("[ ] The", "[x] The")
    assert str(refusal(page, checks=[check("An example")])) == "criterion_not_found"


def test_state_drops_hidden_characters_and_refuses_text_that_holds_nothing_else():
    assert "\nDone.\n" in with_update(markdown=STORY, state="Do\u202ene.\x07", checks=[])
    assert "holds no text" in refusal(STORY, state=" \n\u200e\n").hint


@pytest.mark.parametrize(("page", "joined"), [
    ("# Plan\n\nText.", "# Plan\n\nText.\n\n"), ("# Plan\n\nText.\n", "# Plan\n\nText.\n\n"),
    ("# Plan\r\n\r\nText.\r\n", "# Plan\r\n\r\nText.\r\n\r\n"), ("", ""),
    ("# Plan\n\n```\ncode\n", "# Plan\n\n```\ncode\n```\n\n"), ("# Plan\r\n\r\n```\r\ncode", "# Plan\r\n\r\n```\r\ncode\r\n```\r\n\r\n"),
    ("---\nrun: |\n  ```\n---\n\nText.\n", "---\nrun: |\n  ```\n---\n\nText.\n\n"), ("- ```\n  code\n  ```\n", "- ```\n  code\n  ```\n\n"),
    ("# Plan\n\n#### State\n\nOld.\n", "# Plan\n\n#### State\n\nOld.\n\n"),
])
def test_a_plan_with_no_state_section_gets_one_at_its_end(page, joined):
    newline = "\r\n" if "\r\n" in page else "\n"
    updated = with_update(markdown=page, state="Line one.\nLine two.", checks=[])
    assert updated == f"{joined}## State\n\nLine one.\nLine two.\n".replace("\r\n", "\n").replace("\n", newline)
    assert with_update(markdown=updated, state="Line one.\nLine two.", checks=[]) == updated


@pytest.mark.parametrize(("page", "updated"), [
    ("## State", "## State\n\nDone.\n"), ("## State\n", "## State\n\nDone.\n"), ("## State\nOld.", "## State\nDone."),
    ("## State\n\nOld.\n## Links\n", "## State\n\nDone.\n\n## Links\n"), ("## State\nOld.\n>>> Plan\n", "## State\nDone.\n\n>>> Plan\n"),
    ("## State\n\n## Links\n", "## State\n\nDone.\n\n## Links\n"), ("## State\n## Links\n", "## State\n\nDone.\n\n## Links\n"),
    ("## **State** ##\n\nOld.\n", "## **State** ##\n\nDone.\n"), ("State\n---\n\nOld.\n", "State\n---\n\nDone.\n"),
    ("---\ntitle: State\n---\n\n## State\n\nOld.\n", "---\ntitle: State\n---\n\n## State\n\nDone.\n"),
    ("```\n## State\n```\n\n## State\n\nOld.\n", "```\n## State\n```\n\n## State\n\nDone.\n"),
])
def test_an_empty_or_restyled_state_section_is_found(page, updated):
    assert with_update(markdown=page, state="Done.", checks=[]) == updated


@pytest.mark.parametrize("heading", ["## State:", "## **State:** ##", "## State :", "State:\n---"])
def test_a_heading_typed_with_a_colon_is_the_section_it_names(heading):
    page = STORY.replace("## State", heading).replace("## Acceptance criteria", "## Acceptance criteria:")
    updated = with_update(markdown=page, state="Done.", checks=[check("It retries three times.")])
    assert updated == page.replace("Nothing started.", "Done.").replace("- [ ] It retries", "- [x] It retries", 1)
    assert with_added_text(markdown=page, text="A line.") == page.replace(heading, f"A line.\n\n{heading}")
    # Only one colon is dropped, so another name stays another name.
    assert with_update(markdown="## State::\n\nOld.\n", state="Done.", checks=[]).endswith("\n\n## State\n\nDone.\n")


def test_a_page_with_only_a_request_has_no_checkbox_to_tick():
    refused = refusal("Fix the sync.\n\n- [ ] And the clock\n", checks=[check("And the clock")])
    assert str(refused) == "no_acceptance_checkboxes"
    assert "Send state alone" in refused.hint and "your section of the Findings" in refused.hint
    assert str(refusal("## Acceptance criteria\n\nIt works.\n", checks=[check("It works.")])) == "no_acceptance_checkboxes"


def test_text_the_user_changed_is_kept_and_named_in_the_refusal():
    """The user reworded a criterion and wrote around the sections in Linear's spelling, with CRLF line ends."""
    page = (STORY.replace("- [", "* [").replace("It retries three times.", "It retries five times.", 1)
            .replace("## How to test", "My own note.\n\n## How to test").replace("\n", "\r\n"))
    refused = refusal(page, checks=[check("It retries three times.")])
    assert '"It retries five times."' in refused.hint
    updated = with_update(markdown=page, state="One.\n\nTwo.", checks=[check("It retries five")])
    assert updated == page.replace("* [ ] It retries five", "* [x] It retries five").replace(
        "Nothing started.", "One.\r\n\r\nTwo.")


def test_a_refusal_lists_a_bounded_part_of_the_criteria():
    page = "## Acceptance criteria\n\n" + "".join(f"- [ ] Criterion {number} {'x' * 500}\n" for number in range(100))
    hint = refusal(page, checks=[check("y" * 5_000)]).hint
    assert "Criterion 39 " in hint and "Criterion 40 " not in hint and "; and 60 more" in hint and len(hint) < 10_000


@pytest.mark.parametrize(("page", "added"), [
    ("# Plan\n\n## State\n\nOld.\n", "# Plan\n\nA line.\n\n## State\n\nOld.\n"),
    ("# Plan\n## State\n", "# Plan\n\nA line.\n\n## State\n"), ("## State\n", "A line.\n\n## State\n"),
    ("The request", "The request\n\nA line."), ("", "A line."), ("The request\n", "The request\n\nA line."),
])
def test_added_text_goes_before_state_or_at_the_end(page, added):
    assert with_added_text(markdown=page, text="\nA line.") == added


@pytest.mark.parametrize(("text", "closed"), [("```\ncode", "```\ncode\n```"), ("<!-- later", "<!-- later\n-->")])
def test_added_text_that_leaves_a_fence_or_a_comment_open_takes_no_state(text, closed):
    page = with_added_text(markdown="# Plan\n\n## State\n\nOld.\n", text=text)
    assert page == f"# Plan\n\n{closed}\n\n## State\n\nOld.\n"


CRITERIA = "# Plan\n\n## Acceptance criteria\n\n- [ ] It retries.\n- [x] It logs.\n\n## State\n\nOld.\n"


@pytest.mark.parametrize("text", [
    "- [ ] It works offline.", "\n## Acceptance criteria\n\n- [ ] It works offline.\n", "### acceptance criteria:\n- [ ] It works offline.",
    "  - [ ] It works offline.", "Acceptance criteria\n---\n\n- [ ] It works offline.",
])
def test_an_added_criterion_goes_at_the_end_of_the_criteria_where_it_can_be_checked(text):
    added = with_added_text(markdown=CRITERIA, text=text)
    assert added == CRITERIA.replace("It logs.\n", "It logs.\n- [ ] It works offline.\n")
    assert with_update(markdown=added, state=None, checks=[check("It works offline.")]) == added.replace(
        "[ ] It works", "[x] It works")


@pytest.mark.parametrize(("section", "joined"), [
    ("## Acceptance criteria\n", "## Acceptance criteria\n\n{}\n"),
    ("## Acceptance criteria\n\nNone yet.\n", "## Acceptance criteria\n\nNone yet.\n\n{}\n"),
    ("## Acceptance criteria\n\n- [ ] One\n  over two lines", "## Acceptance criteria\n\n- [ ] One\n  over two lines\n{}\n"),
    ("## Acceptance criteria\n\n- [ ] One\n\n## Links\n", "## Acceptance criteria\n\n- [ ] One\n{}\n\n## Links\n"),
    ("## Acceptance criteria\n- [ ] One\n## Links\n", "## Acceptance criteria\n- [ ] One\n{}\n\n## Links\n"),
    ("## Acceptance criteria\n\n- [ ] One\n\n>>> The plan\n\nSix steps.\n", "## Acceptance criteria\n\n- [ ] One\n{}\n\n>>> The plan\n\nSix steps.\n"),
    ("## Acceptance criteria\n\n### Must\n\n- [ ] One\n\n### Later\n\nTwo.\n", "## Acceptance criteria\n\n### Must\n\n- [ ] One\n\n### Later\n\nTwo.\n\n{}\n"),
    ("## Acceptance criteria\r\n\r\n- [ ] One\r\n\r\n## Links\r\n", "## Acceptance criteria\r\n\r\n- [ ] One\r\n{}\r\n\r\n## Links\r\n"),
], ids=["an empty section", "a sentence", "an item over two lines", "a section below", "no blank line below", "a fold below", "smaller headings", "CRLF"])
def test_added_criteria_join_the_list_or_start_one(section, joined):
    items = "- [ ] It works offline.\n  - With no network.\n- [x] It is fast."
    newline = "\r\n" if "\r\n" in section else "\n"
    assert with_added_text(markdown=section, text=items) == joined.format(items.replace("\n", newline))


@pytest.mark.parametrize("text", [
    "A line.\n\n- [ ] It works offline.", "- [ ] It works offline.\n\nA line.", "- [ ] It works offline.\n- A bullet.",
    "## Offline\n\n- [ ] It works offline.", "## Acceptance criteria\n\nIt works offline.", "## Acceptance criteria",
    "```\n- [ ] It works offline.\n```",
])
def test_text_with_more_than_checkboxes_goes_before_state(text):
    assert with_added_text(markdown=CRITERIA, text=text) == CRITERIA.replace("## State", f"{text}\n\n## State")


def test_added_criteria_go_before_state_on_a_page_that_has_none():
    page = "# Plan\n\n## State\n\nOld.\n"
    for text in ("- [ ] It works offline.", "## Acceptance criteria\n\n- [ ] It works offline."):
        assert with_added_text(markdown=page, text=text) == page.replace("## State", f"{text}\n\n## State")


def test_the_checkboxes_of_every_acceptance_criteria_section_are_read():
    page = CRITERIA + "\n### Acceptance criteria\n\n- [ ] It works offline.\n\n## Acceptance criteria\n\n### Acceptance criteria\n\n- [ ] It is fast.\n"
    updated = with_update(markdown=page, state=None, checks=[check("It works offline."), check("It is fast."), check("It retries.")])
    assert updated == page.replace("[ ]", "[x]")
    assert refusal(page, checks=[check("It sings.")]).hint.count('"It is fast."') == 1
