"""The User story's State section and acceptance checkboxes, changed as text: only the named part changes, and a
refused update changes nothing."""

import time

import pytest

from cowork.factory.user_story import StoryUpdate
from cowork.factory.user_story_text import (
    AcceptanceCheck, StoryUpdateRefused, state_lines, with_added_text, with_update,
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


def after_update(markdown, *, state=None, checks=()):
    """The page after an update, where the whole of its State is an agent's text."""
    return with_update(markdown=markdown, state=state, checks=checks, agent=state_lines(markdown)).markdown


def refusal(markdown, *, state=None, checks=()):
    with pytest.raises(StoryUpdateRefused) as refused:
        after_update(markdown, state=state, checks=checks)
    return refused.value


def test_state_replaces_its_own_body_and_nothing_else():
    updated = after_update(STORY, state="\n\nCode is done. [The PR](https://example.com/1) waits.\n\n")
    assert updated == STORY.replace("Nothing started.", "Code is done. [The PR](https://example.com/1) waits.")
    middle = STORY + "\n## Links\n\nA link.\n"
    assert after_update(middle, state="Code is done.") == middle.replace("Nothing started.", "Code is done.")
    assert after_update(STORY, state="Nothing started.") == STORY


def section(state):
    return f"# Plan\n\n## State\n\n{state}\n"


def after(state, *, typed, agent="Nothing started."):
    """The user's text that an update to ``state`` keeps on a page whose State reads ``typed``, where an agent wrote
    ``agent``. The next update keeps the same."""
    page = section(typed)
    for text in (state, "Shipped."):
        update = with_update(markdown=page, state=text, checks=[], agent=agent.split("\n"))
        shown = section("\n\n".join(part for part in (text, update.kept_user_text) if part))
        assert update.markdown.rstrip("\n") == shown.rstrip("\n")
        # The lines the version counts as the agent's are its text, whatever stands below them.
        page, agent = update.markdown, "\n".join(state_lines(update.markdown)[:update.agent_state_lines])
        assert agent == text
        assert with_update(markdown=page, state=text, checks=[], agent=text.split("\n")) == update
        if text == state:
            kept = update.kept_user_text
    assert update.kept_user_text == kept
    return kept


@pytest.mark.parametrize(("typed", "kept"), [
    ("Nothing started.\n\nMy note.", "My note."),
    ("My note.\n\nNothing started.\n\nAnother one.", "My note.\n\nAnother one."),
    ("Nothing started.\nMy note\nover two lines.", "My note\nover two lines."),
    ("  Nothing started.\t\n\n  My note.", "My note."),
    ("Nothing started.\n\nOne.\n\n\n \nTwo.", "One.\n\n\n \nTwo."),
    ("Nothing started.\n\n---\n\nMy note.", "---\n\nMy note."),
    ("Nothing started.\n\n```sh\npytest -q\n\n# Then\n```\n\nAnd this.", "```sh\npytest -q\n\n# Then\n```\n\nAnd this."),
    ("Nothing started.\n\n```sh\npytest -q", "```sh\npytest -q\n```"),
    ("Nothing started.\n\n- ```sh\n  pytest -q\n  ```\n- Passed", "- ```sh\n  pytest -q\n  ```\n- Passed"),
    ("Nothing started.\n\n    pytest -q\n\n    npm test", "```\npytest -q\n\nnpm test\n```"),
    ("Nothing started.\n\n\t```\n\n    # Then\nMine.", "````\n```\n\n# Then\n````\nMine."),
    ("Nothing started.\n\nMine:\n\n    pytest -q", "Mine:\n\n    pytest -q"),
    ("Nothing started.\n    # Mine", "```\n# Mine\n```"),
    ("Nothing started.\n\n  - One\n    - Two\n  * Three\n\n Four\n     # Five", "- One\n  - Two\n* Three\n\nFour\n     # Five"),
    ("Nothing started.\n\n One.\n\n- Two\n  - Three", "One.\n\n- Two\n  - Three"),
    ("Nothing started.\n\n> Quoted\n> twice", "> Quoted\n> twice"),
    ("Nothing started.\n\n<!-- later", "<!-- later\n-->"), ("Nothing started.\n\n<pre>\npytest", "<pre>\npytest\n</pre>"),
    ("Nothing started.\n\n| Region | Runs |\n| --- | --- |\n| us | yes |", "| Region | Runs |\n| --- | --- |\n| us | yes |"),
    ("Nothing started.\n\n#### Mine\n\nA line.", "#### Mine\n\nA line."),
    ("Nothing started.\n\n  [1]: https://example.com\n\n    make", "[1]: https://example.com\n\n    make"), ("Nothing started.\n\n👍", "👍"),
    ("Nothing started.\n\nNothing started.", "Nothing started."), ("Nothing.", "Nothing."),
    ("Nothing started.\n\n\n", None), ("", None),
], ids=[
    "a note below", "a note above and one below", "a note right under", "an indented note", "blank lines between two notes",
    "a note below a line of dashes", "a code block", "an open code block", "a code block in a list", "an indented code block",
    "an indented code block that holds a fence", "an indented code block below a note", "an indented line right under",
    "an indented list", "a list below an indented note", "a quote", "an open comment", "an open pre", "a table", "a small heading", "a link's address",
    "an emoji", "the agent's line again", "the agent's line changed", "blank lines", "nothing",
])
def test_what_the_user_types_under_state_stays_below_the_new_text(typed, kept):
    assert after("Built.", typed=typed) == kept
    # A list that ends the agent's text takes none of it in.
    assert after("Built:\n\n- the retry\n- the message", typed=typed) == kept


def test_the_users_line_takes_the_list_item_the_quote_or_the_code_block_around_it():
    listed = "- The PR waits.\n- Which region?\n  - us-east-1\n\n1. Ran\n2. Passed"
    assert after("Built.", typed=listed, agent=listed.replace("\n  - us-east-1", "")) == "- Which region?\n  - us-east-1"
    fenced = "```sh\npytest\nnpm test\n```\n\n> A finding\n> Fixed?"
    assert after("Built.", typed=fenced, agent="```sh\npytest\n```\n\n> A finding") == fenced


@pytest.mark.parametrize(("agent", "typed", "kept"), [
    ("Pick:\n- Stop it\n- Keep it", "Pick:\n- Stop it\n- Keep it\n\nMine:\n- Keep it", "Mine:\n- Keep it"),
    ("Pick:\n- Stop it\n- Keep it", "- Keep it\n\nPick:\n- Stop it\n- Keep it", "- Keep it"),
    ("One.\nTwo.", "Two.\nOne.", "Two."),
    ("```\na\n}\n```", "```\na\n}\n```\n\n```\nb\n}\n```", "```\nb\n}\n```"),
    ("```\na\n}\n```", "```\nb\n}\n```\n\n```\na\n}\n```", "```\nb\n}\n```"),
    ("One.\n\nTwo.\n\nThree.", "Mine 1.\n\nOne.\n\nMine 2.\nTwo.\nMine 3.\n\nThree.", "Mine 1.\n\nMine 2.\n\nMine 3."),
    ("| PR | Status |\n| --- | --- |\n| 12 | open |", "| PR | Merged |\n| --- | --- |\n| 12 | yes |",
     "| PR | Merged |\n| --- | --- |\n| 12 | yes |"),
    ("It fails:\n\n```\nTimeoutError\n```\n\nNext I add the retry.",
     "It fails:\n\nNext I add the retry.\n\nUse this:\n\n```\nmake sync\n```", "Use this:\n\n```\nmake sync\n```"),
    ("One.\n\n---\n\nTwo.", "One.\n\n---\n\nMine.\n\n---\n\nTwo.", "Mine.\n\n---"),
    ("\n".join(["- the same"] * 300), "\n".join(["Mine.", "", *["- the same"] * 300]), "Mine."),
    ("👍", "👍\n\nMine.", "Mine."), ("", "Mine.\n\n- [ ] And this", "Mine.\n\n- [ ] And this"),
], ids=["a pick below", "a pick above", "another order", "a block below that ends the same", "a block above that ends the same",
        "lines among the agent's", "a table whose words changed",
        "a code block in place of the agent's", "a second rule", "a long list of one line", "marks alone", "no line of an agent's"])
def test_only_the_lines_the_agent_wrote_go_each_once_and_in_order(agent, typed, kept):
    assert after("Built.", typed=typed, agent=agent) == kept


def test_state_text_that_repeats_the_users_line_leaves_theirs_on_the_page():
    """Were theirs left out, the line would be the agent's, and its next update would take it off."""
    assert after("Built.\n\nUse the old command.", typed="Nothing started.\n\nUse the old command.") == "Use the old command."


def test_the_kept_text_has_the_checkboxes_as_the_page_has_them():
    page = section("Nothing started.\n\n### Acceptance criteria\n\n- [ ] It works offline.")
    kept = "### Acceptance criteria\n\n- [x] It works offline."
    checks = [check("It works offline.")]
    assert with_update(markdown=page, state="Built.", checks=checks, agent=["Nothing started."]) == StoryUpdate(
        section(f"Built.\n\n{kept}"), agent_state_lines=1, kept_user_text=kept)
    assert with_update(markdown=page, state=None, checks=checks, agent=["Nothing started."]) == StoryUpdate(
        page.replace("[ ]", "[x]"), agent_state_lines=None, kept_user_text=kept)


@pytest.mark.parametrize("end", [" ", "  ", "\t", " \n\n  "])
def test_the_spaces_at_the_end_of_the_users_text_stay_as_they_are(end):
    page = f"# Plan\n\n## State\n\nOld.\n\nMine.{end}\n\n## Links\n"
    update = with_update(markdown=page, state="New.", checks=[], agent=["Old."])
    assert update.markdown == page.replace("Old.", "New.")
    assert with_update(markdown=update.markdown, state="New.", checks=[], agent=["New."]) == update


def test_a_page_that_holds_the_text_already_stays_as_it_is():
    """The user's text below it stays as typed, an indented code block or an open one included."""
    page = "## State\n\nBuilt.\n\n\n    make sync\n\n```\nhalf\n"
    assert with_update(markdown=page, state="Built.", checks=[], agent=["Built."]).markdown == page
    # Spaces at the end of a line are no other text, on either side.
    spaced = section("Built. \nIt works.  \n\nMine.")
    for agent in (["Built. ", "It works.  "], ["Built.", "It works."]):
        assert with_update(markdown=spaced, state="Built.\nIt works.", checks=[], agent=agent).markdown == spaced
    # The user typed the same words, so the agent's own go above them.
    assert with_update(markdown=section("Built."), state="Built.", checks=[], agent=[]).markdown == section("Built.\n\nBuilt.")


def test_a_state_heading_in_the_users_open_code_block_never_counts_their_text_as_the_agents():
    """The update closes the block, so that heading then starts the page's State section."""
    typed = "The template I use:\n\n```\n## State\n\nKeep the old command."
    update = with_update(
        markdown=f"# Plan\n\n### State\n\nOld.\n\n{typed}\n", state="Built.", checks=[], agent=["Old."])
    assert state_lines(update.markdown) == ["Keep the old command."] and update.agent_state_lines is None
    assert "Built.\n\nThe template I use:" in update.markdown


def test_the_lines_of_state_run_from_its_first_line_of_text_to_its_last():
    page = "# Plan\n\n## State\n \n\n  One.\n\nTwo. \n\n\n## Links\n\nA link.\n"
    assert state_lines(page) == ["  One.", "", "Two. "]
    assert state_lines(page.replace("\n", "\r\n")) == state_lines(page)
    for without in ("", "# Plan\n", "## State\n\n \n## Links\n\nA link.\n"):
        assert state_lines(without) == []
    # A blank first line that Markdown shows as text counts for neither side.
    update = with_update(markdown=section("Old.\n\nMine."), state="\u00a0\n\u00a0\nNew.", checks=[], agent=["Old."])
    assert (update.markdown, update.agent_state_lines) == (section("New.\n\nMine."), 1)


def test_a_long_state_is_read_at_once():
    """Each line reads the same, so every one of the agent's fits every one of the user's."""
    typed = "\n".join(["- x", *["- y", "}"] * 5_000])
    started = time.perf_counter()
    update = with_update(markdown=section(f"{'}\n' * 999}}}\n\n{typed}"), state="Built.", checks=[], agent=["}"] * 1_000)
    assert update.kept_user_text == typed
    assert time.perf_counter() - started < 10


def test_the_users_text_keeps_the_pages_line_ends_and_its_place_above_the_next_section():
    page = "# Plan\r\n\r\n## State\r\n\r\nOld.\r\n\r\nMine\r\nand mine.\r\n\r\n## Links\r\n"
    update = with_update(markdown=page, state="New.", checks=[], agent=["Old."])
    assert update == StoryUpdate(page.replace("Old.", "New."), agent_state_lines=1, kept_user_text="Mine\nand mine.")
    assert with_update(markdown=page, state=None, checks=[], agent=["Old."]) == StoryUpdate(
        page, agent_state_lines=None, kept_user_text="Mine\nand mine.")
    assert with_update(markdown="# Plan\n", state=None, checks=[], agent=["Old."]) == StoryUpdate("# Plan\n")


@pytest.mark.parametrize("bullet", ["-", "*", "+", "1.", "2)", "  -", "\t*"])
def test_a_check_changes_one_character_whatever_marks_the_list(bullet):
    page = f"## Acceptance criteria\n\n{bullet} [ ] It retries.\n{bullet} [X] It shows the error.\n"
    assert after_update(page, checks=[check("It retries.")]) == page.replace("[ ]", "[x]")
    assert after_update(page, checks=[check("It shows the error.", False)]) == page.replace("[X]", "[ ]")
    # A checkbox that already says so keeps its own mark, so the page is unchanged.
    assert after_update(page, checks=[check("It shows the error."), check("It retries.", False)]) == page


def test_only_the_acceptance_criteria_are_checked():
    updated = after_update(STORY, checks=[check("It retries three times.")])
    assert updated == STORY.replace("- [ ] It retries", "- [x] It retries", 1)
    refused = refusal(STORY, checks=[check("Not a criterion")])
    assert str(refused) == "criterion_not_found"
    assert '"It retries three times."; "It shows the error."' in refused.hint
    fenced = "## Acceptance criteria\n\n```\n- [ ] An example\n```\n\n- [ ] The real one\n"
    assert str(refusal(fenced, checks=[check("An example")])) == "criterion_not_found"


def test_a_check_matches_the_whole_text_first_and_else_one_beginning():
    page = "## Acceptance criteria\n\n- [ ] It retries\n- [ ] It retries   three times, then\n  shows the error\n- [ ] It logs\n"
    assert after_update(page, checks=[check("It retries")]) == page.replace("[ ]", "[x]", 1)
    for text in ("It retries three times, then shows the error", " It  retries three", "It retries three times, then"):
        assert after_update(page, checks=[check(text)]) == page.replace(
            "[ ] It retries   three", "[x] It retries   three")
    refused = refusal(page, checks=[check("It")])
    assert str(refused) == "criterion_ambiguous" and '"It retries three times, then shows the error"' in refused.hint
    assert str(refusal(page, checks=[check("retries")])) == "criterion_not_found"
    assert str(refusal(page, checks=[check("  ")])) == "criterion_not_found"


def test_a_criterion_ticked_by_its_beginning_comes_back_whole():
    page = "## Acceptance criteria\n\n- [ ] It retries **three** times.\n- [x] It shows the error. It names the file.\n"

    def in_full(*checks):
        return with_update(markdown=page, state=None, checks=checks, agent=()).ticked_in_full

    whole = "It shows the error. It names the file."
    assert in_full(check("It shows the error"), check("It retries")) == (whole, "It retries **three** times.")
    assert in_full(check("It shows"), check("It shows the error...")) == (whole,)
    # Named by its whole text, marks aside, or cleared, it says nothing the agent didn't send.
    assert in_full(check(whole), check("- [ ] it retries three times")) == ()
    assert in_full(check("It shows", met=False)) == ()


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
    assert after_update(page, checks=[check(sent)]) == page.replace("- [ ] ", "- [x] ", 1)


@pytest.mark.parametrize(("written", "sent"), [
    ("The Caf\u00e9 page loads.", "The Cafe\u0301 page loads."), ("The Cafe\u0301 page loads.", "The Caf\u00e9 page loads."),
    ("The Cafe\u0301 page loads.", "the CAF\u00c9 page"), ("The Caf\u00e9 page loads.", "The Cafe\u0301"),
], ids=["composed on the page", "composed in the check", "another case", "a beginning"])
def test_an_accent_names_the_same_criterion_in_either_unicode_form(written, sent):
    page = f"## Acceptance criteria\n\n- [ ] {written}\n- [ ] The menu loads.\n"
    # The page keeps the form it is written in.
    assert after_update(page, checks=[check(sent)]) == page.replace("[ ]", "[x]", 1)
    assert with_update(markdown=page, state=None, checks=[check(written)], agent=()).ticked_in_full == ()


def test_a_criterion_whose_marks_differ_is_never_guessed():
    page = "## Acceptance criteria\n\n- [ ] It works.\n- [ ] It works offline\n- [ ] `It` logs\n- [ ] *It* logs\n"
    # The whole text wins over a beginning, with its marks and without them.
    for sent in ("It works", "it works", "- [ ] It works"):
        assert after_update(page, checks=[check(sent)]) == page.replace("[ ]", "[x]", 1)
    for sent in ("It works...", "It logs", "it"):
        assert str(refusal(page, checks=[check(sent)])) == "criterion_ambiguous"
    for sent in ("...", "- [ ]", "**", "It fails", "works"):
        assert str(refusal(page, checks=[check(sent)])) == "criterion_not_found"


@pytest.mark.parametrize("sent", [
    "It shows the error.", "it shows the ERROR.", "**It shows the error.**", "- [ ] It shows the error", "[x] It shows the error.",
])
def test_a_whole_sentence_never_names_the_criterion_the_user_made_stricter(sent):
    page = "## Acceptance criteria\n\n- [ ] It retries.\n- [ ] It shows the error in the window and in the log.\n"
    refused = refusal(page, checks=[check(sent)])
    assert str(refused) == "criterion_not_found"
    assert '"It shows the error in the window and in the log."' in refused.hint
    # Cut short, or with neither mark, it is a beginning.
    for start in ("It shows the error...", "- [ ] It shows the error…", "it shows the error", "- It shows the error"):
        assert after_update(page, checks=[check(start)]) == page.replace("[ ] It shows", "[x] It shows")


@pytest.mark.parametrize("now", ["It shows the error. It names the file too.", "It shows the error.log and the file."])
def test_a_whole_sentence_never_names_the_criterion_the_user_added_to(now):
    page = f"## Acceptance criteria\n\n- [ ] It retries.\n- [ ] {now}\n"
    refused = refusal(page, checks=[check("It shows the error.")])
    assert str(refused) == "criterion_not_found" and f'"{now}"' in refused.hint
    for start in ("It shows the error", "It shows the error....", now):
        assert after_update(page, checks=[check(start)]) == page.replace("[ ] It shows", "[x] It shows")


def test_a_long_criterion_is_listed_as_a_beginning_that_ticks_it():
    first = f"{'It retries. ' * 16}It stops"
    page = f"## Acceptance criteria\n\n- [ ] {first}. It says why.\n- [ ] It logs.\n"
    listed = refusal(page, checks=[check("It sings.")]).hint.split('has: "')[1].split('"')[0]
    assert len(listed) == 203 and listed.endswith("...")
    assert after_update(page, checks=[check(listed)]) == page.replace("[ ]", "[x]", 1)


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
    assert after_update(page, state="Done.") == page.replace("Nothing started.", "Done.")
    # A fold in a fenced example is State's own text.
    example = f"{STORY}\n```\n{fold}\n```\n\n## Links\n"
    assert after_update(example, state="Done.") == f"{STORY}\n## Links\n".replace("Nothing started.", "Done.")


@pytest.mark.parametrize("heading", ["# Notes", "## Notes", "Notes\n=====", "Notes\n---"])
def test_state_ends_at_the_next_heading_however_it_is_after_update(heading):
    page = f"{STORY}\n{heading}\n\nThe user's own notes.\n"
    assert after_update(page, state="Done.") == page.replace("Nothing started.", "Done.")
    assert after_update(page, state="### Now\n\nDone.\n\n---") == page.replace(
        "Nothing started.", "### Now\n\nDone.\n\n---")


@pytest.mark.parametrize("state", [
    "# Done", "Done.\n\n## Next", "Done\n====", "Next\n---", "- One\n\n  ## Next", ">>> More\n\nText", "+++ More", "<details>\nText",
    "---\n# Done\n---",
])
def test_state_takes_no_heading_and_no_fold(state):
    refused = refusal(STORY, state=state)
    assert str(refused) == "invalid_argument" and refused.hint.startswith("State holds a ")


@pytest.mark.parametrize("heading", [
    "# Acceptance criteria", "## Acceptance criteria", "### **Acceptance criteria:**", "#### acceptance  criteria ##",
    "###### Acceptance criteria", "Acceptance criteria\n---", "- One\n\n  ### Acceptance criteria", "> ### Acceptance criteria",
])
def test_state_takes_no_acceptance_criteria_heading_of_any_level(heading):
    """A second section of that name would hold checkboxes that the next check could name."""
    for state in (f"Done.\n\n{heading}\n\n- [x] It retries three times.", f"## State\n\n{heading}"):
        refused = refusal(STORY, state=state)
        assert str(refused) == "invalid_argument"
        assert refused.hint.startswith("State holds an Acceptance criteria heading.") and "the checks of user_story_update" in refused.hint
    for state in ("Done. The Acceptance criteria hold.", "```\n### Acceptance criteria\n```", "#### Acceptance criteria met"):
        assert after_update(STORY, state=state) == STORY.replace("Nothing started.", state)


@pytest.mark.parametrize("heading", ["# State", "## State", "### **State:**", "#### state ##", "State\n---", "\n\n## State"])
def test_states_own_heading_is_dropped(heading):
    assert after_update(STORY, state=f"{heading}\n\nDone.") == STORY.replace("Nothing started.", "Done.")
    assert "holds no text" in refusal(STORY, state=heading).hint


def test_only_a_first_heading_that_reads_state_is_dropped():
    for state in ("Done.\n\n## State", "## State of the work\n\nDone.", "## State\n\n## State\n\nDone."):
        assert refusal(STORY, state=state).hint.startswith("State holds a level 1 or 2 heading")
    assert "\nState\n\nDone.\n" in after_update(STORY, state="State\n\nDone.")


@pytest.mark.parametrize("line", ["---", "===", "-"])
def test_text_right_above_a_line_of_dashes_is_refused_with_the_rule_named(line):
    refused = refusal(STORY, state=f"The tests pass.\n{line}\nReview is next.")
    assert refused.agent_text() == (
        f'invalid_argument: State holds a line of text right above "{line}", which Markdown reads as a level'
        f' {1 if line == "===" else 2} heading. Leave a blank line between them.')
    fixed = f"The tests pass.\n\n---\nReview is next."
    assert after_update(STORY, state=fixed) == STORY.replace("Nothing started.", fixed)


def test_state_may_quote_a_heading_in_a_fence():
    text = "The page starts with:\n\n```\n## Setup\n```"
    assert after_update(STORY, state=text) == STORY.replace("Nothing started.", text)


@pytest.mark.parametrize(("state", "stored"), [
    ("Output:\n\n```\nok", "Output:\n\n```\nok\n```"), ("~~~~\nok\n", "~~~~\nok\n~~~~"), ("<!-- later", "<!-- later\n-->"),
])
def test_a_fence_or_a_comment_state_leaves_open_is_closed(state, stored):
    page = STORY + "\n## Links\n\nA link.\n"
    updated = after_update(page, state=state)
    assert updated == page.replace("Nothing started.", stored)
    assert after_update(updated, state="Done.") == page.replace("Nothing started.", "Done.")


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
    updated = after_update(FULL_STORY, state=text)
    assert updated == FULL_STORY.replace("Nothing started.", text)
    assert after_update(updated, state="Done.") == FULL_STORY.replace("Nothing started.", "Done.")

    added = with_added_text(markdown=FULL_STORY, text=text)
    assert added == FULL_STORY.replace("## State", f"{text}\n\n## State")
    assert after_update(added, state="Done.") == added.replace("Nothing started.", "Done.")


@pytest.mark.parametrize("text", ["<pre>\npytest", "Ran:\n\n<script>\nrun()", "<![CDATA[\nx"])
def test_a_block_that_no_line_of_coworks_closes_is_refused(text):
    refused = refusal(FULL_STORY, state=text)
    assert refused.agent_text().startswith(LEFT_OPEN) and "put the text in the Findings" in refused.hint
    with pytest.raises(StoryUpdateRefused) as refused:
        with_added_text(markdown=FULL_STORY, text=text)
    assert refused.value.agent_text().startswith(LEFT_OPEN)


def test_a_text_that_would_change_a_heading_outside_it_is_refused_and_names_it():
    # An HTML block runs to the next blank line, so one stands between State and what follows it.
    assert after_update("## State\nOld.\n## Links\n", state="<div>\nDone.") == (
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
    # A block the page itself leaves open would hold the State section Cowork adds below it, so it is closed.
    assert after_update("# Plan\n\n<pre>\nSix steps.\n", state="Done.") == (
        "# Plan\n\n<pre>\nSix steps.\n</pre>\n\n## State\n\nDone.\n")


@pytest.mark.parametrize("level", ["#", "##", "###"])
def test_a_section_is_found_at_each_level_and_ends_at_the_next_heading_of_its_own_level(level):
    page = f"{level} Acceptance criteria\n\n- [ ] It retries.\n\n#### Later\n\n- [ ] It logs.\n\n{level} State\n\nOld.\n\n"
    page += f"#### Then\n\nMore of it.\n\n{level} Links\n\nA link.\n"
    updated = after_update(page, state="Done.", checks=[check("It retries."), check("It logs.")])
    assert updated == page.replace("[ ]", "[x]").replace("Old.\n\n#### Then\n\nMore of it.", "Done.")
    assert with_added_text(markdown=page, text="A line.") == page.replace(f"{level} State", f"A line.\n\n{level} State")


def test_smaller_headings_are_part_of_their_section():
    page = ("## Acceptance criteria\n\n### Must\n\n- [ ] It retries.\n\n### Should\n\n- [ ] It logs.\n\n"
            "## State\n\n### Now\n\nOld.\n\n### Next\n\nMore of it.\n\n## Links\n")
    updated = after_update(page, state="Done.", checks=[check("It logs.")])
    assert updated == page.replace("[ ] It logs", "[x] It logs").replace("### Now\n\nOld.\n\n### Next\n\nMore of it.", "Done.")


def test_a_smaller_state_heading_ends_at_every_larger_one_and_takes_none():
    page = "# Plan\n\n### State\n\nOld.\n\n## Links\n\nA link.\n"
    assert after_update(page, state="Done.\n\n#### Next") == page.replace("Old.", "Done.\n\n#### Next")
    refused = refusal(page, state="Done.\n\n### Next")
    assert refused.hint == "State holds a level 1 to 3 heading. Send the section's text without one."
    assert "level 1 or 2 heading" in refusal(STORY, state="## Next").hint
    # A section below State stays, though State's own heading is larger.
    larger = "# State\n\nOld.\n\n## Links\n\nA link.\n"
    assert after_update(larger, state="Done.") == larger.replace("Old.", "Done.")


@pytest.mark.parametrize("above", ["## Design\n\n", "## Design\n\n### API\n\n", "Design\n---\n\n", "## Design\n\n# More\n\n"])
def test_a_level_three_state_below_a_level_two_heading_is_a_part_of_that_section(above):
    part = f"# Plan\n\n{above}### State\n\nIt keeps the cursor.\n"
    assert state_lines(part) == []
    # With no State section of its own, the page gets one at its end, and added text goes to the end too.
    assert after_update(part, state="Done.") == f"{part}\n## State\n\nDone.\n"
    assert with_added_text(markdown=part, text="A line.") == f"{part}\nA line."
    # A level 2 heading is the section, whatever a smaller one of that name above it holds.
    both = f"{part}\n## State\n\nOld.\n"
    assert after_update(both, state="Done.") == both.replace("Old.", "Done.")
    assert with_added_text(markdown=both, text="A line.") == both.replace("## State\n\nOld", "A line.\n\n## State\n\nOld")


@pytest.mark.parametrize("opened", ["```sh\npytest -q", "~~~\nok", "<!-- later", "<pre>\nok", "Ran:\n\n```"])
@pytest.mark.parametrize("below", ["## Links\n\nA link.\n", "# Links\n", "My links\n---\n", ">>> The plan\n\nSix steps.\n"])
def test_a_block_that_the_pages_state_leaves_open_costs_nothing_below_it(opened, below):
    page = f"# Plan\n\n## State\n\n{opened}\n\n{below}"
    assert after_update(page, state="Done.") == f"# Plan\n\n## State\n\nDone.\n\n{below}"
    # The user's own block stays, closed, and what stands below it still does under the next text.
    for state in ("Done.", "Shipped."):
        update = with_update(markdown=page, state=state, checks=[], agent=[] if state == "Done." else ["Done."])
        assert update.markdown.startswith(f"# Plan\n\n## State\n\n{state}\n\n{opened}\n")
        assert update.markdown.endswith(f"\n\n{below}") and update.markdown.count(opened) == 1
        page = update.markdown


def test_a_small_heading_ends_an_open_block_too_and_is_the_users_from_then_on():
    page = "## State\n\n```sh\npytest -q\n\n  ### Links\n\n    A line.\n\n## More\n"
    updated = "## State\n\nDone.\n\n  ### Links\n\n    A line.\n\n## More\n"
    assert after_update(page, state="Done.") == updated
    # With the block gone, the heading is a part of State. The same call again leaves it as it is.
    assert with_update(markdown=updated, state="Done.", checks=[], agent=["Done."]).markdown == updated
    assert with_update(markdown=updated, state="Shipped.", checks=[], agent=["Done."]).markdown == (
        "## State\n\nShipped.\n\n### Links\n\n    A line.\n\n## More\n")


def test_a_list_nested_deeper_than_the_parser_reads_costs_nothing_below_it():
    deep = "- " * 30 + "mine"
    page = f"## State\n\n{deep}\n\n## Links\n"
    assert after_update(page, state="Done.") == "## State\n\nDone.\n\n## Links\n"
    # The user's own list of that depth stays too, so the call is refused, and the user can move it.
    with pytest.raises(StoryUpdateRefused) as refused:
        with_update(markdown=page, state="Done.", checks=[], agent=[])
    assert 'would change the heading "## Links"' in refused.value.hint
    assert refusal(page, state=deep).agent_text().startswith(LEFT_OPEN)


def test_a_block_that_the_pages_state_leaves_open_ends_with_the_page_when_no_section_follows():
    page = "## State\n\n```sh\npytest -q\n\n#!/bin/sh\n"
    assert after_update(page, state="Done.") == "## State\n\nDone.\n"


def test_a_checkbox_below_a_fence_in_a_list_is_found_and_one_in_the_fence_is_not():
    page = "## Acceptance criteria\n\n- ```\n  - [ ] An example\n  ```\n- [ ] The real one\n"
    assert after_update(page, checks=[check("The real one")]) == page.replace("[ ] The", "[x] The")
    assert str(refusal(page, checks=[check("An example")])) == "criterion_not_found"


def test_state_drops_hidden_characters_and_refuses_text_that_holds_nothing_else():
    assert "\nDone.\n" in after_update(STORY, state="Do\u202ene.\x07")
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
    updated = after_update(page, state="Line one.\nLine two.")
    assert updated == f"{joined}## State\n\nLine one.\nLine two.\n".replace("\r\n", "\n").replace("\n", newline)
    assert after_update(updated, state="Line one.\nLine two.") == updated


@pytest.mark.parametrize(("page", "updated"), [
    ("## State", "## State\n\nDone.\n"), ("## State\n", "## State\n\nDone.\n"), ("## State\nOld.", "## State\nDone."),
    ("## State\n\nOld.\n## Links\n", "## State\n\nDone.\n\n## Links\n"), ("## State\nOld.\n>>> Plan\n", "## State\nDone.\n\n>>> Plan\n"),
    ("## State\n\n## Links\n", "## State\n\nDone.\n\n## Links\n"), ("## State\n## Links\n", "## State\n\nDone.\n\n## Links\n"),
    ("## **State** ##\n\nOld.\n", "## **State** ##\n\nDone.\n"), ("State\n---\n\nOld.\n", "State\n---\n\nDone.\n"),
    ("---\ntitle: State\n---\n\n## State\n\nOld.\n", "---\ntitle: State\n---\n\n## State\n\nDone.\n"),
    ("```\n## State\n```\n\n## State\n\nOld.\n", "```\n## State\n```\n\n## State\n\nDone.\n"),
])
def test_an_empty_or_restyled_state_section_is_found(page, updated):
    assert after_update(page, state="Done.") == updated


@pytest.mark.parametrize("heading", ["## State:", "## **State:** ##", "## State :", "State:\n---"])
def test_a_heading_typed_with_a_colon_is_the_section_it_names(heading):
    page = STORY.replace("## State", heading).replace("## Acceptance criteria", "## Acceptance criteria:")
    updated = after_update(page, state="Done.", checks=[check("It retries three times.")])
    assert updated == page.replace("Nothing started.", "Done.").replace("- [ ] It retries", "- [x] It retries", 1)
    assert with_added_text(markdown=page, text="A line.") == page.replace(heading, f"A line.\n\n{heading}")
    # Only one colon is dropped, so another name stays another name.
    assert after_update("## State::\n\nOld.\n", state="Done.").endswith("\n\n## State\n\nDone.\n")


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
    updated = after_update(page, state="One.\n\nTwo.", checks=[check("It retries five")])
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


@pytest.mark.parametrize(("page", "added"), [
    ("# Plan\n\n## State\n\nOld.\n", "# Plan\n\n## State\n\nOld.\n\nUse us-east-1.\nAsk first.\n"),
    ("## State\n\nOld.", "## State\n\nOld.\n\nUse us-east-1.\nAsk first.\n"),
    ("## State\n", "## State\n\nUse us-east-1.\nAsk first.\n"), ("## State", "## State\n\nUse us-east-1.\nAsk first.\n"),
    ("## State\n\nOld.\n\n\n## Links\n\nA link.\n", "## State\n\nOld.\n\nUse us-east-1.\nAsk first.\n\n\n## Links\n\nA link.\n"),
    ("## State\nOld.\n## Links\n", "## State\nOld.\n\nUse us-east-1.\nAsk first.\n\n## Links\n"),
    ("## State\n\nOld.\n\n>>> The plan\n\nSix steps.\n", "## State\n\nOld.\n\nUse us-east-1.\nAsk first.\n\n>>> The plan\n\nSix steps.\n"),
    ("### State\n\nOld.\n\n### Links\n", "### State\n\nOld.\n\nUse us-east-1.\nAsk first.\n\n### Links\n"),
    ("## State\r\n\r\nOld.\r\n", "## State\r\n\r\nOld.\r\n\r\nUse us-east-1.\r\nAsk first.\r\n"),
    ("## State\n\nOld.\n\n```sh\nmake\n", "## State\n\nOld.\n\n```sh\nmake\n```\n\nUse us-east-1.\nAsk first.\n"),
    ("## State\n\nOld.\n\n```sh\nmake\n\n## Links\n\nA link.\n",
     "## State\n\nOld.\n\n```sh\nmake\n```\n\nUse us-east-1.\nAsk first.\n\n## Links\n\nA link.\n"),
], ids=["a page's last section", "no line end", "an empty section", "a heading alone", "a section below", "no blank line below",
        "a fold below", "a level three section", "CRLF", "a code block left open", "a code block left open above a section"])
@pytest.mark.parametrize("heading", ["## State\n\n", "\n \n### **State:**\n", "State\n---\n", "## State\u200b\n\n"])
def test_added_text_that_starts_with_a_state_heading_goes_at_the_end_of_that_section(page, added, heading):
    assert with_added_text(markdown=page, text=f"{heading}Use us-east-1.\nAsk first.\n") == added


@pytest.mark.parametrize(("text", "kept"), [
    ("Use us-east-1.", "Use us-east-1."), ("  - One\n    - Two", "- One\n  - Two"), ("    make sync", "```\nmake sync\n```"),
    ("```\nmake sync", "```\nmake sync\n```"), ("- [ ] Ask first.", "- [ ] Ask first."), ("### Region\n\nus-east-1", "### Region\n\nus-east-1"),
], ids=["a line", "an indented list", "an indented code block", "an open code block", "a checkbox", "a small heading"])
def test_the_next_update_keeps_the_text_added_under_state_as_the_users(text, kept):
    page = section("Built:\n\n- the retry\n- the message")
    added = with_added_text(markdown=page, text=f"## State\n\n{text}")
    assert added == section(f"Built:\n\n- the retry\n- the message\n\n{kept}")
    update = with_update(markdown=added, state="Shipped.", checks=[], agent=state_lines(page))
    assert (update.markdown, update.kept_user_text) == (section(f"Shipped.\n\n{kept}"), kept)


@pytest.mark.parametrize(("page", "added"), [
    ("The request", "The request\n\n## State\n\nUse us-east-1.\n"), ("", "## State\n\nUse us-east-1.\n"),
    ("# Plan\r\n\r\nText.\r\n", "# Plan\r\n\r\nText.\r\n\r\n## State\r\n\r\nUse us-east-1.\r\n"),
    ("## Design\n\n### State\n\nA cursor.\n", "## Design\n\n### State\n\nA cursor.\n\n## State\n\nUse us-east-1.\n"),
], ids=["a request", "an empty page", "CRLF", "a design's own part"])
def test_added_text_that_starts_with_a_state_heading_makes_the_section_on_a_page_that_has_none(page, added):
    for heading in ("## State", "### State:"):
        assert with_added_text(markdown=page, text=f"{heading}\nUse us-east-1.") == added


@pytest.mark.parametrize(("text", "why"), [
    ("A line.\n\n## State\n\nUse us-east-1.", "The text holds a State heading below its first line"),
    ("### Region\n\n### State\n\nUse us-east-1.", "The text holds a State heading below its first line"),
    ("## State\n\nUse us-east-1.\n\n## Links\n\nA link.", "The text starts with a State heading and then holds another section."),
    ("## State\n\nUse us-east-1.\n\n# Links", "The text starts with a State heading and then holds another section."),
    ("## State\n\nOne.\n\n## State\n\nTwo.", "The text starts with a State heading and then holds another section."),
])
def test_added_text_that_mixes_state_with_other_text_is_refused_with_the_way_to_send_it(text, why):
    with pytest.raises(StoryUpdateRefused) as refused:
        with_added_text(markdown=STORY, text=text)
    assert str(refused.value) == "invalid_argument" and refused.value.hint.startswith(why)
    assert refused.value.hint.endswith(
        " Send the text for State in a call of its own that starts with the State heading, and the rest in another call.")


def test_added_text_never_makes_a_second_state_section():
    for page, text, why in (
        ("The request", "A line.\n\n## State\n\nOne.\n\n## State\n\nTwo.", "The text holds more than one State heading."),
        ("The request", "A line.\n\n### State\n\nOne.\n\n### State\n\nTwo.", "The text holds more than one State heading."),
        # A level 3 State below another section's heading is a part of that section, so the next update would add a State.
        ("# Plan\n\n### State\n\nOld.\n", "## Links\n\nA link.", "The page's State section would become a part of"),
    ):
        with pytest.raises(StoryUpdateRefused) as refused:
            with_added_text(markdown=page, text=text)
        assert str(refused.value) == "invalid_argument" and refused.value.hint.startswith(why)


def test_added_text_under_state_holds_no_more_than_an_agents_state_may():
    for text, hint in (("## State", "holds no text"), ("## State\n\n### Acceptance criteria\n\n- [ ] It is fast.", "the checks of"),
                       ("## State\n\n>>> More\n\nText", "a collapsible section"), ("## State\n\n<pre>\nText", "is left open")):
        with pytest.raises(StoryUpdateRefused) as refused:
            with_added_text(markdown=STORY, text=text)
        assert str(refused.value) == "invalid_argument" and hint in refused.value.hint


def test_added_text_may_hold_a_state_heading_that_makes_no_second_state_section():
    design = "## Design\n\n### State\n\nIt keeps the cursor."
    assert with_added_text(markdown=STORY, text=design) == STORY.replace("## State", f"{design}\n\n## State")
    fenced = "The page starts with:\n\n```\n## State\n```"
    assert with_added_text(markdown=STORY, text=fenced) == STORY.replace("## State", f"{fenced}\n\n## State")
    # On a page with no State section, the text brings the only one.
    assert with_added_text(markdown="The request", text="A line.\n\n## State\n\nOld.") == "The request\n\nA line.\n\n## State\n\nOld."


def test_a_refusal_says_whether_it_quotes_the_page():
    page = f"{STORY}\n## Links\n"
    assert refusal(page, checks=[check("It sings.")]).quotes_page
    assert refusal(page, checks=[check("It")], state="Done.").quotes_page
    assert refusal(page, checks=[check("It shows the error."), check("It shows the error.", met=False)]).quotes_page
    with pytest.raises(StoryUpdateRefused) as refused:
        with_update(markdown=f"## State\n\n{'- ' * 30}mine\n\n## Links\n", state="Done.", checks=[], agent=[])
    assert '"## Links"' in refused.value.hint and refused.value.quotes_page
    assert not refusal("# Plan\n", checks=[check("It sings.")], state="Done.").quotes_page
    for state in ("# Done", "", ">>> More", "<pre>\nText"):
        assert not refusal(page, state=state).quotes_page


CRITERIA = "# Plan\n\n## Acceptance criteria\n\n- [ ] It retries.\n- [x] It logs.\n\n## State\n\nOld.\n"


@pytest.mark.parametrize("text", [
    "- [ ] It works offline.", "\n## Acceptance criteria\n\n- [ ] It works offline.\n", "### acceptance criteria:\n- [ ] It works offline.",
    "  - [ ] It works offline.", "Acceptance criteria\n---\n\n- [ ] It works offline.",
])
def test_an_added_criterion_goes_at_the_end_of_the_criteria_where_it_can_be_checked(text):
    added = with_added_text(markdown=CRITERIA, text=text)
    assert added == CRITERIA.replace("It logs.\n", "It logs.\n- [ ] It works offline.\n")
    assert after_update(added, checks=[check("It works offline.")]) == added.replace(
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
    updated = after_update(page, checks=[check("It works offline."), check("It is fast."), check("It retries.")])
    assert updated == page.replace("[ ]", "[x]")
    assert refusal(page, checks=[check("It sings.")]).hint.count('"It is fast."') == 1
