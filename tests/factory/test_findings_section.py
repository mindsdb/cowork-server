"""The "Needs your word" read, over the findings skill's sample pages and the rule's edge cases."""

import re
import time
from pathlib import Path

import pytest

from cowork.factory.findings_section import (
    answer_line, merged_questions, page_lines, read_needs_your_word, with_answer,
)

PAGES_DIR = Path(__file__).parent / "fixtures" / "findings_pages"
HEADER = re.compile(r"<!-- findings-fixture open: (?P<open>[^·]*?) · closed: (?P<closed>.*?) -->")


def listed(value: str) -> list[str]:
    return [] if value == "none" else [key.strip() for key in value.split(",")]


def keys(markdown: str) -> tuple[list[str], list[str]]:
    items = read_needs_your_word(markdown)
    return [item.key for item in items if not item.answered], [item.key for item in items if item.answered]


def section(*lines: str) -> str:
    return "\n".join(["## What I found", "", "Text.", "", "## Needs your word", "", *lines, "", "## How I checked", ""])


#: Realistic pages beside the skill's samples, for the read's both-ways check: what it must find and what it must
#: leave alone. cowork's paired contract test reads both folders through its own copy of the rule too.
BOTH_WAYS_DIR = PAGES_DIR.with_name("findings_pages_both_ways")


@pytest.mark.parametrize("path", sorted([*PAGES_DIR.glob("*.md"), *BOTH_WAYS_DIR.glob("*.md")]), ids=lambda path: path.name)
def test_each_sample_page_reads_with_the_keys_it_lists(path):
    text = path.read_bytes().decode("utf-8")
    match = HEADER.fullmatch(page_lines(text)[0])
    assert match
    assert keys(text) == (listed(match["open"]), listed(match["closed"]))


def test_an_item_carries_its_line_and_text_without_its_key():
    text = section("- [q1] Should part a wait?", "- [q2] Is 100 runs too slow?")
    first, second = read_needs_your_word(text)
    assert (first.key, first.line, first.text, first.answered) == ("q1", 7, "Should part a wait?", False)
    assert text.split("\n")[second.line - 1] == "- [q2] Is 100 runs too slow?"


def test_twelve_open_items_all_read_in_page_order():
    text = section(*(f"- [q{n}] Question {n}?" for n in range(1, 13)))
    assert keys(text) == ([f"q{n}" for n in range(1, 13)], [])


@pytest.mark.parametrize("line", [
    "- [q01] A leading zero.", "- [q0] Zero.", " - [q1] Indented.", "- [Q1] Upper case.", "-  [q1] Two spaces.",
    "- [q1]No space.", "* [q1] Another bullet.", "- [q1] ",
])
def test_a_line_outside_the_rule_is_no_item(line):
    assert read_needs_your_word(section(line)) == []


def test_only_an_exact_heading_starts_the_section():
    for heading in ("## Needs your word ", "### Needs your word", "## needs your word", "# Needs your word"):
        assert read_needs_your_word(f"{heading}\n\n- [q1] A question?\n") == []


def test_the_section_ends_at_the_next_level_one_or_two_heading_and_only_the_first_counts():
    text = "\n".join([
        "## Needs your word", "- [q1] First?", "### A level-three heading", "- [q2] Still inside?",
        "## Replies to your notes", "- [q3] Outside?", "## Needs your word", "- [q4] A second section?",
    ])
    assert keys(text) == (["q1", "q2"], [])


def test_an_answer_line_closes_only_the_item_above_it():
    text = section(
        "- [q1] First?", "  **Answer (user):** Yes.", "- [q2] Second?", "   **Answer (user):** Three spaces.",
        "- [q3] Third?", "", "Some words.", "  **Answer (user):** Later in the same item.",
    )
    assert keys(text) == (["q2"], ["q1", "q3"])


def test_an_answer_line_above_any_item_closes_nothing():
    assert keys(section("  **Answer (user):** Orphan.", "- [q1] First?")) == (["q1"], [])


def test_a_repeated_key_counts_once_at_its_first_item():
    text = section("- [q1] First?", "- [q1] Again?", "  **Answer (user):** Closes the repeat, not the first.")
    assert [(item.key, item.text, item.answered) for item in read_needs_your_word(text)] == [("q1", "First?", False)]


def test_an_example_of_the_section_inside_a_code_block_reads_nothing():
    text = "\n".join([
        "## What I found", "", "```markdown", "## Needs your word", "", "- [q8] An example?", "```", "",
        "## Needs your word", "", "- [q1] The real one?", "",
    ])
    assert keys(text) == (["q1"], [])


def test_a_fence_closes_only_with_its_own_character_at_least_as_long():
    text = section(
        "````", "- [q7] Inside?", "```", "~~~~", "- [q8] Still inside?", "    ````", "- [q9] Indented four is no close?",
        "````  ", "- [q1] Outside again?",
    )
    assert keys(text) == (["q1"], [])


def test_a_fence_that_never_closes_hides_everything_below_it():
    assert keys(section("- [q1] Before?", "~~~", "- [q2] After?", "  **Answer (user):** Hidden.")) == (["q1"], [])


def test_a_repeated_question_takes_the_later_copys_text_as_one_block():
    code = "  ```yaml\n  port: 80\n  ```"
    merged = merged_questions(["- [q1] Which database?\n\n- [q2] Which port?", f"- [q1] Which database?\n\n{code}\n\n- [q3] Which host?"])
    assert merged == f"- [q1] Which database?\n\n{code}\n\n- [q2] Which port?\n\n- [q3] Which host?"
    assert keys(f"## Needs your word\n\n{merged}") == (["q1", "q2", "q3"], [])


@pytest.mark.parametrize(("earlier", "later", "under"), [
    ("  One.\n\n  Two.", "  Three.\n\n  Two.", "  One.\n\n  Two.\n\n  Three.\n\n  Two."),
    ("  One.\n\n  Two.", "  One.\n\n  Two.", "  One.\n\n  Two."), ("  One.\n\n  Two.", "  Two.", "  One.\n\n  Two."),
    ("  One.", "\n  One.", "\n  One."), ("  One.\n\n  Two.", "\n  Two.", "  One.\n\n  Two."),
    ("  One.", "  One.\n  **Answer (user):** Yes.", "  One.\n  **Answer (user):** Yes."),
    ("  One.", "  **Answer (user):** Yes.", "  One.\n\n  **Answer (user):** Yes."),
    ("  **Answer (user):** Yes.", "", "  **Answer (user):** Yes."), ("", "  **Answer (user):** Yes.", "  **Answer (user):** Yes."),
    ("  Port 8.", "  Port 80.", "  Port 8.\n\n  Port 80."),
    ("  ```\n  a\n  ```", "  ```\n  b\n  ```", "  ```\n  a\n  ```\n\n  ```\n  b\n  ```"),
], ids=["paragraphs", "the same", "a part of it", "below a blank line", "a part below a blank line", "with the answer",
        "the answer alone", "an answer that a copy lacks", "a copy with the answer", "a line that begins another",
        "two code blocks"])
def test_a_repeated_questions_text_is_kept_once_and_whole(earlier, later, under):
    question = "- [q1] Which database?"
    copies = ["\n".join(part for part in (question, text) if part) for text in (earlier, later)]
    assert merged_questions(copies) == f"{question}\n{under}"


def test_crlf_pages_read_and_keep_their_line_endings():
    text = section("- [q1] First?", "- [q2] Second?").replace("\n", "\r\n")
    first, _ = read_needs_your_word(text)
    answered = with_answer(text, item_line=first.line, text="Yes.")
    assert "- [q1] First?\r\n  **Answer (user):** Yes.\r\n- [q2]" in answered
    assert keys(answered) == (["q2"], ["q1"])


def test_the_answer_goes_on_one_line_so_it_cannot_open_a_fence_or_an_item():
    text = section("- [q1] First?", "- [q2] Second?")
    answered = with_answer(text, item_line=7, text="Both.\n```\n- [q3] Not an item\n\n  spaced   out")
    assert answer_line("Both.\n```\n- [q3] x") == "  **Answer (user):** Both. ``` - [q3] x"
    assert keys(answered) == (["q2"], ["q1"])


def test_a_two_megabyte_page_of_unclosed_fences_reads_in_under_a_second():
    fences = "\n".join(f"```{n}\n- [q{n + 1}] Inside a fence?" for n in range(10_000))
    filler = "x" * (2 * 1024 * 1024 - len(fences) - 200)
    text = section("- [q1] Before the fences?", fences, filler)
    assert len(text.encode()) >= 2 * 1024 * 1024 - 256
    started = time.perf_counter()
    assert keys(text) == (["q1"], [])
    assert time.perf_counter() - started < 1.0


def test_a_backtick_line_with_more_backticks_is_inline_code_and_opens_no_fence():
    markdown = "```code``` is inline.\n\n## Needs your word\n\n- [q1] Real?\n"
    assert [item.key for item in read_needs_your_word(markdown)] == ["q1"]
    # A tilde fence's line may hold anything, and a backtick fence may carry an info string.
    assert read_needs_your_word("~~~ a `b`\n## Needs your word\n- [q1] Hidden?\n") == []
    assert read_needs_your_word("```python\n## Needs your word\n- [q1] Hidden?\n") == []


def test_nothing_inside_an_html_comment_counts():
    markdown = "\n".join([
        "## Needs your word", "", "- [q1] Real?", "<!--", "- [q2] Hidden?", "  **Answer (user):** Hidden.", "-->",
        "<!-- one line --> ", "- [q3] Real too?", "   <!-- unclosed", "- [q4] Hidden?", "",
    ])
    assert [(item.key, item.answered) for item in read_needs_your_word(markdown)] == [("q1", False), ("q3", False)]
    # Inside a fence a comment opens nothing, and inside a comment a fence opens nothing.
    assert [item.key for item in read_needs_your_word("```\n<!--\n```\n## Needs your word\n- [q1] A?\n")] == ["q1"]
    assert [item.key for item in read_needs_your_word("<!--\n```\n-->\n## Needs your word\n- [q1] A?\n")] == ["q1"]


def test_a_heading_underlined_with_dashes_ends_nothing():
    markdown = "## Needs your word\n\n- [q1] A?\n\nOther\n---\n\n- [q2] B?\n"
    assert [item.key for item in read_needs_your_word(markdown)] == ["q1", "q2"]


def test_a_lone_carriage_return_ends_a_line_as_the_reader_counts_it():
    markdown = "## Needs your word\r\r- [q1] A?\r\n- [q2] B?\n"
    assert [(item.key, item.line) for item in read_needs_your_word(markdown)] == [("q1", 3), ("q2", 4)]
    assert with_answer(markdown, item_line=3, text="Yes.") == "## Needs your word\r\r- [q1] A?\r\n  **Answer (user):** Yes.\r\n- [q2] B?\n"
    assert with_answer("## Needs your word\n- [q1] A?", item_line=2, text="Yes.") == "## Needs your word\n- [q1] A?\n  **Answer (user):** Yes."


def test_item_text_trims_spaces_and_tabs_only():
    # A no-break space is text to the reader too, so the item counts.
    assert [item.text for item in read_needs_your_word("## Needs your word\n- [q1] \u00a0\t\n")] == ["\u00a0"]


def test_a_two_megabyte_page_of_unclosed_comments_reads_in_linear_time():
    markdown = "## Needs your word\n- [q1] Above?\n" + "<!--\n" * 400_000
    started = time.perf_counter()
    assert [item.key for item in read_needs_your_word(markdown)] == ["q1"]
    assert time.perf_counter() - started < 1
