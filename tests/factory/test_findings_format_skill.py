"""The findings skill and its sample pages stay in step.

The skill states the "Needs your word" parse rule. The sample pages beside
this file are the rule's fixtures: each one's first line lists the keys it
holds open and closed, for the section's parser and its tests to read.
These checks compare text only; they are not a parser of the section.
"""

import re
from pathlib import Path

import pytest
from anton.core.tools.skill_format import parse_skill_dir

from cowork.services.skills import BUILTIN_SKILLS_DIR

PAGES_DIR = Path(__file__).parent / "fixtures" / "findings_pages"
PAGES = ("open_items.md", "answered_item.md", "fenced_items.md")
HEADER = re.compile(r"<!-- findings-fixture open: (?P<open>[^·]*?) · closed: (?P<closed>.*?) -->")
KEY = re.compile(r"q[1-9][0-9]*")
ANSWER = "  **Answer (user):**"
CLOSING_LINE = "Each of these needs you in the Inbox, and your answer is written back here."
SECTION_HEADINGS = ("## Build", "### Decisions", "### How I checked", "## Earlier description", "## Change log")


def skill_body() -> str:
    skill = parse_skill_dir(BUILTIN_SKILLS_DIR / "findings-format")
    assert skill is not None
    return skill.instructions


def page(name: str) -> str:
    return (PAGES_DIR / name).read_text(encoding="utf-8")


def listed_keys(text: str) -> tuple[list[str], list[str]]:
    first, _, _ = text.partition("\n")
    match = HEADER.fullmatch(first)
    assert match, f"first line must list the keys: {first!r}"

    def keys(value: str) -> list[str]:
        return [] if value == "none" else [item.strip() for item in value.split(",")]

    return keys(match["open"]), keys(match["closed"])


def markdown_examples(body: str) -> list[str]:
    return re.findall(r"^```markdown\n(.*?)^```$", body, flags=re.S | re.M)


def test_the_three_sample_pages_ship_and_nothing_else():
    assert sorted(path.name for path in PAGES_DIR.iterdir()) == sorted(PAGES)


@pytest.mark.parametrize("name", PAGES)
def test_each_sample_page_lists_its_open_and_closed_keys(name):
    text = page(name)
    open_keys, closed_keys = listed_keys(text)
    assert open_keys, name
    # Cowork shows the title above the page, so the Markdown opens with the first section.
    assert text.split("\n")[1].startswith("## "), name
    assert not re.search(r"^# ", text, flags=re.M), name
    assert all(KEY.fullmatch(key) for key in open_keys + closed_keys), name
    assert not set(open_keys) & set(closed_keys), name
    lines = text.splitlines()
    for key in open_keys + closed_keys:
        item = [index for index, line in enumerate(lines) if line.startswith(f"- [{key}] ")]
        assert item, f"{name}: no item line for {key}"
        answered = lines[item[-1] + 1].startswith(ANSWER)
        assert answered == (key in closed_keys), f"{name}: {key}"
    assert text.count(CLOSING_LINE) >= 1


def test_the_sample_pages_cover_open_answered_and_fenced_items():
    assert listed_keys(page("open_items.md")) == (["q1", "q2"], [])
    assert listed_keys(page("answered_item.md"))[1] == ["q1"]
    fenced = page("fenced_items.md")
    open_keys, closed_keys = listed_keys(fenced)
    listed = set(open_keys + closed_keys)
    fence_bodies = [body for _, body in re.findall(r"^(```|~~~)[^\n]*\n(.*?)^\1$", fenced, flags=re.S | re.M)]
    fenced_items = re.findall(r"^- \[(q\d+)\] ", "".join(fence_bodies), flags=re.M)
    assert {"q7", "q8", "q9"} <= set(fenced_items)
    assert not listed & set(fenced_items)
    assert "```" in fenced and "~~~" in fenced
    # A shorter fence inside a longer one closes nothing, so this answer line closes no item.
    assert "\n- [q3] " in fenced and f"````markdown\n```\n{ANSWER}" in fenced


def test_the_skills_examples_match_the_open_and_answered_pages():
    examples = [example for example in markdown_examples(skill_body()) if example.startswith("## Needs your word\n")]
    assert len(examples) == 2
    open_example, answered_example = examples
    assert open_example in page("open_items.md")
    assert answered_example in page("answered_item.md")


def test_the_skill_states_the_parse_rule_once():
    body = skill_body()
    assert body.count("Cowork reads the section by this rule:") == 1
    for rule in ("exactly `## Needs your word`", "`- [q<n>] `", "no leading zero",
                 "two spaces and then `**Answer (user):**`", "fenced code block",
                 "a shorter fence inside a longer one closes nothing", "never closes runs to the end of the page",
                 CLOSING_LINE):
        assert rule in body, rule


def test_all_stages_edit_the_same_findings_page_at_its_current_version():
    body = skill_body()
    for heading in SECTION_HEADINGS:
        assert f"`{heading}`" in body
    assert "Plan, Build, Review and any other stage contribute to the same Library page" in body
    assert "`library_write`, kind `findings`" in body
    assert "`findings_page_id` from `work_item_get`" in body
    assert "read the page with `library_read` immediately before saving" in body
    assert "existing `page_id`, the `version` you read as `base_version`" in body
    assert "the reasons for its decisions before hand-off" in body
    assert "Write in your own stage's section" in body
    assert "Keep the other stages' sections, `## Earlier description` and user edits as they are" in body
    # The signed plan is the User story, so no stage copies it into the page.
    assert "Cowork saves the signed draft as the work item's User story, so never copy it here" in body
    assert "adds the change log entry for each sign-off and hand-off" in body
    for shared in ("## Signed plan", "## Decisions", "## Findings", "## How I checked"):
        assert f"`{shared}`" not in body, shared


def test_the_skill_keeps_keys_and_never_writes_the_users_answer():
    body = skill_body()
    assert "Never renumber an item" in body
    assert "Never write an `**Answer (user):**` line yourself" in body
    assert "removed keys included" in body and "Never reuse a key." in body
    assert "right before you save a new version" in body
    assert "`concurrent_with`, the version Cowork kept may hold an answer" in body
    assert "When a notice from Cowork names your page and a key" in body


def test_the_skill_sends_blocking_questions_through_ask_user():
    body = skill_body()
    assert "A question you need answered before your next step goes through `ask_user`" in body
    assert "never repeats an `ask_user` question" in body
    assert "Whether to merge is such a sign-off" in body
    assert "a follow-up work item, never goes here either" in body


def test_replies_cite_the_passage_and_the_sends_thread_on_the_shared_page():
    body = skill_body()
    replies = next(example for example in markdown_examples(body) if example.startswith("### Replies to your notes\n"))
    assert re.search(r"^\*\*Passage 1\*\* · \[the send's thread\]\(library:pg_\w+#snd_\w+\)$", replies, flags=re.M)
    assert re.search(r"^> ", replies, flags=re.M)
    assert re.search(r"^You: ", replies, flags=re.M)
    assert re.search(r"^Build: ", replies, flags=re.M)
    assert "at the end of your stage's section of the Findings, under `### Replies to your notes`" in body
    assert "Quote the passage's text with `>` at the start of each line" in body
    assert "With `tray_read`, use each note's `number`" in body
    assert "the address on the message's `Thread:` line" in body
    assert replies in page("answered_item.md")
