"""Place a stage's section on the Findings as text, with no store."""

import pytest

from cowork.factory.findings_section import read_needs_your_word
from cowork.factory.findings_stages import (
    dated_decisions, demoted, holds_only_dated_decisions, section_text, with_decisions, with_section, with_sections_added_since,
)
from cowork.factory.handoffs import flow_agents, stage_names
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, WorkItemCreate
from cowork.factory.work_items import create_work_item
from tests.factory import test_work_items

store = test_work_items.store

STAGES = ("Plan", "Build", "Review")
TITLE = "# Findings · Keep the cursor\n"


def headings(markdown):
    return [line for line in markdown.splitlines() if line.startswith("## ")]


def placed(markdown, *titles, follows=None):
    for title in titles:
        markdown = with_section(markdown, title=title, text=f"By {title}.", stages=STAGES, follows=follows)
    return markdown


@pytest.mark.parametrize("kind, flow", [
    ("small_fix", ["Plan", "Build", "Review"]), ("debug", ["Plan", "Debug", "Review"]), ("general", ["Plan", "Answer"]),
    ("pr_review", ["PR review"]), (None, ["Plan"]),
])
def test_a_work_items_stages_are_named_in_the_order_of_its_flow(store, kind, flow):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Keep the cursor", work_kind=kind))
    names = stage_names(item)
    assert list(names.values())[:len(flow)] == flow
    assert [names[agent] for agent in flow_agents(item.work_kind)] == flow
    # A stage outside the flow has its name too, since a kind can change after an agent wrote.
    assert names == FLOW_AGENT_LABELS


@pytest.mark.parametrize("written", [("Plan", "Build", "Review"), ("Review", "Build", "Plan"), ("Build", "Review", "Plan")])
def test_stages_stand_in_flow_order_whichever_writes_first(written):
    page = placed(TITLE + "\n## Change log\n", *written)
    assert page == (TITLE + "\n## Plan\n\nBy Plan.\n\n## Build\n\nBy Build.\n\n## Review\n\nBy Review.\n\n## Change log\n")


def test_a_stage_that_wrote_nothing_has_no_line():
    page = placed(TITLE, "Build")
    assert page == TITLE + "\n## Build\n\nBy Build.\n"
    assert with_section(page, title="Review", text=" \n", stages=STAGES) == page


@pytest.mark.parametrize("below", ["Earlier findings", "Earlier description", "Change log"])
def test_a_new_section_goes_above_what_stays_below_the_stages(below):
    page = f"{TITLE}\n## {below}\n\nKept.\n"
    for title in ("Build", "Needs your word"):
        page = placed(page, title)
    assert headings(page) == ["## Build", "## Needs your word", f"## {below}"]
    assert headings(placed(page, "Review")) == ["## Build", "## Review", "## Needs your word", f"## {below}"]


def test_the_earlier_description_goes_below_the_stages_and_above_the_log():
    page = placed(TITLE + "\n## Change log\n\nLogged.\n", "Review", "Plan", "Earlier description")
    assert headings(page) == ["## Plan", "## Review", "## Earlier description", "## Change log"]


def test_a_new_stage_goes_above_the_shared_sections_log_on_a_page_in_the_old_layout():
    old = TITLE + "\n## Decisions\n\n- Keep it.\n\n## Findings\n\n### Plan\n\nSeen.\n\n## Change log\n\nLogged.\n\n## Earlier findings\n\n- One\n"
    page = placed(old, "Build")
    assert page.replace("## Build\n\nBy Build.\n\n", "") == old
    assert headings(page) == ["## Decisions", "## Findings", "## Build", "## Change log", "## Earlier findings"]


def test_a_section_that_follows_another_goes_below_it_and_the_sessions_that_already_do():
    page = placed(TITLE + "\n## Change log\n", "Plan", "Build", "Review")
    page = placed(page, "Session 1", "Session 2", follows="Build")
    assert headings(page) == ["## Plan", "## Build", "## Session 1", "## Session 2", "## Review", "## Change log"]
    # A session can follow a session. Its section stays flat.
    page = placed(page, "Session 3", follows="Session 1")
    assert headings(page)[1:5] == ["## Build", "## Session 1", "## Session 2", "## Session 3"]
    assert placed(page, "Session 2", follows="Plan") == page


def test_a_section_whose_parent_is_not_on_the_page_goes_where_a_new_section_goes():
    page = placed(TITLE + "\n## Change log\n", "Plan")
    page = placed(page, "Session 1", follows="Build")
    assert headings(page) == ["## Plan", "## Session 1", "## Change log"]


def test_a_later_stage_goes_below_the_sessions_of_the_stage_before_it():
    page = placed(placed(TITLE, "Build"), "Session 1", "Session 12", follows="Build")
    assert headings(placed(page, "Review")) == ["## Build", "## Session 1", "## Session 12", "## Review"]


def test_a_section_is_replaced_where_it_stands_with_the_rest_byte_for_byte():
    page = "# T\r\n\r\n## Review\r\n\r\nLate.\r\n\r\n## Build\r\nOld.\r\n\r\n\r\n## Notes\r\nMine.   \r\n"
    changed = with_section(page, title="Build", text="New.\n\nTwice.", stages=STAGES)
    assert changed == page.replace("## Build\r\nOld.\r\n\r\n\r\n", "## Build\r\n\r\nNew.\r\n\r\nTwice.\r\n\r\n")


def test_a_change_log_goes_last():
    page = placed(TITLE + "\n## Earlier findings\n\n- One\n\n## Earlier description\n\nOld.\n", "Change log", "Plan")
    assert headings(page) == ["## Plan", "## Earlier findings", "## Earlier description", "## Change log"]


def test_the_sections_the_other_side_added_join_the_page():
    base = TITLE + "\n## Plan\n\nSeen.\n"
    mine = placed(base, "Review").replace("Seen.", "Mine.")
    other = placed(base, "Build", "Review", "Change log").replace("Seen.", "Theirs.")
    merged = with_sections_added_since(mine, base=base, other=other, stages=STAGES)
    assert merged == placed(mine, "Build", "Change log")


def test_an_open_example_never_takes_the_sections_below_it():
    page = with_section(TITLE + "\n## Change log\n", title="Build", text="~~~~sh\nmake", stages=STAGES)
    assert page == TITLE + "\n## Build\n\n~~~~sh\nmake\n~~~~\n\n## Change log\n"
    # A section goes below an example that the page itself leaves open.
    assert placed(TITLE + "\n## Plan\n\n```\nmake", "Build").endswith("```\nmake\n```\n\n## Build\n\nBy Build.\n")


def test_headings_in_an_example_or_a_comment_are_no_sections():
    page = f"{TITLE}\n```md\n## Build\n```\n<!--\n## Build\n-->\n\n## Review\n\nBy Review.\n"
    assert section_text(page, title="Build") == ""
    assert placed(page, "Build") == page.replace("## Review", "## Build\n\nBy Build.\n\n## Review")


@pytest.mark.parametrize("text, below", [
    ("# Report\n\n## Checks\n\n#### Deep\n", "### Report\n\n#### Checks\n\n###### Deep\n"),
    ("## Checks\n### One ##\n", "### Checks\n#### One ##\n"),
    ("### Checks\n\n#### One\n", "### Checks\n\n#### One\n"),
    ("Report\n===\n\nChecks\nin full\n---\nDone.\n", "### Report\n\n\n#### Checks in full\n\n\nDone.\n"),
    ("## Needs your word\n\n- [q1] Ship it?\n", "### Needs your word\n\n- [q1] Ship it?\n"),
    ("## A\n\n```\n# not a heading\n```\n<!--\n# nor this\n-->\n", "### A\n\n```\n# not a heading\n```\n<!--\n# nor this\n-->\n"),
    ("<div>\n## A\n</div>\n", "<div>\n### A\n</div>\n"),
    ("#hashtag\n\n- a\n---\n", "#hashtag\n\n- a\n---\n"),
    ("No heading.\n", "No heading.\n"),
])
def test_demoted_headings_start_no_section_of_the_page(text, below):
    assert demoted(text) == below
    assert read_needs_your_word(demoted(text)) == []


def test_decisions_go_newest_first_under_one_heading():
    first, second = "**2026-12-28 09:00** · First.", "**2026-12-28 10:00** · Second."
    text = with_decisions("Checked.", entries=[first])
    assert text == f"Checked.\n\n### Decisions\n\n{first}"
    text = with_decisions(text + "\n\n- Mine, because it is short.\n\n### Checks\n\nRan.", entries=[second])
    assert text == (f"Checked.\n\n### Decisions\n\n{second}\n\n{first}\n\n- Mine, because it is short.\n\n### Checks\n\nRan.")
    assert dated_decisions(text) == [second, first]
    assert with_decisions(text, entries=[]) == text
    assert with_decisions("", entries=[first]) == f"### Decisions\n\n{first}"


def test_only_the_dated_lines_under_decisions_are_cowork_records():
    line = "**2026-12-28 09:00** · Started Build on Codex."
    assert dated_decisions(f"{line}\n\n### Decisions\n\n```\n{line}\n```\n\n**2026-12-28** · No time.") == []
    assert holds_only_dated_decisions(f"### Decisions\n\n{line}\n\n{line}")
    assert holds_only_dated_decisions("")
    assert not holds_only_dated_decisions(f"### Decisions\n\n{line}\n\n- Mine.")
