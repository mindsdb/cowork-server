"""The first stage is called Scope wherever an agent reads its name: tool descriptions, launch frames, the
coordinator's start line and the built-in skills."""

import json
import re

import pytest

from cowork.factory.coordinator import coordinator_start_line
from cowork.factory.launch_frame import agent_frame
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS
from cowork.services.skills import BUILTIN_SKILLS_DIR
from tests.factory.test_launch_frame import HARNESSES, work_item
from tests.factory.test_launch_frame_contract import FLOW_CASES

#: "Plan" as a name. Plan mode is Claude Code's and Codex's own, and "Plan, implement and verify" is Build's verb.
STAGE_NAMED_PLAN = re.compile(r"\bPlan\b(?! mode\b|, implement and verify\b)|[Ss]igned plan\b|Start work agent\b")


def named_plan(text: str) -> list[str]:
    return [text[max(0, match.start() - 40):match.end() + 40] for match in STAGE_NAMED_PLAN.finditer(text)]


def test_the_stage_shown_as_scope_keeps_its_id():
    assert FLOW_AGENT_LABELS["start_work"] == "Scope"


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_description_names_the_stage_scope(name):
    assert named_plan(json.dumps(TOOLS[name].definition(), ensure_ascii=False)) == []


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("kind", "agent"), FLOW_CASES)
def test_a_launch_frame_names_the_stage_scope(kind, agent, harness):
    frame = agent_frame(item=work_item(kind=kind), flow_agent=agent, harness=harness)
    assert named_plan(frame) == []
    if agent == "start_work":
        assert frame.startswith("You are the Scope agent on work item ")


def test_the_coordinators_start_line_names_the_stage_scope():
    line = coordinator_start_line(label="auth")
    assert "for Scope" in line and named_plan(line) == []


@pytest.mark.parametrize("path", sorted(BUILTIN_SKILLS_DIR.rglob("*.md")), ids=lambda path: path.parent.name)
def test_a_built_in_skill_names_the_stage_scope(path):
    assert named_plan(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(("text", "found"), [
    ("Ask the Plan agent for it.", True), ("Plan drafts the ticket.", True), ("Keep the signed plan.", True),
    ("Leave Plan mode first.", False), ("Report the build plan (plan).", False), ("Cowork plans nothing.", False),
])
def test_the_search_tells_the_stage_from_other_plans(text, found):
    assert bool(named_plan(text)) is found
