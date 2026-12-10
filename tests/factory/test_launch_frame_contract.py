"""The step ids the job skills and the launch frames name, against the sidecar's step table, and the tools a frame
names, against the tools the sidecar serves."""

import re
from datetime import UTC, datetime
from typing import get_args

import pytest
from anton.core.tools.skill_format import parse_skill_dir

from cowork.factory.handoffs import _STEPS, PLAN_STEPS, flow_agents
from cowork.factory.launch_frame import (
    AGENT_FRAMES, TOOL_NAME, FrameHarness, agent_frame, frame_step_ids, served_tools,
)
from cowork.factory.starter_skills import AGENT_SKILLS
from cowork.factory.work_item_contracts import FlowAgent, WorkItem, WorkKind
from cowork.services.skills import BUILTIN_SKILLS_DIR


HARNESSES: tuple[FrameHarness, ...] = get_args(FrameHarness)
WORK_AGENTS: tuple[FlowAgent, ...] = tuple(agent for agent in AGENT_SKILLS if agent != "coordinator")
#: A numbered step in a job skill, such as "1. **Picks.** `picks`." or "2. **Verify** on a Debug work item. `verify`."
NUMBERED_STEP = re.compile(r"^\d+\. \*\*.*$", re.MULTILINE)
STEP_ID = re.compile(r"^\d+\. \*\*[^*\n]+\*\*[^`\n]* `([a-z_]+)`\.")
#: Every agent on every kind whose flow holds it.
FLOW_CASES = tuple((kind, agent) for kind in get_args(WorkKind) for agent in flow_agents(kind))


def skill_text(flow_agent: FlowAgent) -> str:
    skill = parse_skill_dir(BUILTIN_SKILLS_DIR / AGENT_SKILLS[flow_agent])
    assert skill is not None, flow_agent
    return skill.instructions


def accepted_steps(flow_agent: FlowAgent) -> frozenset[str]:
    """The ids the sidecar takes from this agent. It takes Review's verify on a Debug work item only."""
    return frozenset(_STEPS[flow_agent] | ({"verify"} if flow_agent == "review" else set()))


def step_ids(text: str) -> list[str | None]:
    """The id printed beside each numbered step, or None for a step that prints none."""
    ids = []
    for line in NUMBERED_STEP.findall(text):
        match = STEP_ID.match(line)
        ids.append(match.group(1) if match else None)
    return ids


def step_id_mismatches(*, flow_agent: FlowAgent, text: str) -> list[str]:
    """Each numbered step with no id, and each id the sidecar's step table refuses for this agent."""
    ids = step_ids(text)
    problems = [f"step {number} has no id" for number, step in enumerate(ids, start=1) if step is None]
    problems += [f"{step} is not a {flow_agent} step" for step in ids if step and step not in accepted_steps(flow_agent)]
    return problems


def work_item(*, kind: WorkKind | None, agent: FlowAgent) -> WorkItem:
    made = datetime.now(UTC)
    return WorkItem(
        id="wi_7", number=7, title="Fix the login redirect", project_id="project", owner_user_id="owner",
        work_kind=kind, flow_step=agent, state="in_progress", created_at=made, updated_at=made,
    )


@pytest.mark.parametrize("agent", WORK_AGENTS)
def test_every_numbered_step_prints_an_id_the_sidecar_takes(agent):
    text = skill_text(agent)
    ids = step_ids(text)
    assert ids, agent
    assert step_id_mismatches(flow_agent=agent, text=text) == []
    # Every id in the step table is one the skill names, so no step is unreachable.
    assert _STEPS[agent] <= set(ids)


def test_a_renamed_step_id_fails_the_check():
    text = skill_text("build")
    edited = text.replace("3. **Code.** `code`.", "3. **Code.** `coding`.")
    assert edited != text
    assert step_id_mismatches(flow_agent="build", text=edited) == ["coding is not a build step"]


def test_a_step_with_no_id_fails_the_check():
    text = skill_text("build")
    edited = text.replace("3. **Code.** `code`.", "3. **Code.**")
    assert edited != text
    assert step_id_mismatches(flow_agent="build", text=edited) == ["step 3 has no id"]


def test_verify_is_a_review_step_only():
    assert "verify" not in _STEPS["review"]
    assert step_id_mismatches(flow_agent="review", text="2. **Verify** on a Debug work item. `verify`. Repeat.") == []
    assert step_id_mismatches(flow_agent="debug", text="2. **Verify.** `verify`. Repeat.") == [
        "verify is not a debug step"]


def test_every_frame_stop_is_a_step_the_sidecar_takes():
    frames = frame_step_ids()
    assert set(frames) == set(WORK_AGENTS)
    for agent, steps in frames.items():
        assert steps <= _STEPS[agent], agent


def test_each_writers_plan_stop_is_its_plan_step():
    for agent, frame in AGENT_FRAMES.items():
        plan_stops = [stop.step for stop in frame.stops if stop.step in PLAN_STEPS.values()]
        assert plan_stops == ([PLAN_STEPS[agent]] if agent in PLAN_STEPS else []), agent


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("kind", "agent"), FLOW_CASES)
def test_a_frame_names_only_tools_the_sidecar_serves(kind, agent, harness):
    served = served_tools(flow_agent=agent, harness=harness, work_item_id="wi_7")
    frame = agent_frame(item=work_item(kind=kind, agent=agent), flow_agent=agent, harness=harness)
    named = set(TOOL_NAME.findall(frame))
    assert named, (agent, harness)
    assert named <= served, (agent, harness, named - served)


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_build_parts_frame_names_only_tools_the_sidecar_serves(harness):
    served = served_tools(flow_agent="build", harness=harness, work_item_id="wi_7")
    frame = agent_frame(item=work_item(kind="feature", agent="build"), flow_agent="build", harness=harness,
                        part_label="api")
    named = set(TOOL_NAME.findall(frame))
    assert named, harness
    assert named <= served, (harness, named - served)
