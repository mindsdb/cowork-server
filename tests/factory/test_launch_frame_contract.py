"""The step ids the job skills and the launch frames name, against the sidecar's step table, and the tools a frame
names, against the tools the sidecar serves."""

import re
from typing import get_args

import pytest
from anton.core.tools.skill_format import parse_skill_dir
from anton.core.tools.tool_defs import ASK_USER_TOOL

from cowork.capability_tokens import SessionScope
from cowork.factory.anton_bridge import agent_tools
from cowork.factory.handoffs import AGENT_STEPS, PLAN_STEPS, flow_agents, step_allowed
from cowork.factory.launch_frame import AGENT_FRAMES, FrameHarness, agent_frame, frame_step_ids, served_tools
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.starter_skills import AGENT_SKILLS
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.services.skills import BUILTIN_SKILLS_DIR
from tests.factory.test_launch_frame import HARNESSES, ITEM_ID, TOOL_NAME, work_item

#: Tools the sidecar does not serve to a work-item agent, so no frame names them.
UNSERVED_TOOLS = ("part_set",)
#: The tool that appends to the work item's note, which the sidecar serves every work item's agent.
NOTE_APPEND = "work_item_note_append"
WORK_AGENTS: tuple[FlowAgent, ...] = tuple(agent for agent in AGENT_SKILLS if agent != "coordinator")
#: A numbered step in a job skill, such as "1. **Picks.** `picks`." or "2. **Verify** on a Debug work item. `verify`."
NUMBERED_STEP = re.compile(r"^\d+\. \*\*.*$", re.MULTILINE)
STEP_ID = re.compile(r"^\d+\. \*\*[^*\n]+\*\*[^`\n]* `([a-z_]+)`\.")
#: Every agent on every kind whose flow holds it, the item with no kind included.
FLOW_CASES = tuple((kind, agent) for kind in (*get_args(WorkKind), None) for agent in flow_agents(kind))
#: The tools a harness registers itself that its frame may name, from that harness's own definitions.
OWN_TOOLS: dict[FrameHarness, frozenset[str]] = {
    "claude_code": frozenset(), "codex_engine": frozenset(), "anton": frozenset({ASK_USER_TOOL.name}),
}


def skill_text(flow_agent: FlowAgent) -> str:
    skill = parse_skill_dir(BUILTIN_SKILLS_DIR / AGENT_SKILLS[flow_agent])
    assert skill is not None, flow_agent
    return skill.instructions


def accepted_on_some_kind(*, flow_agent: FlowAgent, step: str) -> bool:
    """Whether the sidecar takes this id from this agent on any kind of work, as Review's verify on Debug."""
    return any(step_allowed(work_kind=kind, flow_agent=flow_agent, step=step) for kind in (*get_args(WorkKind), None))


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
    problems += [f"{step} is not a {flow_agent} step" for step in ids
                 if step and not accepted_on_some_kind(flow_agent=flow_agent, step=step)]
    return problems


@pytest.mark.parametrize("agent", WORK_AGENTS)
def test_every_numbered_step_prints_an_id_the_sidecar_takes(agent):
    text = skill_text(agent)
    ids = step_ids(text)
    assert ids, agent
    assert step_id_mismatches(flow_agent=agent, text=text) == []
    # Every id in the step table is one the skill names, so no step is unreachable.
    assert AGENT_STEPS[agent] <= set(ids)


def test_a_renamed_step_id_fails_the_check():
    text = skill_text("build")
    edited = text.replace("2. **Code.** `code`.", "2. **Code.** `coding`.")
    assert edited != text
    assert step_id_mismatches(flow_agent="build", text=edited) == ["coding is not a build step"]


def test_a_step_with_no_id_fails_the_check():
    text = skill_text("build")
    edited = text.replace("2. **Code.** `code`.", "2. **Code.**")
    assert edited != text
    assert step_id_mismatches(flow_agent="build", text=edited) == ["step 2 has no id"]


def test_verify_is_a_review_step_only():
    assert "verify" not in AGENT_STEPS["review"]
    assert step_id_mismatches(flow_agent="review", text="2. **Verify** on a Debug work item. `verify`. Repeat.") == []
    assert step_id_mismatches(flow_agent="debug", text="2. **Verify.** `verify`. Repeat.") == [
        "verify is not a debug step"]


def test_every_frame_stop_is_a_step_the_sidecar_takes():
    frames = frame_step_ids()
    assert set(frames) == set(WORK_AGENTS)
    for agent, steps in frames.items():
        assert steps <= AGENT_STEPS[agent], agent


@pytest.mark.parametrize(("kind", "agent"), FLOW_CASES)
def test_a_frame_names_only_stops_the_sidecar_takes_on_its_kind(kind, agent):
    """Start work on General names no create_ticket, since the sidecar refuses it there."""
    for harness in HARNESSES:
        frame = agent_frame(item=work_item(kind=kind), flow_agent=agent, harness=harness)
        named = set(re.findall(r"^- .+? \(([a-z_]+)\): ", frame, re.MULTILINE))
        assert named == {stop.step for stop in AGENT_FRAMES[agent].stops
                         if step_allowed(work_kind=kind, flow_agent=agent, step=stop.step)}, (kind, agent)
    assert ("create_ticket" in frame) == (agent == "start_work" and kind != "general")


def test_each_writers_plan_stop_is_its_plan_step():
    for agent, frame in AGENT_FRAMES.items():
        plan_stops = [stop.step for stop in frame.stops if stop.step in PLAN_STEPS.values()]
        assert plan_stops == ([PLAN_STEPS[agent]] if agent in PLAN_STEPS else []), agent


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("kind", "agent"), FLOW_CASES)
def test_a_frame_names_only_tools_the_sidecar_serves(kind, agent, harness):
    served = served_tools(flow_agent=agent, harness=harness, work_item_id=ITEM_ID) | OWN_TOOLS[harness]
    frame = agent_frame(item=work_item(kind=kind), flow_agent=agent, harness=harness)
    named = set(TOOL_NAME.findall(frame))
    assert named, (agent, harness)
    assert named <= served, (agent, harness, named - served)
    assert ("linear_issue_create" in served) == (agent in {"start_work", "build"})
    if "linear_issue_create" in frame:
        assert "linear_issue_create" in served
    for tool in UNSERVED_TOOLS:
        assert tool not in served
        assert tool not in frame
    # The sidecar serves the note's append to every work item's agent, Start work's included.
    assert NOTE_APPEND in served
    if agent == "start_work":
        # Start work's draft enters the description only at the person's Sign off, so its frame sends nothing there,
        # and a skill's status line stays what it is with no append.
        assert NOTE_APPEND not in frame and "Append your conclusions" not in frame
        assert ("a status line is text in this chat" if harness == "anton"
                else "a status line is a `step_done` progress report") in frame
        return
    # Every other agent's frame sends conclusions there and names it as a skill's status line, in place of a
    # step_done progress report.
    assert f"within each approved step. Append your conclusions and evidence with `{NOTE_APPEND}`." in frame
    if harness == "anton":
        assert f"a status line is `{NOTE_APPEND}`, and a message to another agent is `mail_send`" in frame
    else:
        assert f"within each approved step. Append your conclusions and evidence with `{NOTE_APPEND}`. Report each" in frame
        assert f"a status line is `{NOTE_APPEND}`, a report is `library_write`" in frame
    assert "a status line is a `step_done` progress report" not in frame
    assert "a status line is text in this chat" not in frame


@pytest.mark.parametrize("harness", HARNESSES)
def test_start_works_frame_names_no_append_while_builds_and_reviews_do(harness):
    """Start work's draft enters the description only at the person's Sign off, so its frame sends neither its
    conclusions nor a skill's status line there, on every harness. Build's and Review's frames send both. The sidecar
    still serves Start work the tool, for an append the person asks for in the chat."""
    frames = {agent: agent_frame(item=work_item(kind="feature"), flow_agent=agent, harness=harness)
              for agent in ("start_work", "build", "review")}

    assert NOTE_APPEND in served_tools(flow_agent="start_work", harness=harness, work_item_id=ITEM_ID)
    assert NOTE_APPEND not in frames["start_work"]
    for agent in ("build", "review"):
        assert f"Append your conclusions and evidence with `{NOTE_APPEND}`." in frames[agent], agent
        assert f"a status line is `{NOTE_APPEND}`" in frames[agent], agent


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("kind", "agent"), [("feature", "start_work"), ("feature", "build"), ("general", "answer")])
def test_a_frame_names_no_note_append_the_sidecar_does_not_serve(kind, agent, harness, monkeypatch):
    monkeypatch.delitem(TOOLS, NOTE_APPEND)
    frame = agent_frame(item=work_item(kind=kind), flow_agent=agent, harness=harness)
    assert NOTE_APPEND not in frame and "Append your conclusions" not in frame
    if harness == "anton":
        assert "a status line is text in this chat" in frame
    else:
        assert "within each approved step. Report each" in frame
        assert "a status line is a `step_done` progress report" in frame


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_build_parts_frame_names_only_tools_the_sidecar_serves(harness):
    served = served_tools(flow_agent="build", harness=harness, work_item_id=ITEM_ID) | OWN_TOOLS[harness]
    frame = agent_frame(item=work_item(kind="feature"), flow_agent="build", harness=harness, part_label="api")
    named = set(TOOL_NAME.findall(frame))
    assert named, harness
    assert named <= served, (harness, named - served)


@pytest.mark.parametrize("agent", WORK_AGENTS)
def test_an_anton_turn_is_served_the_tools_its_turn_registers(agent):
    """An Anton turn registers Cowork's Factory tools as built-in tools (``cowork.factory.anton_bridge``), so the
    sidecar lists exactly those for it."""
    scope = SessionScope(db_uri="", user_id="", project_id="", work_item_id=ITEM_ID, harness="anton",
                         flow_agent=agent, launch_mode=None)
    registered = {tool.name for tool in agent_tools(scope=scope, session_id="chat")}

    assert registered
    assert served_tools(flow_agent=agent, harness="anton", work_item_id=ITEM_ID) == registered


@pytest.mark.parametrize(("kind", "agent", "part_label"), [
    *((kind, agent, None) for kind, agent in FLOW_CASES),
    *((kind, "build", "api") for kind, agent in FLOW_CASES if agent == "build"),
])
def test_an_anton_frame_names_only_tools_its_turn_registers_even_unquoted(kind, agent, part_label):
    """Backticks or not, every Factory tool an Anton frame names is one its turn registers or one Anton has itself."""
    served = served_tools(flow_agent=agent, harness="anton", work_item_id=ITEM_ID) | OWN_TOOLS["anton"]
    frame = agent_frame(item=work_item(kind=kind), flow_agent=agent, harness="anton", part_label=part_label)
    named = {name for name in TOOLS if re.search(rf"\b{name}\b", frame)}
    assert named <= served, (kind, agent, named - served)
