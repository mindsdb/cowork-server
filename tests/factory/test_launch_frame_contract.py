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
from cowork.factory.launch_frame import (
    AGENT_FRAMES, CLAUDE_CODE_READS_APART, FrameHarness, agent_frame, frame_step_ids, served_tools,
)
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.stage_steps import StageStep, default_steps, resolve_steps
from cowork.factory.starter_skills import AGENT_SKILLS
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.services.skills import BUILTIN_SKILLS_DIR
from tests.factory.test_launch_frame import HARNESSES, ITEM_ID, TOOL_NAME, line_starting, stops_of, work_item

#: Tools the sidecar does not serve to a work-item agent, so no frame names them.
UNSERVED_TOOLS = ("part_set",)
#: The tool that appends to the work item's note, which the sidecar serves every work item's agent.
NOTE_APPEND = "work_item_note_append"
#: The frame's one sentence on the note's append, bounded to a few lines of what changed, once, before the agent's
#: sign-off, and the same before Answer's hand-off, since Answer has no sign-off.
APPEND_BEFORE_SIGN_OFF = (f"With `{NOTE_APPEND}`, append to the description a few lines of what changed, once, before "
                          "your sign-off.")
APPEND_BEFORE_HAND_OFF = (f"With `{NOTE_APPEND}`, append to the description a few lines of what changed, once, before "
                          "your hand-off.")
#: What a skill's status line is in a frame, on every agent: a progress report, never an append to the description.
STATUS_LINE: dict[FrameHarness, str] = {
    "claude_code": "a status line is a `step_done` progress report",
    "codex_engine": "a status line is a `step_done` progress report",
    "anton": "a status line is text in this chat",
}
#: The agents whose stage has steps. A sub-session has no stage.
WORK_AGENTS: tuple[FlowAgent, ...] = tuple(agent for agent in AGENT_SKILLS if agent not in ("coordinator", "sub_session"))
#: A numbered step in a job skill, such as "1. **Picks.** `picks`." or "2. **Verify** on a Debug work item. `verify`."
NUMBERED_STEP = re.compile(r"^\d+\. \*\*.*$", re.MULTILINE)
STEP_ID = re.compile(r"^\d+\. \*\*[^*\n]+\*\*[^`\n]* `([a-z_]+)`\.")
#: Every agent on every kind whose flow holds it, the item with no kind included.
FLOW_CASES = tuple((kind, agent) for kind in (*get_args(WorkKind), None) for agent in flow_agents(kind))
#: The tools a harness registers itself that its frame may name, from that harness's own definitions.
OWN_TOOLS: dict[FrameHarness, frozenset[str]] = {
    "claude_code": frozenset(), "codex_engine": frozenset(), "anton": frozenset({ASK_USER_TOOL.name}),
}


def named_tools(frame: str) -> set[str]:
    """The backticked names in ``frame``, leaving out the shell commands its read line names, which are no tools."""
    return set(TOOL_NAME.findall(frame.replace(CLAUDE_CODE_READS_APART, "")))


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
    named = named_tools(frame)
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
    # A skill's status line stays a progress report on every agent, so no status line becomes a version of the
    # description.
    assert STATUS_LINE[harness] in frame
    assert f"a status line is `{NOTE_APPEND}`" not in frame
    if agent == "start_work":
        # Start work's draft enters the description only at the person's Sign off, so its frame sends nothing there.
        assert NOTE_APPEND not in frame and "a few lines of what changed" not in frame
        assert "Submit the ticket draft for sign-off. Save Plan's findings on the work item's shared findings page." in frame
        return
    # Every other agent's frame names the tool once, in one sentence that bounds the append: a few lines of what
    # changed, once, before the agent's sign-off, or before Answer's hand-off.
    sentence = APPEND_BEFORE_HAND_OFF if agent == "answer" else APPEND_BEFORE_SIGN_OFF
    assert f"within each approved step. {sentence}" in frame
    assert frame.count(NOTE_APPEND) == 1
    if harness != "anton":
        assert f"within each approved step. {sentence} Report each" in frame


@pytest.mark.parametrize("harness", HARNESSES)
def test_start_works_frame_names_no_append_while_builds_and_reviews_do(harness):
    """Start work's draft enters the description only at the person's Sign off, so its frame names no append, on every
    harness. Build's and Review's frames append a few lines of what changed, once, before their sign-off, and keep a
    skill's status line a progress report. The sidecar still serves Start work the tool, for an append the person asks
    for in the chat."""
    frames = {agent: agent_frame(item=work_item(kind="feature"), flow_agent=agent, harness=harness)
              for agent in ("start_work", "build", "review")}

    assert NOTE_APPEND in served_tools(flow_agent="start_work", harness=harness, work_item_id=ITEM_ID)
    assert NOTE_APPEND not in frames["start_work"]
    for agent in ("build", "review"):
        assert APPEND_BEFORE_SIGN_OFF in frames[agent], agent
        assert STATUS_LINE[harness] in frames[agent], agent


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("kind", "agent"), [("feature", "start_work"), ("feature", "build"), ("general", "answer")])
def test_a_frame_names_no_note_append_the_sidecar_does_not_serve(kind, agent, harness, monkeypatch):
    monkeypatch.delitem(TOOLS, NOTE_APPEND)
    frame = agent_frame(item=work_item(kind=kind), flow_agent=agent, harness=harness)
    assert NOTE_APPEND not in frame and "a few lines of what changed" not in frame
    assert STATUS_LINE[harness] in frame
    if harness != "anton":
        assert "within each approved step. Report each" in frame


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_build_parts_frame_names_only_tools_the_sidecar_serves(harness):
    served = served_tools(flow_agent="build", harness=harness, work_item_id=ITEM_ID) | OWN_TOOLS[harness]
    frame = agent_frame(item=work_item(kind="feature"), flow_agent="build", harness=harness, part_label="api")
    named = named_tools(frame)
    assert named, harness
    assert named <= served, (harness, named - served)
    # The parent Build appends what changed before its sign-off, so a part names no append, and a skill's status
    # line stays a progress report there too.
    assert NOTE_APPEND not in frame
    assert STATUS_LINE[harness] in frame


@pytest.mark.parametrize("agent", (*WORK_AGENTS, "sub_session"))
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


def declared(*, flow_agent: FlowAgent, steps: str) -> list[StageStep]:
    """The steps a launch on a feature records for a skill that declares ``steps``."""
    resolved, _ = resolve_steps(declaration=steps, flow_agent=flow_agent, work_kind="feature", edits=False)
    assert resolved is not None
    return resolved


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("agent", ["start_work", "build", "review"])
def test_a_frame_names_the_stops_a_skill_declares_beside_factorys_own(agent, harness):
    item = work_item(kind="feature")
    plain = agent_frame(item=item, flow_agent=agent, harness=harness)
    frame = agent_frame(item=item, flow_agent=agent, harness=harness,
                        stage_steps=declared(flow_agent=agent, steps="design: Design (stop), lint: Lint, risks: Risks (stop)"))
    skill_stops = line_starting(frame, "- Skill stops: ")
    # Only the stops, in the stage's order, by id: the author's labels stay out of the frame.
    assert skill_stops.startswith("- Skill stops: design, risks. ")
    assert "call `step_done` with its agent_step and a summary" in skill_stops
    assert "Design" not in skill_stops
    # Factory's own stops stay, word for word, and the skill's follow them.
    assert stops_of(frame) == stops_of(plain)
    lines = frame.splitlines()
    assert lines[lines.index(skill_stops) - 1].startswith("- ")
    assert "Skill stops" not in plain


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("kind", "agent"), FLOW_CASES)
def test_a_skill_that_declares_no_stop_leaves_the_frame_as_it_is(kind, agent, harness):
    item = work_item(kind=kind)
    plain = agent_frame(item=item, flow_agent=agent, harness=harness)
    for steps in (None, default_steps(agent, kind), [StageStep(id="lint", label="Lint", kind="work")]):
        assert agent_frame(item=item, flow_agent=agent, harness=harness, stage_steps=steps) == plain


def test_reviews_frame_names_push_fixes_as_the_person_renamed_it():
    item = work_item(kind="feature")
    plain = agent_frame(item=item, flow_agent="review", harness="claude_code")
    renamed = agent_frame(item=item, flow_agent="review", harness="claude_code",
                          stage_steps=[StageStep(id="push_fixes", label="Ship the fixes", kind="work")])
    assert "At Push fixes, after the fix plan approval" in plain
    assert renamed == plain.replace("At Push fixes, ", 'At "Ship the fixes", ')


@pytest.mark.parametrize("agent", ["start_work", "build", "review"])
def test_an_anton_frame_sends_no_skill_stop_to_ask_user(agent):
    """Anton turns the approvals of a skill written for another tool into ``ask_user`` questions. The Inbox alone
    answers a skill stop, so the frame leaves those out."""
    frame = agent_frame(item=work_item(kind="feature"), flow_agent=agent, harness="anton",
                        stage_steps=declared(flow_agent=agent, steps="design: Design (stop)"))
    approvals = line_starting(frame, "In a skill written for another tool, ")
    assert approvals.startswith("In a skill written for another tool, except at the skill stops above, an approval ")


@pytest.mark.parametrize(("steps", "before_plan"), [
    ("scope: Scope (stop), verify", True), ("risks: Risks (stop), push_fixes", False), ("scope: Scope, verify", False),
])
def test_a_claude_code_writer_reports_a_stop_that_comes_before_its_plan_first(steps, before_plan):
    """Its plan goes through ExitPlanMode, which nothing refuses while the stop is owed, and its frame holds every
    other report made in plan mode until that plan is approved."""
    def frame(harness: FrameHarness) -> str:
        return agent_frame(item=work_item(kind="feature"), flow_agent="review", harness=harness,
                           stage_steps=declared(flow_agent="review", steps=steps))

    first = "Skill stops before your plan (scope) come first: report each before you call EnterPlanMode."
    assert (first in frame("claude_code")) is before_plan
    assert first not in frame("codex_engine")


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_labeled_build_that_kept_its_steps_reads_the_whole_frame(harness):
    """A launch records no steps for a part of an approved split, so one that did owns its stage, whatever label its
    proposal carries."""
    item = work_item(kind="feature")
    steps = declared(flow_agent="build", steps="design: Design (stop), code")
    whole = agent_frame(item=item, flow_agent="build", harness=harness, stage_steps=steps)
    assert agent_frame(item=item, flow_agent="build", harness=harness, stage_steps=steps, part_label="api") == whole
    part = agent_frame(item=item, flow_agent="build", harness=harness, part_label="api")
    assert stops_of(part) == [] != stops_of(whole)
