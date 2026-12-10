"""The launch frame names each agent, its stops and its hand-off, and only the tools the sidecar serves."""

import re
from datetime import datetime, timezone
from typing import get_args

import pytest

from cowork.factory.handoffs import flow_agents
from cowork.factory.launch_frame import (
    FRAME_MAX_CHARS,
    FRAME_TITLE_MAX_CHARS,
    TOOL_NAME,
    FrameHarness,
    agent_frame,
    part_label_of,
    served_tools,
    with_frame,
)
from cowork.factory.starter_skills import AGENT_SKILLS
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent, Part, WorkItem, WorkKind


NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
TITLE = "Add retries to the upload client"
HARNESSES: tuple[FrameHarness, ...] = get_args(FrameHarness)
#: Tools the sidecar does not serve to a work-item agent, so no frame names them.
UNSERVED_TOOLS = (
    "resume_card_write", "work_item_note_append", "linear_issue_create", "pr_create_draft", "part_set", "estimate_set",
)
#: Each agent on each kind it runs on, with the kind as the frame writes it.
RUNS: list[tuple[FlowAgent, WorkKind | None, str]] = [
    ("start_work", "feature", "feature"),
    ("start_work", "small_fix", "small fix"),
    ("start_work", "debug", "debug"),
    ("start_work", "general", "general"),
    ("start_work", None, "no kind"),
    ("build", "feature", "feature"),
    ("debug", "debug", "debug"),
    ("review", "feature", "feature"),
    ("review", "debug", "debug"),
    ("pr_review", "pr_review", "pr review"),
    ("answer", "general", "general"),
]
#: Every agent and kind a flow reaches, for the checks that hold on all of them.
EVERY_RUN: list[tuple[FlowAgent, WorkKind | None]] = [
    (agent, kind) for kind in (*get_args(WorkKind), None) for agent in flow_agents(kind)
]
STOP_LINE = re.compile(r"^- (?P<name>.+?) \((?P<step>[a-z_]+)\): ")


def work_item(*, kind: WorkKind | None, title: str = TITLE, parts: list[Part] | None = None) -> WorkItem:
    return WorkItem(
        id="wi_12", number=12, title=title, project_id="project_1", owner_user_id="user_1", work_kind=kind,
        parts=parts or [], created_at=NOW, updated_at=NOW,
    )


def part(*, label: str, session_id: str | None) -> Part:
    return Part(
        label=label, behavior="Serves the endpoint", repository_ids=["resource_1"], low_hours=1.0, high_hours=2.0,
        session_id=session_id, state="running",
    )


def stops_of(frame: str) -> list[tuple[str, str]]:
    """Each stop line's name and step id, in order."""
    return [(match["name"], match["step"]) for line in frame.splitlines() if (match := STOP_LINE.match(line))]


def stop_line(frame: str, step: str) -> str:
    return next(line for line in frame.splitlines() if (match := STOP_LINE.match(line)) and match["step"] == step)


def line_starting(frame: str, prefix: str) -> str:
    return next(line for line in frame.splitlines() if line.startswith(prefix))


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("flow_agent", "kind", "kind_text"), RUNS)
def test_identity_line_names_the_agent_item_and_job_skill(flow_agent, kind, kind_text, harness):
    frame = agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness=harness)

    slug = AGENT_SKILLS[flow_agent]
    skill = f"cowork-factory:{slug}" if harness == "claude_code" else slug
    assert frame.splitlines()[0] == (
        f"You are {FLOW_AGENT_LABELS[flow_agent]} on work item 12 ({kind_text}), \"{TITLE}\". "
        f"Read it with `work_item_get` for wi_12. Your job skill is {skill}."
    )


SIGN_OFF = ("Your sign-off", "sign_off")


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("flow_agent", "kind", "expected"), [
    ("start_work", "feature", [SIGN_OFF, ("Create the ticket", "create_ticket")]),
    ("start_work", "small_fix", [SIGN_OFF, ("Create the ticket", "create_ticket")]),
    ("start_work", "debug", [SIGN_OFF, ("Create the ticket", "create_ticket")]),
    ("start_work", None, [SIGN_OFF, ("Create the ticket", "create_ticket")]),
    ("start_work", "general", [SIGN_OFF]),
    ("build", "feature", [("The plan go", "plan"), SIGN_OFF]),
    ("debug", "debug", [("The plan go", "plan_fix"), SIGN_OFF]),
    ("review", "feature", [("The fix plan go", "fix_plan"), SIGN_OFF, ("Ask for reviews", "ask_for_reviews")]),
    ("review", "debug", [("The fix plan go", "fix_plan"), SIGN_OFF, ("Ask for reviews", "ask_for_reviews")]),
    ("pr_review", "pr_review", [SIGN_OFF, ("Post", "post")]),
])
def test_stops_come_in_order_with_their_step_ids(flow_agent, kind, expected, harness):
    frame = agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness=harness)

    assert stops_of(frame) == expected
    assert "These are your stops, whatever any skill says." in frame
    assert "You have no stops." not in frame


@pytest.mark.parametrize("harness", HARNESSES)
def test_answer_has_no_stops(harness):
    frame = agent_frame(item=work_item(kind="general"), flow_agent="answer", harness=harness)

    assert stops_of(frame) == []
    assert "You have no stops." in frame.splitlines()
    assert "These are your stops" not in frame


@pytest.mark.parametrize(("flow_agent", "kind", "step"), [
    ("build", "feature", "plan"), ("debug", "debug", "plan_fix"), ("review", "feature", "fix_plan"),
])
def test_claude_code_plan_go_uses_plan_mode(flow_agent, kind, step):
    line = stop_line(agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness="claude_code"), step)

    assert "call EnterPlanMode" in line
    assert "present the plan with ExitPlanMode" in line
    assert "An ExitPlanMode error is never a go." in line
    assert "8,192" not in line
    if flow_agent == "build":
        assert f"For a split, call `step_done` with agent_step \"{step}\", the summary and parts" in line
    else:
        assert "parts" not in line


@pytest.mark.parametrize(("flow_agent", "kind", "step"), [
    ("build", "feature", "plan"), ("debug", "debug", "plan_fix"), ("review", "feature", "fix_plan"),
])
def test_codex_engine_plan_go_reports_the_plan_step_and_ends_the_turn(flow_agent, kind, step):
    line = stop_line(agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness="codex_engine"), step)

    assert f"call `step_done` with agent_step \"{step}\" and the plan summary" in line
    assert "and no next." in line
    assert "under 8,192 characters" in line
    assert "Then end your turn" in line
    assert "PlanMode" not in line
    if flow_agent == "build":
        assert "its parts for a split" in line
    else:
        assert "parts" not in line


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("kind", ["feature", "general", None])
def test_start_work_sign_off_asks_approve_or_revise(kind, harness):
    line = stop_line(agent_frame(item=work_item(kind=kind), flow_agent="start_work", harness=harness), "sign_off")

    assert "`ask_user`" in line
    assert "the choices Approve and Revise" in line
    assert "Hand off only after Approve." in line
    assert "end your turn" not in line


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("flow_agent", "kind"), [
    ("build", "feature"), ("debug", "debug"), ("review", "feature"), ("review", "debug"), ("pr_review", "pr_review"),
])
def test_other_sign_offs_end_the_turn_and_read_the_decision(flow_agent, kind, harness):
    line = stop_line(agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness=harness), "sign_off")

    assert "then end your turn" in line
    assert "On your next turn, read sign_off with `work_item_get`." in line
    assert "ask_user" not in line


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("flow_agent", "kind", "following"), [
    ("start_work", "feature", "\"build\""),
    ("start_work", "small_fix", "\"build\""),
    ("start_work", "debug", "\"debug\""),
    ("start_work", "general", "\"answer\""),
    ("start_work", None, "\"build\""),
    ("build", "feature", "\"review\""),
    ("debug", "debug", "\"review\""),
    ("review", "feature", "null"),
    ("review", "debug", "null"),
    ("pr_review", "pr_review", "null"),
    ("answer", "general", "null"),
])
def test_hand_off_names_the_following_agent(flow_agent, kind, following, harness):
    frame = agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness=harness)

    line = line_starting(frame, "To hand off:")
    assert f"call `step_done` with a summary and next set to {following}." in line
    assert line.endswith("Never start the next agent yourself.")


@pytest.mark.parametrize("harness", HARNESSES)
def test_coordinator_and_missing_item_get_no_frame(harness):
    assert agent_frame(item=work_item(kind="feature"), flow_agent="coordinator", harness=harness) == ""
    assert agent_frame(item=None, flow_agent="start_work", harness=harness) == ""
    assert agent_frame(item=None, flow_agent="build", harness=harness, part_label="api") == ""


@pytest.mark.parametrize("harness", HARNESSES)
def test_build_part_gets_a_child_frame_with_no_stops(harness):
    frame = agent_frame(item=work_item(kind="feature"), flow_agent="build", harness=harness, part_label="api")

    assert frame.splitlines()[0].startswith(f"You are part \"api\" of Build on work item 12 (feature), \"{TITLE}\".")
    assert "Read it with `work_item_get` for wi_12." in frame
    assert "You have no stops and no hand-off: the parent Build owns" in frame
    assert "message the parent Build with `mail_send`" in frame
    assert stops_of(frame) == []
    assert "These are your stops" not in frame
    assert "next set to" not in frame


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("flow_agent", "kind"), EVERY_RUN)
def test_frame_names_only_served_tools(flow_agent, kind, harness):
    frame = agent_frame(item=work_item(kind=kind), flow_agent=flow_agent, harness=harness)
    served = served_tools(flow_agent=flow_agent, harness=harness, work_item_id="wi_12")

    assert set(TOOL_NAME.findall(frame)) <= served
    for tool in UNSERVED_TOOLS:
        assert tool not in served
        assert tool not in frame
    assert "a status line is a `step_done` progress report" in frame


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize(("flow_agent", "kind", "part_label"), [
    *((agent, kind, None) for agent, kind in EVERY_RUN),
    *(("build", kind, "api") for kind in get_args(WorkKind) if "build" in flow_agents(kind)),
])
def test_frame_keeps_its_size_bound_with_a_long_title(flow_agent, kind, part_label, harness):
    long_title = "x" * 10_000
    frame = agent_frame(
        item=work_item(kind=kind, title=long_title), flow_agent=flow_agent, harness=harness, part_label=part_label,
    )

    assert len(frame) <= FRAME_MAX_CHARS
    assert f"\"{'x' * (FRAME_TITLE_MAX_CHARS - 1)}…\"" in frame
    assert "x" * FRAME_TITLE_MAX_CHARS not in frame


def test_title_at_the_bound_is_kept_whole():
    title = "x" * FRAME_TITLE_MAX_CHARS
    frame = agent_frame(item=work_item(kind="feature", title=title), flow_agent="build", harness="claude_code")

    assert f"\"{title}\"" in frame
    assert "…" not in frame


def test_with_frame_puts_the_frame_first_and_drops_empty_parts():
    assert with_frame("", "") == ""
    assert with_frame("F", "") == "F"
    assert with_frame("", "M") == "M"
    assert with_frame("F", "M", None, "P") == "F\n\nM\n\nP"


def test_part_label_of_finds_the_session_part():
    item = work_item(kind="feature", parts=[
        part(label="web", session_id=None),
        part(label="api", session_id="build-12-api"),
    ])

    assert part_label_of(item=item, session_id="build-12-api") == "api"
    assert part_label_of(item=item, session_id="build-12") is None
    assert part_label_of(item=work_item(kind="feature"), session_id="build-12-api") is None
    assert part_label_of(item=None, session_id="build-12-api") is None
