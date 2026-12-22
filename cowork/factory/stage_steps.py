"""The ordered progress and approval steps of one Factory stage attempt."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from cowork.factory.work_item_contracts import FlowAgent, WorkKind

if TYPE_CHECKING:
    from sqlmodel import Session


DEFAULT_STEP_IDS: dict[FlowAgent, tuple[str, ...]] = {
    "start_work": ("draft", "ticket_draft", "sign_off", "create_ticket"),
    "build": ("plan", "code", "sign_off"),
    "review": ("fix_plan", "push_fixes", "sign_off", "ask_for_reviews"),
    "debug": ("reproduce", "find_cause", "plan_fix", "fix", "sign_off"),
    "pr_review": ("read_ask", "review", "reconcile", "draft_comments", "sign_off", "post"),
    "answer": ("answer",),
}
FACTORY_STOPS = frozenset({"plan", "fix_plan", "plan_fix", "sign_off", "create_ticket", "ask_for_reviews", "post"})
_RESERVED = FACTORY_STOPS | {"picks", "draft_pr", "pr_create_draft", "verify"} | {
    step for steps in DEFAULT_STEP_IDS.values() for step in steps
}
CUSTOMIZABLE_STAGES = {"start_work", "build", "review"}
_ID = re.compile(r"[a-z][a-z0-9_-]{0,47}")


class StageStep(BaseModel):
    """A null label selects the translated Factory name for this built-in step."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    label: str | None = None
    kind: Literal["work", "stop"]


@dataclass(frozen=True)
class _Declaration:
    id: str
    label: str | None
    kind: Literal["work", "stop"]


def parse_declaration(value: str) -> list[_Declaration]:
    """Parse the flat metadata string. A bare id references an ordinary built-in step."""
    if not value:
        return []
    if len(value) > 2048:
        raise ValueError("Use at most 2048 characters for the stage steps.")
    if not value.isprintable():
        raise ValueError("Write the stage declaration on one line, using printable characters.")
    if not value.strip():
        return []
    if value.count(",") >= 24:
        raise ValueError("Use at most 24 entries for the stage steps.")
    seen: set[str] = set()
    entries: list[_Declaration] = []
    for item in value.split(","):
        step_id, separator, text = item.strip().partition(":")
        step_id = step_id.strip()
        if not _ID.fullmatch(step_id):
            raise ValueError("Use a lowercase step id, starting with a letter, up to 48 characters.")
        if step_id in seen:
            raise ValueError(f"The stage steps repeat {step_id}.")
        seen.add(step_id)
        text = text.strip()
        stop = text.endswith(" (stop)")
        label = text.removesuffix(" (stop)").rstrip() if stop else text.removesuffix(" (work)").rstrip()
        if separator and (text in {"(stop)", "(work)"} or not label or len(label) > 80 or not label.isprintable()):
            raise ValueError(f"Use a single-line label of 1 to 80 characters for {step_id}.")
        if not separator and step_id not in _RESERVED:
            raise ValueError(f"Give {step_id} a label after its id and a colon.")
        entries.append(_Declaration(step_id, label if separator else None, "stop" if stop else "work"))
    return entries


def default_steps(flow_agent: FlowAgent, work_kind: WorkKind | None) -> list[StageStep]:
    ids = DEFAULT_STEP_IDS.get(flow_agent, ())
    if flow_agent == "start_work" and work_kind == "general":
        ids = tuple(step for step in ids if step != "create_ticket")
    elif flow_agent == "review" and work_kind == "debug":
        ids = ("verify", *ids)
    return [StageStep(id=step, kind="stop" if step in FACTORY_STOPS else "work") for step in ids]


def resolve_steps(*, declaration: str, flow_agent: FlowAgent, work_kind: WorkKind | None) -> tuple[list[StageStep] | None, list[str]]:
    """Merge additions into the role's defaults; return the ids that tried to redeclare a Factory step.

    A run of additions goes before its following ordinary anchor, or immediately after its preceding
    anchor. With no anchors it goes before Sign-off. A declaration cannot reorder Factory's steps.
    """
    if flow_agent not in CUSTOMIZABLE_STAGES or not declaration:
        return None, []
    defaults = default_steps(flow_agent, work_kind)
    ordinary = {step.id: index for index, step in enumerate(defaults) if step.kind == "work"}
    additions: dict[int, list[StageStep]] = {}
    pending: list[StageStep] = []
    reserved: list[str] = []
    previous = -1
    for entry in parse_declaration(declaration):
        if entry.id not in _RESERVED:
            pending.append(StageStep(id=entry.id, label=entry.label, kind=entry.kind))
        elif entry.id in ordinary and entry.label is None:
            index = ordinary[entry.id]
            if index <= previous:
                raise ValueError("List ordinary Factory step ids in their existing order.")
            additions[index] = pending
            pending = []
            previous = index
        else:
            reserved.append(entry.id)
    index = previous + 1 if previous >= 0 else next(i for i, step in enumerate(defaults) if step.id == "sign_off")
    additions.setdefault(index, []).extend(pending)
    if not any(additions.values()):
        return None, reserved
    steps: list[StageStep] = []
    for index, step in enumerate(defaults):
        steps.extend(additions.get(index, ()))
        steps.append(step)
    steps.extend(additions.get(len(defaults), ()))
    return steps, reserved


def steps_for_session(*, session: "Session", session_id: str | None, flow_agent: FlowAgent,
                      work_kind: WorkKind | None) -> list[StageStep]:
    """Read the same launch snapshot the work item projects. Older launches use the built-in lists."""
    from cowork.factory.models import FactorySessionRow

    row = session.get(FactorySessionRow, session_id) if session_id else None
    if row is not None and row.projection.get("flow_agent") == flow_agent and row.projection.get("stage_steps"):
        steps = [StageStep.model_validate(step) for step in row.projection["stage_steps"]]
        # Plan can pick General at sign-off after a launch that had no kind.
        return [step for step in steps if not (
            step.id == "create_ticket" and flow_agent == "start_work" and work_kind == "general"
        )]
    return default_steps(flow_agent, work_kind)


def stage_steps_instruction(steps: Sequence[StageStep] | None) -> str:
    """Use ids only in the launch frame. Skill authors' display labels appear on the work item."""
    if not steps:
        return ""
    order = ", ".join(step.id + (" (skill stop)" if step.label and step.kind == "stop" else "") for step in steps)
    return (f"Stage steps in order: {order}. Report each custom work step with step_done(agent_step). "
            "At a skill stop send its agent_step and summary with step_done, omit next, and wait for the person's answer.")
