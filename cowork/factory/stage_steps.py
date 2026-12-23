"""The ordered progress and approval steps of one Factory stage attempt."""

import re
from collections.abc import Sequence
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
CUSTOMIZABLE_STAGES: frozenset[FlowAgent] = frozenset({"start_work", "build", "review"})
# The ids a skill can't give its own step. An id of a Factory stop stays reserved even where the stop belongs to an
# agent that takes no declaration, such as ``post``. A step shown under that id then always means the gate that
# Factory enforces, never a skill's own step.
_RESERVED = FACTORY_STOPS | {"picks", "draft_pr", "pr_create_draft", "verify"} | {
    step for stage in CUSTOMIZABLE_STAGES for step in DEFAULT_STEP_IDS[stage]
}
_ID = re.compile(r"[a-z][a-z0-9_-]{0,47}")
_MARKER = re.compile(r"\(\s*(?:(?P<stop>stop)|work)\s*\)\Z", re.IGNORECASE)
# A marker that ``_MARKER`` doesn't take: one at the end such as ``(stop).``, ``[work]``, ``( stop`` or ``stop)``, and
# any bracket that opens with the word stop, such as ``(stop for review)``. Read as plain text, it would turn a stop
# into a work step that waits for nobody. Parentheses around other words, such as ``Check (scope of work)``, are part
# of the label.
_OPENING, _CLOSING = r"(\[{<（［｛【「『〔", r")\]}>）］｝】」』〕"
_BROKEN_MARKER = re.compile(
    rf"[{_OPENING}]\s*(?:stop|work)\b\W*\Z"
    rf"|(?:\A|[{_CLOSING}])[^{_OPENING}{_CLOSING}]*\b(?:stop|work)\s*[{_CLOSING}]\W*\Z"
    rf"|[{_OPENING}](?:[^\w{_OPENING}{_CLOSING}]|_)*stop(?![^\W_])",
    re.IGNORECASE,
)

StepsErrorCode = Literal["id", "label", "marker", "repeated", "too_long", "too_many", "one_line", "order", "reserved"]


class StepsError(ValueError):
    """Why a declaration can't be used. ``code`` names the reason for a client that shows its own words."""

    def __init__(self, code: StepsErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: StepsErrorCode = code


class StageStep(BaseModel):
    """A null label selects the translated Factory name for this built-in step."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    label: str | None = None
    kind: Literal["work", "stop"]


def _built_in(step_id: str) -> StageStep:
    return StageStep(id=step_id, kind="stop" if step_id in FACTORY_STOPS else "work")


def declaration_text(value: str) -> str:
    """The declaration without the space around it. Anton stores an empty YAML value as the text ``None``, which
    reads as empty here."""
    text = value.strip()
    return "" if text == "None" else text


def parse_declaration(value: str) -> list[StageStep]:
    """Parse the flat metadata string. A bare id references a built-in step."""
    text = declaration_text(value)
    if not text:
        return []
    if len(text) > 2048:
        raise StepsError("too_long", "Use at most 2048 characters for the stage steps.")
    if not text.isprintable():
        raise StepsError("one_line", "Write the stage declaration on one line, using printable characters.")
    if text.count(",") >= 24:
        raise StepsError("too_many", "Use at most 24 entries for the stage steps.")
    seen: set[str] = set()
    entries: list[StageStep] = []
    for item in text.split(","):
        step_id, separator, label = item.partition(":")
        step_id, label = step_id.strip(), label.strip()
        if not _ID.fullmatch(step_id):
            raise StepsError("id", "Use a lowercase step id, starting with a letter, up to 48 characters.")
        if step_id in seen:
            raise StepsError("repeated", f"The stage steps repeat {step_id}.")
        seen.add(step_id)
        if not separator:
            if step_id not in _RESERVED:
                raise StepsError("label", f"Give {step_id} a label after its id and a colon.")
            entries.append(_built_in(step_id))
            continue
        marker = _MARKER.search(label)
        if marker is not None:
            label = label[:marker.start()].rstrip()
        if _BROKEN_MARKER.search(label):
            raise StepsError("marker", f"Write the marker of {step_id} as (stop) or (work), at the end of its label.")
        if not label or len(label) > 80:
            raise StepsError("label", f"Use a single-line label of 1 to 80 characters for {step_id}.")
        entries.append(StageStep(id=step_id, label=label, kind="stop" if marker and marker["stop"] else "work"))
    return entries


def check_declaration(value: str) -> None:
    """Refuse at save each declaration that a launch would hold for, or whose entry it would leave out. A launch
    keeps Factory's own step in place of a labeled entry with its id."""
    for entry in parse_declaration(value):
        if entry.label is not None and entry.id in _RESERVED:
            raise StepsError("reserved", f"Use another id for {entry.id}, which is one of Factory's own steps.")
    # A saved skill can run any of the stages, and only a launch knows which.
    for flow_agent in CUSTOMIZABLE_STAGES:
        resolve_steps(declaration=value, flow_agent=flow_agent, work_kind=None)


def _stage_order(flow_agent: FlowAgent) -> list[StageStep]:
    """The stage's built-in steps in order, with those that only some kinds of work have."""
    ids = DEFAULT_STEP_IDS.get(flow_agent, ())
    if flow_agent == "review":
        ids = ("verify", *ids)
    return [_built_in(step_id) for step_id in ids]


def _kind_has(*, step: StageStep, flow_agent: FlowAgent, work_kind: WorkKind | None) -> bool:
    """Whether this kind of work has the built-in step. General creates no ticket, and only Debug verifies its fix."""
    if flow_agent == "start_work" and step.id == "create_ticket":
        return work_kind != "general"
    if flow_agent == "review" and step.id == "verify":
        return work_kind == "debug"
    return True


def default_steps(flow_agent: FlowAgent, work_kind: WorkKind | None) -> list[StageStep]:
    return [step for step in _stage_order(flow_agent)
            if _kind_has(step=step, flow_agent=flow_agent, work_kind=work_kind)]


def resolve_steps(
    *, declaration: str, flow_agent: FlowAgent, work_kind: WorkKind | None,
) -> tuple[list[StageStep] | None, list[StageStep]]:
    """Merge additions into the role's defaults. Also return the entries that tried to redeclare a Factory step,
    which are left out of the steps, so the caller can tell which of them asked for a stop.

    A run of additions goes before its following ordinary anchor, or immediately after its preceding
    anchor. With no anchors it goes before Sign-off. An anchor holds its place on a kind of work that
    lacks its step, so a declaration gives every kind the same order. A bare id of any other Factory
    step places nothing. A declaration cannot reorder Factory's steps.
    """
    if flow_agent not in CUSTOMIZABLE_STAGES:
        return None, []
    order = _stage_order(flow_agent)
    ordinary = {step.id: index for index, step in enumerate(order) if step.kind == "work"}
    additions: dict[int, list[StageStep]] = {}
    pending: list[StageStep] = []
    reserved: list[StageStep] = []
    previous = -1
    for entry in parse_declaration(declaration):
        if entry.id not in _RESERVED:
            pending.append(entry)
        elif entry.label is not None:
            reserved.append(entry)
        elif entry.id in ordinary:
            index = ordinary[entry.id]
            if index <= previous:
                raise StepsError("order", "List ordinary Factory step ids in their existing order.")
            additions[index] = pending
            pending = []
            previous = index
    index = previous + 1 if previous >= 0 else next(i for i, step in enumerate(order) if step.id == "sign_off")
    additions.setdefault(index, []).extend(pending)
    if not any(additions.values()):
        return None, reserved
    steps: list[StageStep] = []
    for index, step in enumerate(order):
        steps.extend(additions.get(index, ()))
        if _kind_has(step=step, flow_agent=flow_agent, work_kind=work_kind):
            steps.append(step)
    return steps, reserved


def steps_for_session(*, session: "Session", session_id: str | None, flow_agent: FlowAgent,
                      work_kind: WorkKind | None) -> list[StageStep]:
    """Read the same launch snapshot the work item projects. Older launches use the built-in lists."""
    from cowork.factory.models import FactorySessionRow

    row = session.get(FactorySessionRow, session_id) if session_id else None
    if row is not None and row.projection.get("flow_agent") == flow_agent and row.projection.get("stage_steps"):
        steps = [StageStep.model_validate(step) for step in row.projection["stage_steps"]]
        # Plan can pick General at sign-off after a launch that had no kind.
        return [step for step in steps if _kind_has(step=step, flow_agent=flow_agent, work_kind=work_kind)]
    return default_steps(flow_agent, work_kind)


def stage_steps_instruction(steps: Sequence[StageStep] | None) -> str:
    """Use ids only in the launch frame. Skill authors' display labels appear on the work item."""
    if not steps:
        return ""
    order = ", ".join(step.id + (" (skill stop)" if step.label and step.kind == "stop" else "") for step in steps)
    return (f"Stage steps in order: {order}. Report each custom work step with step_done(agent_step). "
            "At a skill stop send its agent_step and summary with step_done, omit next, and wait for the person's answer.")
