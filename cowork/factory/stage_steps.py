"""The ordered progress and approval steps of one Factory stage attempt."""

import itertools
import json
import re
import unicodedata
from collections.abc import Collection, Sequence
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from cowork.factory.work_item_contracts import FlowAgent, WorkKind

if TYPE_CHECKING:
    from sqlmodel import Session


DEFAULT_STEP_IDS: dict[FlowAgent, tuple[str, ...]] = {
    "start_work": ("draft", "ticket_draft", "sign_off", "create_ticket"),
    "build": ("plan", "code", "sign_off"),
    "review": ("fix_plan", "push_fixes", "sign_off"),
    "debug": ("reproduce", "find_cause", "plan_fix", "fix", "sign_off"),
    "pr_review": ("read_ask", "review", "reconcile", "draft_comments", "sign_off", "post"),
    "answer": ("answer",),
}
FACTORY_STOPS = frozenset({"plan", "fix_plan", "plan_fix", "sign_off", "create_ticket", "post"})
#: The work step each writer goes on to once its plan is approved, the one after its plan's stop. The line that starts
#: the build turn finds it by id (``engine_plan_go.plan_go_line``), so a person can rename it and never remove it.
BUILD_STEPS: dict[FlowAgent, str] = {
    agent: after for agent, ids in DEFAULT_STEP_IDS.items() for before, after in itertools.pairwise(ids)
    if before in FACTORY_STOPS and after not in FACTORY_STOPS
}
CUSTOMIZABLE_STAGES: frozenset[FlowAgent] = frozenset({"start_work", "build", "review"})
#: The metadata key of a stage skill's own declaration, and the keys a kind of work's skill declares the steps of its
#: stages under. A kind's key replaces the stage skill's declaration for that kind alone.
STEPS_KEY = "cowork.steps"
KIND_STEP_KEYS: dict[FlowAgent, str] = {
    "start_work": f"{STEPS_KEY}.start-work", "build": f"{STEPS_KEY}.build", "review": f"{STEPS_KEY}.review",
}
# The ids a skill can't give its own step. An id of a Factory stop stays reserved even where the stop belongs to an
# agent that takes no declaration, such as ``post``. A step shown under that id then always means the gate that
# Factory enforces, never a skill's own step. ``picks`` and ``ask_for_reviews`` are ids of steps Factory no longer has:
# a saved declaration can still name one, and so can the steps an older launch pinned.
_RESERVED = FACTORY_STOPS | {"picks", "ask_for_reviews", "draft_pr", "pr_create_draft", "verify"} | {
    step for stage in CUSTOMIZABLE_STAGES for step in DEFAULT_STEP_IDS[stage]
}
_ID = re.compile(r"[a-z][a-z0-9_-]{0,47}")
#: The label that takes a step out of a stage, in a kind's key: one of Factory's work steps, or a stop that the
#: declaration the key replaces has. Such a stop would be missing without a word otherwise (``skill_stop_replaced``).
_REMOVED = "(removed)"
_REMOVES = re.compile(r"\(\s*removed\s*\)", re.IGNORECASE)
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

StepsErrorCode = Literal["id", "label", "marker", "repeated", "too_long", "too_many", "one_line", "order", "reserved",
                         "comma"]


class StepsError(ValueError):
    """Why a declaration can't be used. ``code`` names the reason for a client that shows its own words."""

    def __init__(self, code: StepsErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: StepsErrorCode = code


class StageStep(BaseModel):
    """A null label selects the translated Factory name for this built-in step. A built-in work step with a label is
    one the person renamed."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    label: str | None = None
    kind: Literal["work", "stop"]


def _built_in(step_id: str) -> StageStep:
    return StageStep(id=step_id, kind="stop" if step_id in FACTORY_STOPS else "work")


def built_in_step(step_id: str) -> StageStep | None:
    """Factory's own step of ``step_id``, or None for an id a skill can use."""
    return _built_in(step_id) if step_id in _RESERVED else None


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
        if any(_BROKEN_MARKER.search(text) for text in (label, unicodedata.normalize("NFKC", label))):
            raise StepsError("marker", f"Write the marker of {step_id} as (stop) or (work), at the end of its label.")
        if not label or len(label) > 80:
            raise StepsError("label", f"Use a single-line label of 1 to 80 characters for {step_id}.")
        entries.append(StageStep(id=step_id, label=label, kind="stop" if marker and marker["stop"] else "work"))
    return entries


def check_declaration(value: str, *, flow_agent: FlowAgent | None = None) -> None:
    """Refuse at save each declaration that a launch would hold for, or whose entry it would leave out. A launch
    keeps Factory's own step in place of a labeled entry with its id. ``flow_agent`` is the one stage a kind's
    declaration is for (``KIND_STEP_KEYS``), the only one that can rename or remove Factory's work steps."""
    for entry in parse_declaration(value):
        if entry.label is None or flow_agent is not None and _is_edit(entry=entry, flow_agent=flow_agent):
            continue
        if entry.id in _RESERVED:
            raise StepsError("reserved", f"Use another id for {entry.id}, which is one of Factory's own steps.")
        if _removes(entry) and (flow_agent is None or entry.kind == "stop"):
            raise StepsError("marker", f"Leave {entry.id} out to remove it. Only a kind's skill takes {_REMOVED}.")
    # A saved skill can run any of the stages, and only a launch knows which.
    for stage in CUSTOMIZABLE_STAGES if flow_agent is None else (flow_agent,):
        resolve_steps(declaration=value, flow_agent=stage, work_kind=None, edits=flow_agent is not None,
                      from_kind=flow_agent is not None)


def _removes(entry: StageStep) -> bool:
    return entry.label is not None and _REMOVES.fullmatch(entry.label) is not None


def _takes_out(entry: StageStep) -> bool:
    """Whether an entry of a kind's key says that a stop of the declaration it replaces is left out on purpose."""
    return entry.id not in _RESERVED and entry.kind == "work" and _removes(entry)


def taken_out(declaration: str) -> list[str]:
    """The ids of the stops a kind's key leaves out on purpose. None for a declaration that can't be used."""
    try:
        return [entry.id for entry in parse_declaration(declaration) if _takes_out(entry)]
    except StepsError:
        return []


def _is_edit(*, entry: StageStep, flow_agent: FlowAgent) -> bool:
    """Whether a labeled entry renames or removes one of the stage's work steps, on any kind of work. An entry marked
    as a stop does neither."""
    if entry.kind == "stop" or entry.id not in {step.id for step in _stage_order(flow_agent) if step.kind == "work"}:
        return False
    return not _removes(entry) or entry.id != BUILD_STEPS.get(flow_agent)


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


def renamable_steps(flow_agent: FlowAgent, work_kind: WorkKind | None) -> list[str]:
    """The ids of Factory's steps that a person whose own text the stage runs can rename, in order: its work steps."""
    if flow_agent not in CUSTOMIZABLE_STAGES:
        return []
    return [step.id for step in default_steps(flow_agent, work_kind) if step.kind == "work"]


def removable_steps(flow_agent: FlowAgent, work_kind: WorkKind | None) -> list[str]:
    """The ids of ``renamable_steps`` that the person can also remove."""
    return [step_id for step_id in renamable_steps(flow_agent, work_kind) if step_id != BUILD_STEPS.get(flow_agent)]


def resolve_steps(
    *, declaration: str, flow_agent: FlowAgent, work_kind: WorkKind | None, edits: bool, from_kind: bool = False,
) -> tuple[list[StageStep] | None, list[StageStep]]:
    """Merge the declaration into the role's defaults. Also return the entries that tried to redeclare a Factory step
    and are left out of the steps, so the caller can tell which of them asked for a stop.

    With ``edits`` (``StageSkills.edits_steps``), a labeled id of one of the stage's work steps renames that step, and
    ``(removed)`` as its label takes the step out.

    A run of additions goes before its following ordinary anchor, or immediately after its preceding
    anchor. With no anchors it goes before Sign-off. An anchor holds its place on a kind of work that
    lacks its step, so a declaration gives every kind the same order. A labeled anchor places additions as the bare id
    does, also when its edit is left out, so an ignored edit never moves a stop. A bare id of any other Factory
    step places nothing. A declaration cannot reorder Factory's steps.

    With ``from_kind`` the declaration is a kind's key (``KIND_STEP_KEYS``). It can also list a stop as ``(removed)``
    (``taken_out``), and each of its steps must run on the side of Factory's stops where it is written.
    """
    if flow_agent not in CUSTOMIZABLE_STAGES:
        return None, []
    order = _stage_order(flow_agent)
    ordinary = {step.id: index for index, step in enumerate(order) if step.kind == "work"}
    additions: dict[int, list[StageStep]] = {}
    pending: list[StageStep] = []
    edited: dict[str, StageStep] = {}
    reserved: list[StageStep] = []
    previous = -1
    entries = [entry for entry in parse_declaration(declaration) if not (from_kind and _takes_out(entry))]
    for entry in entries:
        if entry.id not in _RESERVED:
            pending.append(entry)
            continue
        if entry.label is not None:
            if edits and _is_edit(entry=entry, flow_agent=flow_agent):
                edited[entry.id] = entry
            else:
                reserved.append(entry)
        if entry.id in ordinary:
            index = ordinary[entry.id]
            if index <= previous:
                raise StepsError("order", "List ordinary Factory step ids in their existing order.")
            additions[index] = pending
            pending = []
            previous = index
    index = previous + 1 if previous >= 0 else next(i for i, step in enumerate(order) if step.id == "sign_off")
    additions.setdefault(index, []).extend(pending)
    if from_kind:
        places = {step.id: place for place, step in enumerate(
            step for index, own in enumerate(order) for step in (*additions.get(index, ()), own))}
        written = [places[entry.id] for entry in entries if entry.id in places]
        if written != sorted(written):
            raise StepsError("order", "Write each step on the side of Factory's approvals where it runs.")
    steps: list[StageStep] = []
    for index, step in enumerate(order):
        steps.extend(additions.get(index, ()))
        shown = edited.get(step.id, step)
        if _kind_has(step=step, flow_agent=flow_agent, work_kind=work_kind) and not _removes(shown):
            steps.append(shown)
    return None if steps == default_steps(flow_agent, work_kind) else steps, reserved


def stage_steps(
    *, declaration: str, flow_agent: FlowAgent, work_kind: WorkKind | None, edits: bool, from_kind: bool = False,
) -> list[StageStep]:
    """Every step the stage runs with ``declaration``, Factory's own list where it changes nothing."""
    steps, _ = resolve_steps(declaration=declaration, flow_agent=flow_agent, work_kind=work_kind, edits=edits,
                             from_kind=from_kind)
    return steps if steps is not None else default_steps(flow_agent, work_kind)


def declaration_for(
    *, steps: Sequence[StageStep], flow_agent: FlowAgent, work_kind: WorkKind, edits: bool,
    without: Sequence[str] = (),
) -> str:
    """The kind's key that resolves to exactly ``steps``, Factory's own included, with the fewest anchors, and says
    that the stops ``without`` names are left out (``taken_out``). Empty when they are Factory's own steps alone and
    it leaves out none. With ``edits``, a label on a Factory work step renames it and leaving one out
    removes it. Raises ``StepsError``: ``reserved`` for such a change the stage doesn't take, ``order`` when no
    declaration gives that order, since additions sit beside Factory's work steps and never move a Factory step, and
    the parser's own codes for a label it wouldn't read back."""
    renamable = renamable_steps(flow_agent, work_kind)
    for step in steps:
        if step.label is None:
            continue
        if "," in step.label:
            raise StepsError("comma", f"Leave commas out of the label of {step.id}.")
        if _removes(step) or parse_declaration(_entry(step)) != [step]:
            # A closing (work) or (stop) reads as the marker, and (removed) takes a step out.
            raise StepsError("marker", f"The label of {step.id} reads as something else.")
        if step.id in _RESERVED and not (edits and step.kind == "work" and step.id in renamable):
            raise StepsError("reserved", f"Use another id for {step.id}, which is one of Factory's own steps.")
    wanted = list(steps)
    left_out = [_entry(StageStep(id=step_id, label=_REMOVED, kind="work")) for step_id in without]
    if wanted == default_steps(flow_agent, work_kind):
        return ", ".join(left_out)
    present = {step.id for step in wanted}
    removed = [step_id for step_id in renamable if step_id not in present]
    removable = removable_steps(flow_agent, work_kind) if edits else []
    for step_id in removed:
        if step_id not in removable:
            raise StepsError("reserved", f"Keep {step_id}, which is one of Factory's own steps.")
    order = _stage_order(flow_agent)
    laid = list(wanted)
    for index, step in enumerate(order):
        if step.kind == "work" and step.id not in present:
            # A step the person removed or the kind lacks still holds its place, right before the Factory step after it.
            after = {later.id for later in order[index + 1:]}
            at = next((place for place, other in enumerate(laid) if other.id in after), len(laid))
            laid.insert(at, StageStep(id=step.id, label=_REMOVED, kind="work") if step.id in removed else step)
    anchors = [step.id for step in order if step.kind == "work"]
    for size in range(len(anchors) + 1):
        for named in itertools.combinations(anchors, size):
            text = ", ".join([*(_entry(step) for step in laid if step.label is not None or step.id in named), *left_out])
            if stage_steps(declaration=text, flow_agent=flow_agent, work_kind=work_kind, edits=edits,
                           from_kind=True) == wanted:
                return text
    raise StepsError("order", "A step can't go there beside the stage's other steps.")


def _entry(step: StageStep) -> str:
    if step.label is None:
        return step.id
    return f"{step.id}: {step.label}{' (stop)' if step.kind == 'stop' else ''}"


def step_slots(
    *, steps: Sequence[StageStep], flow_agent: FlowAgent, work_kind: WorkKind, edits: bool,
) -> list[int]:
    """The places in ``steps`` a new step can go, each as the index it would take."""
    if flow_agent not in CUSTOMIZABLE_STAGES:
        return []
    taken = {step.id for step in steps}
    probe = StageStep(id=next(f"slot_{n}" for n in itertools.count() if f"slot_{n}" not in taken), label="Step", kind="work")
    slots: list[int] = []
    for index in range(len(steps) + 1):
        try:
            declaration_for(steps=[*steps[:index], probe, *steps[index:]], flow_agent=flow_agent, work_kind=work_kind,
                            edits=edits)
        except StepsError:
            continue
        slots.append(index)
    return slots


def step_id_for(*, label: str, taken: Collection[str]) -> str:
    """A new step's id, from its label's ASCII letters and digits. A step keeps its id when its label changes. An id
    that can't hold the whole label ends in a digest of it: a person's approval is stored under the id, so a new stop
    never takes the id, and with it the approval, of another one."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", label) if not unicodedata.combining(char)).lower()
    words = re.sub(r"[^a-z0-9]+", "_", plain).strip("_")
    base = words if words[:1].isalpha() else "step"
    if words != base or len(words) > 40 or any(char.isalnum() and not char.isascii() for char in plain):
        base = f"{base[:31].rstrip('_')}_{sha256(label.encode()).hexdigest()[:8]}"
    blocked = {*taken, *_RESERVED}
    if base not in blocked:
        return base
    return next(name for n in itertools.count(1) if (name := f"{base}_{n}") not in blocked)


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


def _step_text(step: StageStep) -> str:
    """A step's id, and for a step a skill or a kind declares or renames, its label as a quoted one-line string. An id
    made from the label can say nothing, as ``step_4d5e6f70`` for a Japanese one, so the agent reads the label too."""
    if step.label is None:
        return step.id
    stop = ", skill stop" if step.kind == "stop" else ""
    return f"{step.id} ({json.dumps(step.label, ensure_ascii=False)}{stop})"


def stage_steps_instruction(steps: Sequence[StageStep] | None) -> str:
    """The launch frame's line on the stage's order. A report names a step by its id."""
    if not steps:
        return ""
    return (f"Stage steps in order: {', '.join(map(_step_text, steps))}. Report each custom work step with "
            "step_done(agent_step), naming it by its id. At a skill stop send its agent_step and summary with step_done, "
            "omit next, and wait for the person's answer.")
