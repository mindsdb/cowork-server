"""The stages of each kind of work, as Settings' Kinds of work shows and changes them."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from cowork.coding.skill_layers import SkillLayer
from cowork.factory.contract import PLUGIN_SKILL_NAME_PATTERN
from cowork.factory.stage_steps import StageStep
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.schemas.skills import AdaptedForm

# Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_KIND_STAGES_PATH = "/api/v1/factory/kind-stages"

#: ``disabled``: the skill is switched off. ``unavailable``: a layer holds it but it can't be read. A start with a
#: skill that isn't ``ready`` waits for the person or is refused.
StageSkillState = Literal["ready", "disabled", "missing", "unavailable"]
#: ``managed``: the organization's managed skill of the name wins over every other. ``own_skill``: Skills holds a skill
#: of the person's under the name that doesn't replace the built-in, or a link in its place, which no start follows.
#: ``unavailable``: a layer's skill can't be read.
KindLock = Literal["managed", "own_skill", "unavailable"]
#: ``factory``: only Factory sets the stage's steps. ``managed``: the organization's skill for the stage declares them.
StageLock = Literal["factory", "managed"]


class _Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StageSkill(_Answer):
    """The skill a stage runs, and the layer it comes from. ``layer`` is None when no layer holds it."""

    name: str
    state: StageSkillState
    layer: SkillLayer | None = None
    source_name: str | None = None
    replaced: list[SkillLayer] = Field(default_factory=list)


class KindStage(_Answer):
    flow_agent: FlowAgent
    skill: StageSkill
    #: The skill Factory built for the stage.
    factory_skill: str
    #: Every step in order. A null label is one of Factory's own steps under Factory's name.
    steps: list[StageStep]
    #: The places a new step can go, each as the index in ``steps`` it would take.
    slots: list[int]
    #: The ids of Factory's steps the person can rename here, in stage order.
    rename_steps: list[str]
    #: The ids of Factory's steps the person can remove here, one they already removed included.
    remove_steps: list[str]
    #: Whether the kind's skill declares the steps, in place of the stage's skill.
    steps_from_kind: bool
    #: Whether the person's own version of the kind's skill declares them, so sending null steps brings back
    #: ``steps_below``.
    steps_are_mine: bool
    #: Where the steps come from without the person's version: the stage's skill, or a team's version of the kind's.
    steps_below: Literal["stage_skill", "team"]
    #: The kinds whose stage takes its steps from the same skill, this one included when it does.
    shared_kinds: int
    #: The declaration can't be used, so the stage runs Factory's own steps and its start waits for the person.
    steps_invalid: bool
    steps_lock: StageLock | None
    skill_lock: Literal["managed"] | None
    #: The stage a sign-off's Send back runs, or None where a sign-off takes none.
    send_back_to: FlowAgent | None


class KindVersion(_Answer):
    """The person's own version of a kind's skill."""

    form: AdaptedForm
    #: Whether it holds text of its own, which Reset deletes.
    has_text: bool
    #: Whether agents get it here: not while it is switched off, limited to other Projects, or under a managed skill.
    applies: Literal["yes", "off", "other_projects", "managed"]


class KindStages(_Answer):
    work_kind: WorkKind
    skill: StageSkill
    #: None when the person has none.
    version: KindVersion | None
    #: Whether Reset deletes the person's version, one that can't be read included.
    reset_deletes: bool
    lock: KindLock | None
    stages: list[KindStage]


class FactoryKindStages(_Answer):
    """The answer of ``GET FACTORY_KIND_STAGES_PATH``, of a stage's save and of a kind's reset: every kind in one
    Project, or in a new one."""

    project_id: str | None
    kinds: list[KindStages]


class StageStepWrite(BaseModel):
    """One step of a save, in the stage's order. Factory's own step is its id alone, under Factory's name. With a label
    it is renamed (``KindStage.rename_steps``), and left out of the list it is removed (``KindStage.remove_steps``). A
    step of the person's has a label, and an id only when it has been saved before."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, max_length=48)
    label: str | None = Field(default=None, min_length=1, max_length=80)
    waits: StrictBool = False

    @model_validator(mode="after")
    def _names_a_step(self) -> Self:
        if self.id is None and self.label is None:
            raise ValueError("a step needs an id or a label")
        if self.label is None and self.waits:
            raise ValueError("Factory decides which of its own steps wait")
        return self


class KindStageWrite(BaseModel):
    """One change to one stage: the skill it runs, or its steps. A null value takes what applies without the
    person's version. Steps come with ``shown``, the stage's steps as the page had them, since they replace every step
    there: a save from an older view would take out what another one added."""

    model_config = ConfigDict(extra="forbid")

    skill: str | None = Field(default=None, pattern=PLUGIN_SKILL_NAME_PATTERN)
    steps: list[StageStepWrite] | None = Field(default=None, max_length=48)
    shown: list[StageStep] | None = Field(default=None, max_length=48)

    @model_validator(mode="after")
    def _one_change(self) -> Self:
        if self.model_fields_set not in ({"skill"}, {"steps", "shown"}) or "steps" in self.model_fields_set and self.shown is None:
            raise ValueError("send the stage's skill, or its steps with the ones shown")
        return self
