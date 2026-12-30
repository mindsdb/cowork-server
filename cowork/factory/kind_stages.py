"""Each kind of work's stages, with the skill and the steps each one runs, and the changes a person makes to them.

What a kind runs lives in the kind's skill (``skill_runtime.stage_skills``). A change is written to the person's own
version of that skill, which holds only the keys they changed (``skill_layers.changes_settings_only``)."""

import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple, get_args
from uuid import UUID

from sqlmodel import Session

from cowork.coding.skill_layers import (
    AGENTS_KEY, CASCADED_KEYS, SkillLayers, SkillUnavailable, agent_pairs, agents_text, changes_settings_only,
)
from cowork.coding.skill_runtime import SkillReader, StageSkills, stage_skills
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.handoffs import send_back_agent
from cowork.factory.kind_stage_contract import (
    FactoryKindStages, KindLock, KindStage, KindStages, KindStageWrite, KindVersion, StageSkill, StageStepWrite,
)
from cowork.factory.launches import dependency_layers, new_project_skill_layers
from cowork.factory.stage_steps import (
    CUSTOMIZABLE_STAGES, KIND_STEP_KEYS, STEPS_KEY, StageStep, StepsError, built_in_step, declaration_for, default_steps,
    removable_steps, renamable_steps, stage_steps, step_id_for, step_slots,
)
from cowork.factory.starter_skills import AGENT_SKILLS, KIND_SKILLS
from cowork.factory.work_item_contracts import FlowAgent, WorkKind, flow_agents
from cowork.models.skill import Skill
from cowork.schemas.skills import AdaptedForm, FactorySkillFields
from cowork.services.projects import ProjectService
from cowork.services.skill_adaptation import THIN_HEADER, adapt, read_adaptation, reset
from cowork.services.skills import SkillNotFoundError, SkillService, SkillStoreFolders, reaches_project

#: A save reads the person's version, changes one key and writes the file, so two saves never run at once.
_SAVES = threading.Lock()


class KindStageRefused(Exception):
    """A save the page doesn't offer. ``code`` is the answer's detail."""

    def __init__(self, code: str, *, status_code: int = 409) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def project_layers(*, session: Session, project_id: UUID | None) -> SkillLayers:
    """The layers an agent of the Project gets its skills from, or of a new Project. Raises ``ProjectNotFoundError``
    and ``TeamSourcesUnreadable``."""
    if project_id is None:
        return new_project_skill_layers(session=session)
    ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
    return dependency_layers(session=session, project_id=str(project_id))


class _Own(NamedTuple):
    """The person's own version of a kind's skill, or why there is none to change."""

    skill: Skill | None = None
    form: AdaptedForm | None = None
    lock: KindLock | None = None

    @property
    def metadata(self) -> dict[str, str]:
        return dict(self.skill.metadata) if self.skill is not None else {}


def _own_version(*, slug: str, service: SkillService, layers: SkillLayers) -> _Own:
    # A reserved name refuses every write (``SkillService._refuse_if_reserved``), also where the person switched the
    # managed skill off for themselves.
    locked: KindLock | None = (
        "managed" if layers.managed is not None and slug in layers.managed.skills.reserved else None
    )
    try:
        skill = service.get_skill(slug)
    except SkillNotFoundError:
        return _Own(lock=locked)
    read = read_adaptation(service, skill, folders=SkillStoreFolders.for_scope(LOCAL_SCOPE))
    if read.as_shipped:
        return _Own(lock=locked)
    if read.adaptation is None:
        return _Own(lock=locked or "own_skill")
    return _Own(skill=skill, form=read.adaptation.form, lock=locked)


def _version(*, own: _Own, service: SkillService, layers: SkillLayers) -> KindVersion | None:
    skill = own.skill
    if skill is None or own.form is None:
        return None
    applies = "yes"
    if own.lock == "managed":
        applies = "managed"
    elif not skill.enabled or skill.name in service.off_for_me():
        applies = "off"
    elif not reaches_project(skill, project_name=layers.project_name):
        applies = "other_projects"
    return KindVersion(
        form=own.form, has_text=not changes_settings_only(metadata=skill.metadata, body=skill.instructions),
        applies=applies,
    )


def _skill(*, reader: SkillReader, name: str) -> StageSkill:
    try:
        matches = reader.lookup(name)
    except SkillUnavailable as error:
        return StageSkill(name=name, state="unavailable", layer=error.layer, source_name=error.source_name)
    if not matches:
        return StageSkill(name=name, state="disabled" if reader.is_disabled(name) else "missing")
    winner, *below = matches
    return StageSkill(
        name=name, state="ready", layer=winner.layer,
        source_name=winner.team_source.name if winner.team_source is not None else None,
        replaced=[candidate.layer for candidate in below],
    )


def _without_mine(*, reader: SkillReader, slug: str) -> SkillReader:
    """The same skills with the person's version of ``slug`` left out."""
    below = SkillReader(reader.layers)
    below.candidates = dict(reader.candidates)
    below.disabled = reader.disabled
    below.candidates[slug] = [candidate for candidate in reader.lookup(slug) if candidate.layer != "yours"]
    return below


class _Steps(NamedTuple):
    steps: list[StageStep]
    invalid: bool


def _steps(*, stage: StageSkills, flow_agent: FlowAgent, work_kind: WorkKind) -> _Steps:
    try:
        return _Steps(stage_steps(declaration=stage.declaration, flow_agent=flow_agent, work_kind=work_kind,
                                  edits=stage.edits_steps), False)
    except StepsError:
        return _Steps(default_steps(flow_agent, work_kind), True)


def _stage(*, reader: SkillReader, below: SkillReader, own: _Own, work_kind: WorkKind,
           flow_agent: FlowAgent) -> KindStage:
    kind = KIND_SKILLS[work_kind]
    try:
        stage = stage_skills(reader=reader, work_kind=work_kind, flow_agent=flow_agent)
        lower = stage_skills(reader=below, work_kind=work_kind, flow_agent=flow_agent)
    except SkillUnavailable as error:
        # The kind's skill or the stage's can't be read, so a start is refused until its layer is repaired.
        stage = lower = StageSkills(agent=error.name if error.name != kind else AGENT_SKILLS[flow_agent],
                                    steps_skill="", declaration="", skill_locked=False, steps_locked=False)
    steps, invalid = _steps(stage=stage, flow_agent=flow_agent, work_kind=work_kind)
    key = KIND_STEP_KEYS.get(flow_agent)
    lock = "factory" if flow_agent not in CUSTOMIZABLE_STAGES else "managed" if stage.steps_locked else None
    edits = lock is None and stage.own_text
    return KindStage(
        flow_agent=flow_agent, skill=_skill(reader=reader, name=stage.agent), factory_skill=AGENT_SKILLS[flow_agent],
        steps=steps,
        slots=[] if lock else step_slots(steps=steps, flow_agent=flow_agent, work_kind=work_kind, edits=edits),
        rename_steps=renamable_steps(flow_agent, work_kind) if edits else [],
        remove_steps=removable_steps(flow_agent, work_kind) if edits else [],
        steps_from_kind=stage.steps_from_kind, steps_are_mine=stage.steps_from_kind and key in own.metadata,
        steps_below="team" if lower.steps_from_kind else "stage_skill", shared_kinds=0, steps_invalid=invalid,
        steps_lock=lock, skill_lock="managed" if stage.skill_locked else None,
        send_back_to=send_back_agent(work_kind=work_kind, flow_agent=flow_agent),
    )


def _kind(*, reader: SkillReader, service: SkillService, work_kind: WorkKind) -> KindStages:
    slug = KIND_SKILLS[work_kind]
    own = _own_version(slug=slug, service=service, layers=reader.layers)
    skill = _skill(reader=reader, name=slug)
    below = reader if skill.state != "ready" else _without_mine(reader=reader, slug=slug)
    return KindStages(
        work_kind=work_kind, skill=skill, version=_version(own=own, service=service, layers=reader.layers),
        lock=own.lock or ("unavailable" if skill.state == "unavailable" else None),
        stages=[_stage(reader=reader, below=below, own=own, work_kind=work_kind, flow_agent=flow_agent)
                for flow_agent in flow_agents(work_kind)],
    )


def read_kind_stages(*, session: Session, project_id: UUID | None) -> FactoryKindStages:
    """Every kind's stages as a start in the Project would run them now. A running agent keeps the steps its launch
    recorded (``stage_steps.steps_for_session``)."""
    reader = SkillReader(project_layers(session=session, project_id=project_id))
    service = SkillService(LOCAL_SCOPE)
    kinds = [_kind(reader=reader, service=service, work_kind=kind) for kind in get_args(WorkKind)]
    shared = Counter((stage.flow_agent, stage.skill.name) for kind in kinds for stage in kind.stages
                     if not stage.steps_from_kind)
    return FactoryKindStages(
        project_id=str(project_id) if project_id is not None else None,
        kinds=[kind.model_copy(update={"stages": [
            stage.model_copy(update={"shared_kinds": shared[stage.flow_agent, stage.skill.name]})
            for stage in kind.stages
        ]}) for kind in kinds],
    )


def _written_steps(*, steps: Sequence[StageStepWrite]) -> list[StageStep]:
    """The steps a save sends, with an id for each new one. ``declaration_for`` checks a rename of Factory's step."""
    taken = {step.id for step in steps if step.id is not None}
    written: list[StageStep] = []
    for step in steps:
        if step.label is None:
            factory = built_in_step(step.id or "")
            if factory is None:
                raise StepsError("label", f"Give {step.id} a label.")
            written.append(factory)
            continue
        label = step.label.strip()
        step_id = step.id
        if step_id is None:
            step_id = step_id_for(label=label, taken=taken)
            taken.add(step_id)
        written.append(StageStep(id=step_id, label=label, kind="stop" if step.waits else "work"))
    return written


def _change(*, reader: SkillReader, own: _Own, work_kind: WorkKind, flow_agent: FlowAgent,
            write: KindStageWrite) -> FactorySkillFields:
    """The one key of the kind's skill that ``write`` changes. It goes, so the layer below applies again, when the
    change asks for what that layer gives."""
    below = _without_mine(reader=reader, slug=KIND_SKILLS[work_kind])
    lower = stage_skills(reader=below, work_kind=work_kind, flow_agent=flow_agent)
    if "skill" in write.model_fields_set:
        if write.skill is not None and _skill(reader=reader, name=write.skill).state != "ready":
            raise KindStageRefused("skill_unavailable", status_code=422)
        role = flow_agent.replace("_", "-")
        pairs = agent_pairs(own.metadata.get(AGENTS_KEY, ""))
        pairs.pop(role, None)
        if write.skill is not None and write.skill != lower.agent:
            pairs[role] = write.skill
        return FactorySkillFields(factory_agents=agents_text(pairs) or None)
    field = f"factory_steps_{flow_agent}"
    if write.steps is None:
        return FactorySkillFields.model_validate({field: None})
    # The stage's skill can be the person's own choice, so its steps are what applies without the kind's.
    stage = stage_skills(reader=reader, work_kind=work_kind, flow_agent=flow_agent)
    fallback = (replace(lower, agent=stage.agent, own_text=stage.own_text) if lower.steps_from_kind
                else _declared_by(reader=reader, agent=stage.agent))
    wanted = _written_steps(steps=write.steps)
    current = _steps(stage=fallback, flow_agent=flow_agent, work_kind=work_kind)
    if wanted == current.steps and not current.invalid:
        return FactorySkillFields.model_validate({field: None})
    return FactorySkillFields.model_validate(
        {field: declaration_for(steps=wanted, flow_agent=flow_agent, work_kind=work_kind, edits=stage.own_text)},
    )


def _declared_by(*, reader: SkillReader, agent: str) -> StageSkills:
    """The steps ``agent`` declares itself."""
    return StageSkills(agent=agent, steps_skill=agent, declaration=reader.metadata(agent).get(STEPS_KEY, ""),
                       skill_locked=False, steps_locked=False)


def save_kind_stage(*, session: Session, project_id: UUID | None, work_kind: WorkKind, flow_agent: FlowAgent,
                    write: KindStageWrite) -> None:
    """Change the skill or the steps of one stage in the person's own version of the kind's skill, for every Project.
    The first change makes the version, and undoing the last one removes it. Raises ``KindStageRefused`` for a change
    the page locks, ``StepsError`` for steps no declaration gives, and the Adapt service's refusals."""
    if flow_agent not in flow_agents(work_kind):
        raise KindStageRefused("stage_not_in_kind", status_code=404)
    slug = KIND_SKILLS[work_kind]
    service = SkillService(LOCAL_SCOPE)
    folders = SkillStoreFolders.for_scope(LOCAL_SCOPE)
    with _SAVES:
        reader = SkillReader(project_layers(session=session, project_id=project_id))
        kind = _kind(reader=reader, service=service, work_kind=work_kind)
        stage = next(stage for stage in kind.stages if stage.flow_agent == flow_agent)
        locked = stage.skill_lock if "skill" in write.model_fields_set else stage.steps_lock
        if kind.lock is not None or locked is not None:
            raise KindStageRefused(f"locked_{kind.lock or locked}")
        own = _own_version(slug=slug, service=service, layers=reader.layers)
        change = _change(reader=reader, own=own, work_kind=work_kind, flow_agent=flow_agent, write=write)
        metadata = own.metadata
        changed = change.apply_to(metadata)
        if own.skill is None:
            if changed:
                adapt(service=service, folders=folders, slug=slug, form=AdaptedForm.THIN, body=THIN_HEADER,
                      factory_fields=change)
        elif changes_settings_only(metadata=metadata, body=own.skill.instructions) and not any(
            key in metadata for key in CASCADED_KEYS
        ):
            reset(service=service, folders=folders, slug=slug)
        elif changed:
            service.update_skill(slug, factory_fields=change)


def reset_kind_skill(*, session: Session, work_kind: WorkKind) -> None:
    """Delete the person's own version of the kind's skill, if they have one."""
    slug = KIND_SKILLS[work_kind]
    service = SkillService(LOCAL_SCOPE)
    with _SAVES:
        own = _own_version(slug=slug, service=service, layers=new_project_skill_layers(session=session))
        if own.skill is not None and own.lock is None:
            reset(service=service, folders=SkillStoreFolders.for_scope(LOCAL_SCOPE), slug=slug)
