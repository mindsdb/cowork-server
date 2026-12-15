"""Which layer each Factory skill comes from, for a new Project and for each Project. The layers resolve as a launch
resolves them (``skill_layers.layer_candidates`` over ``launches.new_project_skill_layers`` and
``launches.with_project``), but nothing is copied into a snapshot or bundled."""

from uuid import UUID

from sqlmodel import Session

from cowork.coding.skill_layers import (
    LayerCandidate,
    SkillLayers,
    SkillUnavailable,
    layer_candidates,
    shipped_candidate,
)
from cowork.coding.skill_library import SkillLibraryService
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.launches import TeamSourcesUnreadable, new_project_skill_layers, with_project
from cowork.factory.skill_layer_contract import (
    FactorySkillLayers,
    SkillLayerAnswer,
    SkillLayerState,
    SkillLayerUnavailable,
    SkillLayerWinner,
)
from cowork.factory.starter_skills import AGENT_SKILLS, FACTORY_SKILL_SLUGS, KIND_SKILLS
from cowork.models.project import Project
from cowork.services.projects import ProjectNotFoundError, ProjectService
from cowork.services.skills import BUILTIN_SKILLS_DIR


def read_skill_layers(*, session: Session, library: SkillLibraryService, project_id: UUID | None) -> FactorySkillLayers:
    """Each Factory skill's layer for a new Project, and for each Project the person sees, or only for
    ``project_id``. Every Project's team layer reads its sources through ``library``. Raises
    ``ProjectNotFoundError`` for a ``project_id`` the person doesn't see."""
    projects = ProjectService(ScopedSession(session, LOCAL_SCOPE)).list_visible_projects()
    if project_id is not None:
        projects = [project for project in projects if project.id == project_id]
        if not projects:
            raise ProjectNotFoundError("Project not found")
    # The packaged skills, the managed skills and the person's own switches are the same for every Project, so each
    # is read once.
    built_ins = {
        slug: shipped_candidate(name=slug, folder=BUILTIN_SKILLS_DIR / slug) for slug in sorted(FACTORY_SKILL_SLUGS)
    }
    new_project = new_project_skill_layers(session=session)
    return FactorySkillLayers(
        kinds=KIND_SKILLS,
        agents=AGENT_SKILLS,
        default=_answer(session=session, project=None, new_project=new_project, library=library, built_ins=built_ins),
        projects=[
            _answer(session=session, project=project, new_project=new_project, library=library, built_ins=built_ins)
            for project in projects
        ],
    )


def _answer(
    *, session: Session, project: Project | None, new_project: SkillLayers, library: SkillLibraryService,
    built_ins: dict[str, LayerCandidate],
) -> SkillLayerAnswer:
    project_id = str(project.id) if project is not None else None
    project_name = project.name if project is not None else None
    try:
        layers = (
            with_project(new_project, session=session, project=project, library=library)
            if project is not None else new_project
        )
    except TeamSourcesUnreadable:
        return SkillLayerAnswer(
            project_id=project_id, project_name=project_name, error="team_sources_unreadable", skills={},
        )
    return SkillLayerAnswer(
        project_id=project_id, project_name=project_name, error=None,
        skills={slug: _state(name=slug, layers=layers, built_in=built_in) for slug, built_in in built_ins.items()},
    )


def _state(*, name: str, layers: SkillLayers, built_in: LayerCandidate) -> SkillLayerState:
    """The skill an agent gets for ``name``, or the layer whose skill of ``name`` can't be read, which refuses a
    launch that needs it."""
    try:
        winner, *below = layer_candidates(name=name, layers=layers, built_in=built_in)
    except SkillUnavailable as error:
        return SkillLayerUnavailable(layer=error.layer, source_name=error.source_name)
    team = winner.team_source
    return SkillLayerWinner(
        layer=winner.layer,
        source_id=team.source_id if team is not None else None,
        source_name=team.name if team is not None else None,
        version=winner.version,
        replaced=[candidate.layer for candidate in below],
    )
