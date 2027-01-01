"""The answers of the Factory's skill layer reads: which layer each Factory skill comes from, for a new Project and for
each Project, and what a team Git skill source's fetched update changes."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from cowork.coding.skill_layers import SkillLayer
from cowork.factory.contract import PLUGIN_SKILLS_MAX, PluginSkill
from cowork.factory.work_item_contracts import FlowAgent, WorkKind

# Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_SKILL_LAYERS_PATH = "/api/v1/factory/skill-layers"
FACTORY_SKILL_SOURCE_UPDATE_PATH = "/api/v1/factory/skill-sources/{source_id}/update"


FACTORY_SKILL_DEPENDENCIES_PATH = "/api/v1/factory/skill-dependencies"
FACTORY_SESSION_SKILLS_PATH = "/api/v1/factory/sessions/{session_id}/skills"
FACTORY_SESSION_SKILL_FILES_PATH = "/api/v1/factory/sessions/{session_id}/skill-files"


class FactoryPinnedSkill(BaseModel):
    """The public metadata for one entry of the session's pinned manifest."""

    name: str
    layer: SkillLayer
    source_name: str
    version: str
    replaced: list[SkillLayer]


class FactorySessionSkills(BaseModel):
    skills: list[FactoryPinnedSkill]


class FactorySkillFilesPage(BaseModel):
    skills: list[PluginSkill] = Field(max_length=PLUGIN_SKILLS_MAX)
    next: int | None


class SkillLayerWinner(BaseModel):
    """The skill an agent of the Project gets for a name: the highest layer that holds it
    (``skill_layers.layer_candidates``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["resolved"] = "resolved"
    layer: SkillLayer
    #: The team Git skill source a team skill comes from; None in every other layer.
    source_id: str | None
    #: That source's display name; None in every other layer.
    source_name: str | None
    #: A team skill's applied revision, the user's own skill's last save, or a managed or built-in skill's
    #: ``metadata.version``; None when the skill carries none.
    version: str | None
    #: The lower layers that also hold the name, highest first. The built-in is always last.
    replaced: list[SkillLayer]


class SkillLayerUnavailable(BaseModel):
    """A skill above the built-in holds the name but can't be read, so a launch that needs it is refused
    (``skill_layers.SkillUnavailable``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["unavailable"] = "unavailable"
    #: The layer whose skill can't be read.
    layer: SkillLayer
    #: The team source's display name for a team skill; None in every other layer.
    source_name: str | None


SkillLayerState = Annotated[SkillLayerWinner | SkillLayerUnavailable, Field(discriminator="state")]


class SkillLayerAnswer(BaseModel):
    """Each Factory skill's layer, for one Project or for a new one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: None for the answer a new Project gets.
    project_id: str | None
    #: The Project's name, which a skill's ``projects`` names to limit it to the Project; None for a new Project.
    project_name: str | None
    #: ``team_sources_unreadable`` when the catalog of team skill sources can't be read, so no name of a Project that
    #: switches a source on resolves, as a go there is refused.
    error: Literal["team_sources_unreadable"] | None
    #: Every Factory skill by its slug; empty when ``error`` is set.
    skills: dict[str, SkillLayerState]


class FactorySkillLayers(BaseModel):
    """The answer of ``GET FACTORY_SKILL_LAYERS_PATH``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Each kind of work's skill slug.
    kinds: dict[WorkKind, str]
    #: Each agent's skill slug.
    agents: dict[FlowAgent, str]
    #: What a new Project gets: the managed skills, the user's own skills that no ``projects`` limits, and the
    #: built-ins.
    default: SkillLayerAnswer
    #: One answer for each Project the person sees, or only the Project the read asked for.
    projects: list[SkillLayerAnswer]


class SkillSourceUpdate(BaseModel):
    """The answer of ``GET FACTORY_SKILL_SOURCE_UPDATE_PATH``: what a team Git skill source's fetched revision
    changes from the one its Projects read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    name: str
    applied_revision: str
    #: The revision the source's last refresh fetched. It equals ``applied_revision`` when there is no update.
    available_revision: str
    #: The unified diff of the source's files from ``applied_revision`` to ``available_revision``, empty when they
    #: match, cut at ``skill_library.DIFF_MAX_CHARS`` characters.
    patch: str
    #: True when ``patch`` was cut.
    truncated: bool
