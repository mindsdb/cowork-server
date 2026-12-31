from datetime import datetime
from enum import StrEnum
from typing import get_args

from anton.core.tools.skill_format import validate_name
from pydantic import AliasChoices, BaseModel, Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from cowork.factory.stage_steps import KIND_STEP_KEYS, STEPS_KEY, StepsError, check_declaration
from cowork.factory.work_item_contracts import FlowAgent
from cowork.schemas.base import CamelRequest, CamelResponse
from cowork.schemas.shared_resources import ResourceAttribution, SkillCapabilities


class SkillSection(StrEnum):
    """The skills page's bucket a skill is listed under for the caller, by
    who it is shared with (cowork.services.skill_sharing.SkillViewer.section)."""

    # Their own, shared with nobody or only with people.
    MINE = "mine"
    # Someone else's, shared with the caller personally.
    SHARED_WITH_ME = "shared_with_me"
    # Shared with a team the caller is in, or their own shared with a team.
    TEAM = "team"
    # Shared with everyone at the org (or its default team).
    ORG = "org"


class AdaptedForm(StrEnum):
    """How the caller's own version of a Factory built-in relates to it
    (cowork.services.skill_adaptation)."""

    # Starts from the shipped text and lists changes, so it gets the built-in's updates.
    THIN = "thin"
    # A full copy: a later change to the built-in reaches it only when the person takes it.
    COPY = "copy"


class AdaptationState(StrEnum):
    """How the shipped text an adapted skill started from compares with the
    one shipped now (skill_adaptation.adaptation_of)."""

    UP_TO_DATE = "up_to_date"
    # A copy whose built-in changed: the person decides whether to take the change.
    UPDATE_AVAILABLE = "update_available"
    # A thin version whose built-in changed: it follows the new text already.
    SOURCE_CHANGED = "source_changed"


FACTORY_METADATA_FIELDS = {"factory_agents": "cowork.agents", "factory_requires": "cowork.requires",
                           "factory_steps": STEPS_KEY,
                           **{f"factory_steps_{stage}": key for stage, key in KIND_STEP_KEYS.items()}}
_FACTORY_ROLES = {role.replace("_", "-") for role in get_args(FlowAgent) if role != "sub_session"}


class StoredFactorySkillFields(BaseModel):
    """The skill's own declarations. An absent key can inherit from a lower layer."""

    factory_agents: str | None = Field(default=None, exclude_if=lambda value: value is None)
    factory_requires: str | None = Field(default=None, exclude_if=lambda value: value is None)
    factory_steps: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # On a kind of work's skill, the steps of each of its stages, in place of the stage skill's own.
    factory_steps_start_work: str | None = Field(default=None, exclude_if=lambda value: value is None)
    factory_steps_build: str | None = Field(default=None, exclude_if=lambda value: value is None)
    factory_steps_review: str | None = Field(default=None, exclude_if=lambda value: value is None)


class FactorySkillFields(StoredFactorySkillFields, CamelRequest):
    """An omitted field keeps the stored value, null restores inheritance, and an empty
    string clears the declaration. Validate edits, leaving earlier stored text readable."""

    @field_validator("factory_steps", *(f"factory_steps_{stage}" for stage in KIND_STEP_KEYS))
    @classmethod
    def _stage_steps(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None:
            stage = (info.field_name or "").removeprefix("factory_steps").removeprefix("_")
            try:
                check_declaration(value, flow_agent=stage or None)
            except StepsError as error:
                # The type tells the editor which reason to show.
                raise PydanticCustomError(f"stage_steps_{error.code}", "{reason}", {"reason": str(error)}) from error
        return value

    @field_validator("factory_agents")
    @classmethod
    def _agent_pairs(cls, value: str | None) -> str | None:
        if value:
            roles: set[str] = set()
            for pair in value.split(","):
                role, _, slug = pair.partition(":")
                role = role.strip()
                if role not in _FACTORY_ROLES:
                    raise ValueError("Use comma-separated role: skill pairs with a valid Factory role and skill name.")
                validate_name(slug.strip())
                if role in roles:
                    raise ValueError(f"Choose only one skill for the {role} role.")
                roles.add(role)
        return value

    @field_validator("factory_requires")
    @classmethod
    def _skill_names(cls, value: str | None) -> str | None:
        if value:
            for slug in value.split(","):
                validate_name(slug.strip())
        return value

    def apply_to(self, metadata: dict[str, str]) -> bool:
        changed = False
        for field, key in FACTORY_METADATA_FIELDS.items():
            if field not in self.model_fields_set:
                continue
            value = getattr(self, field)
            if value == metadata.get(key):
                continue
            changed = True
            if value is None:
                metadata.pop(key, None)
            else:
                metadata[key] = value
        return changed


class SkillCreateRequest(FactorySkillFields):
    label: str
    name: str | None = None
    description: str | None = None
    instructions: str | None = Field(default=None, alias="declarative")
    enabled: bool | None = None
    projects: list[str] | None = None
    # Share the new skill with everyone, read-only. Only where the skills
    # list's ``canShare`` is true; false keeps it the creator's alone.
    shared: bool = False


class SkillSharingRequest(CamelRequest):
    """Who one skill is shared with.

    MindsHub mode reads the skill's audience, under MindsHub's artifact rule
    names (cowork.services.sharing_contract.AudienceField): ``org_allowed``
    (everyone at the org), ``allowed_team_ids``, ``allowed_user_ids`` (user
    ids of people in the org) and ``always_on`` (put a skill shared with
    everyone or a team in every turn's prompt of the org or the team instead
    of recalling it on demand), and ``roles``: each principal's role by
    principal key (``org``, ``team:<id>``, ``user:<id>``), ``viewer`` or
    ``editor``, ``viewer`` for one it leaves out; None keeps each one's role
    and gives anyone the save adds ``viewer``
    (cowork.services.sharing_contract.checked_roles). Each is accepted in
    camelCase too; a field left out keeps what the skill has. In
    single-tenant mode, where a person
    shares their own skills one at a time, ``shared`` shares one with
    everyone, read-only, or stops sharing it.
    """

    shared: bool | None = None
    org_allowed: bool | None = None
    allowed_team_ids: list[str] | None = None
    allowed_user_ids: list[str] | None = None
    always_on: bool | None = None
    roles: dict[str, str] | None = None


class SkillAccessView(CamelResponse):
    """Who a skill is shared with in MindsHub mode (its skill_access row).
    All empty elsewhere. ``allowed_user_ids`` and ``roles`` (each
    principal's role by principal key) are listed only to whoever may
    change them (owner or admin). ``always_on``: a skill shared with everyone
    or a team, in every turn's prompt of the org or the team; false for one
    recalled on demand, a built-in, a managed skill, and outside MindsHub
    mode."""

    org_allowed: bool = False
    allowed_team_ids: list[str] = Field(default_factory=list)
    allowed_user_ids: list[str] = Field(default_factory=list)
    always_on: bool = False
    roles: dict[str, str] = Field(default_factory=dict)


class SkillOwner(CamelResponse):
    """The skill's owner, by user id. ``email`` only when the owner is the
    caller; anyone else is named through GET /hub/people/?ids=. ``is_owner``
    says whether the owner is the caller, which the app groups the skills
    page by (Yours, Shared by others), whether or not their email is known."""

    id: str | None = None
    email: str | None = None
    is_owner: bool = False


class SkillUpdateRequest(FactorySkillFields):
    label: str | None = None
    name: str | None = None
    description: str | None = None
    instructions: str | None = Field(default=None, alias="declarative")
    enabled: bool | None = None
    projects: list[str] | None = None


class SkillAdaptRequest(FactorySkillFields):
    """POST /skills/{slug}/adapt: the caller's own version of the Factory
    built-in ``slug``, under its name (cowork.services.skill_adaptation).
    ``declarative`` is the whole body; a thin one starts with
    skill_adaptation.THIN_HEADER. With ``team_item_id``, the version is of
    that team library item's skill instead, whose name must be ``slug``
    (skill_adaptation.adapt_team_skill), and a thin one starts with
    skill_adaptation.TEAM_THIN_HEADER."""

    form: AdaptedForm
    instructions: str = Field(alias="declarative")
    # A Skills Library item id, ``<source id>:<path of its SKILL.md>``.
    team_item_id: str | None = Field(default=None, min_length=1, max_length=4096)


class SkillAdaptationView(CamelResponse):
    """The caller's own version of a Factory built-in: its form, and how the
    shipped text it started from compares with the one shipped now
    (skill_adaptation.adaptation_of). ``adapted_from`` and ``current`` are
    ``built-in@<fingerprint>``; ``adapted_from`` is None for a copy edited
    before Adapt recorded one."""

    form: AdaptedForm
    state: AdaptationState
    adapted_from: str | None
    current: str


class BuiltinUpdate(CamelResponse):
    """GET /skills/{slug}/update: what changed in the Factory built-in since
    the caller's version started from it (skill_adaptation.builtin_update).
    ``diff`` is a unified diff of SKILL.md from the kept starting text to the
    package shipped now, or None when no starting text is kept for the
    version's ``adapted_from``; ``current`` is the shipped SKILL.md text."""

    diff: str | None
    current: str


class SkillEnabledForMeRequest(CamelRequest):
    """PUT /skills/{slug}/me: the caller's own on/off for one skill they
    see. Off leaves it out of their turns only; on is the default."""

    enabled: bool


class SkillResponse(StoredFactorySkillFields, CamelResponse):
    id: str  # the slug
    label: str
    # get "name" (is the human-readable display name) from skill.display_name
    name: str = Field(validation_alias=AliasChoices("display_name", "name"))
    description: str | None
    instructions: str = Field(
        validation_alias=AliasChoices("instructions", "declarative"),
        serialization_alias="declarative",
    )
    created_at: datetime | None
    updated_at: datetime | None
    # Global: false turns the skill off for everyone who reads it (SKILL.md
    # metadata). Changed only with edit rights (PUT /skills/{slug}).
    enabled: bool
    # The caller's own setting (PUT /skills/{slug}/me): false leaves the skill
    # out of their turns only. A turn uses a skill that is both.
    enabled_for_me: bool = True
    # Whether the caller may turn the skill off for everyone: they may edit
    # it. Never for a built-in.
    can_disable_for_everyone: bool = False
    # Whether anyone besides the caller reads the skill: shared with people,
    # a team or the org, someone else's, a built-in or a managed one, or one
    # of a store every person reads. False for the caller's own private
    # skill, where the switch is the global ``enabled``.
    visible_to_others: bool = False
    projects: list[str]
    attribution: ResourceAttribution
    is_builtin: bool
    # Shipped Factory instructions and copies with their origin marker appear
    # in the library. Ordinary chat offers the other entries.
    factory_only: bool = Field(default=False, exclude_if=lambda value: not value)
    # In the shared-skill list: one someone else shares with the caller,
    # read-only for them, or one of the caller's own they share. With skills
    # left shared, also one someone else created, read-only for the caller.
    shared: bool = False
    capabilities: SkillCapabilities
    # Sharing in MindsHub mode. Outside it: section "mine" (managed skills
    # "org"), can_edit as capabilities.can_edit, access all empty.
    access: SkillAccessView = Field(default_factory=SkillAccessView)
    # The skills page's bucket for the caller, by audience (the owner's too).
    section: SkillSection = SkillSection.MINE
    can_edit: bool = False
    owner: SkillOwner = Field(default_factory=SkillOwner)
    # The caller's own skill that replaces the Factory built-in of its name,
    # where adapting is available.
    adaptation: SkillAdaptationView | None = Field(default=None, exclude_if=lambda value: value is None)
    # Whether the caller may make their own version of this packaged Factory
    # built-in (POST /skills/{slug}/adapt).
    can_adapt: bool = Field(default=False, exclude_if=lambda value: not value)


class SkillListResponse(CamelResponse):
    skills: list[SkillResponse]
    # Whether the caller may share their own skills here, one at a time:
    # what asks "who can use it" when a skill is created, before any exists.
    can_share: bool = False


class SkillSharingCapabilities(CamelResponse):
    """What the caller may do with sharing (GET /skills/sharing-capabilities).
    ``enabled`` is MindsHub mode. The three capabilities are MindsHub's
    ``skills.share_org``, ``skills.write_org`` and ``artifacts.share_org``;
    an admin holds all three. ``permissions_known`` false means MindsHub
    couldn't be asked for the caller's permissions, so a false capability
    is "couldn't ask", not "may not"; ``teams_known`` false means the same
    for the caller's teams. Both are true outside MindsHub mode, where there
    is nothing to ask."""

    enabled: bool = False
    can_share_skills_org: bool = False
    can_write_skills_org: bool = False
    can_share_artifacts_org: bool = False
    permissions_known: bool = False
    teams_known: bool = False
