from __future__ import annotations

from datetime import datetime, timezone

import sqlalchemy as sa
from anton.core.tools.skill_format import AgentSkill
from sqlmodel import Field

from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, FACTORY_SKILL_SLUGS

from .base import BaseSQLModel


META_DISPLAY_NAME = "display_name"
META_CREATED_AT = "created_at"
META_UPDATED_AT = "updated_at"
META_ENABLED = "enabled"
META_PROJECTS = "projects"
# Who created the skill: their sub, recorded on a deployment that trusts
# identity headers (cowork.creators). Built-ins, the operator's managed skills
# and the operator view's own carry none.
META_CREATED_BY = "created_by"
# What generated a skill nobody wrote by hand: only the org's Brand
# guidelines skill (cowork.services.org_branding) carries one, so a local
# store can tell it from a person's own skill of the same name.
META_MANAGED_BY = "managed_by"
# In MindsHub mode it is also the scope's person, and tells a skill made
# since sharing from one that predates it when the skill has no skill_access
# row. Who a skill is shared with is that row's (cowork.models.skill_access).


def is_factory_skill(metadata: dict[str, str]) -> bool:
    """Both a shipped starter and its personal copies carry the original built-in's slug."""
    return metadata.get(FACTORY_BUILTIN_ORIGIN) in FACTORY_SKILL_SLUGS


class Skill(AgentSkill):
    """Cowork's alias for the agentskills.io in-memory model.
    """

    @property
    def id(self) -> str:
        """The slug; alias kept for call sites that expect ``label``."""
        return self.name

    @property
    def label(self) -> str:
        """The slug; alias kept for call sites that expect ``label``."""
        return self.name

    @property
    def display_name(self) -> str:
        return self.metadata.get(META_DISPLAY_NAME) or self.name

    @property
    def enabled(self) -> bool:
        # Default-on: only an explicit "false" disables the skill.
        return self.metadata.get(META_ENABLED, "true").strip().lower() != "false"

    @property
    def projects(self) -> list[str]:
        """Project ids the skill is distributed to (empty = none)."""
        raw = self.metadata.get(META_PROJECTS, "")
        return [p for p in (s.strip() for s in raw.split(",")) if p]

    @property
    def created_by(self) -> str | None:
        """The sub of the person who created it, or None when nobody is recorded."""
        return self.metadata.get(META_CREATED_BY) or None

    @property
    def created_at(self) -> datetime | None:
        return self._dt(META_CREATED_AT)

    @property
    def updated_at(self) -> datetime | None:
        return self._dt(META_UPDATED_AT)

    def _dt(self, key: str) -> datetime | None:
        raw = self.metadata.get(key)
        if not raw:
            return None
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return None
        # Migrated skills carry a naive value (SQLite); new ones are aware.
        # Normalize to UTC-aware so comparisons/sorts never mix the two.
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed


class SkillLegacy(BaseSQLModel, table=True):
    """Archived pre-file skills table.

    Read-only; kept only as a backup and as the source for the one-time file migration.
    """
    __tablename__ = "skills"

    label: str = Field(max_length=80, unique=True)
    name: str = Field(max_length=255, unique=True)
    description: str | None = Field(default=None, sa_type=sa.Text())
    when_to_use: str | None = Field(default=None, sa_type=sa.Text())
    instructions: str = Field(sa_type=sa.Text())
