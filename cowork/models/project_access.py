"""Who one project is shared with, and which project each person has selected,
in MindsHub mode (ENG-4943).

A project's folder is shared by everyone who can see it; who that is lives
here, server-owned, so an agent that can write the project's folder can't
widen its audience. Field names mirror skills' SkillAccess and MindsHub's
artifact rule (cowork.services.sharing_contract.AudienceField):
``org_allowed``, ``allowed_team_ids`` and ``allowed_user_ids``.

Each principal of the audience has a role (cowork.services.sharing_contract
.ShareRole): ``viewer`` reads, ``editor`` also runs tasks and changes files
and instructions. ``org_role`` is everyone's, ``team_roles`` and
``user_roles`` each team's and person's by id. A principal with no role reads
as ``viewer``; the migration that added them gave every existing one
``editor``, what they could do before.

A project with no row is private to its ``Project.created_by``
(cowork.services.project_access.audience_for). One row per project, removed
with it.

``is_default`` marks a person's current default project for new tasks, one
per person per org (``uq_project_access_default_per_owner``): their built-in
"My workspace" until they pick another private project (ENG-5823). ``shared_notice`` is set by the
migration that made an existing project org-wide, until its owner reads it.

``ProjectSelection`` is the project a person has selected, one per person per
org. It replaces the org-wide ``Project.is_active`` flag in MindsHub mode,
where picking a project must not change anyone else's.

Both tables are read and written only in MindsHub mode, where every resource
is partitioned. Their org and owner columns are strings, as ``projects``
keeps its own.
"""

from __future__ import annotations

from uuid import UUID

import sqlalchemy as sa
from sqlmodel import Field

from cowork.models.base import BaseSQLModel
from cowork.services.sharing_contract import DEFAULT_SHARE_ROLE, SharedKind

_DEFAULT_ORG_ROLE = DEFAULT_SHARE_ROLE[SharedKind.PROJECT].value


class ProjectAccess(BaseSQLModel, table=True):
    __tablename__ = "project_access"
    __table_args__ = (
        sa.UniqueConstraint("project_id", name="uq_project_access_project"),
        sa.Index(
            "uq_project_access_default_per_owner",
            "org_id",
            "owner_user_id",
            unique=True,
            sqlite_where=sa.text("is_default"),
            postgresql_where=sa.text("is_default"),
        ),
    )

    # The project delete is an ORM delete, and the desktop's SQLite runs with
    # foreign keys off, so Project.access's cascade removes this row there.
    project_id: UUID = Field(
        sa_column=sa.Column(
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        description="The project this audience is for",
    )
    org_id: str | None = Field(default=None, index=True, max_length=36, description="Owning organization")
    owner_user_id: str | None = Field(default=None, max_length=36, description="User id of the project's owner")
    org_allowed: bool = Field(default=False, description="Everyone in the organization")
    allowed_team_ids: list[str] = Field(
        default_factory=list,
        sa_column=sa.Column(sa.JSON, nullable=False, server_default="[]"),
        description="Teams of the organization",
    )
    allowed_user_ids: list[str] = Field(
        default_factory=list,
        sa_column=sa.Column(sa.JSON, nullable=False, server_default="[]"),
        description="User ids of people in the organization",
    )
    org_role: str = Field(
        default=_DEFAULT_ORG_ROLE,
        max_length=16,
        sa_column_kwargs={"server_default": _DEFAULT_ORG_ROLE},
        description="Everyone's role, when shared with everyone",
    )
    team_roles: dict[str, str] = Field(
        default_factory=dict,
        sa_column=sa.Column(sa.JSON, nullable=False, server_default="{}"),
        description="Each team's role, by team id",
    )
    user_roles: dict[str, str] = Field(
        default_factory=dict,
        sa_column=sa.Column(sa.JSON, nullable=False, server_default="{}"),
        description="Each person's role, by user id",
    )
    shared_notice: bool = Field(
        default=False,
        description="The migration made this project org-wide and its owner has not read that yet",
    )
    is_default: bool = Field(default=False, description="The owner's current default project for new tasks")


class ProjectSelection(BaseSQLModel, table=True):
    __tablename__ = "project_selections"
    __table_args__ = (sa.UniqueConstraint("org_id", "user_id", name="uq_project_selections_person"),)

    project_id: UUID = Field(
        sa_column=sa.Column(
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        description="The project the person has selected",
    )
    org_id: str | None = Field(default=None, index=True, max_length=36, description="Owning organization")
    user_id: str = Field(max_length=36, description="The person who selected it")
