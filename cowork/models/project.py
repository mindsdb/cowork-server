from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlmodel import Field, Relationship

from cowork.models.base import BaseSQLModel

if TYPE_CHECKING:
    from cowork.models.project_access import ProjectAccess, ProjectSelection


class Project(BaseSQLModel, table=True):
    __tablename__ = "projects"

    name: str = Field(description="Name of the project", max_length=255)
    display_name: str | None = Field(
        default=None,
        max_length=255,
        description=(
            "What the user typed, preserved verbatim. NULL means the row predates "
            "this column; readers resolve it as `display_name or name` via "
            "`projects.display_label`. Never an identifier - `name` remains the "
            "directory, the URL segment and the lookup key (ENG-1676)."
        ),
    )
    path: str = Field(
        description="Path to the project directory on the server",
        max_length=1024,
    )
    is_active: bool = Field(default=True, description="Whether the project is active")

    # Deleting a project must take its schedules with it. Without this
    # relationship SQLAlchemy has no dependency edge between the two tables and
    # emits `DELETE FROM projects` first, which Postgres refuses on the
    # `schedules.project_id` foreign key -- ENG-2357. The cascade also reaches
    # each schedule's runs through `Schedule.runs` (ENG-2356), so the whole
    # subtree goes in one correctly-ordered flush.
    #
    # SQLite never surfaced either bug: it does not enforce foreign keys unless
    # `PRAGMA foreign_keys=ON`, and nothing sets it. Desktop and the whole test
    # suite run SQLite; only the hosted Postgres complains.
    schedules: list["Schedule"] = Relationship(
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )
    # The repositories and local folders the project holds, read and changed
    # only through cowork.services.project_repositories. The cascade is what
    # deletes them with the project on SQLite, for the reason above.
    repositories: list["ProjectRepository"] = Relationship(
        sa_relationship_kwargs={
            "cascade": "all, delete-orphan",
            "order_by": "ProjectRepository.position",
        },
    )
    # Who the project is shared with and who selected it (ENG-4943), read and
    # changed only through cowork.services.project_access. The cascades delete
    # them with the project on SQLite, for the reason above.
    sharing_rows: list["ProjectAccess"] = Relationship(
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )
    selections: list["ProjectSelection"] = Relationship(
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )

    # Code mode's settings for the project, one column each. NULL means
    # CodeProject's default; cowork.services.project_repositories reads and
    # writes them through ProjectCodeSettings. No route writes them yet. The JSON
    # ones store None as SQL NULL, as the columns the revision added hold.
    code_connections: list[dict] | None = Field(
        default=None,
        sa_type=sa.JSON(none_as_null=True),  # type: ignore
        description="Code mode's connections, as ProjectConnection",
    )
    code_environment: dict | None = Field(
        default=None,
        sa_type=sa.JSON(none_as_null=True),  # type: ignore
        description="Code mode's environment variables and port names, as ProjectEnvironment",
    )
    code_skill_sources: list[dict] | None = Field(
        default=None,
        sa_type=sa.JSON(none_as_null=True),  # type: ignore
        description="Code mode's skill sources, as ProjectSkillSource",
    )
    code_playbook: dict | None = Field(
        default=None,
        sa_type=sa.JSON(none_as_null=True),  # type: ignore
        description="Code mode's playbook, as PlaybookReference",
    )
    code_default_engine_id: str | None = Field(default=None, max_length=255, description="Code mode's default engine")
    code_default_model: str | None = Field(default=None, max_length=255, description="Code mode's default model")
    code_default_reasoning_effort: str | None = Field(
        default=None, max_length=32, description="Code mode's default reasoning effort"
    )
    code_permission_mode: str | None = Field(default=None, max_length=32, description="Code mode's permission mode")
    code_default_workspace_mode: str | None = Field(
        default=None, max_length=32, description="Code mode's default workspace mode"
    )

    org_id: str | None = Field(default=None, index=True, max_length=36, description="Owning organization; NULL on local/desktop rows")
    created_by: str | None = Field(default=None, max_length=36, description="User who created the row; NULL on local/desktop rows")

