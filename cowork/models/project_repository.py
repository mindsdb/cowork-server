from uuid import UUID

import sqlalchemy as sa
from sqlmodel import Field

from cowork.models.base import BaseSQLModel


class ProjectRepository(BaseSQLModel, table=True):
    """One repository or local folder a project holds, in the project's order.

    ``resource`` is a ``RepositoryResource`` or ``LocalFolderResource``
    (cowork.coding.project_models) as JSON. cowork.services.project_repositories
    is its one reader and writer, and validates it both ways. The two unique
    constraints hold a project's rules in the database as well, so two writers
    that race can't both add the same id or location.
    """

    __tablename__ = "project_repositories"
    __table_args__ = (
        sa.UniqueConstraint("project_id", "resource_id", name="uq_project_repositories_resource_id"),
        sa.UniqueConstraint("project_id", "location_key", name="uq_project_repositories_location"),
    )

    # The project delete is an ORM delete, and the desktop's SQLite runs with
    # foreign keys off, so Project.repositories' cascade is what removes these
    # rows there. ON DELETE CASCADE covers a delete that bypasses the ORM on
    # Postgres.
    project_id: UUID = Field(
        sa_column=sa.Column(
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        description="The project that holds this resource",
    )
    resource_id: str = Field(
        max_length=120,
        description="The resource's own id, once per project. A work item names a repository by it",
    )
    kind: str = Field(max_length=32, description="repository or local_folder, as the resource says")
    position: int = Field(description="Where the resource sits in the project's list; a new one goes last")
    resource: dict = Field(
        sa_type=sa.JSON,  # type: ignore
        description="The resource, as RepositoryResource or LocalFolderResource dumps it to JSON",
    )
    location_key: str = Field(
        max_length=64,
        description=(
            "SHA-256 of the resource's case-folded location (resource_location), once per "
            "project. A hash, because a location can be longer than a Postgres index entry"
        ),
    )
    org_id: str | None = Field(
        default=None, index=True, max_length=36, description="Owning organization, as the project's; NULL on desktop rows"
    )
    created_by: str | None = Field(
        default=None, max_length=36, description="User who added the row; NULL on desktop rows"
    )
