"""Desktop Code Project import history and its stable foreign identifiers."""

from datetime import datetime
from uuid import UUID

import sqlalchemy as sa
from sqlmodel import Field, SQLModel


class CodeProjectAlias(SQLModel, table=True):
    __tablename__ = "code_project_aliases"

    legacy_id: str = Field(primary_key=True)
    legacy_uuid: UUID | None = Field(default=None, index=True)
    project_id: UUID = Field(foreign_key="projects.id", ondelete="CASCADE", index=True)
    # The folder can have different resource IDs in two Code Projects that joined.
    resource_ids: dict[str, str] = Field(sa_column=sa.Column(sa.JSON, nullable=False))
    preferred: bool = Field(description="This legacy project supplied the merged Code settings")
    collision: bool = Field(description="Its UUID already identified an unrelated Project")
    imported_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class CodeProjectImportFile(SQLModel, table=True):
    __tablename__ = "code_project_import_files"

    filename: str = Field(primary_key=True)
    imported: bool = Field(description="False when an unreadable file was skipped")


class CodeProjectImportState(SQLModel, table=True):
    __tablename__ = "code_project_import_state"

    id: int = Field(primary_key=True)
    imported_count: int = Field(default=0)
    notice_claimed: bool = Field(default=False)
