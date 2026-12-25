"""The desktop Repositories card's folder preview, selection, and refusals."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

REPOSITORY_IMPORT_PREVIEW_PATH = "/api/v1/factory/projects/{project_id}/repository-import/preview"
REPOSITORY_IMPORT_ADD_PATH = "/api/v1/factory/projects/{project_id}/repository-import/add"

RepositoryImportStatus = Literal[
    "available", "added", "other_checkout", "not_checkout", "no_remote", "no_default_branch", "unavailable",
    "unsupported_layout", "uninspected_config", "invalid_identity",
]
RepositoryImportRefusalCode = Literal[
    "folder_not_absolute", "folder_missing", "not_a_folder", "inside_private_storage", "contains_private_storage",
    "user_config_folder", "overlaps_project_folder", "capacity", "selection_changed", "stale_settings", "duplicate_checkout", "extra_folder_overlap",
]
REPOSITORY_IMPORT_REFUSAL_STATUS: dict[RepositoryImportRefusalCode, int] = {
    "folder_not_absolute": 422,
    "folder_missing": 422,
    "not_a_folder": 422,
    "inside_private_storage": 422,
    "contains_private_storage": 422,
    "user_config_folder": 422,
    "overlaps_project_folder": 422,
    "capacity": 422,
    "duplicate_checkout": 422,
    "extra_folder_overlap": 422,
    "selection_changed": 422,
    "stale_settings": 409,
}
_Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class RepositoryImportFolder(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str


class RepositoryImportSelection(RepositoryImportFolder):
    names: list[str] = Field(min_length=1)
    row_revisions: dict[str, _Revision]
    expected_settings_revision: _Revision
    preview_revision: _Revision


class RepositoryImportRow(BaseModel):
    name: str
    remote: str | None
    default_branch: str | None
    status: RepositoryImportStatus
    revision: _Revision


class RepositoryImportPreview(BaseModel):
    rows: list[RepositoryImportRow]
    preview_revision: _Revision


class RepositoryImportRefusal(BaseModel):
    code: RepositoryImportRefusalCode
    folder: str
