from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from cowork.coding.contracts import ResolvedSkill, utc_now
from cowork.harnesses.memory.registry import StandardSlot

#: The skill library's folder under a Code store's root (``SkillLibraryService.root``), which holds the sources'
#: catalog (``SkillSourceStore``), their clones and the session snapshots.
SKILL_LIBRARY_FOLDER = "skill-library"
#: A Code store's session snapshots, under its skill library's folder (``SkillRuntimeResolver.snapshots``).
SNAPSHOTS_FOLDER = "snapshots"


#: The most skills, instruction files and workflows one source lists.
SOURCE_ITEMS_MAX = 250
#: The most paths one source has on: everything it lists, its standards included.
SOURCE_PATHS_MAX = SOURCE_ITEMS_MAX + len(StandardSlot)


class ProjectSkillSource(BaseModel):
    source_id: str = Field(min_length=1, max_length=120)
    enabled_paths: list[str] = Field(default_factory=list, max_length=SOURCE_PATHS_MAX)


class TeamSkillSource(BaseModel):
    schema_version: int = 1
    id: str
    name: str = Field(min_length=1, max_length=120)
    repository: str = Field(min_length=1, max_length=32_768)
    branch: str = Field(default="main", min_length=1, max_length=255)
    applied_revision: str
    available_revision: str
    cache_path: str
    last_checked_at: datetime = Field(default_factory=utc_now)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class SkillLibraryItem(BaseModel):
    id: str
    kind: Literal["skill", "instructions", "workflow", "standard"]
    #: Which standard a team source's file is; None for every kind but ``standard``.
    standard: StandardSlot | None = None
    name: str
    description: str = ""
    origin: Literal["team", "personal", "built_in"]
    source_id: str | None = None
    source_name: str
    path: str
    version: str | None = None
    enabled: bool = True
    enabled_project_ids: list[str] = Field(default_factory=list)
    supersedes: list[SkillLibraryItem] = Field(default_factory=list)
    #: Whether the Skills page can edit a team skill in a folder source's folder or adapt it from a Git URL source.
    #: False when a folder on the item's path has a name Cowork's no-follow folder walk refuses, such as one with a
    #: backslash on macOS or Linux, and for a Git URL source's skill at the repository's top level, which Adapt
    #: doesn't take. That row offers neither Edit nor Adapt.
    actionable: bool = True


class SkillLibrarySource(BaseModel):
    id: str
    name: str
    repository: str
    #: ``folder`` for a source cloned from a Git folder on this computer (``git_transport.is_local_git_source``),
    #: whose team skills the Skills page edits in that folder; ``git`` for a Git URL source.
    kind: Literal["folder", "git"]
    branch: str
    current_revision: str
    available_revision: str
    update_available: bool = False
    last_checked_at: datetime
    item_count: int = 0
    enabled_project_count: int = 0
    diff: str = ""
    error: str | None = None


class SkillLibraryPage(BaseModel):
    sources: list[SkillLibrarySource] = Field(default_factory=list)
    items: list[SkillLibraryItem] = Field(default_factory=list)


class SkillLibraryDocument(BaseModel):
    item: SkillLibraryItem
    files: list[str] = Field(min_length=1, max_length=100)
    selected_path: str
    content: str


class SkillSourceFolderStatus(BaseModel):
    """A folder source's own folder, read without a fetch, a write or a hook (``skill_folder.TeamSkillFolders``)."""

    source_id: str
    #: The folder's checked-out branch; None when its HEAD is detached.
    branch: str | None
    #: Whether ``branch`` is the source's branch, the one Apply takes commits from.
    on_source_branch: bool
    #: Repository-relative paths with uncommitted changes (staged, unstaged or untracked) under the folders of the
    #: source's team skills, sorted, at most ``UNCOMMITTED_MAX``.
    uncommitted: list[str]
    #: How many such paths there are, before the cap.
    uncommitted_count: int
    #: Whether the source's branch in the folder names another commit than the source's applied revision.
    unapplied_commit: bool


class TeamSkillFolderFile(BaseModel):
    #: Relative to the skill folder.
    path: str
    size: int
    #: Hex SHA-256 of the file's bytes.
    sha256: str


class TeamSkillFolderDocument(BaseModel):
    """One file of a team skill, read from the source's own folder rather than its clone."""

    item_id: str
    source_id: str
    #: The skill folder, relative to the repository root.
    skill_path: str
    #: Every editable file in the skill folder, under the Skills Library's listing rules
    #: (``skill_library.readable_files``).
    files: list[TeamSkillFolderFile]
    #: Relative to the skill folder.
    selected_path: str
    content: str
    #: Hex SHA-256 of the selected file's bytes as read.
    sha256: str


class TeamSkillFolderWrite(BaseModel):
    """A save of one listed file of a team skill, in the source's own folder."""

    item_id: str = Field(min_length=1, max_length=2_000)
    #: Relative to the skill folder; one of the read's ``files``.
    path: str = Field(min_length=1, max_length=2_000)
    #: The new text, written as its UTF-8 bytes, so its line endings stay as sent.
    content: str
    #: Hex SHA-256 of the bytes the edit started from; the write refuses when the file no longer holds them.
    base_sha256: str = Field(min_length=64, max_length=64)


class SkillSourceCreateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    repository: str = Field(min_length=1, max_length=32_768)
    branch: str = Field(default="main", min_length=1, max_length=255)


class SkillSourceItemsRequest(BaseModel):
    enabled_paths: list[str] = Field(default_factory=list, max_length=SOURCE_PATHS_MAX)


class SkillProjectAssignment(BaseModel):
    project_id: str = Field(min_length=1, max_length=120)
    enabled_paths: list[str] = Field(default_factory=list, max_length=SOURCE_PATHS_MAX)


class SkillSourceAssignmentsRequest(BaseModel):
    assignments: list[SkillProjectAssignment] = Field(min_length=1, max_length=250)

    @model_validator(mode="after")
    def unique_projects(self) -> SkillSourceAssignmentsRequest:
        project_ids = [item.project_id for item in self.assignments]
        if len(project_ids) != len(set(project_ids)):
            raise ValueError("a project can only appear once in a skill assignment update")
        return self


class SkillResolution(BaseModel):
    factory_bundle_digest: str | None = Field(default=None, exclude=True)
    items: list[ResolvedSkill] = Field(default_factory=list)
    roots: list[str] = Field(default_factory=list)
    developer_instructions: str = ""
    summary: str | None = None

    @model_validator(mode="after")
    def unique_items(self) -> SkillResolution:
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("resolved skill ids must be unique")
        return self
