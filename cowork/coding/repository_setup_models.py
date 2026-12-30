from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TaskRepositorySetup(BaseModel):
    """Per-task choices, never persisted back into the project's defaults."""

    model_config = ConfigDict(extra="forbid")
    branch: str | None = Field(default=None, min_length=1, max_length=255)
    base_branches: dict[str, str] = Field(default_factory=dict, max_length=64)
    include_local_changes: bool = False

    @field_validator("base_branches")
    @classmethod
    def bounded_branches(cls, value: dict[str, str]) -> dict[str, str]:
        if any(
            not key or len(key) > 120 or not branch or len(branch) > 255
            for key, branch in value.items()
        ):
            raise ValueError("Choose a valid resource and base branch")
        return value


class RepositoryStatus(BaseModel):
    resource_id: str
    available: bool = True
    local: bool = False
    branch: str | None = None
    branches: list[str] = Field(default_factory=list)
    changes: list[str] = Field(default_factory=list)
    change_count: int = 0
    detail: str = ""


class ProjectBranch(BaseModel):
    """One branch a project's repository can start from, by the bare name its base branch saves."""

    name: str
    #: The branch exists in the checkout itself.
    local: bool = False
    #: The checkout's remote that has the branch. None for a branch only the
    #: checkout has, and for a repository with no checkout on this computer.
    remote: str | None = None


class ProjectBranchPage(BaseModel):
    items: list[ProjectBranch] = Field(default_factory=list)
