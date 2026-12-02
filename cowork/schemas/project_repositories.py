from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cowork.coding.project_models import ProjectCommand


class ProjectResourcePatch(BaseModel):
    """A change to one of a project's repositories or local folders.

    Every field is optional, and only the fields the body sets change. A
    resource's ``id`` and ``kind`` never change, so the body can't carry them.
    The limits are RepositoryResource's and LocalFolderResource's; the merged
    resource is validated as one of them again before it is stored.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    # A repository's fields.
    source_url: str | None = Field(default=None, max_length=8_192)
    provider: Literal["github", "gitlab", "bitbucket", "git"] | None = None
    repository: str | None = Field(default=None, max_length=512)
    connector_name: str | None = Field(default=None, max_length=512)
    use_connector_for_clone: bool | None = None
    local_path: str | None = Field(default=None, max_length=32_768)
    default_branch: str | None = Field(default=None, max_length=255)
    checkout_strategy: Literal["worktree", "clone"] | None = None
    # A local folder's field.
    path: str | None = Field(default=None, min_length=1, max_length=32_768)
    # Both kinds.
    computer_id: str | None = Field(default=None, max_length=128)
    commands: list[ProjectCommand] | None = Field(default=None, max_length=32)
