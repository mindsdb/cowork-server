from datetime import datetime
from enum import StrEnum
from pathlib import PurePath
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from cowork.coding.project_models import MAX_PROJECT_RESOURCES, ProjectResource
from cowork.schemas.base import CamelRequest, CamelResponse
from cowork.schemas.shared_resources import ProjectCapabilities, ResourceAttribution
from cowork.services.sharing_contract import ShareRole


class ProjectCreateRequest(CamelRequest):
    name: str
    repositories: list[ProjectResource] = Field(default_factory=list, max_length=MAX_PROJECT_RESOURCES)
    # A string, not a Path: pydantic coerces "" to Path("."), which is then
    # indistinguishable from a caller who really sent ".". One of those means
    # "no folder chosen" and the other is a relative path to refuse.
    path: str | None = None
    #: MindsHub mode: start the project shared with everyone at the organization, as an editor, when the creator may
    #: share that widely (``artifacts.share_org``). Else, and with this left out, it starts private. The response's
    #: ``access`` says which. The Factory's New project sends it; a chat's project stays private.
    share_with_organization: bool = False

    @field_validator("path")
    @classmethod
    def _absolute_path_only(cls, path: str | None) -> str | None:
        # Syntax only: a field validator runs before the handler, so a
        # filesystem check here would precede the service's tenancy refusal.
        if path is None or not path.strip():
            return None
        # Not stripped. A directory name may legally end in a space on POSIX
        # and the picker returns it verbatim, so trimming would refuse a
        # folder that exists. Leading whitespace fails the absolute check
        # below rather than being silently repaired.
        raw = path
        # `~` is deliberately not expanded. expanduser consults the passwd
        # database, so over HTTP it separates a real account from a missing one
        # before the request has been refused at all. The picker sends an
        # absolute path, so nothing legitimate needs it.
        if raw.startswith("~"):
            raise ValueError("path must be absolute, not ~-relative")
        if not PurePath(raw).is_absolute():
            raise ValueError("path must be absolute")
        return raw


class ProjectLocationRefusal(StrEnum):
    """Why create refused the folder ``ProjectCreateRequest.path`` names as the new project's Location. The 400
    names the code in ``X-MindsHub-Error-Code`` and the folder in ``X-MindsHub-Error-Folder``. Mirrored in cowork's
    New project dialog, which words each code in the person's language."""

    #: The folder is, holds or sits inside a folder with the person's agent settings or keys, such as ``~/.ssh`` or
    #: ``~/.claude`` (``project_extra_folders.claude_config_folders`` and ``other_user_config_folders``). The home
    #: folder holds them.
    agent_config = "location_agent_config"
    #: The folder is, holds or sits inside a folder where Cowork keeps its own data and keys, such as ``~/.anton``
    #: (``private_stores.app_data_roots``).
    cowork_data = "location_cowork_data"
    #: The folder is, holds or sits inside a folder where another project's agents work in place: its folder, a
    #: folder it lists, a checkout it lists with no remote, or a folder Factory keeps worktrees in, in this store or
    #: another store of this build.
    project_folder = "location_project_folder"


class ProjectUpdateRequest(CamelRequest):
    name: str | None = None
    is_active: bool | None = None


class ProjectResponse(BaseModel):
    """Project wire shape; legacy project keys intentionally remain snake_case."""

    id: UUID
    created_at: datetime | None = None
    modified_at: datetime | None = None
    name: str
    # The label the user typed; `name` stays the slug. NULL means the row
    # predates the column, and every reader resolves it as `display_name or
    # name` (ENG-1676). It has to be declared here or FastAPI filters it out
    # of the response and the whole feature disappears from the wire.
    display_name: str | None = None
    path: str
    # In MindsHub mode the caller's own selection (ENG-4943), not an org-wide
    # flag: picking a project changes nobody else's.
    is_active: bool
    org_id: str | None = None
    created_by: str | None = None
    shared: bool = False
    attribution: ResourceAttribution
    capabilities: ProjectCapabilities
    # Who the project is shared with (ENG-4943). Snake_case like every other
    # key of this payload.
    access: "ProjectAccessView | None" = None
    # What the person reads: the project's label. Who it is shared with is
    # `access` (the app shows "Everyone at <org>" for an org-wide one).
    display_label: str | None = None
    # The caller's current default project for new tasks (ENG-5823): where a
    # task started with no project goes (voice, Home, channels, schedules).
    # Their built-in project until they pick another private one (PUT
    # /api/v1/projects/{id}/default). Always private, so it can't be shared
    # while it is the default. Outside MindsHub mode, the one General.
    is_default: bool = False
    # The caller's built-in private project, "My workspace" until they rename
    # it (slug `_general-<id>`). Can be renamed, never deleted or shared.
    # False outside MindsHub mode.
    is_personal: bool = False


class ProjectAccessView(BaseModel):
    """Who a project is shared with, as one caller reads it. The audience
    lists and the migration's notice are filled for the owner only."""

    mode: Literal["private", "org", "specific"]
    owner_user_id: str | None = None
    is_owner: bool = False
    # The caller's own role (ShareRole): owner, editor or viewer.
    role: ShareRole | None = None
    org_allowed: bool = False
    allowed_team_ids: list[str] = Field(default_factory=list)
    allowed_user_ids: list[str] = Field(default_factory=list)
    # Each principal's role by principal key (``org``, ``team:<id>``,
    # ``user:<id>``); the owner's only.
    roles: dict[str, str] = Field(default_factory=dict)
    shared_notice: bool = False


class ProjectSharingRequest(CamelRequest):
    """A save of a project's Share dialog: its whole audience. ``notify`` asks
    to tell the people the save adds. ``roles`` gives each principal its
    role by principal key (``org``, ``team:<id>``, ``user:<id>``):
    ``viewer`` or ``editor``, and ``editor`` for one it leaves out; None
    keeps each one's role, and gives anyone the save adds ``editor``
    (sharing_contract.checked_roles)."""

    org_allowed: bool = False
    allowed_team_ids: list[str] = Field(default_factory=list)
    allowed_user_ids: list[str] = Field(default_factory=list)
    roles: dict[str, str] | None = None
    notify: bool = False


class ProjectSharingCapabilities(CamelResponse):
    can_share: bool = False


class ProjectSharingResponse(BaseModel):
    access: ProjectAccessView
    capabilities: ProjectSharingCapabilities


# What a project's owner does with other people's work in it (ENG-4943):
# delete it, or give it back to its owner's own `personal-<project>`.
OthersWorkAction = Literal["delete", "return"]


class ProjectArtifactRemoveRequest(CamelRequest):
    """What the project's owner does with an artifact someone else owns."""

    action: OthersWorkAction


class ProjectArtifactRemoveResponse(BaseModel):
    action: OthersWorkAction
    moved_to_project_id: UUID | None = None


class ReturnedWork(BaseModel):
    """What one person gets back when a project is deleted."""

    user_id: str
    conversations: int = 0
    artifacts: int = 0
    schedules: int = 0


class ProjectDeleteImpact(BaseModel):
    returned: list[ReturnedWork] = Field(default_factory=list)


ProjectResponse.model_rebuild()
