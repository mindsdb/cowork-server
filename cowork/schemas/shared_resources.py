from __future__ import annotations

from datetime import datetime

from cowork.schemas.base import CamelResponse


class AttributionActor(CamelResponse):
    user_id: str
    email: str


class ResourceAttribution(CamelResponse):
    created_by: AttributionActor | None
    last_modified_by: AttributionActor | None
    last_modified_at: datetime | None


class ProjectCapabilities(CamelResponse):
    can_rename: bool
    can_delete: bool
    can_edit_instructions: bool
    can_run: bool = True
    can_write_files: bool = True
    # The project's directory is a folder the user chose, not one Cowork
    # allocated. Renaming it is refused and deleting the project leaves it in
    # place, so the client has to say both things differently.
    directory_is_external: bool = False
    # The caller may change who the project is shared with (its owner, in
    # MindsHub mode; PUT /api/v1/projects/{id}/sharing). False on the org's
    # General, a person's built-in project and their current default.
    can_share: bool = False
    # The caller may make this project their default for new tasks (PUT
    # /api/v1/projects/{id}/default, ENG-5823): its owner, while only they
    # can see it, never the org's General. True on the current default too.
    can_set_default: bool = False


class SkillCapabilities(CamelResponse):
    can_edit: bool
    can_delete: bool
    can_disable: bool
    # The caller may share this skill of their own with everyone, or hide it
    # again (PUT /api/v1/skills/{skill_id}/sharing).
    can_share: bool = False


class MutableResourceCapabilities(CamelResponse):
    can_edit: bool
    can_delete: bool
