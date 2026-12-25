"""Who may edit a doc: its owner and, in an organization, whoever its sharing gives ``editor``.

Seeing the doc's project comes first and is checked by whoever finds the doc; a role
in the project alone lets nobody edit someone else's doc.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi.concurrency import run_in_threadpool

from cowork.db.scoped import TenantScope
from cowork.db.units import run_db
from cowork.docs.changelog import get_changelog
from cowork.models.project import Project
from cowork.services import product_permissions
from cowork.services.artifact_access import ArtifactAccessUnavailable, viewer_role
from cowork.services.artifact_authorization_identity import existing_authorization_key
from cowork.services.artifact_permissions import artifact_capabilities
from cowork.services.product_permissions import permission_unavailable
from cowork.services.project_access import edits_project
from cowork.services.sharing_contract import ShareRole


def has_editor_role(scope: TenantScope, artifact_id: str) -> bool:
    """Nobody has it while editing together is off. Asks MindsHub, so call it off the event loop;
    ArtifactAccessUnavailable when it can't tell."""
    if not scope.org_mode or get_changelog() is None:
        return False
    try:
        # The sharing is kept under the id MindsHub gave the doc when it was first published.
        key = existing_authorization_key(artifact_id, scope)
    except ArtifactAccessUnavailable:
        return False  # MindsHub hasn't given it one yet, so it is shared with nobody
    return key is not None and viewer_role(key=key, scope=scope) is ShareRole.EDITOR


async def may_edit(scope: TenantScope, source, folder: Path, artifact_id: str) -> bool:
    """Whether the doc is the person's to edit. ``artifact.manage`` is the caller's to check."""
    if (await run_db(lambda unit: artifact_capabilities(unit, source, folder.name), scope=scope))["canEdit"]:
        return True
    try:
        return await run_in_threadpool(has_editor_role, scope, artifact_id)
    except ArtifactAccessUnavailable as exc:
        raise permission_unavailable(route="/v1/internal/artifact-access/check/", cause=exc) from exc


def project_of(unit, source) -> Project | None:
    return unit.get(Project, UUID(str(source.project_id))) if source.project_id else None


async def may_run_agent(scope: TenantScope, source) -> bool:
    """Whether the person may run tasks in the doc's project, which editing it through their agent takes."""
    def edits(unit) -> bool:
        project = project_of(unit, source)
        return project is not None and edits_project(unit, project)

    return await run_db(edits, scope=scope) and await product_permissions.has_product_permission(scope, "product.execute")


__all__ = ["has_editor_role", "may_edit", "may_run_agent", "project_of"]
