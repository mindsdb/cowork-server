"""Read a Code Project's own permission mode for the agents a next-agent ask starts.

The ask's setting itself, and the rule that turns this mode into an agent's
mode, live in ``cowork.factory.permission_contracts``.
"""

from sqlmodel import Session

from cowork.coding.contracts import PermissionMode
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, local_project_in_transaction
from cowork.services.project_repositories import code_settings


def project_permission_mode(*, session: Session, project_id: str) -> PermissionMode | None:
    """The Code Project's own permission mode, read in the caller's transaction the way Code mode reads it
    (``code_settings``). None when the desktop's active store holds no such Project; any other failure raises."""
    try:
        project = local_project_in_transaction(session=session, project_id=project_id)
    except WorkItemProjectNotFound:
        return None
    return code_settings(project).permission_mode
