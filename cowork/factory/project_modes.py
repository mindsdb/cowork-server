"""The Mode the Start box last picked in each Project.

The Start box's Mode pill picks a work item's Mode, Manual or Auto, and the
Project keeps that pick, so its next work item starts in it
(``kind_of_work.starting_mode``). Only a pick the user made in the pill is
kept: a Start that leaves the pill as it opened changes nothing.
"""

from uuid import UUID

from pydantic import TypeAdapter
from sqlmodel import Session

from cowork.factory.models import FactoryProjectMode
from cowork.factory.work_item_contracts import WorkItemMode

_MODE = TypeAdapter(WorkItemMode)


def _project_key(*, project_id: str) -> UUID | None:
    """The key of the Project's row, or None for an id that isn't a UUID, which names no Project."""
    try:
        return UUID(project_id)
    except ValueError:
        return None


def remembered_mode(*, session: Session, project_id: str) -> WorkItemMode | None:
    """The Mode the Start box last picked in the Project, or None when it never picked one there."""
    key = _project_key(project_id=project_id)
    if key is None:
        return None
    row = session.get(FactoryProjectMode, key)
    return None if row is None else _MODE.validate_python(row.mode)


def remember_mode(*, session: Session, project_id: str, mode: WorkItemMode) -> None:
    """Keep ``mode`` as the Project's last pick, in the caller's transaction."""
    key = _project_key(project_id=project_id)
    if key is not None:
        session.merge(FactoryProjectMode(project_id=key, mode=mode))
