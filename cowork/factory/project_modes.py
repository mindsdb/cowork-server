"""The Mode the Start box last picked in each Project.

The Start box's Mode pill picks a work item's Mode, Manual or Auto, and the
Project keeps that pick, so its next work item and coordinator start in it
while the person's mode for new work items is Manual
(``kind_of_work.starting_mode``). Only a pick the user made in the pill while
that setting is Manual is kept: a Start that leaves the pill as it opened
changes nothing, and a pick made under Auto is for its own work item.
"""

from uuid import UUID

from pydantic import TypeAdapter
from sqlmodel import Session

from cowork.factory.models import FactoryProjectMode
from cowork.factory.work_item_contracts import WorkItemMode

_MODE = TypeAdapter(WorkItemMode)


def remembered_mode(*, session: Session, project_id: UUID) -> WorkItemMode | None:
    """The Mode the Start box last picked in the Project, or None when it never picked one there."""
    row = session.get(FactoryProjectMode, project_id)
    return None if row is None else _MODE.validate_python(row.mode)


def remember_mode(*, session: Session, project_id: UUID, mode: WorkItemMode) -> None:
    """Keep ``mode`` as the Project's last pick, in the caller's transaction."""
    session.merge(FactoryProjectMode(project_id=project_id, mode=mode))
