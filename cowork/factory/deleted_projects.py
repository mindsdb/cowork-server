"""Tell a deleted project's coordinator from every other agent.

Deleting a Cowork project keeps its Factory records. Its coordinator has no project left to coordinate, so the Agents
list, the Inbox and search leave it out (``session_rows.read_session_rows``, ``snapshot``, ``search``), no relaunch
brings it back (``relaunch``), and the Stop batch asks desktop main to end it
(``stop_commands.StopBatch.ending_coordinators``). The project's work items and their agents stay as they are.
"""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import inspect
from sqlmodel import Session, col, select

from cowork.factory.models import FactorySessionRow
from cowork.models.project import Project


@dataclass(frozen=True)
class StoredProjects:
    """The Cowork projects the store still has, whoever owns them."""

    #: None when the store has no projects table, so nothing says which project is gone.
    ids: frozenset[UUID] | None

    def deleted(self, project_id: str) -> bool:
        """Whether ``project_id`` names a project the store no longer has. An id that no project could have reads
        as not deleted."""
        if self.ids is None:
            return False
        try:
            return UUID(project_id) not in self.ids
        except ValueError:
            return False


def stored_projects(*, session: Session) -> StoredProjects:
    # Factory-only stores have no public project inventory.
    if not inspect(session.connection()).has_table(Project.__tablename__):
        return StoredProjects(ids=None)
    return StoredProjects(ids=frozenset(session.exec(select(Project.id))))


def is_deleted_projects_coordinator(*, row: FactorySessionRow, projects: StoredProjects) -> bool:
    return row.projection.get("flow_agent") == "coordinator" and projects.deleted(row.project_id)


def deleted_project_coordinators(*, session: Session, owner: str) -> list[FactorySessionRow]:
    """The owner's coordinators whose project was deleted, ended ones and replacements still starting included."""
    rows = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.user_id == owner,
        col(FactorySessionRow.projection)["flow_agent"].as_string() == "coordinator",
    ).order_by(FactorySessionRow.session_id)).all()
    if not rows:
        return []
    projects = stored_projects(session=session)
    return [row for row in rows if is_deleted_projects_coordinator(row=row, projects=projects)]
