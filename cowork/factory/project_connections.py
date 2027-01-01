"""Project-owned connector settings for the local Factory and its authenticated tools."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlmodel import Session, select

from cowork.coding.contracts import utc_now
from cowork.coding.project_models import (
    CodeProject,
    ProjectConnection,
    RepositoryResource,
    selected_linear_connection,
)
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.caller import caller_scope
from cowork.factory.connector_reads import project_github_repository
from cowork.factory.models import FactoryProjectLinearTeam
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project_repository import ProjectRepository
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.project_repositories import ProjectRepositoryService, apply_patch
from cowork.services.projects import ProjectService

ConnectionName = Annotated[str, Field(min_length=1, max_length=512)]
TeamKey = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_upper=True,
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$",
    ),
]


class SelectedConnection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    provider: Literal["github", "linear"]
    name: ConnectionName


class ProjectConnections(BaseModel):
    connections: list[SelectedConnection]
    repository_connections: dict[str, str | None]
    linear_team: str | None


class ProjectConnectionsChanged(ValueError):
    """A settings draft names an earlier Linear account selection."""


class ProjectConnectionsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    connections: list[SelectedConnection] = Field(default_factory=list, max_length=24)
    repository_connections: dict[str, ConnectionName | None] = Field(default_factory=dict)
    expected_linear_connection: ConnectionName | None = None
    linear_team: TeamKey | None = None


def connector_read_scope(
    *, db_uri: str, project_id: str
) -> tuple[CodeProject, str | None]:
    """Read both the allowlist and the team in one snapshot of the launch's database."""
    with read_transaction(db_uri=db_uri) as session:
        return connector_read_scope_in_session(session=session, project_id=project_id)


def connector_read_scope_in_session(*, session: Session, project_id: str) -> tuple[CodeProject, str | None]:
    """Read the Project bindings in the caller's transaction."""
    scoped = ScopedSession(session, caller_scope())
    project = ProjectService(scoped).get_project(UUID(project_id))
    team = session.get(FactoryProjectLinearTeam, project.id)
    code = ProjectRepositoryService(scoped).code_project_for(project)
    if team and team.connection_name == selected_linear_connection(code.connections):
        return code, team.team_key
    return code, None


def _github_rows(*, project: CodeProject) -> dict[str, str | None]:
    return {
        row.id: row.connector_name
        for row in project.resources
        if isinstance(row, RepositoryResource)
        and project_github_repository(row=row) is not None
    }


def _settings(*, project: CodeProject, team: str | None) -> ProjectConnections:
    return ProjectConnections(
        connections=[
            SelectedConnection(provider=item.provider, name=item.name)
            for item in project.connections
            if item.provider in {"github", "linear"}
        ],
        repository_connections=_github_rows(project=project),
        linear_team=team,
    )


def get_connections(*, db_uri: str, project_id: UUID) -> ProjectConnections:
    project, team = connector_read_scope(db_uri=db_uri, project_id=str(project_id))
    return _settings(project=project, team=team)


def _selected_connections(
    *,
    current: list[ProjectConnection],
    requested: list[SelectedConnection],
    available: set[tuple[str, str]],
) -> list[ProjectConnection]:
    if len(set(requested)) != len(requested):
        raise ValueError("Select each connection only once")
    if sum(choice.provider == "linear" for choice in requested) > 1:
        raise ValueError("Select one Linear connection for this Project")
    previous = {(item.provider, item.name): item for item in current}
    result = [item for item in current if item.provider not in {"github", "linear"}]
    for choice in requested:
        key = choice.provider, choice.name
        if key not in previous and key not in available:
            raise ValueError("Select a connection from Connect Apps and Data")
        result.append(
            previous.get(key)
            or ProjectConnection(provider=choice.provider, name=choice.name)
        )
    if len(result) > 24:
        raise ValueError("A Project can have at most 24 connections")
    return result


def _store_bindings(
    *,
    session: Session,
    project_id: UUID,
    existing: dict[str, str | None],
    changes: dict[str, str | None],
    connections: list[ProjectConnection],
    removed: set[str],
) -> None:
    if changes.keys() - existing.keys():
        raise ValueError("Select a GitHub repository belonging to this Project")
    allowed = {item.name for item in connections if item.provider == "github"}
    for resource_id, name in (existing | changes).items():
        if name and name not in allowed and (resource_id in changes or name in removed):
            raise ValueError("Select a GitHub connection attached to this Project")
    updated = {key: value for key, value in changes.items() if existing[key] != value}
    if updated:
        rows = session.exec(
            select(ProjectRepository).where(
                ProjectRepository.project_id == project_id,
                ProjectRepository.resource_id.in_(updated),
            )
        ).all()
        for row in rows:
            resource = RepositoryResource.model_validate(row.resource)
            patch = ProjectResourcePatch(connector_name=updated[row.resource_id])
            row.resource = apply_patch(resource, patch).model_dump(mode="json")
            session.add(row)


def update_connections(
    *, db_uri: str, project_id: UUID, patch: ProjectConnectionsPatch
) -> ProjectConnections:
    """Save the Project's connector settings. A change of its connections or its Linear team also has every open window
    read the Factory's state again, since the state says whether a work item can still take a Linear ticket
    (``handoffs.takes_linear_ticket``), and no event carries that."""
    changes = patch.model_fields_set
    available = (
        {(item.engine, item.name) for item in ConnectionsService(LOCAL_SCOPE).list()}
        if "connections" in changes
        else set()
    )
    with write_transaction(db_uri=db_uri) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        repositories = ProjectRepositoryService(scoped)
        code = repositories.code_project_for(project)
        previous_linear = selected_linear_connection(code.connections)
        if changes & {"connections", "linear_team"} and (
            "expected_linear_connection" not in changes
            or patch.expected_linear_connection != previous_linear
        ):
            raise ProjectConnectionsChanged("Reload Project settings and confirm the Linear connection.")
        stored_team = session.get(FactoryProjectLinearTeam, project_id)
        connections = code.connections
        if "connections" in changes:
            connections = _selected_connections(
                current=code.connections,
                requested=patch.connections,
                available=available,
            )
            project.code_connections = [
                item.model_dump(mode="json") for item in connections
            ]
        removed = {
            item.name for item in code.connections if item.provider == "github"
        } - {item.name for item in connections if item.provider == "github"}
        _store_bindings(
            session=session,
            project_id=project_id,
            existing=_github_rows(project=code),
            changes=patch.repository_connections,
            connections=connections,
            removed=removed,
        )
        linear = selected_linear_connection(connections)
        team = (
            stored_team.team_key
            if stored_team and stored_team.connection_name == previous_linear == linear
            else None
        )
        if "linear_team" in changes:
            team = patch.linear_team
        if team and linear is None:
            raise ValueError("Choose a Linear connection for this team")
        if team and (
            not stored_team
            or (stored_team.connection_name, stored_team.team_key) != (linear, team)
        ):
            session.merge(
                FactoryProjectLinearTeam(
                    project_id=project_id, connection_name=linear, team_key=team
                )
            )
        elif not team and stored_team:
            session.delete(stored_team)
        if changes - {"expected_linear_connection"}:
            project.modified_at = utc_now()
            session.add(project)
        session.flush()
        saved = _settings(project=repositories.code_project_for(project), team=team)
    if changes & {"connections", "linear_team"}:
        notifier_for(db_uri=db_uri).publish_state_change()
    return saved
