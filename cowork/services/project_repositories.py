"""A project's repositories and local folders, and Code mode's settings for it.

Each row of ``project_repositories`` holds one RepositoryResource or
LocalFolderResource, and the rows keep CodeProject's rules: a resource id once
per project, a location once per project (``resource_location``, compared
case-insensitively), and at most MAX_PROJECT_RESOURCES rows. So a project
with at least one row always builds a valid CodeProject
(``ProjectRepositoryService.code_project_for``).

A row that names this machine, a local folder, a local checkout, a local
``source_url`` or a command, is refused wherever a scope can be one of many
people (``tenant_scope_required``). The routes also accept such a body only
over loopback (``require_local``, in cowork.api.v1.endpoints.project_repositories).
"""

from __future__ import annotations

import hashlib

import sqlalchemy as sa
from pydantic import TypeAdapter

from cowork.coding.git_transport import is_local_git_source
from cowork.coding.project_models import (
    CODE_PROJECT_NAME_MAX_LEN,
    MAX_PROJECT_RESOURCES,
    CodeProject,
    LocalFolderResource,
    ProjectCodeSettings,
    ProjectResource,
    RepositoryResource,
    resource_location,
)
from cowork.db.scoped import ScopedSession, tenant_scope_required
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services.projects import ProjectPathNotAllowedError, display_label

_RESOURCE: TypeAdapter[ProjectResource] = TypeAdapter(ProjectResource)

LOCAL_RESOURCE_REFUSAL = (
    "Local folders, local checkouts and commands are not available on this deployment"
)


class ProjectResourceConflictError(ValueError):
    """The change breaks one of the project's rules: too many rows, or an id or
    location the project already holds. Nothing was written."""


class ProjectResourceNotFoundError(LookupError):
    """The project holds no resource with that id."""


def carries_local_data(body: RepositoryResource | LocalFolderResource | ProjectResourcePatch) -> bool:
    """Whether a new resource or a change names something on this machine.

    A local folder, a local checkout, a ``source_url`` that is a local path
    (``validate_git_source`` accepts one), or a command, which Code mode runs
    in the resource's folder. Clearing a field, with an empty list or a null,
    names nothing.
    """
    if isinstance(body, LocalFolderResource):
        return True
    if body.local_path or body.commands:
        return True
    if body.source_url and is_local_git_source(body.source_url):
        return True
    return isinstance(body, ProjectResourcePatch) and body.path is not None


def refuse_local_data_on_shared_deployments(
    body: RepositoryResource | LocalFolderResource | ProjectResourcePatch,
) -> None:
    """Refuse a body that names this machine where a scope can be one of many
    people: in org mode, and on a deployment that trusts identity headers.
    There this machine is the server, not the caller's."""
    if carries_local_data(body) and tenant_scope_required():
        raise ProjectPathNotAllowedError(LOCAL_RESOURCE_REFUSAL)


def location_key(resource: ProjectResource) -> str:
    return hashlib.sha256(resource_location(resource).encode("utf-8")).hexdigest()


def apply_patch(current: ProjectResource, patch: ProjectResourcePatch) -> ProjectResource:
    """``current`` with the fields ``patch`` sets, validated as its kind again.

    A field the resource's kind doesn't have is refused. A new ``source_url``
    drops the provider and repository taken from the old one, unless the
    patch sets them, so RepositoryResource derives them from the new URL.
    """
    changes = patch.model_dump(exclude_unset=True)
    foreign = sorted(set(changes) - set(type(current).model_fields))
    if foreign:
        raise ValueError(f"a {current.kind} has no {', '.join(foreign)}")
    merged = current.model_dump(mode="python")
    if "source_url" in changes:
        for derived in ("provider", "repository"):
            if derived not in changes:
                merged.pop(derived, None)
    merged.update(changes)
    return _RESOURCE.validate_python(merged)


def code_settings(project: Project) -> ProjectCodeSettings:
    """The project's Code mode settings; a NULL column reads as CodeProject's default."""
    stored = {
        name: getattr(project, f"code_{name}") for name in ProjectCodeSettings.model_fields
    }
    return ProjectCodeSettings.model_validate(
        {name: value for name, value in stored.items() if value is not None}
    )


def store_code_settings(project: Project, settings: ProjectCodeSettings) -> None:
    """Write ``settings`` onto the project's columns. The caller commits."""
    for name, value in settings.model_dump(mode="json").items():
        setattr(project, f"code_{name}", value)


class ProjectRepositoryService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def list_resources(self, project: Project) -> list[ProjectResource]:
        return [_RESOURCE.validate_python(row.resource) for row in self._rows(project)]

    def add_resource(self, project: Project, resource: ProjectResource) -> ProjectResource:
        refuse_local_data_on_shared_deployments(resource)
        rows = self._locked_rows(project)
        if len(rows) >= MAX_PROJECT_RESOURCES:
            raise ProjectResourceConflictError(
                f"A project holds at most {MAX_PROJECT_RESOURCES} repositories and folders"
            )
        self._refuse_duplicates(resource, rows)
        self.session.add(
            ProjectRepository(
                project_id=project.id,
                resource_id=resource.id,
                kind=resource.kind,
                position=max((row.position for row in rows), default=-1) + 1,
                resource=resource.model_dump(mode="json"),
                location_key=location_key(resource),
            )
        )
        self._commit()
        return resource

    def update_resource(
        self, project: Project, *, resource_id: str, patch: ProjectResourcePatch
    ) -> ProjectResource:
        refuse_local_data_on_shared_deployments(patch)
        rows = self._locked_rows(project)
        row = self._row(rows, resource_id)
        updated = apply_patch(_RESOURCE.validate_python(row.resource), patch)
        self._refuse_duplicates(updated, [other for other in rows if other is not row])
        row.resource = updated.model_dump(mode="json")
        row.location_key = location_key(updated)
        self.session.add(row)
        self._commit()
        return updated

    def remove_resource(self, project: Project, *, resource_id: str) -> None:
        row = self._row(self._locked_rows(project), resource_id)
        self.session.delete(row)
        self._commit()

    def code_project_for(self, project: Project) -> CodeProject | None:
        """The project as a CodeProject, or None while it holds no resource,
        since a CodeProject holds at least one."""
        resources = self.list_resources(project)
        if not resources:
            return None
        times = {
            name: value
            for name, value in (("created_at", project.created_at), ("updated_at", project.modified_at))
            if value is not None
        }
        return CodeProject(
            id=str(project.id),
            name=display_label(project)[:CODE_PROJECT_NAME_MAX_LEN],
            resources=resources,
            **code_settings(project).model_dump(),
            **times,
        )

    def _rows(self, project: Project) -> list[ProjectRepository]:
        statement = (
            self.session.select(ProjectRepository)
            .where(ProjectRepository.project_id == project.id)
            .order_by(ProjectRepository.position)
        )
        return list(self.session.exec(statement).all())

    def _locked_rows(self, project: Project) -> list[ProjectRepository]:
        """The project's rows, read after a lock on the project's own row.

        Every write takes it first, so two writers to one project on Postgres
        count and check the rows one after the other, and a project never ends
        up past MAX_PROJECT_RESOURCES. SQLite takes one writer at a time anyway,
        and SQLAlchemy renders no FOR UPDATE there.
        """
        locked = self.session.exec(
            self.session.select(Project).where(Project.id == project.id).with_for_update()
        ).first()
        if locked is None:
            # Deleted since the caller read it.
            raise ProjectResourceNotFoundError("Project not found")
        return self._rows(project)

    @staticmethod
    def _row(rows: list[ProjectRepository], resource_id: str) -> ProjectRepository:
        for row in rows:
            if row.resource_id == resource_id:
                return row
        raise ProjectResourceNotFoundError("The project holds no repository or folder with this id")

    @staticmethod
    def _refuse_duplicates(resource: ProjectResource, others: list[ProjectRepository]) -> None:
        if any(row.resource_id == resource.id for row in others):
            raise ProjectResourceConflictError("The project already holds a repository or folder with this id")
        key = location_key(resource)
        if any(row.location_key == key for row in others):
            raise ProjectResourceConflictError("The same folder cannot be added twice")

    def _commit(self) -> None:
        try:
            self.session.commit()
        except sa.exc.IntegrityError as exc:
            # A writer that skipped the project lock, or one on a database that
            # ignores it, added the same id or location first. The unique
            # constraints refuse it here.
            self.session.rollback()
            raise ProjectResourceConflictError(
                "The project already holds this repository or folder"
            ) from exc
