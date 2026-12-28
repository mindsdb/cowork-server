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
over loopback (``require_local``, in cowork.api.v1.endpoints.project_repositories),
and a change from elsewhere may not leave such a row behind
(``refuse_local_data_off_this_machine``).
"""

from __future__ import annotations

import hashlib
import ntpath
import posixpath
from datetime import datetime, timezone

import sqlalchemy as sa
from pydantic import TypeAdapter

from cowork.coding.git_transport import is_absolute_machine_path, is_local_git_source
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
from cowork.coding.contracts import utc_now
from cowork.common.datetime_utils import ensure_utc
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


class ProjectResourceLocalOnlyError(PermissionError):
    """A change from off this machine would leave a row that names it."""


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


def refuse_local_data_off_this_machine(
    patch: ProjectResourcePatch, updated: ProjectResource, *, from_this_machine: bool
) -> None:
    """Refuse a change from off this machine that leaves a row naming it.

    The route's guard (``require_local_for_local_change``) judges the change's
    own body. A body that names nothing local can still point a row's command
    at another repository, branch or computer, so this judges the row the
    change leaves: off this machine, a row that holds a local folder, a local
    checkout, a local ``source_url`` or a command can only be renamed or have
    its commands cleared, which points nothing anywhere new.
    """
    if from_this_machine:
        return
    if patch.model_fields_set <= {"name", "commands"} and not patch.commands:
        return
    if carries_local_data(updated):
        raise ProjectResourceLocalOnlyError


def _machine_path(path: str) -> str:
    """``path`` written one way, so two spellings of a folder share a location:
    a trailing separator goes, ``.`` and ``..`` collapse, and so do repeated
    leading slashes. A POSIX path, a Windows drive path and a Windows network
    share (``\\\\server\\share``) are taken. A relative path or ``~`` is not,
    since the row may name another computer, where this server can't resolve
    it."""
    if path.startswith("\\\\"):
        return ntpath.normpath(path)
    if not is_absolute_machine_path(path):
        raise ValueError("A folder's path must be absolute on its computer")
    if path.startswith("/"):
        return posixpath.normpath("/" + path.lstrip("/"))
    return ntpath.normpath(path)


def with_machine_paths(resource: ProjectResource) -> ProjectResource:
    """``resource`` with its folder's ``path`` or its checkout's ``local_path``
    written as ``_machine_path`` writes it."""
    if isinstance(resource, LocalFolderResource):
        return resource.model_copy(update={"path": _machine_path(resource.path)})
    if resource.local_path:
        return resource.model_copy(update={"local_path": _machine_path(resource.local_path)})
    return resource


def location_key(resource: ProjectResource) -> str:
    return hashlib.sha256(resource_location(resource).encode("utf-8")).hexdigest()


def apply_patch(current: ProjectResource, patch: ProjectResourcePatch) -> ProjectResource:
    """``current`` with the fields ``patch`` sets, validated as its kind again.

    A field the resource's kind doesn't have is refused. A new ``source_url``
    drops the provider and repository taken from the old one, unless the
    patch sets them, so RepositoryResource derives them from the new URL. The
    same URL sent again keeps them.
    """
    changes = patch.model_dump(exclude_unset=True)
    foreign = sorted(set(changes) - set(type(current).model_fields))
    if foreign:
        raise ValueError(f"a {current.kind} has no {', '.join(foreign)}")
    merged = current.model_dump(mode="python")
    # RepositoryResource stores the URL stripped, so compare it stripped.
    if "source_url" in changes and (changes["source_url"] or "").strip() != (merged.get("source_url") or ""):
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


def _utc(stamp: datetime | None) -> datetime | None:
    """``stamp`` in UTC. SQLite reads it back with no zone, and a Postgres
    session whose TimeZone isn't UTC reads it back in that zone."""
    stamp = ensure_utc(stamp)
    return stamp.astimezone(timezone.utc) if stamp is not None else None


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
        resource = with_machine_paths(resource)
        locked, rows = self._lock(project)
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
                # The project's own partition, also where the scope stamps
                # none (the operator view on a server that trusts identity
                # headers), so the project's owner reads the row.
                org_id=project.org_id,
            )
        )
        self._commit(locked)
        return resource

    def update_resource(
        self,
        project: Project,
        *,
        resource_id: str,
        patch: ProjectResourcePatch,
        from_this_machine: bool,
    ) -> ProjectResource:
        refuse_local_data_on_shared_deployments(patch)
        locked, rows = self._lock(project)
        row = self._row(rows, resource_id)
        updated = apply_patch(_RESOURCE.validate_python(row.resource), patch)
        refuse_local_data_off_this_machine(patch, updated, from_this_machine=from_this_machine)
        updated = with_machine_paths(updated)
        self._refuse_duplicates(updated, [other for other in rows if other is not row])
        row.resource = updated.model_dump(mode="json")
        row.location_key = location_key(updated)
        self.session.add(row)
        self._commit(locked)
        return updated

    def remove_resource(self, project: Project, *, resource_id: str) -> None:
        locked, rows = self._lock(project)
        self.session.delete(self._row(rows, resource_id))
        self._commit(locked)

    def code_project_for(self, project: Project) -> CodeProject | None:
        """The project as a CodeProject, or None while it holds no resource,
        since a CodeProject holds at least one."""
        rows = self._rows(project)
        if not rows:
            return None
        resources = [_RESOURCE.validate_python(row.resource) for row in rows]
        # Every row write stamps the project's modified_at (_commit), so it is
        # when the Code project last changed.
        times = {
            name: value
            for name, value in (("created_at", _utc(project.created_at)), ("updated_at", _utc(project.modified_at)))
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

    def _lock(self, project: Project) -> tuple[Project, list[ProjectRepository]]:
        """The project's own row, locked, and its rows, read after the lock.

        Every write takes it first, so two writers to one project on Postgres
        count and check the rows one after the other, and a project never ends
        up past MAX_PROJECT_RESOURCES. SQLAlchemy renders no FOR UPDATE on
        SQLite. There the limit holds because run_db gives SQLite one unit slot
        (cowork.db.units._slots), so only one of these writes runs at a time.
        """
        locked = self.session.exec(
            self.session.select(Project).where(Project.id == project.id).with_for_update()
        ).first()
        if locked is None:
            # Deleted since the caller read it.
            raise ProjectResourceNotFoundError("Project not found")
        return locked, self._rows(project)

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

    def _commit(self, locked: Project) -> None:
        """Commit a change to the project's rows, stamping the project's own
        modified_at as a rename does, so a removal moves it too."""
        locked.modified_at = utc_now()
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
