"""A project's repositories and local folders, and Code mode's settings for it.

Each row of ``project_repositories`` holds one RepositoryResource or
LocalFolderResource, and the rows keep CodeProject's rules: a resource id once
per project, a location once per project (``resource_location``, compared
case-insensitively). New projects hold at most MAX_PROJECT_RESOURCES rows;
a legacy merge preserves all existing resources. Each Project builds a CodeProject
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
import json
import ntpath
import posixpath
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from pydantic import TypeAdapter

from cowork.coding.git_transport import is_absolute_machine_path, is_local_git_source
from cowork.coding.project_models import (
    MAX_PROJECT_RESOURCES,
    CodeProject,
    LocalFolderResource,
    ProjectCodeSettings,
    ProjectConnection,
    ProjectResource,
    RepositoryResource,
    resource_location,
    selected_linear_connection,
)
from cowork.coding.contracts import utc_now
from cowork.common.datetime_utils import ensure_utc
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, tenant_scope_required
from cowork.factory.models import FactoryProjectLinearTeam
from cowork.factory.notifier import notifier_for
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services.projects import (
    LibraryFolderOwners,
    ProjectPathNotAllowedError,
    display_label,
    library_folder_overlap,
)

_RESOURCE: TypeAdapter[ProjectResource] = TypeAdapter(ProjectResource)
_BRANCH_SOURCE_FIELDS = ("default_branch", "source_url", "local_path")

LOCAL_RESOURCE_REFUSAL = (
    "Local folders, local checkouts and commands are not available on this deployment"
)


class ProjectResourceConflictError(ValueError):
    """The change breaks one of the project's rules: too many rows, an id or
    location the project already holds, or a folder agents work in in place
    that overlaps a project's own Library folder. Nothing was written."""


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
    if isinstance(current, RepositoryResource):
        changes.update(current.clone_preference_after(changes))
        if any(key in changes and changes[key] != merged.get(key) for key in _BRANCH_SOURCE_FIELDS):
            changes["default_branch_remote"] = None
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


def _refresh_factory_state() -> None:
    notifier_for(db_uri=get_app_settings().database.uri).publish_state_change()


def settings_revision(*, code: CodeProject) -> str:
    editable = code.model_dump(mode="json", include={"id", "name", "resources", *ProjectCodeSettings.model_fields})
    canonical = json.dumps(editable, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ProjectRepositoryService:
    def __init__(self, session: ScopedSession, *, library_folders: LibraryFolderOwners | None = None) -> None:
        """``library_folders`` is the caller's ``LibraryFolderOwners`` when it has read the other stores already, or
        will check a folder of its own with it (``ProjectService.library_folders``)."""
        self.session = session
        self.library_folders = library_folders or LibraryFolderOwners(session)

    def list_resources(self, project: Project) -> list[ProjectResource]:
        return [_RESOURCE.validate_python(row.resource) for row in self._rows(project)]

    def add_resource(self, project: Project, resource: ProjectResource) -> ProjectResource:
        [added] = self.stage_added_resources(project=project, resources=[resource])
        self._commit(project)
        return added

    def stage_added_resources(self, *, project: Project, resources: list[ProjectResource]) -> list[ProjectResource]:
        """Append in order under the project's write lock. The caller commits the whole selection."""
        additions = []
        for resource in resources:
            refuse_local_data_on_shared_deployments(resource)
            resource = with_machine_paths(resource)
            if isinstance(resource, RepositoryResource) and resource.resume_connector_for_clone:
                resource = resource.model_copy(update={"resume_connector_for_clone": False})
            additions.append(resource)
        self.compare_library_folders(additions)
        _, rows = self._lock(project)
        if len(rows) + len(additions) > MAX_PROJECT_RESOURCES:
            raise ProjectResourceConflictError(
                f"A project holds at most {MAX_PROJECT_RESOURCES} repositories and folders"
            )
        position = max((row.position for row in rows), default=-1) + 1
        for offset, resource in enumerate(additions):
            self._refuse_duplicates(resource, rows)
            self._refuse_a_library_folder(resource)
            row = self._new_row(project=project, resource=resource, position=position + offset)
            self.session.add(row)
            rows.append(row)
        return additions

    def update_resource(
        self,
        project: Project,
        *,
        resource_id: str,
        patch: ProjectResourcePatch,
        from_this_machine: bool,
    ) -> ProjectResource:
        refuse_local_data_on_shared_deployments(patch)
        _, _, unlocked = self._updated(
            self._rows(project), resource_id=resource_id, patch=patch, from_this_machine=from_this_machine,
        )
        self.compare_library_folders([unlocked])
        locked, rows = self._lock(project)
        row, current, updated = self._updated(
            rows, resource_id=resource_id, patch=patch, from_this_machine=from_this_machine,
        )
        self._refuse_duplicates(updated, [other for other in rows if other is not row])
        self._refuse_a_library_folder(updated, before=current)
        row.resource = updated.model_dump(mode="json")
        row.location_key = location_key(updated)
        self.session.add(row)
        self._commit(locked)
        return updated

    def _updated(
        self, rows: list[ProjectRepository], *, resource_id: str, patch: ProjectResourcePatch, from_this_machine: bool,
    ) -> tuple[ProjectRepository, ProjectResource, ProjectResource]:
        """The row ``resource_id`` names among ``rows``, its resource as stored, and that resource with ``patch``
        applied, once the change passes the checks of one resource on its own."""
        row = self._row(rows, resource_id)
        current = _RESOURCE.validate_python(row.resource)
        updated = apply_patch(current, patch)
        refuse_local_data_off_this_machine(patch, updated, from_this_machine=from_this_machine)
        return row, current, with_machine_paths(updated)

    def compare_library_folders(self, resources: Iterable[ProjectResource]) -> None:
        """Compare the folder each of ``resources`` has agents work in in place with every saved Library folder, in
        this store and the other stores of this build, before the caller takes this store's writer lock. The check
        under the lock (``_refuse_a_library_folder``) then reads neither the other stores nor the disk, but for a
        Library folder saved since (``LibraryFolderOwners``). A resource that a check of its own refuses, such as
        local data on a shared deployment or a path that isn't absolute, is left to that check, which runs in its own
        order, so nothing here reads the disk for it."""
        from cowork.factory.work_item_repositories import in_place_folder

        for resource in resources:
            try:
                refuse_local_data_on_shared_deployments(resource)
                folder = in_place_folder(resource=with_machine_paths(resource))
            except ValueError:
                continue
            if folder is not None:
                self.library_folders.owner(path=Path(folder))

    def remove_resource(self, project: Project, *, resource_id: str) -> None:
        locked, rows = self._lock(project)
        self.session.delete(self._row(rows, resource_id))
        self._commit(locked)

    @staticmethod
    def _new_row(*, project: Project, resource: ProjectResource, position: int) -> ProjectRepository:
        return ProjectRepository(
            project_id=project.id,
            resource_id=resource.id,
            kind=resource.kind,
            position=position,
            resource=resource.model_dump(mode="json"),
            location_key=location_key(resource),
            org_id=project.org_id,
        )

    def stage_resources(
        self, project: Project, resources: list[ProjectResource], *, importing: bool = False
    ) -> None:
        """Replace the parent's ordered rows in the current transaction."""
        rows = self._rows(project)
        existing = {row.resource_id: row for row in rows}
        would_exceed_limit = len(resources) > MAX_PROJECT_RESOURCES or len(rows) > MAX_PROJECT_RESOURCES
        if not importing and would_exceed_limit and any(resource.id not in existing for resource in resources):
            raise ProjectResourceConflictError(
                f"A project holds at most {MAX_PROJECT_RESOURCES} repositories and folders"
            )
        staged: list[ProjectRepository] = []
        resource_ids = set()
        locations = set()
        for item in resources:
            refuse_local_data_on_shared_deployments(item)
            old = existing.get(item.id)
            if not importing and isinstance(item, RepositoryResource) and old and old.kind == "repository":
                # A pick in project settings names the remote its base branch comes from, and that holds
                # while the row keeps its source. Without one, an unchanged row keeps the stored remote,
                # which an older client leaves out, and any other edit opts back into manual branch resolution.
                unchanged = {key for key in _BRANCH_SOURCE_FIELDS if old.resource.get(key) == getattr(item, key)}
                same_source = unchanged >= {"source_url", "local_path"}
                remote = item.default_branch_remote if same_source else None
                if remote is None and unchanged == set(_BRANCH_SOURCE_FIELDS):
                    remote = old.resource.get("default_branch_remote")
                item = item.model_copy(update={"default_branch_remote": remote})
            if isinstance(item, RepositoryResource) and item.resume_connector_for_clone:
                previous = old.resource if old and old.kind == "repository" else {}
                preferred = previous.get("source_url") == item.source_url and (
                    previous.get("use_connector_for_clone") or previous.get("resume_connector_for_clone")
                )
                # A replacement can carry a dormant preference only from this stored repository.
                item = item.model_copy(update={
                    "use_connector_for_clone": item.use_connector_for_clone or bool(preferred and item.connector_name),
                    "resume_connector_for_clone": bool(preferred and not item.connector_name),
                })
            row = self._new_row(project=project, resource=with_machine_paths(item), position=len(staged))
            if row.resource_id in resource_ids or row.location_key in locations:
                raise ProjectResourceConflictError("The project already holds this repository or folder")
            stored = existing.get(row.resource_id)
            if not importing and (stored is None or stored.resource != row.resource):
                # Only a new or changed row, so an edit elsewhere in the project still saves.
                self._refuse_a_library_folder(
                    _RESOURCE.validate_python(row.resource),
                    before=None if stored is None else _RESOURCE.validate_python(stored.resource),
                )
            resource_ids.add(row.resource_id)
            locations.add(row.location_key)
            staged.append(row)
        if len(staged) == len(rows) and all(
            old.resource == new.resource for old, new in zip(rows, staged, strict=True)
        ):
            return
        for row in rows:
            self.session.delete(row)
        self.session.flush()
        for row in staged:
            self.session.add(row)

    def discard_changed_linear_team(self, project: Project, connections: list[ProjectConnection]) -> None:
        previous = selected_linear_connection(code_settings(project).connections)
        if previous == selected_linear_connection(connections):
            return
        if self.session.has_table(FactoryProjectLinearTeam):
            self.session.reach_factory_rows()
            team = self.session.get(FactoryProjectLinearTeam, project.id)
            if team:
                self.session.delete(team)

    def stage_code_project(self, project: Project, code: CodeProject, *, importing: bool = False) -> None:
        self.stage_resources(project, code.resources, importing=importing)
        self.discard_changed_linear_team(project, code.connections)
        store_code_settings(project, ProjectCodeSettings.model_validate(code, from_attributes=True))
        self.session.add(project)
        self.refresh_factory_on_commit()

    def refresh_factory_on_commit(self) -> None:
        """Have the Factory's open views read their state again once this change to a Code Project commits. An
        open next-agent ask shows its Project's permission mode, which a stream event alone doesn't carry."""
        self.session.after_commit(_refresh_factory_state)

    def code_project_for(self, project: Project) -> CodeProject:
        """Project either API's record into Code mode, including chat-only projects."""
        return self._code_project(project, self._rows(project))

    def code_projects_for(self, projects: list[Project]) -> list[CodeProject]:
        if not projects:
            return []
        by_project: dict[UUID, list[ProjectRepository]] = defaultdict(list)
        for row in self.session.exec(
            self.session.select(ProjectRepository).order_by(ProjectRepository.position)
        ).all():
            by_project[row.project_id].append(row)
        return [self._code_project(project, by_project[project.id]) for project in projects]

    @staticmethod
    def _code_project(project: Project, rows: list[ProjectRepository]) -> CodeProject:
        resources = [_RESOURCE.validate_python(row.resource) for row in rows]
        # Every row write stamps the project's modified_at (_commit), so it is
        # when the Code project last changed.
        times = {
            name: value
            for name, value in (("created_at", _utc(project.created_at)), ("updated_at", _utc(project.modified_at)))
            if value is not None
        }
        code = CodeProject(
            id=str(project.id),
            name=display_label(project),
            resources=resources,
            **code_settings(project).model_dump(),
            **times,
        )
        # SQLite reserves its writer lock before this read. Use the editable contents, independent
        # of that lock's timestamp or the derived folders projection, as the optimistic precondition.
        code.settings_revision = settings_revision(code=code)
        return code

    def _rows(self, project: Project) -> list[ProjectRepository]:
        statement = (
            self.session.select(ProjectRepository)
            .where(ProjectRepository.project_id == project.id)
            .order_by(ProjectRepository.position)
        )
        return list(self.session.exec(statement).all())

    def _lock(self, project: Project) -> tuple[Project, list[ProjectRepository]]:
        """Read repository rows after acquiring the parent's write lock."""
        self.lock_for_change(project)
        return project, self._rows(project)

    def lock_for_change(self, project: Project) -> None:
        """Serialize both Code's synchronous writers and the projects API.

        SQLite ignores FOR UPDATE. A real update before the read reserves its
        writer lock until commit, including for concurrent processes.
        """
        if self.session.get_bind().dialect.name == "sqlite":
            project.modified_at = utc_now()
            self.session.add(project)
            self.session.flush()
        locked = self.session.exec(
            self.session.select(Project).where(Project.id == project.id).with_for_update().execution_options(populate_existing=True)
        ).first()
        if locked is None:
            # Deleted since the caller read it.
            raise ProjectResourceNotFoundError("Project not found")

    @staticmethod
    def _row(rows: list[ProjectRepository], resource_id: str) -> ProjectRepository:
        for row in rows:
            if row.resource_id == resource_id:
                return row
        raise ProjectResourceNotFoundError("The project holds no repository or folder with this id")

    def _refuse_a_library_folder(self, resource: ProjectResource, *, before: ProjectResource | None = None) -> None:
        """Refuse a folder the project lists, or a checkout with no remote,
        that equals, sits inside or holds a project's own Library folder, in
        any store of this build (``LibraryFolderOwners``): Factory's agents
        work in it in place, so the files they work on would list as the
        project's pages, as a worktree's would. The refusal names the folder
        and that project (``library_folder_overlap``). When ``before``, the
        row as stored, was a checkout of the same folder with its remote, the
        change only removes the remote, and the refusal says so. A checkout
        with a remote is taken, since Factory's agents work in worktrees of
        it, so a notes repository can be both.

        Each pair of folders is compared once per service, and the other
        stores are read once (``LibraryFolderOwners``). ``add_resource`` and
        ``update_resource`` compare before they take the project's lock, and
        so do ``ProjectService.create_project`` and the Code project store's
        save, for the resources they stage (``compare_library_folders``). The
        check under the lock then reads the disk only for a Library folder
        saved since. The Code project store's ``update_many`` learns the
        resources only from its change, under the lock, so it reads the other
        stores before the lock and compares under it."""
        from cowork.factory.work_item_repositories import in_place_folder

        folder = in_place_folder(resource=resource)
        if folder is None:
            return
        project_name = self.library_folders.owner(path=Path(folder))
        if project_name is None:
            return
        removes_a_remote = (
            isinstance(before, RepositoryResource) and before.local_path == folder
            and in_place_folder(resource=before) is None
        )
        raise ProjectResourceConflictError(
            library_folder_overlap(folder=folder, project_name=project_name, removes_a_remote=removes_a_remote)
        )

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
