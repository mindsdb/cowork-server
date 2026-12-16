from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from cowork.coding.control_errors import StateConflict
from cowork.coding.contracts import utc_now
from cowork.coding.project_identity import (
    has_desktop_catalogue,
    lookup_project_alias,
    preferred_project_alias,
    project_uuid,
    resolve_project_id,
    saved_alias_applies,
)
from cowork.coding.project_models import CodeProject, LocalFolderResource, ProjectCodeSettings
from cowork.common.datetime_utils import ensure_utc
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.db.units import unit_session
from cowork.factory.models import CodeProjectAlias
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import GENERAL_PROJECT, ProjectService, display_label, is_comparison_sandbox


@contextmanager
def _desktop_session() -> Iterator[ScopedSession]:
    if tenant_scope_required():
        raise PermissionError("Code Projects are available only on a single-user desktop")
    with unit_session(scope=LOCAL_SCOPE) as session:
        yield session


class CodeProjectStore:
    """Code mode's view of the desktop's canonical SQL Projects."""

    def __init__(self, root: Path, migration_computer_id: str = "local") -> None:
        self.computer_id = migration_computer_id

    @staticmethod
    def _find(session: ScopedSession, project_id: str) -> Project | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", project_id):
            raise ValueError("invalid Code Project id")
        resolved = resolve_project_id(session, project_id)
        project = session.get(Project, resolved) if resolved is not None else None
        return project if project and not is_comparison_sandbox(project.name) else None

    @classmethod
    def _require(cls, session: ScopedSession, project_id: str) -> Project:
        project = cls._find(session, project_id)
        if project is None:
            raise KeyError("Code Project not found")
        return project

    def canonical_id(self, project_id: str) -> str:
        with _desktop_session() as session:
            return str(self._require(session, project_id).id)

    def resolve_saved_id(self, old_id: str, created_at: datetime) -> str:
        with _desktop_session() as session:
            alias = lookup_project_alias(session, old_id)
            if alias and saved_alias_applies(alias, created_at):
                return str(alias.project_id)
            identifier = project_uuid(old_id)
            return str(identifier) if identifier else old_id

    def saved_ids(
        self, references: Iterable[tuple[str, datetime]], *, session: ScopedSession | None = None
    ) -> dict[tuple[str, datetime], str]:
        """Project all stored task references with one read of desktop aliases."""
        refs = set(references)
        if not refs:
            return {}
        with nullcontext(session) if session is not None else _desktop_session() as db:
            if db.scope.partitioned or tenant_scope_required() or not has_desktop_catalogue(db):
                return {ref: ref[0] for ref in refs}
            aliases = db.exec(db.select(CodeProjectAlias).order_by(CodeProjectAlias.legacy_id)).all()
            by_id = {row.legacy_id: row for row in aliases}
            by_uuid = {}
            for row in aliases:
                if row.legacy_uuid:
                    by_uuid.setdefault(row.legacy_uuid, row)
            result = {}
            for ref in refs:
                old_id, created_at = ref
                identifier = project_uuid(old_id)
                alias = by_id.get(old_id) or by_uuid.get(identifier)
                if alias and saved_alias_applies(alias, created_at):
                    result[ref] = str(alias.project_id)
                else:
                    result[ref] = str(identifier) if identifier else old_id
            return result

    def resolve_legacy_id(self, old_id: str) -> str:
        with _desktop_session() as session:
            resolved = resolve_project_id(session, old_id, legacy=True)
            return str(resolved) if resolved else old_id

    def preferred_legacy_id(self, canonical_id: str) -> str | None:
        with _desktop_session() as session:
            project = self._require(session, canonical_id)
            alias = preferred_project_alias(session, project.id)
            return alias.legacy_id if alias else None

    def saved_resource_ids(self, old_id: str, created_at: datetime) -> dict[str, str]:
        with _desktop_session() as session:
            alias = lookup_project_alias(session, old_id)
            if alias and ensure_utc(created_at) <= ensure_utc(alias.imported_at):
                return dict(alias.resource_ids)
            return {}

    def get_legacy(self, project_id: str) -> CodeProject:
        return self.get(self.resolve_legacy_id(project_id))

    def get(self, project_id: str) -> CodeProject:
        with _desktop_session() as session:
            return ProjectRepositoryService(session).code_project_for(self._require(session, project_id))

    def list(self) -> list[CodeProject]:
        with _desktop_session() as session:
            service = ProjectService(session)
            repositories = ProjectRepositoryService(session)
            projects = repositories.code_projects_for(service.list_visible_projects())
            return sorted(projects, key=lambda project: project.updated_at, reverse=True)

    def save(self, project: CodeProject) -> CodeProject:
        return self._persist(project, create_only=False)

    def create(self, project: CodeProject) -> CodeProject:
        return self._persist(project, create_only=True)

    def _persist(self, code: CodeProject, *, create_only: bool) -> CodeProject:
        with _desktop_session() as session:
            projects = ProjectService(session)
            repositories = ProjectRepositoryService(session, library_folders=projects.library_folders)
            # The Library folder checks read the other stores and the disk, so the folders the project will list are
            # compared before the name lock and before this store's writer lock. The checks under those locks then
            # compare only a Library folder saved since.
            # A checkout with a remote can also become the project's own folder
            # even though the in-place resource comparison skips it.
            repositories.library_folders.read_other_stores()
            repositories.compare_library_folders(code.resources)
            with projects._name_namespace_lock():
                row = self._find(session, code.id)
                allocated = None
                try:
                    if row is None:
                        try:
                            project_id = UUID(code.id)
                        except ValueError:
                            project_id = uuid4()
                        path = self._available_folder(projects, code)
                        row = projects.stage_project_create(
                            code.name, project_id=project_id, path=path, allow_name_collision=True
                        )
                        if path is None:
                            allocated = Path(row.path)
                        session.flush()
                        if str(project_id) != code.id:
                            if not has_desktop_catalogue(session):
                                raise ValueError("Legacy Code Project IDs require the desktop import catalogue")
                            session.add(CodeProjectAlias(
                                legacy_id=code.id, project_id=project_id, resource_ids={}, preferred=True,
                                collision=False, imported_at=utc_now(),
                            ))
                        # Keep the unique display label allocated by the Project.
                        code = code.model_copy(update={"name": display_label(row)})
                    elif create_only:
                        raise StateConflict("Code Project already exists")
                    else:
                        repositories.lock_for_change(row)
                    self._stage(session, row, code, repositories=repositories)
                    session.flush()
                    result = repositories.code_project_for(row)
                    session.commit()
                except BaseException:
                    session.rollback()
                    if allocated is not None:
                        projects.discard_allocated_dir(allocated)
                    raise
                return result

    def _available_folder(self, projects: ProjectService, project: CodeProject) -> Path | None:
        for resource in project.resources:
            if resource.computer_id not in {None, self.computer_id}:
                continue
            path = resource.path if isinstance(resource, LocalFolderResource) else resource.local_path
            if path:
                folder = Path(path).resolve()
                if folder.is_dir() and not projects._within_root(folder) and not projects._path_in_use(folder):
                    return folder
        return None

    @staticmethod
    def _stage(
        session: ScopedSession, row: Project, code: CodeProject, *, repositories: ProjectRepositoryService,
    ) -> None:
        validated = CodeProject.model_validate(code.model_dump(exclude={"folders"}))
        if validated.name != display_label(row):
            if row.name == GENERAL_PROJECT:
                raise ValueError("Cannot rename the General project")
            row.display_name = ProjectService(session).resolve_display_label(row, validated.name)
        for field in ("default_engine_id", "default_model"):
            value = getattr(validated, field)
            if len(value) > 255 and value != getattr(row, f"code_{field}"):
                raise ValueError(f"{field} is limited to 255 characters")
        row.modified_at = utc_now()
        repositories.stage_code_project(row, validated)

    def update(self, project_id: str, operation: Callable[[CodeProject], None]) -> CodeProject:
        return self.update_many({project_id: operation})[0]

    def update_many(self, operations: dict[str, Callable[[CodeProject], None]]) -> list[CodeProject]:
        """Apply a batch of changes against the locked live rows in one transaction."""
        with _desktop_session() as session:
            repo = ProjectRepositoryService(session)
            # A change can list a new folder, which is checked against every saved Library folder under the lock,
            # since only the locked row tells what the change makes. This store's lock doesn't guard the other
            # stores, so they are read before it.
            repo.library_folders.read_other_stores()
            with ProjectService(session)._name_namespace_lock():
                changed = []
                for project_id, operation in operations.items():
                    row = self._require(session, project_id)
                    repo.lock_for_change(row)
                    code = repo.code_project_for(row)
                    operation(code)
                    self._stage(session, row, code, repositories=repo)
                    session.flush()
                    changed.append(repo.code_project_for(row))
                session.commit()
                return changed

    def delete(self, project_id: str) -> None:
        """Removing Code setup keeps the Project, conversations and folder intact."""
        with _desktop_session() as session:
            project = self._require(session, project_id)
            repo = ProjectRepositoryService(session)
            repo.lock_for_change(project)
            repo.stage_resources(project, [])
            repo.discard_changed_linear_team(project, [])
            for name in ProjectCodeSettings.model_fields:
                setattr(project, f"code_{name}", None)
            project.modified_at = utc_now()
            session.add(project)
            repo.refresh_factory_on_commit()
