"""Preview existing checkouts and append a selection to a local Factory project."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple
from uuid import UUID, uuid5

from cowork.coding.computer_identity import local_computer_id
from cowork.coding.project_models import (
    MAX_PROJECT_RESOURCES, CodeProject, ProjectResource, RepositoryResource, same_repository,
)
from cowork.common.paths import desktop_coding_root
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.repository_import_contract import (
    RepositoryImportPreview, RepositoryImportRefusal, RepositoryImportRefusalCode, RepositoryImportRow,
    RepositoryImportSelection,
)
from cowork.factory.repository_import_discovery import DiscoveredRepository, discover_repositories
from cowork.factory.worktree_folder_settings import all_worktree_roots
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.project_repositories import ProjectRepositoryService, settings_revision
from cowork.services.projects import ProjectService


class RepositoryImportRefused(ValueError):
    def __init__(self, *, code: RepositoryImportRefusalCode, folder: str) -> None:
        self.detail = RepositoryImportRefusal(code=code, folder=folder)
        super().__init__(code)


class _Scan(NamedTuple):
    rows: list[DiscoveredRepository]
    worktree_roots: set[Path]
    project: CodeProject
    revision: str
    computer_id: str


def _discover(*, db_uri: str, project_id: UUID, folder: str) -> _Scan:
    with read_transaction(db_uri=db_uri) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        code = ProjectRepositoryService(scoped).code_project_for(project)
        roots = set(all_worktree_roots(session))
    # A large parent can hold many checkouts. Read Git outside the database transaction.
    computer_id = local_computer_id(desktop_coding_root())
    rows = discover_repositories(folder=folder, computer_id=computer_id, worktree_roots=list(roots))
    fingerprint = [(r.name, r.remote, r.default_branch, r.status, r.identity) for r in rows]
    revision = hashlib.sha256(json.dumps([str(project_id), folder, fingerprint]).encode()).hexdigest()
    return _Scan(rows, roots, code, revision, computer_id)


def _already_added(
    *, remote: str | None, checkout: str | None, computer_id: str | None, resources: list[ProjectResource],
) -> bool:
    for other in resources:
        if not isinstance(other, RepositoryResource):
            continue
        if checkout and other.local_path == checkout and other.computer_id in (None, computer_id):
            return True
        if remote and other.source_url and same_repository(first=other.source_url, second=remote):
            return True
    return False


def preview_repositories(*, db_uri: str, project_id: UUID, folder: str) -> RepositoryImportPreview:
    scan = _discover(db_uri=db_uri, project_id=project_id, folder=folder)
    rows = []
    for row in scan.rows:
        added = _already_added(remote=row.remote, checkout=row.checkout_path, computer_id=scan.computer_id,
                               resources=scan.project.resources)
        rows.append(RepositoryImportRow(name=row.name, remote=row.remote, default_branch=row.default_branch,
                                        status="added" if added else row.status))
    return RepositoryImportPreview(rows=rows, preview_revision=scan.revision)


def _selection(
    *, rows: list[DiscoveredRepository], project_id: UUID, body: RepositoryImportSelection,
) -> list[RepositoryResource]:
    selected = set(body.names)
    picked = []
    # A retry can recognize exactly the rows this click appended, even after a sidecar restart.
    operation = uuid5(project_id, json.dumps([body.preview_revision, body.expected_settings_revision, sorted(selected)]))
    for row in rows:
        if row.name not in selected:
            continue
        if row.status != "available" or row.resource is None:
            raise RepositoryImportRefused(code="selection_changed", folder=body.folder)
        selected.remove(row.name)
        picked.append(row.resource.model_copy(update={"id": uuid5(operation, row.name).hex}))
    if selected:
        raise RepositoryImportRefused(code="selection_changed", folder=body.folder)
    return picked


def _exact_retry(*, code: CodeProject, picked: list[RepositoryResource], revision: str) -> bool:
    """Only accept an older draft if reversing its exact append recovers the draft's settings."""
    expected = {resource.id: resource for resource in picked}
    matching = [row for row in code.resources if row.id in expected]
    if not matching or matching != code.resources[-len(matching):]:
        return False
    if any(row != expected[row.id] for row in matching):
        return False
    original = code.model_copy(update={"resources": code.resources[:-len(matching)]})
    return settings_revision(code=original) == revision and all(
        _already_added(remote=row.source_url, checkout=row.local_path, computer_id=row.computer_id, resources=code.resources)
        for row in picked
    )


def add_repositories(*, db_uri: str, project_id: UUID, body: RepositoryImportSelection) -> CodeProject:
    scan = _discover(db_uri=db_uri, project_id=project_id, folder=body.folder)
    if scan.revision != body.preview_revision:
        raise RepositoryImportRefused(code="selection_changed", folder=body.folder)
    picked = _selection(rows=scan.rows, project_id=project_id, body=body)
    # BEGIN IMMEDIATE serializes this snapshot and append with the project's ordinary settings saves.
    with write_transaction(db_uri=db_uri) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        repositories = ProjectRepositoryService(scoped)
        code = repositories.code_project_for(project)
        if set(all_worktree_roots(session)) != scan.worktree_roots:
            raise RepositoryImportRefused(code="selection_changed", folder=body.folder)
        if body.expected_settings_revision != code.settings_revision:
            if _exact_retry(code=code, picked=picked, revision=body.expected_settings_revision):
                return code
            raise RepositoryImportRefused(code="stale_settings", folder=body.folder)
        resources = list(code.resources)
        for row in picked:
            if not _already_added(
                remote=row.source_url, checkout=row.local_path, computer_id=row.computer_id, resources=resources,
            ):
                resources.append(row)
        if len(resources) == len(code.resources):
            return code
        if len(resources) > MAX_PROJECT_RESOURCES:
            raise RepositoryImportRefused(code="capacity", folder=body.folder)
        repositories.stage_added_resources(project=project, resources=resources[len(code.resources):])
        session.flush()
        repositories.refresh_factory_on_commit()
        return repositories.code_project_for(project)
