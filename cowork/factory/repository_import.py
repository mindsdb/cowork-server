"""Preview existing checkouts and append a selection to a local Factory project."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import UUID, uuid5

from cowork.coding.computer_identity import local_computer_id
from cowork.coding.project_models import (
    MAX_PROJECT_RESOURCES, CodeProject, ProjectResource, RepositoryResource, same_repository,
)
from cowork.common.paths import desktop_coding_root
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.project_extra_folders import folders_overlap
from cowork.factory.repository_import_contract import (
    RepositoryImportPreview, RepositoryImportRefusal, RepositoryImportRefusalCode, RepositoryImportRow,
    RepositoryImportSelection,
)
from cowork.factory.repository_import_discovery import DiscoveredRepository, discover_repositories
from cowork.factory.worktree_folder_settings import all_worktree_roots, saved_extra_folders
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
    computer_id: str


def _discover(*, db_uri: str, project_id: UUID, folder: str, selected: set[str] | None = None) -> _Scan:
    with read_transaction(db_uri=db_uri) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        code = ProjectRepositoryService(scoped).code_project_for(project)
        roots = set(all_worktree_roots(session))
    # A large parent can hold many checkouts. Read Git outside the database transaction.
    computer_id = local_computer_id(desktop_coding_root())
    rows = discover_repositories(folder=folder, computer_id=computer_id, worktree_roots=list(roots), selected=selected)
    return _Scan(rows, roots, code, computer_id)


def _row_revision(*, project_id: UUID, folder: str, row: DiscoveredRepository) -> str:
    fingerprint = [
        str(project_id), folder, row.name, row.checkout_path, row.remote, row.default_branch,
        row.resource.default_branch_remote if row.resource else None, row.status, row.identity, row.git_identity,
    ]
    return hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()


def _registered(
    *, remote: str | None, checkout: str | None, computer_id: str | None, resources: Sequence[ProjectResource],
) -> Literal["added", "other_checkout"] | None:
    same_remote: Literal["added", "other_checkout"] | None = None
    for other in resources:
        if not isinstance(other, RepositoryResource):
            continue
        if checkout and other.local_path == checkout and other.computer_id in (None, computer_id):
            return "added"
        if remote and other.source_url and same_repository(first=other.source_url, second=remote):
            if not other.local_path:
                return "added"
            if checkout and other.computer_id in (None, computer_id):
                try:
                    if Path(checkout).samefile(other.local_path):
                        return "added"
                except OSError:
                    # A previously stored path may belong to a disconnected volume.
                    pass
            same_remote = "other_checkout"
    return same_remote


def preview_repositories(*, db_uri: str, project_id: UUID, folder: str) -> RepositoryImportPreview:
    scan = _discover(db_uri=db_uri, project_id=project_id, folder=folder)
    rows = []
    for row in scan.rows:
        registered = _registered(
            remote=row.remote, checkout=row.checkout_path, computer_id=scan.computer_id, resources=scan.project.resources,
        )
        rows.append(RepositoryImportRow(
            name=row.name, remote=row.remote, default_branch=row.default_branch, status=registered or row.status,
            revision=_row_revision(project_id=project_id, folder=folder, row=row),
        ))
    preview_revision = hashlib.sha256(json.dumps([row.revision for row in rows]).encode()).hexdigest()
    return RepositoryImportPreview(rows=rows, preview_revision=preview_revision)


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
        if (
            row.status != "available" or row.resource is None
            or _row_revision(project_id=project_id, folder=body.folder, row=row) != body.row_revisions[row.name]
        ):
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
        _registered(remote=row.source_url, checkout=row.local_path, computer_id=row.computer_id,
                    resources=code.resources) == "added"
        for row in picked
    )


def add_repositories(*, db_uri: str, project_id: UUID, body: RepositoryImportSelection) -> CodeProject:
    names = set(body.names)
    if names != body.row_revisions.keys():
        raise RepositoryImportRefused(code="selection_changed", folder=body.folder)
    scan = _discover(db_uri=db_uri, project_id=project_id, folder=body.folder, selected=names)
    picked = _selection(rows=scan.rows, project_id=project_id, body=body)
    # The write transaction (BEGIN IMMEDIATE on SQLite, the Factory's write lock on PostgreSQL) serializes this
    # snapshot and append with the project's ordinary settings saves.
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
        additions: list[RepositoryResource] = []
        for row in picked:
            registered = _registered(
                remote=row.source_url, checkout=row.local_path, computer_id=row.computer_id,
                resources=[*code.resources, *additions],
            )
            if registered == "other_checkout":
                raise RepositoryImportRefused(code="duplicate_checkout", folder=body.folder)
            if registered is None:
                additions.append(row)
        if not additions:
            return code
        if len(code.resources) + len(additions) > MAX_PROJECT_RESOURCES:
            raise RepositoryImportRefused(code="capacity", folder=body.folder)
        paths = [Path(row.local_path) for row in additions if row.local_path]
        for extra_folder in saved_extra_folders(session):
            try:
                overlaps = folders_overlap(path=Path(extra_folder).resolve(), folders=paths)
            except (OSError, RuntimeError):
                overlaps = True
            if overlaps:
                raise RepositoryImportRefused(code="extra_folder_overlap", folder=extra_folder)
        repositories.stage_added_resources(project=project, resources=additions)
        session.flush()
        repositories.refresh_factory_on_commit()
        return repositories.code_project_for(project)
