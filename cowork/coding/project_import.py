"""First-launch import of the desktop's legacy Code Project catalogue."""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import stat
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa

from cowork.coding.computer_identity import local_computer_id
from cowork.coding.contracts import utc_now
from cowork.coding.project_identity import has_desktop_catalogue, project_uuid
from cowork.coding.project_service import CodeProjectService
from cowork.coding.workspace import WorkspaceError
from cowork.coding.project_models import (
    CodeProject,
    ProjectResource,
    RepositoryResource,
    resource_location,
)
from cowork.common.datetime_utils import ensure_utc
from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, open_fd, read_bounded
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.db.session import get_engine
from cowork.factory.dialect import insert_for, inserted_rows
from cowork.factory.models import CodeProjectAlias, CodeProjectImportFile, CodeProjectImportState
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService, with_machine_paths
from cowork.services.projects import GENERAL_PROJECT_ID, ProjectService, is_comparison_sandbox

logger = logging.getLogger(__name__)
_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")
_IMPORT_ID = 1


def _read_json(path: Path) -> dict:
    # Only regular files in the old catalogue are its records. The old store
    # wrote via os.replace, so a symlink is never a file it wrote.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("expected a regular Code Project file")
    fd = open_fd(path, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected a regular Code Project file")
        value = json.loads(b"".join(read_bounded(fd, info.st_size)))
    finally:
        os.close(fd)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _journal_before(directory: Path) -> dict[str, dict]:
    journal = directory / ".transaction.json"
    try:
        journal.lstat()
    except FileNotFoundError:
        return {}
    contents = _read_json(journal)
    if contents.get("schema_version") != 1 or not isinstance(contents.get("entries"), list):
        raise ValueError("unsupported Code Project transaction journal")
    before = {}
    for entry in contents["entries"]:
        if not isinstance(entry, dict):
            raise ValueError("invalid Code Project transaction journal entry")
        key, original = entry.get("project_id"), entry.get("before")
        if not isinstance(key, str) or not _IDENTIFIER.fullmatch(key) or not isinstance(original, dict):
            raise ValueError("invalid Code Project transaction journal entry")
        before[f"{key}.json"] = original
    return before


def _local_ids(root: Path) -> tuple[str, set[str]]:
    current = local_computer_id(root)
    local = {current, "local"}
    # ControlPlaneService._retire_duplicate_local_computers treats only
    # is_local records as previous identities of this machine.
    for path in (root / "control" / "computers").glob("*.json"):
        try:
            record = _read_json(path)
        except (ValueError, OSError):
            continue
        if record.get("is_local") is True and isinstance(record.get("id"), str):
            local.add(record["id"])
    return current, local


def _local_path(resource: ProjectResource) -> str | None:
    if isinstance(resource, RepositoryResource):
        return resource.local_path
    return resource.path


def _read_project(raw: dict, identifier: str, computer_id: str, local_ids: set[str]) -> CodeProject:
    if raw.get("schema_version", 1) not in (1, 2) or raw.get("id") != identifier:
        raise ValueError("unsupported project version or mismatched project id")
    if not _IDENTIFIER.fullmatch(identifier):
        raise ValueError("invalid Code Project id")
    fields = {**raw, "_migration_computer_id": computer_id}
    # The file reader used folders whenever its typed resource list was empty.
    # Live SQL edits can explicitly clear that list and keep it empty.
    if raw.get("folders") and not raw.get("resources"):
        fields.pop("resources", None)
    project = CodeProject.model_validate(fields)
    resources = []
    for resource in project.resources:
        if resource.computer_id in local_ids:
            resource = resource.model_copy(update={"computer_id": computer_id})
        resources.append(with_machine_paths(resource))
    return project.model_copy(update={"resources": resources})


def _paths_on_this_machine(resources: list[ProjectResource], current: str) -> dict[str, Path]:
    paths = {}
    for resource in resources:
        path = _local_path(resource)
        if path and resource.computer_id in {current, None}:
            try:
                paths[resource.id] = Path(path).resolve()
            except (RuntimeError, OSError):
                continue
    return paths


@dataclass
class _Source:
    project: CodeProject
    paths: dict[str, Path]


def _merge_existing_resource(existing: ProjectResource, incoming: ProjectResource) -> ProjectResource:
    """Keep the stable row ID and any location the legacy record did not describe."""
    if not isinstance(existing, RepositoryResource):
        return incoming.model_copy(update={"id": existing.id})
    if not isinstance(incoming, RepositoryResource):
        return existing.model_copy(update={"name": incoming.name, "commands": incoming.commands})

    updates: dict[str, str | None] = {"id": existing.id}
    if not incoming.local_path and existing.local_path:
        updates.update(local_path=existing.local_path, computer_id=existing.computer_id)
    if not incoming.source_url and existing.source_url:
        updates.update(source_url=existing.source_url, provider=existing.provider, repository=existing.repository)
    return incoming.model_copy(update=updates)


def _merge_resources(
    existing: list[ProjectResource], sources: list[_Source], current: str
) -> tuple[list[ProjectResource], dict[str, dict[str, str]]]:
    resources = {item.id: item for item in existing}
    unmatched_existing = set(resources)
    by_location = {resource_location(item): item.id for item in existing}
    by_path = _paths_on_this_machine(existing, current)
    path_ids = {path: identifier for identifier, path in by_path.items()}
    aliases = {}
    for source in sources:
        ids = {}
        for item in source.project.resources:
            key = resource_location(item)
            path = source.paths.get(item.id)
            canonical = by_location.get(key) or path_ids.get(path)
            if canonical is None:
                canonical = item.id
                suffix = 2
                while canonical in resources:
                    ending = f"-{suffix}"
                    canonical = f"{item.id[:120-len(ending)]}{ending}"
                    suffix += 1
                resources[canonical] = item.model_copy(update={"id": canonical})
            elif canonical in unmatched_existing:
                # Sources are newest first. Only the first match supplies settings.
                resources[canonical] = _merge_existing_resource(resources[canonical], item)
                unmatched_existing.remove(canonical)
            ids[item.id] = canonical
            by_location.setdefault(key, canonical)
            if path is not None:
                path_ids.setdefault(path, canonical)
        aliases[source.project.id] = ids
    return list(resources.values()), aliases


def _files(directory: Path) -> list[str]:
    try:
        return sorted(entry.name for entry in directory.iterdir() if entry.suffix == ".json" and entry.name != ".transaction.json")
    except FileNotFoundError:
        return []


def _read_sources(session: ScopedSession, root: Path) -> tuple[list[_Source], str]:
    directory = root / "projects"
    files = _files(directory)
    before = _journal_before(directory)
    names = sorted(set(files) | before.keys())
    if not names:
        return [], ""
    current, local_ids = _local_ids(root)
    sources = []
    classifier: CodeProjectService | None = None
    for name in names:
        try:
            raw = before[name] if name in before else _read_json(directory / name)
            project = _read_project(raw, Path(name).stem, current, local_ids)
            if raw.get("schema_version", 1) == 1 and raw.get("folders") and not raw.get("resources"):
                # The v1 representation carries neither the Git remote nor the
                # repository kind. Use the same classifier as the folder picker.
                classifier = classifier or CodeProjectService(root, computer_id=current)
                typed = []
                for old, resource in zip(project.folders, project.resources, strict=True):
                    try:
                        classified = classifier.resolve_local_resource(old)
                    except (WorkspaceError, ValueError, OSError):
                        classified = resource
                    typed.append(classified if isinstance(classified, RepositoryResource) else resource)
                project = project.model_copy(update={"resources": typed})
            source = _Source(project, _paths_on_this_machine(project.resources, current))
        except (OSError, ValueError, TypeError) as exc:
            if isinstance(exc, OSError) and exc.errno not in {
                errno.EACCES, errno.EPERM, errno.ENOENT, errno.ENOTDIR, errno.ELOOP
            }:
                # Resource exhaustion and device failures must be retried; a
                # permanent receipt here would silently strand a valid project.
                raise
            # A validation exception can echo a project's environment. Only
            # the file and error class belong in the operator log.
            logger.warning(
                "Skipping unreadable Code Project",
                extra={"event": "code_project_import_skipped", "project_file": name, "error_type": type(exc).__name__},
            )
            session.add(CodeProjectImportFile(filename=name, imported=False))
            continue
        session.add(CodeProjectImportFile(filename=name, imported=True))
        sources.append(source)
    sources.sort(key=lambda source: (ensure_utc(source.project.updated_at), source.project.id), reverse=True)
    return sources, current


def _groups(sources: list[_Source]) -> list[tuple[Path | None, list[_Source]]]:
    # Reserve the single-folder matches before selecting a free folder for
    # projects with several choices. Each group is already newest first.
    single: dict[Path, list[_Source]] = defaultdict(list)
    others = []
    for source in sources:
        paths = set(source.paths.values())
        if len(paths) == 1:
            single[paths.pop()].append(source)
        else:
            others.append((None, [source]))
    return list(single.items()) + others


def _store_groups(
    session: ScopedSession,
    sources: list[_Source],
    current: str,
    allocated_dirs: list[Path],
) -> None:
    projects = ProjectService(session)
    repository = ProjectRepositoryService(session)
    imported_at = utc_now()
    rows = session.exec(session.select(Project).order_by(Project.created_at, Project.id)).all()
    reserved = {project.id for project in rows} | {GENERAL_PROJECT_ID}
    by_path = {}
    for project in rows:
        try:
            path = Path(project.path).resolve()
        except (RuntimeError, OSError):
            continue
        # A hidden comparison or stale tenant row still occupies its path. It
        # cannot become a desktop Code Project.
        by_path.setdefault(path, project if project.org_id is None and not is_comparison_sandbox(project.name) else None)

    aliases = []
    for only_path, group in _groups(sources):
        winner = group[0].project
        target = by_path.get(only_path)
        if target is None:
            path = next((
                path for path in group[0].paths.values()
                if path not in by_path and not projects._within_root(path) and path.is_dir()
            ), None)
            requested = project_uuid(winner.id)
            project_id = requested if requested is not None and requested not in reserved else uuid4()
            target = projects.stage_project_create(
                winner.name, project_id=project_id, path=path, allow_name_collision=True
            )
            if path is None:
                allocated_dirs.append(Path(target.path))
            by_path[Path(target.path).resolve()] = target
            reserved.add(target.id)
        session.flush()
        merged, ids = _merge_resources(repository.list_resources(target), group, current)
        code = winner.model_copy(update={"resources": merged, "id": str(target.id)})
        repository.stage_code_project(target, code, importing=True)
        for source in group:
            old_id = source.project.id
            old_uuid = project_uuid(old_id)
            aliases.append(CodeProjectAlias(
                legacy_id=old_id,
                legacy_uuid=old_uuid,
                project_id=target.id,
                preferred=old_id == winner.id,
                resource_ids=ids[old_id],
                collision=False,
                imported_at=imported_at,
            ))
    # Distinct legacy filenames can normalize to the same UUID. A later
    # group may have retained that UUID as its canonical Project identity.
    for alias in aliases:
        alias.collision = alias.legacy_uuid != alias.project_id and alias.legacy_uuid in reserved
        session.add(alias)


def import_code_projects() -> int:
    """Import once after schema migration, before any desktop request is served."""
    if tenant_scope_required():
        return 0
    settings = get_app_settings()
    allocated: list[Path] = []
    if not has_desktop_catalogue(get_engine(settings.database.uri)):
        return 0
    try:
        with write_transaction(db_uri=settings.database.uri) as raw:
            session = ScopedSession(raw, LOCAL_SCOPE)
            table = CodeProjectImportState.__table__
            claim = insert_for(raw, table).values(
                id=_IMPORT_ID, imported_count=0, notice_claimed=False
            ).on_conflict_do_nothing()
            if inserted_rows(raw, claim) == 0:
                return 0
            sources, current = _read_sources(session, Path(settings.coding.root_dir))
            if sources:
                _store_groups(session, sources, current, allocated)
            state = session.get(CodeProjectImportState, _IMPORT_ID)
            state.imported_count = len(sources)
    except BaseException:
        if allocated:
            projects = ProjectService(session)
            for path in allocated:
                projects.discard_allocated_dir(path)
        raise
    return len(sources)


def consume_import_notice() -> int:
    """Claim the first-launch count once across renderers."""
    if tenant_scope_required():
        return 0
    db_uri = get_app_settings().database.uri
    if not has_desktop_catalogue(get_engine(db_uri)):
        return 0
    with write_transaction(db_uri=db_uri) as raw:
        table = CodeProjectImportState.__table__
        count = raw.execute(
            sa.update(table)
            .where(table.c.id == _IMPORT_ID, table.c.imported_count > 0, table.c.notice_claimed.is_(False))
            .values(notice_claimed=True)
            .returning(table.c.imported_count)
        ).scalar_one_or_none()
        return count or 0
