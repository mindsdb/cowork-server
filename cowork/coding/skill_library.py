from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import stat
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from anton.core.tools.skill_format import normalize_name

from cowork.coding.contracts import utc_now
from cowork.coding.git_transport import is_local_git_source
from cowork.coding.guidance_items import GuidanceItemSpec, discover_guidance_items
from cowork.coding.project_models import CodeProject
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_models import (
    SKILL_LIBRARY_FOLDER,
    ProjectSkillSource,
    SkillLibraryDocument,
    SkillLibraryItem,
    SkillLibraryPage,
    SkillLibrarySource,
    SkillProjectAssignment,
    TeamSkillSource,
)
from cowork.coding.skill_source_store import SkillSourceStore
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_lstat, dir_open, dir_scandir, open_pinned_child, pinned_dir, read_bounded,
)
from cowork.factory.contract import STANDARD_MAX_BYTES
from cowork.factory.watched_files import is_link, valid_parts
from cowork.harnesses.memory.registry import STANDARD_REGISTRY
from cowork.models.skill import Skill
from cowork.services.skill_adaptation import (
    ADAPTED_TEAM_ITEM_PREFIX,
    AdaptedTeamCopy,
    adapted_team_copy,
    is_adaptable_team_path,
    team_copy,
    team_copy_store,
)
from cowork.services.skills import BUILTIN_RUNTIME_SIDECAR, CodeSkillService

#: The most bytes a skill file the library shows or edits may hold.
MAX_DOCUMENT_BYTES = 512_000
#: The most bytes agents load from one team standard or one team instruction file.
TEAM_FILE_MAX_BYTES = STANDARD_MAX_BYTES
#: The most bytes agents load from all of a project's team instruction files together.
TEAM_INSTRUCTIONS_MAX_BYTES = 120_000
#: The most files a skill's listing names (``readable_files``).
MAX_DOCUMENT_FILES = 100
#: A source's clone keeps its refs in git's files format, whatever the user's git sets as the default
#: (``init.defaultRefFormat`` or this variable, which wins over it), so a Factory launch reads its HEAD from its files
#: (``cowork.coding.skill_layers``). Git before 2.45 knows no other format and ignores the variable.
CLONE_ENVIRONMENT = {"GIT_DEFAULT_REF_FORMAT": "files"}
#: The most characters of a source's diff the library answers, in its status's ``diff`` and an update's patch.
DIFF_MAX_CHARS = 32_000
#: An open that finds nothing there: no entry, a path through a file, or a link it refused.
NOTHING_THERE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})
#: A subfolder or file the library's listing passes over: nothing there, or one it may not open. A strict listing
#: (``readable_files_in``) passes over only ``NOTHING_THERE_ERRNOS``.
_GONE_ERRNOS = NOTHING_THERE_ERRNOS | {errno.EACCES, errno.EPERM}


#: A full Git object id, SHA-1 or SHA-256, as ``rev-parse`` records a source's revisions. ``update_patch`` refuses any
#: other recorded value before Git sees it: Git, or the runner's own reading of ``diff --output=``, could take one that
#: starts with ``-`` as an option, even after ``--end-of-options``.
OBJECT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


class ReadableFile(NamedTuple):
    """One file of a skill folder that the library shows (``readable_files``)."""

    #: Relative to the skill folder, with ``/`` between its parts.
    path: str
    size: int
    #: Hex SHA-256 of the file's bytes as the listing read them.
    sha256: str


def document_text(data: bytes) -> str:
    """``data`` as the text of a skill file the library shows or edits. Raises ``WorkspaceError`` saying which rule
    it breaks: more than ``MAX_DOCUMENT_BYTES``, a NUL, or bytes that aren't UTF-8."""
    if len(data) > MAX_DOCUMENT_BYTES:
        raise WorkspaceError("That skill file is too large to preview")
    if b"\x00" in data:
        raise WorkspaceError("That skill file is not text")
    try:
        return data.decode("utf-8")
    except UnicodeError as exc:
        raise WorkspaceError("That skill file is not UTF-8 text") from exc


def readable_files(root: Path) -> list[ReadableFile]:
    """The files under the folder ``root`` that the library shows (``readable_files_in``)."""
    with pinned_dir(root) as directory:
        return readable_files_in(directory)


def readable_files_in(directory: PinnedDir, *, strict: bool = False) -> list[ReadableFile]:
    """The files under the opened folder ``directory`` that the library shows, ``SKILL.md`` first and the rest by
    path, at most ``MAX_DOCUMENT_FILES``. The walk goes through the opened folder's descriptor and opens each folder
    and file below it without following a link, so a link, or a folder swapped for one mid-walk, adds nothing. It
    leaves out links, anything but folders and regular files, any path with a part that starts with ``.``,
    ``stats.json``, and files ``document_text`` refuses.

    The library's own listing also leaves out a folder or file it may not open or read. A ``strict`` listing, which
    the folder editor reads, leaves out only what isn't there (``NOTHING_THERE_ERRNOS``) and raises the ``OSError``
    of any other failed open or read, so a folder Cowork can't read never lists as one missing those files."""
    files: list[ReadableFile] = []
    skipped = NOTHING_THERE_ERRNOS if strict else _GONE_ERRNOS

    def visit(folder: PinnedDir, prefix: tuple[str, ...]) -> None:
        with dir_scandir(folder) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            if len(files) >= MAX_DOCUMENT_FILES:
                return
            if name.startswith(".") or name == BUILTIN_RUNTIME_SIDECAR:
                continue
            try:
                info = dir_lstat(folder, name)
            except FileNotFoundError:
                continue
            if is_link(info=info):
                continue
            if stat.S_ISDIR(info.st_mode):
                try:
                    child = open_pinned_child(folder, name)
                except OSError as error:
                    # Gone, swapped for a link or a file since the lstat, or, outside a strict listing, closed to
                    # this account.
                    if error.errno in skipped:
                        continue
                    raise
                try:
                    visit(child, (*prefix, name))
                finally:
                    child.close()
            elif stat.S_ISREG(info.st_mode) and info.st_size <= MAX_DOCUMENT_BYTES:
                sample = _read_regular_file(folder, name, skipped=skipped)
                if sample is None:
                    continue
                try:
                    document_text(sample)
                except WorkspaceError:
                    continue
                files.append(ReadableFile(
                    path="/".join((*prefix, name)), size=len(sample), sha256=hashlib.sha256(sample).hexdigest(),
                ))

    visit(directory, ())
    skill = next((file for file in files if file.path == "SKILL.md"), None)
    if skill is not None:
        files.remove(skill)
        files.insert(0, skill)
    return files


def _read_regular_file(folder: PinnedDir, name: str, *, skipped: frozenset[int]) -> bytes | None:
    """The bytes of the regular file ``name`` in ``folder``, opened without following a link, up to
    ``MAX_DOCUMENT_BYTES``; None when it is anything but a regular file, past the cap, or its open or read fails with
    an errno in ``skipped``, as the listing leaves such a file out. Any other failed open or read raises."""
    try:
        fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except OSError as error:
        if error.errno in skipped:
            return None
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_DOCUMENT_BYTES:
            return None
        return b"".join(read_bounded(fd, info.st_size))
    except OSError as error:
        if error.errno in skipped:
            return None
        raise
    finally:
        os.close(fd)


class SourceUpdatePatch(NamedTuple):
    """A team skill source and the diff of its files from its applied revision to its available one."""

    source: TeamSkillSource
    #: The unified diff, cut at ``DIFF_MAX_CHARS`` characters; empty when the two revisions match.
    patch: str
    #: True when ``patch`` was cut.
    truncated: bool


class _SwitchedOnItem(NamedTuple):
    """An item a project's bindings switch on, and the source that holds it."""

    source: TeamSkillSource
    cache: Path
    spec: GuidanceItemSpec


def _instruction_bytes(specs: Iterable[GuidanceItemSpec]) -> int:
    """The bytes agents load from the instruction files among ``specs``. A file over its own limit isn't loaded, so it
    takes no room from the others."""
    return sum(spec.size for spec in specs if spec.kind == "instructions" and spec.size <= TEAM_FILE_MAX_BYTES)


class SkillLibraryService:
    """Organisation catalogue of versioned, Git-backed agent guidance."""

    def __init__(
        self,
        root: Path,
        projects: CodeProjectStore,
        git: GitRunner | None = None,
        store: SkillSourceStore | None = None,
    ) -> None:
        self.root = root / SKILL_LIBRARY_FOLDER
        self.caches = self.root / "sources"
        self.caches.mkdir(parents=True, exist_ok=True)
        self.projects = projects
        self.git = git or GitRunner()
        self.store = store or SkillSourceStore(root)

    def list(self, project_id: str | None = None) -> SkillLibraryPage:
        projects = self.projects.list()
        selected = self.projects.get(project_id) if project_id else None
        enabled_by_source = self._enabled_by_source(projects)
        sources: list[SkillLibrarySource] = []
        items: list[SkillLibraryItem] = []
        for source in self.store.list():
            enabled_projects = enabled_by_source.get(source.id, {})
            try:
                specs = discover_guidance_items(self._validated_cache(source))
            except WorkspaceError as exc:
                sources.append(
                    self._source_status(source, 0, len(enabled_projects), str(exc))
                )
                continue
            source_items = [self._team_item(source, spec, enabled_projects, selected) for spec in specs]
            items.extend(source_items)
            sources.append(self._source_status(source, len(source_items), len(enabled_projects)))
        return SkillLibraryPage(sources=sources, items=items)

    def catalog(self, code_skills: CodeSkillService, project_id: str | None = None) -> SkillLibraryPage:
        page = self.list(project_id)
        selected = self.projects.get(project_id) if project_id else None
        selected_keys = {selected.id, selected.name} if selected else set()
        code_skills.ensure_builtin_skills()
        builtin_names = code_skills.builtin_skill_names()
        # Mirrors SkillRuntimeResolver.resolve: a team skill enabled for the
        # selected project is the one the task receives, so a same-named
        # personal or built-in skill is folded under it instead of listed twice.
        # The person's copy of that team skill (adapted_team_copy), where the
        # task loads it instead, takes the team skill's place, with the team
        # skill folded under it.
        team_copies = team_copy_store() if selected is not None and selected.skill_sources else None
        effective: dict[str, SkillLibraryItem] = {}
        for index, item in enumerate(page.items):
            if item.kind != "skill" or not item.enabled or not normalize_name(item.name):
                continue
            copy = None if item.source_id is None or selected is None else adapted_team_copy(
                store=team_copies, source_id=item.source_id, name=item.name, project_name=selected.name,
            )
            if copy is not None:
                item = self._adapted_item(copy, selected_keys)
                item.supersedes.append(page.items[index])
                page.items[index] = item
            effective[normalize_name(item.name)] = item
        for skill in code_skills.list_skills():
            item = self._personal_item(skill, builtin_names, selected_keys)
            superseding = effective.get(normalize_name(skill.name))
            if superseding is not None:
                superseding.supersedes.append(item)
                continue
            page.items.append(item)
        return page

    def document(
        self,
        code_skills: CodeSkillService,
        item_id: str,
        selected_path: str | None = None,
    ) -> SkillLibraryDocument:
        """Return one library item's readable source without exposing arbitrary files."""
        item = self._item(code_skills, item_id)

        if item.origin == "team":
            if not item.source_id:
                raise WorkspaceError("This team item has no source")
            _, cache = self.cache_for(item.source_id)
            source_file = self._contained_file(cache, item.path)
        elif item_id.startswith(ADAPTED_TEAM_ITEM_PREFIX):
            copy = self._team_copy(item_id)
            source_file = self._contained_file(copy.folder.parent, f"{copy.folder.name}/SKILL.md")
        else:
            source_file = self._contained_file(code_skills.root, f"{item.path}/SKILL.md")

        if item.kind == "skill":
            root = source_file.parent
            files = [file.path for file in readable_files(root)]
            default_path = "SKILL.md"
        else:
            root = source_file.parent
            files = [source_file.name]
            default_path = source_file.name
        if not files:
            raise WorkspaceError("This skill has no readable files")

        path = selected_path or default_path
        if path not in files:
            raise WorkspaceError("That file is not part of this skill")
        content = self._read_document(self._contained_file(root, path))
        return SkillLibraryDocument(
            item=item,
            files=files,
            selected_path=path,
            content=content,
        )

    def add(self, repository: str, branch: str = "main", name: str | None = None) -> SkillLibrarySource:
        repository = repository.strip()
        if not repository:
            raise ValueError("Choose a Git repository or local Git folder")
        normalized_branch = self._branch(branch)
        repository_key = repository.rstrip("/\\").casefold()
        if any(
            item.repository.rstrip("/\\").casefold() == repository_key
            and item.branch.casefold() == normalized_branch.casefold()
            for item in self.store.list()
        ):
            raise WorkspaceError("That repository branch is already in the Skills Library")
        source_id = str(uuid.uuid4())
        cache = self._cache(source_id)
        staging = self.caches / f".{source_id}.next"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            self.git.run(
                self.caches,
                "clone",
                # Files on disk keep the bytes git holds, which agents load, whatever line endings the user's git makes.
                "--config",
                "core.autocrlf=false",
                "--single-branch",
                "--branch",
                normalized_branch,
                "--",
                repository,
                str(staging),
                environment=CLONE_ENVIRONMENT,
            )
            revision = self._revision(staging, "HEAD")
            specs = discover_guidance_items(staging)
            if not specs:
                raise WorkspaceError(
                    "No skills, instructions, standards, or workflows were found in that repository"
                )
            staging.rename(cache)
            source = TeamSkillSource(
                id=source_id,
                name=self._name(name or self._repository_name(repository)),
                repository=repository,
                branch=normalized_branch,
                applied_revision=revision,
                available_revision=revision,
                cache_path=str(cache),
            )
            try:
                self.store.create(source)
            except Exception:
                shutil.rmtree(cache, ignore_errors=True)
                raise
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return self._source_status(source, len(specs), 0)

    def refresh(self, source_id: str) -> SkillLibrarySource:
        source = self.store.get(source_id)
        cache = self._validated_cache(source)
        result = self.git.run(cache, "fetch", "--quiet", "origin", source.branch, check=False)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "Skill source update check failed").strip()
            return self._source_status(source, len(discover_guidance_items(cache)), self._project_count(source.id), detail[:2_000])
        available = self._revision(cache, "FETCH_HEAD")
        source = self.store.update(source.id, lambda current: self._record_refresh(current, available))
        return self._source_status(source, len(discover_guidance_items(cache)), self._project_count(source.id))

    def apply_update(self, source_id: str) -> SkillLibrarySource:
        source = self.store.get(source_id)
        cache = self._validated_cache(source)
        available = source.available_revision
        if not available:
            return self.refresh(source.id)
        previous = source.applied_revision
        previous_specs = discover_guidance_items(cache)
        changed_paths = self._changed_paths(cache, previous, available)
        self.git.run(cache, "switch", "--detach", available)
        try:
            specs = discover_guidance_items(cache)
            if not specs:
                raise WorkspaceError("The update contains no skills, instructions, standards, or workflows")
            for project in self.projects.list():
                if self._binding(project, source.id):
                    self._validate_project_bindings(
                        project,
                        project.skill_sources,
                        saved=project.skill_sources,
                        candidate_source_id=source.id,
                        candidate_specs=specs,
                        previous_specs=previous_specs,
                        changed_paths=changed_paths,
                    )
            source = self.store.update(source.id, lambda current: self._record_apply(current, available))
        except Exception as exc:
            rollback = self.git.run(cache, "switch", "--detach", previous, check=False)
            if rollback.returncode != 0:
                raise WorkspaceError(
                    "The skill source metadata could not be saved and its cache could not be restored; reconnect the source"
                ) from exc
            raise
        return self._source_status(
            source,
            len(discover_guidance_items(cache)),
            self._project_count(source.id),
        )

    def remove(self, source_id: str) -> None:
        source = self.store.get(source_id)
        projects = [project.name for project in self.projects.list() if self._binding(project, source_id)]
        if projects:
            raise WorkspaceError(
                f"Remove this source from {', '.join(projects[:3])} before deleting it from the library"
            )
        self.store.delete(source_id)
        shutil.rmtree(self._cache(source.id), ignore_errors=True)

    def set_project_items(self, project_id: str, source_id: str, enabled_paths: list[str]) -> SkillLibraryPage:
        project = self.projects.get(project_id)
        source = self.store.get(source_id)
        available = {item.path for item in discover_guidance_items(self._validated_cache(source))}
        selected = set(enabled_paths)
        unknown = selected - available
        if unknown:
            raise WorkspaceError("One or more selected library items are no longer available")

        def update(current: CodeProject) -> None:
            retained = [binding for binding in current.skill_sources if binding.source_id != source_id]
            if selected:
                retained.append(ProjectSkillSource(source_id=source_id, enabled_paths=sorted(selected)))
            self._validate_project_bindings(current, retained, saved=current.skill_sources)
            current.skill_sources = retained

        self.projects.update(project.id, update)
        return self.list(project.id)

    def set_project_assignments(
        self,
        source_id: str,
        assignments: list[SkillProjectAssignment],
    ) -> SkillLibraryPage:
        """Apply one source's project assignments without exposing partial saves."""
        source = self.store.get(source_id)
        available = {item.path for item in discover_guidance_items(self._validated_cache(source))}
        operations = {}
        for assignment in assignments:
            selected = set(assignment.enabled_paths)
            if selected - available:
                raise WorkspaceError("One or more selected library items are no longer available")

            def update(current: CodeProject, *, selected_paths=selected) -> None:
                retained = [binding for binding in current.skill_sources if binding.source_id != source_id]
                if selected_paths:
                    retained.append(
                        ProjectSkillSource(source_id=source_id, enabled_paths=sorted(selected_paths))
                    )
                self._validate_project_bindings(current, retained, saved=current.skill_sources)
                current.skill_sources = retained

            operations[assignment.project_id] = update
        self.projects.update_many(operations)
        return self.list()

    def validate_project(self, project: CodeProject, previous: CodeProject | None = None) -> None:
        """Validate a complete project configuration before its single-file save. ``previous`` is the saved project
        it replaces, None for a new one."""
        self._validate_project_bindings(
            project, project.skill_sources, saved=previous.skill_sources if previous is not None else [],
        )

    def cache_for(self, source_id: str) -> tuple[TeamSkillSource, Path]:
        source = self.store.get(source_id)
        return source, self._validated_cache(source)

    def update_patch(self, source_id: str) -> SourceUpdatePatch:
        """What ``source_id``'s update changes: the diff of its files from the applied revision to the one its last
        refresh fetched. Git's own rendering stays out (``--no-ext-diff``, ``--no-textconv``, ``--no-color``), so the
        patch shows the bytes a Project reads once it applies the update. Raises ``KeyError`` for an unknown source,
        ``OSError`` for a catalogue the store can't open, ``ValueError`` for one it can't parse, and ``WorkspaceError``
        when the source's clone is unavailable or git can't diff the two revisions."""
        source = self.store.get(source_id)
        if source.applied_revision == source.available_revision:
            return SourceUpdatePatch(source=source, patch="", truncated=False)
        for revision in (source.applied_revision, source.available_revision):
            if not OBJECT_ID.fullmatch(revision):
                raise WorkspaceError(f"Skill source {source.id} records a revision that isn't a Git object id")
        # The revisions come from the catalogue file, so ``--end-of-options`` keeps one that starts with ``-`` from
        # reading as an option such as ``--output``.
        patch = self.git.run(
            self._validated_cache(source), "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--end-of-options",
            source.applied_revision, source.available_revision,
        ).stdout
        return SourceUpdatePatch(source=source, patch=patch[:DIFF_MAX_CHARS], truncated=len(patch) > DIFF_MAX_CHARS)

    def _item(self, code_skills: CodeSkillService, item_id: str) -> SkillLibraryItem:
        """Resolve one catalogue id without walking every source."""
        if item_id.startswith(ADAPTED_TEAM_ITEM_PREFIX):
            return self._adapted_item(self._team_copy(item_id), set())
        prefix, _, path = item_id.partition(":")
        if prefix == "personal":
            code_skills.ensure_builtin_skills()
            try:
                skill = code_skills.get_skill(path)
            except ValueError as exc:
                raise KeyError("Skill library item not found") from exc
            return self._personal_item(skill, code_skills.builtin_skill_names(), set())
        try:
            source, cache = self.cache_for(prefix)
        except KeyError as exc:
            raise KeyError("Skill library item not found") from exc
        spec = next((candidate for candidate in discover_guidance_items(cache) if candidate.path == path), None)
        if spec is None:
            raise KeyError("Skill library item not found")
        enabled_projects = self._enabled_by_source(self.projects.list()).get(source.id, {})
        return self._team_item(source, spec, enabled_projects, None)

    @staticmethod
    def _team_item(
        source: TeamSkillSource,
        spec: GuidanceItemSpec,
        enabled_projects: dict[str, set[str]],
        selected: CodeProject | None,
    ) -> SkillLibraryItem:
        return SkillLibraryItem(
            id=f"{source.id}:{spec.path}",
            kind=spec.kind,
            name=spec.name,
            description=spec.description,
            standard=spec.standard,
            origin="team",
            source_id=source.id,
            source_name=source.name,
            path=spec.path,
            version=source.applied_revision,
            enabled=selected is not None and spec.path in enabled_projects.get(selected.id, set()),
            enabled_project_ids=sorted(
                project_id for project_id, paths in enabled_projects.items() if spec.path in paths
            ),
            actionable=SkillLibraryService._actionable(source, spec),
        )

    @staticmethod
    def _actionable(source: TeamSkillSource, spec: GuidanceItemSpec) -> bool:
        """Whether the Skills page can act on a team skill. Edit opens a folder source's skill wherever the no-follow
        walk (named_folder) takes every folder name on its path. Adapt takes a Git URL source's skill only where
        is_adaptable_team_path does, so a skill at the repository's top level isn't actionable there."""
        if is_local_git_source(source.repository):
            return valid_parts(parts=PurePosixPath(spec.path).parts)
        return is_adaptable_team_path(spec.path)

    @staticmethod
    def _team_copy(item_id: str) -> AdaptedTeamCopy:
        """The person's copy of a team's skill that an ``adapted:`` item id names, from Cowork's Skills
        (team_copy_store); KeyError where there is no such copy or no single user's store."""
        store = team_copy_store()
        copy = None if store is None else team_copy(store=store, name=item_id.removeprefix(ADAPTED_TEAM_ITEM_PREFIX))
        if copy is None:
            raise KeyError("Skill library item not found")
        return copy

    @classmethod
    def _adapted_item(cls, copy: AdaptedTeamCopy, selected_keys: set[str]) -> SkillLibraryItem:
        """The person's copy of a team's skill, as Code mode lists it and a Code task records it: one of theirs,
        under its own ``adapted:`` id."""
        item = cls._personal_item(copy.skill, set(), selected_keys)
        item.id = copy.item_id
        return item

    @staticmethod
    def _personal_item(skill: Skill, builtin_names: set[str], selected_keys: set[str]) -> SkillLibraryItem:
        origin = "built_in" if skill.name in builtin_names else "personal"
        return SkillLibraryItem(
            id=f"personal:{skill.name}",
            kind="skill",
            name=skill.display_name,
            description=skill.description,
            origin=origin,
            source_name="MindsHub" if origin == "built_in" else "Yours",
            path=skill.name,
            version=skill.updated_at.isoformat() if skill.updated_at else None,
            enabled=skill.enabled and (not skill.projects or bool(selected_keys.intersection(skill.projects))),
            enabled_project_ids=skill.projects,
        )

    def _source_status(
        self,
        source: TeamSkillSource,
        item_count: int,
        project_count: int,
        error: str | None = None,
    ) -> SkillLibrarySource:
        diff = ""
        if not error and source.applied_revision != source.available_revision:
            cache = self._validated_cache(source)
            diff = self.git.run(
                cache,
                "diff",
                "--stat",
                "--no-ext-diff",
                source.applied_revision,
                source.available_revision,
                check=False,
            ).stdout[:DIFF_MAX_CHARS]
        return SkillLibrarySource(
            id=source.id,
            name=source.name,
            repository=source.repository,
            kind="folder" if is_local_git_source(source.repository) else "git",
            branch=source.branch,
            current_revision=source.applied_revision,
            available_revision=source.available_revision,
            update_available=source.applied_revision != source.available_revision,
            last_checked_at=source.last_checked_at,
            item_count=item_count,
            enabled_project_count=project_count,
            diff=diff,
            error=error,
        )

    @staticmethod
    def _record_refresh(source: TeamSkillSource, revision: str) -> None:
        source.available_revision = revision
        source.last_checked_at = utc_now()

    @staticmethod
    def _record_apply(source: TeamSkillSource, revision: str) -> None:
        source.applied_revision = revision
        source.available_revision = revision
        source.last_checked_at = utc_now()

    @staticmethod
    def _binding(project: CodeProject, source_id: str) -> ProjectSkillSource | None:
        return next((item for item in project.skill_sources if item.source_id == source_id), None)

    @staticmethod
    def _enabled_by_source(projects: list[CodeProject]) -> dict[str, dict[str, set[str]]]:
        enabled: dict[str, dict[str, set[str]]] = {}
        for project in projects:
            for binding in project.skill_sources:
                enabled.setdefault(binding.source_id, {})[project.id] = set(binding.enabled_paths)
        return enabled

    def _project_count(self, source_id: str) -> int:
        return sum(bool(self._binding(project, source_id)) for project in self.projects.list())

    def _changed_paths(self, cache: Path, before: str, after: str) -> frozenset[str]:
        """The files whose bytes or mode differ between two revisions of a source's clone. ``diff-tree`` reads only
        git objects, so unlike ``diff`` it needs no sandbox for the filters git may have."""
        listed = self.git.run(
            cache, "diff-tree", "-r", "--no-renames", "--name-only", "-z", "--end-of-options", before, after,
        ).stdout
        return frozenset(filter(None, listed.split("\0")))

    def _validate_project_bindings(
        self,
        project: CodeProject,
        bindings: list[ProjectSkillSource],
        *,
        saved: list[ProjectSkillSource],
        candidate_source_id: str | None = None,
        candidate_specs: list[GuidanceItemSpec] | None = None,
        previous_specs: Sequence[GuidanceItemSpec] = (),
        changed_paths: frozenset[str] = frozenset(),
    ) -> None:
        """Keep project skill selections resolvable across sources and updates. Only the paths ``bindings`` switches
        on beyond the project's ``saved`` ones are checked as text agents load (``_check_team_files``), so a file
        that was already on never refuses an unrelated save. An update passes its source as ``candidate_source_id``
        with the ``changed_paths`` it brings, and only those are checked, so one project's old file never keeps the
        update from the others. ``previous_specs`` are that source's items before the update."""
        names: dict[str, str] = {}
        saved_paths = {
            (binding.source_id, path)
            for binding in saved for path in binding.enabled_paths
            if binding.source_id != candidate_source_id or path not in changed_paths
        }
        kept: list[_SwitchedOnItem] = []
        turned_on: list[_SwitchedOnItem] = []
        for binding in bindings:
            source = self.store.get(binding.source_id)
            cache = self._validated_cache(source)
            specs = (
                candidate_specs
                if binding.source_id == candidate_source_id and candidate_specs is not None
                else discover_guidance_items(cache)
            )
            by_path = {spec.path: spec for spec in specs}
            missing = [path for path in binding.enabled_paths if path not in by_path]
            if missing:
                raise WorkspaceError(
                    f"The update removes an item used by {project.name}; remove it from the project first"
                )
            for path in binding.enabled_paths:
                spec = by_path[path]
                item = _SwitchedOnItem(source=source, cache=cache, spec=spec)
                (kept if (source.id, path) in saved_paths else turned_on).append(item)
                if spec.kind != "skill":
                    continue
                slug = normalize_name(spec.name)
                existing = names.get(slug)
                if existing:
                    raise WorkspaceError(
                        f"{project.name} already includes a team skill named {spec.name!r} from {existing}"
                    )
                names[slug] = source.name
        updated = {item.spec.path for item in turned_on}
        self._check_team_files(
            project.name, kept=kept, turned_on=turned_on, updating=candidate_source_id is not None,
            replaced_bytes=_instruction_bytes(spec for spec in previous_specs if spec.path in updated),
        )

    @classmethod
    def _check_team_files(
        cls, project_name: str, *, kept: list[_SwitchedOnItem], turned_on: list[_SwitchedOnItem], updating: bool,
        replaced_bytes: int,
    ) -> None:
        """Refuse a ``turned_on`` standard or instruction file that agents couldn't load whole, or that adds a second
        standard of one kind, beside the ``kept`` items the project already had on. Instruction files that would be
        over their limit together refuse any save that switches one on, since it could push out one that agents get
        now. They refuse an update only when it takes them there: ``turned_on`` must hold more than the
        ``replaced_bytes`` it had before, and the ``kept`` files alone must fit. It runs inside the project store's
        write, so it reads files and never starts Git."""
        standards = {item.spec.standard: item.source.name for item in kept if item.spec.standard is not None}
        for item in turned_on:
            spec = item.spec
            if spec.kind not in {"standard", "instructions"}:
                continue
            refusal = f"{project_name} can’t use {spec.path} from {item.source.name}"
            if spec.size > TEAM_FILE_MAX_BYTES:
                raise WorkspaceError(
                    f"{refusal}: it is {spec.size:,} bytes, and agents load at most {TEAM_FILE_MAX_BYTES:,}. "
                    f"Shorten the file in the source, or switch it off for {project_name} and save."
                )
            try:
                cls._contained_file(item.cache, spec.path).read_bytes().decode("utf-8")
            except UnicodeError as exc:
                raise WorkspaceError(
                    f"{refusal}: it isn’t UTF-8 text. "
                    f"Save it as UTF-8 in the source, or switch it off for {project_name} and save."
                ) from exc
            except OSError as exc:
                raise WorkspaceError(f"{refusal}: it couldn’t be read.") from exc
            if spec.standard is None:
                continue
            existing = standards.get(spec.standard)
            if existing is not None:
                raise WorkspaceError(
                    f"{project_name} already includes {STANDARD_REGISTRY[spec.standard].description} from {existing}. "
                    "Switch one of them off and save."
                )
            standards[spec.standard] = item.source.name
        added = [item for item in turned_on if item.spec.kind == "instructions"]
        kept_bytes = _instruction_bytes(item.spec for item in kept)
        added_bytes = _instruction_bytes(item.spec for item in added)
        total = kept_bytes + added_bytes
        already_over = updating and kept_bytes > TEAM_INSTRUCTIONS_MAX_BYTES
        if added_bytes > replaced_bytes and total > TEAM_INSTRUCTIONS_MAX_BYTES and not already_over:
            largest = max(added, key=lambda item: item.spec.size)
            raise WorkspaceError(
                f"{project_name} can’t use {largest.spec.path} from {largest.source.name}: its instruction files "
                f"would hold {total:,} bytes together, and agents load at most {TEAM_INSTRUCTIONS_MAX_BYTES:,}."
            )

    def _validated_cache(self, source: TeamSkillSource) -> Path:
        expected = self._cache(source.id).resolve()
        cache = Path(source.cache_path).resolve()
        if cache != expected or not cache.is_dir():
            raise WorkspaceError("The managed skill source cache is unavailable; reconnect the source")
        return cache

    @staticmethod
    def _contained_file(root: Path, relative: str) -> Path:
        boundary = root.resolve()
        candidate = boundary / relative
        if candidate.is_symlink():
            raise WorkspaceError("The requested skill file is unavailable")
        path = candidate.resolve()
        if not path.is_relative_to(boundary) or not path.is_file():
            raise WorkspaceError("The requested skill file is unavailable")
        return path

    @staticmethod
    def _read_document(path: Path) -> str:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise WorkspaceError("The requested skill file could not be read") from exc
        return document_text(data)

    def _cache(self, source_id: str) -> Path:
        return self.caches / source_id

    def _revision(self, cache: Path, ref: str) -> str:
        return self.git.run(cache, "rev-parse", ref).stdout.strip()

    def _branch(self, value: str) -> str:
        branch = value.strip()
        if self.git.run(self.caches, "check-ref-format", "--branch", branch, check=False).returncode != 0:
            raise WorkspaceError("Enter a valid branch name")
        return branch

    @staticmethod
    def _name(value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("Name this skill source")
        return normalized[:120]

    @staticmethod
    def _repository_name(repository: str) -> str:
        normalized = repository.rstrip("/\\").removesuffix(".git")
        return normalized.replace("\\", "/").rsplit("/", 1)[-1] or "Team skills"
