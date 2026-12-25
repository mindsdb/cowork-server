"""The team's Git skill sources, and the standards and instruction files a Project switches on in them.

``team_bindings`` reads which files the Project switches on, from the database alone, so it runs inside the caller's
read transaction. ``read_team_guidance`` then reads the files, which starts git, so it runs once that transaction has
closed and before any writer lock. Each file's bytes come from git at the source's applied revision, never from the
clone's working tree, since Apply moves that tree before it records the revision.
"""

import logging
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import IO, Literal, NamedTuple

from sqlmodel import Session

from cowork.coding.guidance_items import _INSTRUCTION_FILES, TEAM_STANDARD_FILES
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import EXHAUSTED_ERRNOS, TeamLayerSource
from cowork.coding.skill_library import OBJECT_ID, TEAM_INSTRUCTIONS_MAX_BYTES, SkillLibraryService
from cowork.coding.skill_models import ProjectSkillSource, TeamSkillSource
from cowork.coding.workspace import BLOB_BATCH, GitRunner, WorkspaceError
from cowork.common.paths import desktop_coding_root
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.factory.contract import STANDARD_MAX_BYTES
from cowork.factory.work_item_branch import REPOSITORY_VARIABLES
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, local_project_in_transaction
from cowork.harnesses.memory.registry import StandardSlot
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService

logger = logging.getLogger(__name__)

#: The seconds one read of a Project's sources waits for git, all sources together. It stays well inside
#: ``GO_CHECK_BUDGET_SECONDS``, so a git that hangs leaves the files out rather than failing the start.
TEAM_READ_SECONDS = 5
#: The source's name in a ``MissingTeamFile`` when the catalog that holds the names can't be read.
UNNAMED_SOURCE = "a team source"

MissingReason = Literal["too_large", "over_total", "not_utf8", "link", "not_applied", "unreadable"]


class TeamSourcesUnreadable(Exception):
    """The catalog of team Git skill sources that Code's Skills Library keeps can't be read, so the team layer of a
    Project that switches a source on can't be resolved. A go or a relaunch refuses with
    ``team_sources_unreadable`` rather than leave the layer out, which would read as a Project with no team skill."""


@dataclass(frozen=True)
class TeamFile:
    """One file's text at its source's applied revision."""

    source_name: str
    path: str
    revision: str
    text: str


@dataclass(frozen=True)
class MissingTeamFile:
    """A switched-on file that agents should get and can't."""

    source_name: str
    path: str
    #: Which standard the file is; None for an instruction file.
    standard: StandardSlot | None
    reason: MissingReason


@dataclass(frozen=True)
class TeamGuidance:
    """What a Project's team sources give its agents."""

    standards: Mapping[StandardSlot, TeamFile] = field(default_factory=lambda: MappingProxyType({}))
    instructions: tuple[TeamFile, ...] = ()
    missing: tuple[MissingTeamFile, ...] = ()


NO_TEAM_GUIDANCE = TeamGuidance()


class _GitObject(NamedTuple):
    """One answer of ``git cat-file --batch``."""

    kind: bytes
    size: int
    #: None for a file over ``STANDARD_MAX_BYTES``, which isn't read.
    body: bytes | None


def desktop_skill_library() -> SkillLibraryService:
    """Code's Skills Library in the desktop Code store, which holds the team's Git skill sources and the skill
    snapshots. It is built on the store's folder rather than taken from ``get_coding_service``, which would start
    Code mode's runtimes."""
    root = desktop_coding_root()
    return SkillLibraryService(root, CodeProjectStore(root))


def team_layer_sources(
    *, session: Session, project: Project, library: SkillLibraryService | None = None,
) -> tuple[TeamLayerSource, ...]:
    """The team's Git skill sources switched on for ``project`` in the desktop Code store, each with the revision
    its record applied, read through ``library``, or through a new ``desktop_skill_library`` when it is None. A
    read of many Projects passes one library for all of them. The clone's working tree holds whatever its HEAD
    names, which Apply moves before it records the revision, so the team layer reads a source only while the two
    agree (``skill_layers``). A source whose record or clone is gone is left out with a warning, so its skills fall
    to the built-in until the user reconnects it. A catalog that can't be read or parsed, such as a truncated
    ``sources.json`` or one a newer build wrote, raises ``TeamSourcesUnreadable``, logged as
    ``factory_team_sources_unreadable``, since leaving every source out would answer no team skills for
    could-not-read. The server's own exhaustion stays its error."""
    bindings = _project_bindings(session=session, project=project)
    if not bindings:
        return ()
    library = library or desktop_skill_library()
    sources: list[TeamLayerSource] = []
    for binding in bindings:
        try:
            source, cache = library.cache_for(binding.source_id)
        except (KeyError, WorkspaceError) as error:
            logger.warning(
                "A team skill source switched on for the Project is unavailable, so its skills stay out of the bundle",
                extra={"event": "factory_team_source_unavailable", "project_id": str(project.id),
                       "source_id": binding.source_id, "error_class": type(error).__name__},
            )
            continue
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
                raise
            logger.warning(
                "The catalog of team skill sources can't be read, so the Project's team skills can't be resolved",
                extra={"event": "factory_team_sources_unreadable", "project_id": str(project.id),
                       "error_class": type(error).__name__},
            )
            raise TeamSourcesUnreadable("The catalog of team skill sources can't be read") from error
        sources.append(TeamLayerSource(
            source_id=source.id, name=source.name, applied_revision=source.applied_revision, cache=cache,
            enabled_paths=frozenset(binding.enabled_paths),
        ))
    return tuple(sources)


def _project_bindings(*, session: Session, project: Project) -> list[ProjectSkillSource]:
    return ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE)).code_project_for(project).skill_sources


def team_bindings(*, session: Session, project_id: str | None) -> tuple[ProjectSkillSource, ...]:
    """The team sources ``project_id`` switches on, and the paths in each, read from the database alone. None for no
    project, for one this store doesn't hold, and on a server that serves no single user."""
    if project_id is None or tenant_scope_required():
        return ()
    try:
        project = local_project_in_transaction(session=session, project_id=project_id)
    except WorkItemProjectNotFound:
        return ()
    return tuple(_project_bindings(session=session, project=project))


def read_team_guidance(*, bindings: Sequence[ProjectSkillSource]) -> TeamGuidance:
    """The standards and instruction files ``bindings`` switches on, by their names, at each source's applied
    revision. Call it with no transaction open and no writer lock held, since it reads the catalog and starts git.
    It opens nothing when no path is such a file, so a Project with team skills alone never depends on the read.

    It never raises for a source or a file, since a file that can't be delivered stops no agent: the file goes in
    ``missing`` with a warning, and the agent's text names it (``standards.with_standards``). A source whose record
    or clone is gone is left out with a warning, as its skills are, and an empty file is left out. When two sources
    give one standard, the first one keeps it. An instruction file that would take them all over
    ``TEAM_INSTRUCTIONS_MAX_BYTES`` together is missing, and a smaller one after it still goes in."""
    guided = [(binding.source_id, paths) for binding in bindings if (paths := _guided_paths(binding.enabled_paths))]
    if not guided:
        return NO_TEAM_GUIDANCE
    standards: dict[StandardSlot, TeamFile] = {}
    instructions: list[TeamFile] = []
    missing: list[MissingTeamFile] = []
    room = TEAM_INSTRUCTIONS_MAX_BYTES
    deadline = time.monotonic() + TEAM_READ_SECONDS
    for source_id, paths in guided:
        for file in _source_files(source_id=source_id, paths=paths, deadline=deadline):
            if isinstance(file, TeamFile) and file.path not in TEAM_STANDARD_FILES:
                size = len(file.text.encode())
                if size > room:
                    file = _missing(source_name=file.source_name, path=file.path, reason="over_total")
                else:
                    room -= size
            if isinstance(file, MissingTeamFile):
                logger.warning(
                    "A team file switched on for the Project can't be delivered, so the agent's text names it",
                    extra={"event": "factory_team_file_missing", "source_id": source_id, "reason": file.reason},
                )
                missing.append(file)
            elif not file.text.strip():
                continue  # An empty file says nothing, as a cleared standard of the user's does.
            elif (kind := TEAM_STANDARD_FILES.get(file.path)) is not None:
                standards.setdefault(kind, file)
            else:
                instructions.append(file)
    return TeamGuidance(
        standards=MappingProxyType(standards), instructions=tuple(instructions), missing=tuple(missing),
    )


def _guided_paths(paths: Sequence[str]) -> list[str]:
    """The paths among ``paths`` that name a standard or an instruction file, as ``discover_guidance_items`` does."""
    return [
        path for path in paths
        if path in TEAM_STANDARD_FILES or PurePosixPath(path).name.casefold() in _INSTRUCTION_FILES
    ]


def _missing(*, source_name: str, path: str, reason: MissingReason) -> MissingTeamFile:
    return MissingTeamFile(
        source_name=source_name, path=path, standard=TEAM_STANDARD_FILES.get(path), reason=reason,
    )


def _source_files(*, source_id: str, paths: Sequence[str], deadline: float) -> list[TeamFile | MissingTeamFile]:
    """What one source answers for ``paths``: every path as unreadable when its catalog or git fails, and nothing
    when its record or clone is gone."""
    source_name = UNNAMED_SOURCE
    try:
        library = desktop_skill_library()
        source, cache = library.cache_for(source_id)
    except (KeyError, WorkspaceError) as error:
        logger.warning(
            "A team source switched on for the Project is unavailable, so its standards and instruction files stay out",
            extra={"event": "factory_team_source_unavailable", "source_id": source_id,
                   "error_class": type(error).__name__},
        )
        return []
    except (OSError, ValueError) as error:
        logger.warning(
            "The catalog of team skill sources can't be read, so the agent's text names the files it can't deliver",
            extra={"event": "factory_team_sources_unreadable", "source_id": source_id,
                   "error_class": type(error).__name__},
        )
    else:
        source_name = source.name
        try:
            return _read_files(git=library.git, source=source, cache=cache, paths=paths, deadline=deadline)
        except (OSError, ValueError, WorkspaceError) as error:
            logger.warning(
                "Git can't read a team source at its applied revision, so the agent's text names the missing files",
                extra={"event": "factory_team_source_unreadable", "source_id": source_id,
                       "error_class": type(error).__name__},
            )
    return [_missing(source_name=source_name, path=path, reason="unreadable") for path in paths]


def _read_files(
    *, git: GitRunner, source: TeamSkillSource, cache: Path, paths: Sequence[str], deadline: float,
) -> list[TeamFile | MissingTeamFile]:
    """``paths`` at ``source``'s applied revision, read by one ``git cat-file --batch``. For each path git answers
    each folder down to it, whose entries give the modes, and then the file. The answers go to a temporary file,
    which keeps their bytes exact and a large file out of memory."""
    revision = source.applied_revision
    if not OBJECT_ID.fullmatch(revision):
        raise ValueError("The team source's applied revision isn't a commit id")
    # Each request is one line, so a path that holds a line break can't be asked for.
    asked = [path for path in paths if "\n" not in path]
    files: list[TeamFile | MissingTeamFile] = [
        _missing(source_name=source.name, path=path, reason="unreadable") for path in paths if path not in asked
    ]
    requests = [f"{revision}:"]
    for path in asked:
        names = path.split("/")
        requests += [f"{revision}:{'/'.join(names[:depth])}" for depth in range(1, len(names) + 1)]
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise WorkspaceError("The time to read the team's sources ran out")
    with tempfile.TemporaryFile() as answers:
        git.run(
            cache, "--no-replace-objects", *BLOB_BATCH, input_text="\n".join(requests) + "\n", stdout=answers,
            environment={"GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1"}, unset=REPOSITORY_VARIABLES,
            timeout=math.ceil(remaining),
        )
        answers.seek(0)
        root = _next_object(answers)
        if root is None:
            raise ValueError("The team source's clone doesn't hold its applied revision")
        for path in asked:
            found = [_next_object(answers) for _ in path.split("/")]
            files.append(_file_at(source=source, path=path, root=root, found=found))
    return files


def _file_at(
    *, source: TeamSkillSource, path: str, root: _GitObject, found: Sequence[_GitObject | None],
) -> TeamFile | MissingTeamFile:
    """The file at ``path``, from git's answers for each folder down to it and for itself. A path the revision
    doesn't hold is missing too. The Skills Library lists the clone's working tree, which can show a path that git
    has under another case, or one that a save took while Apply moved the clone. A folder the revision holds and the
    clone lacks makes the file unreadable."""
    folder: _GitObject | None = root
    mode = b""
    for name, answer in zip(path.split("/"), found, strict=True):
        if folder is None:
            return _missing(source_name=source.name, path=path, reason="unreadable")
        entry_mode = _entry_mode(folder=folder, name=name, id_bytes=len(source.applied_revision) // 2)
        if entry_mode is None:
            return _missing(source_name=source.name, path=path, reason="not_applied")
        folder, mode = answer, entry_mode
    return _team_file(source=source, path=path, mode=mode, blob=folder)


def _next_object(answers: IO[bytes]) -> _GitObject | None:
    """The next answer of ``git cat-file --batch``, or None for a name git can't find and for a submodule, whose
    commit another repository holds."""
    header = answers.readline()
    if header.endswith((b" missing\n", b" submodule\n")):
        return None
    _, kind, digits = header.split()
    size = int(digits)
    start = answers.tell()
    body = answers.read(size) if kind == b"tree" or size <= STANDARD_MAX_BYTES else None
    # A line break follows each object.
    answers.seek(start + size + 1)
    return _GitObject(kind=kind, size=size, body=body)


def _entry_mode(*, folder: _GitObject, name: str, id_bytes: int) -> bytes | None:
    """The mode of ``name`` in a git tree, whose entries are each a mode, a space, a name, a NUL and a binary object
    id. None when ``folder`` is no tree or holds no such entry."""
    if folder.kind != b"tree" or folder.body is None:
        return None
    wanted, tree, start = os.fsencode(name), folder.body, 0
    while start < len(tree):
        end = tree.index(b"\0", start)
        mode, _, entry = tree[start:end].partition(b" ")
        if entry == wanted:
            return mode
        start = end + 1 + id_bytes
    return None


def _team_file(
    *, source: TeamSkillSource, path: str, mode: bytes, blob: _GitObject | None,
) -> TeamFile | MissingTeamFile:
    """One file's text, or why agents can't get it. A submodule or a folder in the file's place counts as unreadable,
    as does a file whose object the clone lacks. A link is only listed where git checks links out as files, as on
    Windows."""
    if mode == b"120000":
        return _missing(source_name=source.name, path=path, reason="link")
    if not mode.startswith(b"100") or blob is None:
        return _missing(source_name=source.name, path=path, reason="unreadable")
    if blob.body is None:
        return _missing(source_name=source.name, path=path, reason="too_large")
    try:
        text = blob.body.decode("utf-8")
    except UnicodeDecodeError:
        return _missing(source_name=source.name, path=path, reason="not_utf8")
    return TeamFile(source_name=source.name, path=path, revision=source.applied_revision, text=text)
