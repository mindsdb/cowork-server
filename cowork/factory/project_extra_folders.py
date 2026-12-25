"""A Project's extra folders: folders outside the Project that its agents may read and write.

Save checks each folder in ``ExtraFolderRefusalCode``'s order and stores its
resolved path. A folder can vanish, move or turn into a link after Save, so
every launch checks the list again the same way: the go check and a relaunch
answer the folders to desktop main, which adds each one to the agent's launch, and
a Codex engine's runtime adds them to its ``additional_dirs`` when it opens.
A folder that fails there is ``extra_folder_unavailable``.

Every comparison follows links and matches by file identity
(``codex_config.within``), so another spelling of a folder on a
case-insensitive disk is the same folder. The comparison with another
Project's Library folder follows the Library folder's own rule instead
(``library_folder.overlaps_a_folder``), as that folder's Save compares an
extra folder.

The Library keeps its pages beside the database, inside Cowork's private
storage, so the Library folder and the folders inside it are the one place
there a user may list. The private stores no grant opens, such as the
database and the keys, stay refused even there.

A Project's own Library folder may be, hold or sit inside one of its extra
folders, and every launch grants it beside them while the Project's Shared
context is on (``_granted_library_folder``), so its agents write its pages'
files whether or not the person lists it. Another
Project's Library folder may not (``overlaps_library_folder``), in this store
or another store of this build, since a listing would add each Markdown file
this Project's agents write there as that Project's page. That Project's
Library folder's Save refuses this Project's extra folder from its side
(``library_folder._refuse_overlaps``).
"""

import errno
import os
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote
from uuid import UUID

from sqlmodel import Session, col, select

from cowork.coding.context import EngineFailure, FolderUnavailable, NotAFolder, validate_directories
from cowork.coding.engines.codex_config import (
    contains_private_storage,
    inside_private_storage,
    private_workspace_roots,
    within,
)
from cowork.coding.project_models import LocalFolderResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.claude_trust import declined_folders, forget_folders
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    ERROR_FOLDER_HEADER,
    EXTRA_FOLDER_MAX_CHARS,
    EXTRA_FOLDER_UNAVAILABLE,
    ExtraFolderRefusalCode,
    ExtraFolderRefusalDetail,
    ExtraFolders,
    ExtraFoldersWrite,
)
from cowork.factory.go_records import GoPick
from cowork.factory.library import _library_directory
from cowork.factory.models import AskRow, FactoryProjectExtraFolders, FactoryProjectLibraryFolder, FactoryWorktree
from cowork.factory.other_stores import ProjectFolder, other_stores_library_folders
from cowork.factory.shared_context import shared_context_is_on
from cowork.factory.worktree_folder_settings import saved_worktree_roots
from cowork.factory.worktree_roots import legacy_root
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService

#: The errors that say a folder is gone or can't be read. Any other error is
#: the disk failing to answer, and raises.
_UNREADABLE = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM, errno.ENAMETOOLONG})

#: The user's agent settings and keys, under the home folder. Codex loads the user's own skills from
#: ``~/.agents/skills`` in every session.
_USER_CONFIG_NAMES = (
    ".claude", ".codex", ".agents", ".ssh", ".aws", ".gnupg", ".kube", ".config", "Library/Keychains",
)

#: The variables that move those folders: Claude Code's and Codex's settings, ``~/.config`` and ``~/.gnupg``.
_USER_CONFIG_VARIABLES = ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME", "GNUPGHOME")

#: Claude Code's config folder under the home folder, and the variable that moves it. Claude Code's memory folder has
#: its own rule for this folder (``standards._in_claude_config``), since Claude Code keeps each repository's own auto
#: memory inside it, and a project's own Library folder may not overlap it (``library_folder._refuse_overlaps``).
CLAUDE_CONFIG_NAME = ".claude"
CLAUDE_CONFIG_VARIABLE = "CLAUDE_CONFIG_DIR"

#: The characters a Codex · MindsHub engine can't take in a folder's path. Codex reads a permissions profile key
#: that holds ``*``, ``?``, ``[`` or ``]`` as a pattern, which may only deny, so it refuses to start; and its
#: sandbox can't write a folder whose path holds ``"``. No escape keeps either one literal.
_UNSUPPORTED_CHARACTERS = frozenset('*?[]"')


class ExtraFolderRefused(ValueError):
    """Save's refusal of one folder. Save stores nothing."""

    def __init__(self, *, code: ExtraFolderRefusalCode, folder: str) -> None:
        self.detail = ExtraFolderRefusalDetail(code=code, folder=folder)
        super().__init__(code.value)


class ExtraFolderUnavailable(RuntimeError):
    """A listed folder that is missing or can't be read, or that now fails a check Save runs."""

    def __init__(self, *, folder: str) -> None:
        self.folder = folder
        super().__init__(
            f"The Project's extra folder {folder} is missing, can't be read, or can no longer be listed. "
            "Change it in the Project's settings."
        )

    def failure(self) -> EngineFailure:
        """The failed turn as a Codex engine's task shows it."""
        return EngineFailure(message=str(self), code=EXTRA_FOLDER_UNAVAILABLE, detail=self.folder)


class _Checked(NamedTuple):
    """A folder that passed every check: its resolved path and its file identity."""

    path: Path
    identity: tuple[int, int]


class _Reads(NamedTuple):
    """What a check reads from the store: the Project's list as Save stored it, the folders no extra folder may
    overlap (``overlap_roots``), every other Project's own Library folder in the store, as saved
    (``_other_library_folders``), and the Project's own Library folder, as saved, which a launch grants its agents
    while the Project's Shared context is on (``_granted_library_folder``)."""

    stored: list[str]
    overlaps: list[Path]
    library_folders: list[Path]
    library_folder: str | None = None


def refusal_headers(*, code: str, folder: str) -> dict[str, str]:
    """The headers that name a refusal's code and folder. The folder is percent-encoded, as Code's routes
    encode theirs (``_reason_headers`` in ``cowork.api.v1.endpoints.coding``), because a header carries only
    Latin-1."""
    return {ERROR_CODE_HEADER: code, ERROR_FOLDER_HEADER: quote(folder, safe="")}


def _project_folders(*, session: Session) -> list[str]:
    """Every Project's own folder, each folder it lists and each of its repository checkouts, as stored.

    These are the folders a Factory agent works in in place (``worktrees._ProjectFolders``) and the
    checkouts its worktrees branch from."""
    scoped = ScopedSession(session, LOCAL_SCOPE)
    projects = ProjectService(scoped).list_org_projects()
    folders = [project.path for project in projects]
    for code in ProjectRepositoryService(scoped).code_projects_for(projects):
        for resource in code.resources:
            path = resource.path if isinstance(resource, LocalFolderResource) else resource.local_path
            if path:
                folders.append(path)
    return folders


def _reads(*, session: Session, project_id: str, claude_code: bool) -> _Reads:
    """The Project's stored list and, when it lists any folder, every Project's folders. An ID that names no
    Project has no list. For a Claude Code launch (``claude_code``), the list and the Library folder leave out each
    folder the Project declined for Claude Code (``claude_trust.declined_folders``), matched by the path the Project
    stored, before the launch resolves it again."""
    try:
        key = UUID(project_id)
    except ValueError:
        return _Reads(stored=[], overlaps=[], library_folders=[])
    declined = declined_folders(session=session, project_id=key) if claude_code else frozenset()
    own = session.get(FactoryProjectLibraryFolder, key)
    # With Shared context off, the Project's agents don't read each other's pages through Cowork's tools, so they
    # don't get the folder that holds those pages either (``shared_context``).
    shared = own is not None and shared_context_is_on(session=session, project_id=project_id)
    library_folder = own.folder if shared and own.folder not in declined else None
    row = session.get(FactoryProjectExtraFolders, key)
    stored = [folder for folder in row.folders if folder not in declined] if row is not None else []
    if not stored:
        return _Reads(stored=[], overlaps=[], library_folders=[], library_folder=library_folder)
    return _Reads(
        stored=stored, overlaps=overlap_roots(session=session),
        library_folders=_other_library_folders(session=session, project_id=key), library_folder=library_folder,
    )


def _other_library_folders(*, session: Session, project_id: UUID) -> list[Path]:
    """Every Project's own Library folder in this store but ``project_id``'s, as saved."""
    rows = session.exec(
        select(FactoryProjectLibraryFolder.folder).where(col(FactoryProjectLibraryFolder.project_id) != project_id)
    )
    return [Path(folder) for folder in rows]


def _library_folders(*, db_uri: str, reads: _Reads, others: Sequence[ProjectFolder] | None) -> list[Path]:
    """The Library folders no extra folder of the Project may overlap: ``reads``' other Projects' in this store, and
    every Project's in the other stores of this build (``other_stores``), read outside this store's transaction.
    ``others`` are those other stores' folders when the caller has read them already, as the go and the relaunch
    do; None reads them here."""
    if others is None:
        others = other_stores_library_folders(db_uri=db_uri)
    return [*reads.library_folders, *(each.folder for each in others)]


def overlap_folders(*, session: Session) -> list[Path]:
    """The folders ``overlap_roots`` names, before their links resolve. It reads only the store, so a caller that
    must not touch the disk inside its transaction resolves them afterwards, as Claude Code's memory folder does
    (``standards.memory_folder_refusal``)."""
    in_use = session.exec(
        select(FactoryWorktree.root_path)
        .where(FactoryWorktree.removed_at.is_(None), FactoryWorktree.root_path.is_not(None))  # type: ignore[union-attr]
        .distinct(),
    )
    roots = [Path(folder).expanduser() for folder in _project_folders(session=session)]
    roots += [legacy_root(), *saved_worktree_roots(session), *(Path(root) for root in in_use if root)]
    return roots


def overlap_roots(*, session: Session) -> list[Path]:
    """The folders no extra folder may be, sit inside or hold: every Project's folders, the worktrees root under
    Cowork's home, the root each saved worktrees folder makes, and the root of each worktree not yet removed, which
    can sit under an earlier choice. A folder that doesn't exist still counts by name."""
    return [root.resolve() for root in overlap_folders(session=session)]


def _config_folders(*, names: Iterable[str], variables: Iterable[str]) -> list[Path]:
    """The folders ``names`` name under the home folder and the folders ``variables`` set, present or not."""
    home = Path.home()
    folders = [home / name for name in names]
    folders += [Path(value).expanduser() for name in variables if (value := os.environ.get(name))]
    return [folder.resolve() for folder in folders]


def _user_config_folders() -> list[Path]:
    """The user's agent settings and keys, present or not."""
    return _config_folders(names=_USER_CONFIG_NAMES, variables=_USER_CONFIG_VARIABLES)


def other_user_config_folders() -> list[Path]:
    """The user's agent settings and keys other than Claude Code's config folder, present or not: Codex's
    ``~/.codex`` or ``$CODEX_HOME``, ``~/.agents``, ``~/.ssh``, ``~/.config`` and the rest of
    ``_user_config_folders``."""
    return _config_folders(
        names=[name for name in _USER_CONFIG_NAMES if name != CLAUDE_CONFIG_NAME],
        variables=[name for name in _USER_CONFIG_VARIABLES if name != CLAUDE_CONFIG_VARIABLE],
    )


def claude_config_folders() -> list[Path]:
    """Claude Code's config folder, present or not: ``~/.claude``, and the folder ``CLAUDE_CONFIG_DIR`` names when the
    sidecar's own environment sets it. Both count. A folder that only a tab's login shell names is desktop main's to
    check, since desktop main knows the tab's own environment."""
    return _config_folders(names=[CLAUDE_CONFIG_NAME], variables=[CLAUDE_CONFIG_VARIABLE])


def folders_overlap(*, path: Path, folders: Sequence[Path]) -> bool:
    """Whether ``path`` is one of ``folders``, sits inside one, or holds one."""
    return within(path=path, roots=folders) or any(within(path=folder, roots=(path,)) for folder in folders)


def _resolved(*, folder: str) -> _Checked:
    """``folder`` with its links resolved, once it names a folder that can be read. Raises
    ``ExtraFolderRefused`` with ``folder_not_absolute``, ``folder_missing`` or ``not_a_folder``."""
    # validate_directories would resolve a relative path against the sidecar's own folder.
    if "\x00" in folder or len(folder) > EXTRA_FOLDER_MAX_CHARS or not os.path.isabs(folder):
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_not_absolute, folder=folder)
    try:
        [resolved] = validate_directories([folder])
    except FolderUnavailable:
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_missing, folder=folder) from None
    except NotAFolder:
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.not_a_folder, folder=folder) from None
    path = Path(resolved)
    try:
        found = path.stat()
        # Resolving needs only the folders above it, so list the folder itself to know it can be read.
        with os.scandir(path):
            pass
    except OSError as error:
        if error.errno not in _UNREADABLE:
            raise
        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.folder_missing, folder=folder) from None
    return _Checked(path=path, identity=(found.st_dev, found.st_ino))


def _library_folder(*, db_uri: str) -> Path:
    """Where the Library keeps its pages: beside the database, unless ``COWORK_LIBRARY_DIR`` moves it."""
    return _library_directory(db_uri=db_uri).expanduser().resolve()


def _in_the_library(*, path: Path, library: Path) -> bool:
    """Whether ``path`` is the Library folder or a folder inside it, and inside none of the private stores no grant
    opens and none of Cowork's private homes that sit in the Library, as ``COWORK_LIBRARY_DIR`` can place them."""
    roots, protected = private_workspace_roots()
    nested = [root for root in roots if within(path=root, roots=(library,))]
    return within(path=path, roots=(library,)) and not within(path=path, roots=(*protected, *nested))


def _checked(*, folder: str, overlaps: Sequence[Path], library_folders: Sequence[Path], library: Path) -> _Checked:
    """Run every check Save runs on one folder, in order. Raises ``ExtraFolderRefused`` with the first refusal.
    ``library_folders`` are the other Projects' own Library folders (``_library_folders``), which compare as their
    Save compares an extra folder (``library_folder.overlaps_a_folder``)."""
    # The Library folder's module reads this one's config folders, so it loads on first use.
    from cowork.factory.library_folder import overlaps_a_folder

    checked = _resolved(folder=folder)
    if inside_private_storage(path=checked.path) and not _in_the_library(path=checked.path, library=library):
        code = ExtraFolderRefusalCode.inside_private_storage
    elif contains_private_storage(path=checked.path):
        code = ExtraFolderRefusalCode.contains_private_storage
    elif folders_overlap(path=checked.path, folders=_user_config_folders()):
        code = ExtraFolderRefusalCode.user_config_folder
    elif folders_overlap(path=checked.path, folders=overlaps):
        code = ExtraFolderRefusalCode.overlaps_project_folder
    elif overlaps_a_folder(folder=checked.path, folders=library_folders):
        code = ExtraFolderRefusalCode.overlaps_library_folder
    elif _UNSUPPORTED_CHARACTERS & set(str(checked.path)):
        code = ExtraFolderRefusalCode.unsupported_characters
    else:
        return checked
    raise ExtraFolderRefused(code=code, folder=folder)


def _identities(*, paths: Iterable[str]) -> set[tuple[int, int]]:
    """The file identity of each path that exists."""
    found = set()
    for path in paths:
        try:
            info = os.stat(path)
        except OSError:
            continue
        found.add((info.st_dev, info.st_ino))
    return found


def get_extra_folders(*, db_uri: str, project_id: UUID) -> ExtraFolders:
    """The Project's list as Save stored it, which is empty before its first Save. Raises
    ``ProjectNotFoundError`` for an unknown Project."""
    with read_transaction(db_uri=db_uri) as session:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
        row = session.get(FactoryProjectExtraFolders, project_id)
        return ExtraFolders(project_id=str(project_id), folders=list(row.folders) if row is not None else [])


def save_extra_folders(*, db_uri: str, project_id: UUID, write: ExtraFoldersWrite) -> ExtraFolders:
    """Replace the Project's whole list with ``write.folders``, each resolved, in the user's order, and with no
    two naming the same folder. Raises ``ExtraFolderRefused`` for the first folder that fails a check, and
    ``ProjectNotFoundError`` for an unknown Project, having stored nothing. A folder that leaves the list loses its
    Claude Code trust answer (``claude_trust.forget_folders``), unless it is the Project's own Library folder, which
    keeps its answer as that folder."""
    with read_transaction(db_uri=db_uri) as session:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
        overlap_paths = set(overlap_folders(session=session)) if write.folders else set()
        reads = _Reads(
            stored=list(write.folders), overlaps=[path.resolve() for path in overlap_paths],
            library_folders=_other_library_folders(session=session, project_id=project_id),
        ) if write.folders else _Reads(stored=[], overlaps=[], library_folders=[])
    library_folders = _library_folders(db_uri=db_uri, reads=reads, others=None) if write.folders else []
    library = _library_folder(db_uri=db_uri)
    folders: list[str] = []
    seen: set[tuple[int, int]] = set()
    for folder in write.folders:
        checked = _checked(folder=folder, overlaps=reads.overlaps, library_folders=library_folders, library=library)
        if checked.identity not in seen:
            seen.add(checked.identity)
            folders.append(str(checked.path))
    with write_transaction(db_uri=db_uri) as session:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
        # An import may have registered a checkout since the read above. Serialize this side of the overlap rule too.
        if folders:
            added_paths = set(overlap_folders(session=session)).difference(overlap_paths)
            if added_paths:
                try:
                    added_roots = [path.resolve() for path in added_paths]
                except (OSError, RuntimeError):
                    # A concurrent import introduced a Project folder we cannot compare. Keep the last saved list.
                    raise ExtraFolderRefused(code=ExtraFolderRefusalCode.overlaps_project_folder, folder=folders[0]) from None
                for folder in folders:
                    if folders_overlap(path=Path(folder), folders=added_roots):
                        raise ExtraFolderRefused(code=ExtraFolderRefusalCode.overlaps_project_folder, folder=folder)
        row = session.get(FactoryProjectExtraFolders, project_id) or FactoryProjectExtraFolders(
            project_id=project_id, folders=[], updated_at=datetime.now(UTC),
        )
        own = session.get(FactoryProjectLibraryFolder, project_id)
        removed = set(row.folders).difference(folders, [own.folder] if own is not None else [])
        forget_folders(session=session, project_id=project_id, folders=removed)
        row.folders = folders
        row.updated_at = datetime.now(UTC)
        session.add(row)
    return ExtraFolders(project_id=str(project_id), folders=folders)


def _granted_library_folder(*, folder: str, codex: bool) -> _Checked | None:
    """The Project's own Library folder as a launch grants it, or None when it no longer opens at the path its Save
    stored: missing, not a folder, closed to Cowork, or reached through a link that appeared since. The Save stored the
    folder with its parent's links resolved and refused a folder that is itself a link
    (``library_folder._picked_folder``), so a path that resolves elsewhere now goes through a new link and may lead
    to a folder the Save never checked. The Save also refused the user's agent settings and keys, which a variable
    such as ``CODEX_HOME`` can move into the folder since, so a folder that now overlaps them is left out too. For a
    Codex · MindsHub engine (``codex``), so is a folder whose path holds a character the engine can't take
    (``_UNSUPPORTED_CHARACTERS``), which a Claude Code agent takes. A folder left out never stops the launch: the
    agent still reaches its pages through the Library's tools."""
    try:
        checked = _resolved(folder=folder)
    except ExtraFolderRefused:
        return None
    if checked.path != Path(folder) or folders_overlap(path=checked.path, folders=_user_config_folders()):
        return None
    if codex and _UNSUPPORTED_CHARACTERS & set(folder):
        return None
    return checked


def _launch_folders(
    *, db_uri: str, reads: _Reads, besides: Iterable[str], others: Sequence[ProjectFolder] | None, codex: bool,
) -> list[str]:
    seen = _identities(paths=besides)
    folders = []
    if reads.stored:
        library_folders = _library_folders(db_uri=db_uri, reads=reads, others=others)
        library = _library_folder(db_uri=db_uri)
        for folder in reads.stored:
            try:
                checked = _checked(
                    folder=folder, overlaps=reads.overlaps, library_folders=library_folders, library=library,
                )
            except ExtraFolderRefused:
                raise ExtraFolderUnavailable(folder=folder) from None
            if checked.identity not in seen:
                seen.add(checked.identity)
                folders.append(str(checked.path))
    library_folder = reads.library_folder
    granted = None if library_folder is None else _granted_library_folder(folder=library_folder, codex=codex)
    if granted is not None and granted.identity not in seen:
        folders.append(str(granted.path))
    return folders


def launch_extra_folders(
    *, db_uri: str, project_id: str, besides: Iterable[str] = (), others: Sequence[ProjectFolder] | None = None,
    codex: bool = False, claude_code: bool = False,
) -> list[str]:
    """The Project's extra folders for a launch: each checked again as Save checks it and resolved again, minus
    any that is one of ``besides`` (the agent's own folders). Raises ``ExtraFolderUnavailable`` naming the first
    stored folder that fails. The Project's own Library folder comes last, unless the list or ``besides`` already
    names that same folder or the Project's Shared context is off: a Project's agents read and write its Library
    folder's files as they do an extra folder's (``_granted_library_folder``, which ``codex`` asks for a Codex ·
    MindsHub engine). A Claude Code launch (``claude_code``) gets none the Project declined for Claude Code
    (``_reads``). Empty for a Project with neither. ``others`` are the other stores' Library folders
    (``other_stores.other_stores_library_folders``) when the caller has read them already, as the relaunch does for
    its answer; None reads them here, while the Project lists a folder."""
    with read_transaction(db_uri=db_uri) as session:
        reads = _reads(session=session, project_id=project_id, claude_code=claude_code)
    return _launch_folders(db_uri=db_uri, reads=reads, besides=besides, others=others, codex=codex)


def go_extra_folders(*, db_uri: str, ask_id: str, others: Sequence[ProjectFolder] | None = None) -> list[str]:
    """``launch_extra_folders`` for a go on ``ask_id``'s Project, with ``others`` as there. Empty for an unknown ask,
    whose go the go check refuses. A go whose pick is Claude Code gets no folder the Project declined for Claude
    Code: the go check refuses a request whose harness isn't its pick's."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
        claude_code = row is not None and row.go_pick is not None and (
            GoPick.model_validate(row.go_pick).harness == "claude_code"
        )
        reads = _reads(
            session=session, project_id=row.project_id, claude_code=claude_code,
        ) if row is not None else _Reads([], [], [])
    return _launch_folders(db_uri=db_uri, reads=reads, besides=(), others=others, codex=False)
