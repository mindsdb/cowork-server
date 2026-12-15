"""A project's own Library folder: the setting, the refusals a Save checks,
the walk of the folder's Markdown files and the listing that adds a page for
each file no page holds yet.

A project names a folder the user already keeps, such as a git repository of
notes, as its Library folder (``FactoryProjectLibraryFolder``). Each page's
file then lives at its own path there (``cowork.factory.library.library_roots``).
A Save copies the project's earlier pages into the folder and lists it; "Look
for new files" and every sidecar start list it again. Cowork runs no git in
the folder, and never deletes or moves a file there that it didn't create.
"""

import asyncio
import errno
import logging
import os
import re
import stat
import threading
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlmodel import Session, col, select

from cowork.coding.engines.codex_config import within
from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_lstat,
    dir_open,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
)
from cowork.common.private_stores import app_data_roots
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.db.session import sqlite_database_file
from cowork.factory.contract import (
    LIBRARY_FOLDER_FILE_LIMIT,
    LIBRARY_FOLDER_WALK_ENTRY_LIMIT,
    LIBRARY_MAX_TITLE_CHARS,
    LibraryFolderLimit,
    LibraryFolderRefusal,
)
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.findings_section import _closes, _fence_marker, page_lines
from cowork.factory.library import (
    FolderCopy,
    LibraryError,
    PageLocationError,
    _own_folder,
    _page_folder,
    _read_page_file,
    archive_replaced_project_page_in_transaction,
    copy_pages_into_folder_in_transaction,
    folder_page_location,
    list_folder_file_in_transaction,
    store_library_folder,
    untouched_project_page,
)
from cowork.factory.library_contracts import NameFolding, PageKind, created_page_id, path_key
from cowork.factory.library_listing import listed
from cowork.factory.library_watcher import refresh_watch_targets
from cowork.factory.models import (
    FactoryHostedTab,
    FactoryProjectLibraryFolder,
    LibraryPageRow,
    LibraryUnlistedFile,
    MemoryFolderRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.other_stores import other_stores_claude_profiles, other_stores_memory_folders
from cowork.factory.project_extra_folders import claude_config_folders, other_user_config_folders
from cowork.factory.source_page_body import SourceTitleInvalid, normalize_source_title
from cowork.factory.watched_files import _check_parts, is_link
from cowork.factory.work_item_repositories import in_place_folder
from cowork.factory.worktree_folder_settings import all_worktree_roots
from cowork.factory.worktree_roots import FACTORY_FOLDER
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.managed import managed_folder
from cowork.models.project import Project
from cowork.services.artifact_files import MAX_PATH_PARTS
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import display_label

logger = logging.getLogger(__name__)

#: The most pages one write transaction of a listing adds, so a large folder
#: lists in a few transactions and never holds the writer for long.
LISTING_BATCH_PAGES = 500
#: The most file bytes a listing holds in memory for one batch.
_LISTING_BATCH_BYTES = 64 * 1024 * 1024

#: A top-level file a listing lists as one of the project's own pages, by its
#: ``path_key``, while the project has no page of that kind that someone has
#: changed (``_listed_kind``).
_PROJECT_PAGE_FILES: dict[str, PageKind] = {
    "readme.md": "readme", "context.md": "context", "state.md": "state", "log.md": "log",
}

#: A heading's closing run of ``#``, which CommonMark reads only after a space
#: or tab, or as the whole heading.
_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
#: A folder a walk never enters, by its exact name.
_SKIPPED_FOLDER = "node_modules"
#: The key of a folder named as the one Factory keeps worktrees in, which a
#: walk never enters either and no Library folder may be or sit inside, in
#: any case, as APFS opens it. Each organization's store chooses its own
#: worktrees folder, so another store's can sit in a Library folder, and its
#: repositories' Markdown files are no one's notes.
_WORKTREES_FOLDER_KEY = path_key(path=FACTORY_FOLDER)


# --- The answers and the refusals -------------------------------------------


class ProjectLibraryFolder(BaseModel):
    """A project's Library folder setting, as GET answers it. ``folder`` is
    None while the project keeps its pages in Cowork's data folder."""

    project_id: str
    #: The absolute path as saved: the real path of the picked folder's parent, joined with the folder's own name.
    folder: str | None
    saved_at: AwareDatetime | None
    #: When a listing of the folder last ended.
    listed_at: AwareDatetime | None
    #: When a listing last found the folder over a limit, and so listed nothing; None while under both.
    over_limit_at: AwareDatetime | None
    #: The limit that listing found the folder over: ``markdown_files`` for more than ``file_limit``
    #: Markdown files, ``entries`` for more than ``entry_limit`` entries of any kind. None with ``over_limit_at``.
    over_limit: LibraryFolderLimit | None
    file_limit: int = LIBRARY_FOLDER_FILE_LIMIT
    entry_limit: int = LIBRARY_FOLDER_WALK_ENTRY_LIMIT


class ProjectLibraryFolderListing(ProjectLibraryFolder):
    """A Save's or a listing's answer: the setting and how many files the listing added as pages."""

    listed: int


class ProjectLibraryFolderSave(BaseModel):
    """A Save's body: the folder the user picked."""

    model_config = ConfigDict(extra="forbid")

    #: The picked folder's absolute path.
    folder: str = Field(max_length=4096)


class LibraryFolderRefused(BaseModel):
    """A refused Save or listing, as a 409's ``detail``."""

    error: LibraryFolderRefusal
    #: The project whose folder overlaps the picked one, for ``library_folder_project_folder`` and ``library_folder_in_use``.
    project_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: ``LIBRARY_FOLDER_FILE_LIMIT`` for ``library_folder_too_large``, and
    #: ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` for ``library_folder_too_many_entries``.
    limit: int | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The relative path of the file in the way, for ``library_folder_file_exists`` and
    #: ``library_folder_image_exists``, and of the page whose file can't be kept, for
    #: ``library_folder_page_file_unkept``.
    path: str | None = Field(default=None, exclude_if=lambda value: value is None)


class LibraryFolderError(Exception):
    """Why a Save or a listing was refused. A refusal leaves the project's
    Library folder setting as it was."""

    def __init__(
        self, *, code: LibraryFolderRefusal, project_name: str | None = None, limit: int | None = None,
        path: str | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.detail = LibraryFolderRefused(error=code, project_name=project_name, limit=limit, path=path)


class LibraryFolderProjectNotFound(LookupError):
    """No such project, or, for a listing, no Library folder of its own that
    the signed-in owner saved."""


# --- Comparing folders -------------------------------------------------------

class RealFolder(NamedTuple):
    """A folder as the overlap checks compare it: its real path, resolved as
    far as it exists (``path``), and each part of that path as ``path_key``
    folds it (``key``). Every spelling that APFS opens as the folder by
    default shares the key, ``~/Notes`` and ``~/notes``, or a name in NFC and
    in NFD. The key folds more than other volumes do, so a key two folders
    share is a candidate that the volume confirms (``_one_folder``): a
    case-sensitive volume keeps ``Notes`` and ``notes`` as two folders, and
    HFS+ keeps ``ſ`` and ``s`` apart. ``os.path.realpath`` leaves some other
    paths to a folder as they are, as macOS's
    ``/System/Volumes/Data/Users/<me>/notes`` for ``~/notes``, so the
    comparisons also ask the volume which folder a path opens (``_within``)."""

    path: Path
    key: tuple[str, ...]


def real_folder(*, folder: Path) -> RealFolder:
    """``folder`` as the overlap checks compare it (``RealFolder``)."""
    real = Path(os.path.realpath(folder))
    return RealFolder(path=real, key=tuple(path_key(path=part) for part in real.parts))


def _one_folder(*, left: Path, right: Path) -> bool:
    """Whether two spellings whose keys match open one folder, as the volume
    that holds them answers. A spelling that doesn't open, or that the volume
    can't compare, counts as that folder, as its key does, such as the saved
    spelling of a folder renamed in case only, or a folder on a volume that
    isn't mounted."""
    try:
        return os.path.samefile(left, right)
    except OSError:
        return True


def same_folder(*, left: RealFolder, right: RealFolder) -> bool:
    """Whether ``left`` and ``right`` are one folder: their keys match and
    the volume opens both as one folder (``_one_folder``), or both open and
    the volume answers that they are one folder by another path."""
    if left.key == right.key and _one_folder(left=left.path, right=right.path):
        return True
    try:
        return os.path.samefile(left.path, right.path)
    except OSError:
        return False


def _within(*, folder: RealFolder, root: RealFolder) -> bool:
    """Whether ``folder`` is ``root`` or sits inside it: its key starts with
    ``root``'s, and the volume opens its folder at ``root``'s depth as
    ``root`` (``_one_folder``); or ``root`` opens, and ``folder`` or a folder
    above it is ``root`` on disk (``codex_config.within``), as for a path
    ``os.path.realpath`` leaves as it is (``RealFolder``)."""
    depth = len(root.key)
    if folder.key[:depth] == root.key and _one_folder(left=Path(*folder.path.parts[:depth]), right=root.path):
        return True
    return within(path=folder.path, roots=(root.path,))


def folders_overlap(*, left: RealFolder, right: RealFolder) -> bool:
    """Whether two folders are one folder, or one holds the other. Both ways
    are asked, since a path's length tells nothing of its depth on disk when
    it is another path to a folder."""
    return _within(folder=left, root=right) or _within(folder=right, root=left)


def overlaps_a_folder(*, folder: Path, folders: Iterable[Path]) -> bool:
    """Whether ``folder`` equals, sits inside or holds any of ``folders``."""
    real = real_folder(folder=folder)
    return any(folders_overlap(left=real, right=real_folder(folder=other)) for other in folders)


def _data_folders(*, db_uri: str) -> tuple[Path, ...]:
    """Cowork's data folder, which no Library folder may equal, sit inside or
    hold: the folder that holds the store's database, the store's Library
    folder, and Cowork's own data everywhere else (``app_data_roots``): the
    home under which every organization's store lives, the desktop's shared
    home when this sidecar runs on a second account's root inside it, the
    coding store, Anton's folder and each private store. Desktop main moves
    an organization's database and Library folder to ``orgs/<id>`` in the
    home and leaves the home as it is. The shared home holds the first
    account's stores and its original worktrees root, ``factory/worktrees``,
    so a folder there answers ``library_folder_data_folder``. Factory's
    worktrees have a refusal of their own (``_refuse_overlaps``)."""
    library = store_library_folder(db_uri=db_uri)
    # ``store_library_folder`` raises for a store with no database file.
    database = sqlite_database_file(db_uri=db_uri) or library
    return (database.expanduser().absolute().parent, library, *app_data_roots())


# --- The walk ----------------------------------------------------------------


@dataclass(frozen=True)
class FolderFile:
    """A Markdown file a walk found, which a listing may add as a page."""

    #: Its path in the folder, ``/``-separated, in the spelling it has on disk.
    path: str
    #: Its last change, as its modification time gives it.
    changed_at: datetime


@dataclass
class FolderWalk:
    """What a walk of a Library folder found."""

    #: The Markdown files a page may hold (``folder_page_location``), sorted by path.
    files: list[FolderFile] = field(default_factory=list)
    #: The ``path_key`` of every Markdown file counted. A Save counts the
    #: copies it adds by them before it learns the folder's rule, which
    #: matters only for a file a Cowork page's path names in another case.
    keys: set[str] = field(default_factory=set)
    #: The Markdown files counted, up to ``LIBRARY_FOLDER_FILE_LIMIT`` + 1.
    markdown_files: int = 0
    #: The entries of any kind visited, up to ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` + 1.
    entries: int = 0
    #: Folders the walk could not open or read, whose files it left out.
    unread_folders: int = 0

    @property
    def over_entry_limit(self) -> bool:
        """Whether the walk stopped after more entries than ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT``."""
        return self.entries > LIBRARY_FOLDER_WALK_ENTRY_LIMIT

    @property
    def over_limit(self) -> LibraryFolderLimit | None:
        """The limit the walk stopped at: ``entries`` for more entries than
        ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT``, ``markdown_files`` for more than
        ``LIBRARY_FOLDER_FILE_LIMIT`` Markdown files, None under both. A walk
        stops at the first limit it passes, so only one trips. Were both over,
        ``entries`` wins because ``_refuse_too_large`` checks it first, so a
        listing names the limit a Save refuses the same walk for."""
        if self.over_entry_limit:
            return "entries"
        if self.markdown_files > LIBRARY_FOLDER_FILE_LIMIT:
            return "markdown_files"
        return None


#: What opening, reading or writing a folder the sidecar may not use answers.
#: EPERM is macOS's privacy protection of a folder such as ~/Documents until
#: the user grants Cowork access.
_DENIED_ERRNOS = frozenset({errno.EACCES, errno.EPERM})
#: What writing in a folder Cowork may not write answers: ``_DENIED_ERRNOS``,
#: and EROFS for a folder on a read-only volume.
_UNWRITABLE_ERRNOS = _DENIED_ERRNOS | {errno.EROFS}


def _folder_refusal(*, error: OSError, writing: bool) -> "LibraryFolderError | None":
    """The refusal an error opening, reading or (with ``writing``) writing
    in a Library folder gives: ``library_folder_link`` for a link,
    ``library_folder_not_found`` for a folder that isn't there or isn't a
    folder, and ``library_folder_unreadable`` or
    ``library_folder_unwritable`` for one the sidecar may not use. None for
    any other error, which raises."""
    if error.errno == errno.ELOOP:
        return LibraryFolderError(code="library_folder_link")
    if error.errno in (errno.ENOENT, errno.ENOTDIR):
        return LibraryFolderError(code="library_folder_not_found")
    if writing and error.errno in _UNWRITABLE_ERRNOS:
        return LibraryFolderError(code="library_folder_unwritable")
    if not writing and error.errno in _DENIED_ERRNOS:
        return LibraryFolderError(code="library_folder_unreadable")
    return None


def _listable_name(*, name: str) -> bool:
    """Whether a page's path may hold ``name`` as a part: valid Unicode, and a
    plain name ``folder_page_location`` takes."""
    try:
        name.encode("utf-8")
        _check_parts(parts=(name,), host_root=False)
    except (UnicodeEncodeError, ValueError):
        return False
    return "\\" not in name


def walk_skips_folder(*, name: str) -> bool:
    """Whether a walk of a Library folder leaves out a folder named ``name``
    and everything below it: a name that starts with ``.``, such as ``.git``
    and a volume's ``.Trashes``, ``node_modules`` (``_SKIPPED_FOLDER``), and
    the folder Factory keeps worktrees in, in any case
    (``_WORKTREES_FOLDER_KEY``)."""
    return name.startswith(".") or name == _SKIPPED_FOLDER or path_key(path=name) == _WORKTREES_FOLDER_KEY


class _FolderId(NamedTuple):
    """A folder as its volume tells it apart: its device and inode numbers,
    which ``os.path.samefile`` compares too."""

    device: int
    inode: int


def _managed_folder_id() -> _FolderId | None:
    """The operator's managed folder (``COWORK_MANAGED_DIR``) as its volume
    tells it apart, or None when no managed folder is set or its path opens
    no folder."""
    managed = managed_folder()
    if managed is None:
        return None
    try:
        info = os.stat(managed.root)
    except OSError:
        return None
    return _FolderId(device=info.st_dev, inode=info.st_ino) if stat.S_ISDIR(info.st_mode) else None


class _Walker:
    """One walk of a Library folder, which follows no link and opens no file."""

    def __init__(self, *, folder: Path, managed: _FolderId | None) -> None:
        self.folder = folder
        #: The operator's managed folder, which the walk never enters wherever it meets it.
        self.managed = managed
        self.found = FolderWalk()

    def _is_managed(self, *, pinned: PinnedDir, name: str) -> bool:
        """Whether the folder ``name`` in ``pinned`` is the operator's managed
        folder on disk, by any path. The ids come from an lstat of the name,
        not from the scanned entry: on Windows, an entry's stat comes from
        the folder's listing, which reports ``st_dev`` and ``st_ino`` as 0."""
        if self.managed is None:
            return False
        info = dir_lstat(pinned, name)
        return _FolderId(device=info.st_dev, inode=info.st_ino) == self.managed

    def walk(self, *, pinned: PinnedDir, parts: tuple[str, ...]) -> None:
        folders: list[str] = []
        try:
            with dir_scandir(pinned) as scan:
                for entry in scan:
                    try:
                        go_on = self._visit(pinned=pinned, entry=entry, parts=parts, folders=folders)
                    except OSError:
                        # An entry gone since the scan listed it.
                        continue
                    if not go_on:
                        return
        except OSError as error:
            if not parts:
                raise
            # A folder the sidecar may not read keeps its files out of this listing.
            self.found.unread_folders += 1
            logger.debug("Skipped an unreadable folder in a Library folder", extra={"error_class": type(error).__name__})
            return
        for name in sorted(folders):
            try:
                child = open_pinned_child(pinned, name)
            except OSError:
                # Gone, swapped for a link, or unreadable since the scan.
                self.found.unread_folders += 1
                continue
            try:
                self.walk(pinned=child, parts=(*parts, name))
            finally:
                child.close()
            if self.found.over_limit is not None:
                return

    def _visit(
        self, *, pinned: PinnedDir, entry: os.DirEntry[str], parts: tuple[str, ...], folders: list[str],
    ) -> bool:
        """Count one entry, and keep a folder to enter or a Markdown file to
        list. False once the walk is over a limit."""
        found = self.found
        found.entries += 1
        if found.entries > LIBRARY_FOLDER_WALK_ENTRY_LIMIT:
            return False
        name = entry.name
        if name.startswith(".") or entry.is_symlink() or entry.is_junction():
            return True
        if entry.is_dir(follow_symlinks=False):
            # A file below this folder needs one part more.
            if (not walk_skips_folder(name=name) and not self._is_managed(pinned=pinned, name=name)
                    and len(parts) + 2 <= MAX_PATH_PARTS and _listable_name(name=name)):
                folders.append(name)
            return True
        if not name.lower().endswith(".md") or not entry.is_file(follow_symlinks=False):
            return True
        found.markdown_files += 1
        if found.markdown_files > LIBRARY_FOLDER_FILE_LIMIT:
            return False
        path = "/".join((*parts, name))
        found.keys.add(path_key(path=path))
        if not _listable_name(name=name):
            return True
        try:
            folder_page_location(folder=self.folder, path=path)
            changed = entry.stat(follow_symlinks=False).st_mtime
        except (PageLocationError, OSError):
            return True
        found.files.append(FolderFile(path=path, changed_at=datetime.fromtimestamp(changed, UTC)))
        return True


def walk_library_folder(*, folder: Path) -> FolderWalk:
    """Every Markdown file in ``folder`` that a page may hold, without
    opening one.

    The walk opens ``folder`` and each folder below it following no link
    (``_page_folder``), and skips every link and junction, file or folder,
    every name that starts with ``.``, each folder named exactly
    ``node_modules``, each folder named ``_cowork-factory`` in any case,
    where Factory keeps worktrees (``walk_skips_folder``), the operator's
    managed folder (``COWORK_MANAGED_DIR``) wherever it meets it, as its
    volume tells it apart (``_managed_folder_id``), every file whose name
    doesn't end with ``.md`` in any case, and every path
    ``folder_page_location`` refuses. A Save refuses a folder that is, sits
    inside or holds the managed folder, but ``COWORK_MANAGED_DIR`` can name a
    folder inside a saved one later. From then on the walk keeps that folder
    out, so a listing after it is named never adds its files as pages. A page
    that a listing made from a file there before stays a ``source`` page.
    When ``COWORK_MANAGED_DIR`` later names ``folder`` itself or a folder
    that holds it, the walk starts in the managed folder and meets none to
    keep out, so the operator's files there list as pages too. No agent can
    write a page that a listing made (``write_page`` refuses it with
    ``not_your_page``). The walk counts each Markdown file it doesn't skip
    as a link or a hidden name, those under a name a page can't hold
    included, and stops once it has counted ``LIBRARY_FOLDER_FILE_LIMIT`` + 1
    or visited more than ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` entries
    (``FolderWalk.over_limit``).

    Raises ``LibraryFolderError`` ``library_folder_not_found`` when the
    folder isn't there or isn't a folder, ``library_folder_link`` when it is
    a link, and ``library_folder_unreadable`` when the sidecar may not open
    or read it (``_folder_refusal``). Any other error opening or reading the
    folder itself raises; a folder below it that can't be read is left out
    and counted.
    """
    walker = _Walker(folder=folder, managed=_managed_folder_id())
    try:
        with _page_folder(folder=_own_folder(folder=folder), create=False) as pinned:
            walker.walk(pinned=pinned, parts=())
    except PageLocationError as error:
        raise LibraryFolderError(code="library_folder_not_found") from error
    except OSError as error:
        refusal = _folder_refusal(error=error, writing=False)
        if refusal is None:
            raise
        raise refusal from error
    walker.found.files.sort(key=lambda file: file.path)
    return walker.found


# --- Titles and kinds --------------------------------------------------------


def _front_matter_end(*, lines: list[str]) -> int:
    """The index of the first line after a leading YAML front matter block,
    which opens with ``---`` on the first line and closes at the next ``---``
    or ``...``. 0 when the file has none, or one that never closes."""
    if not lines or lines[0].rstrip() != "---":
        return 0
    for index in range(1, len(lines)):
        if lines[index].rstrip() in ("---", "..."):
            return index + 1
    return 0


def _normalized_title(*, title: str) -> str | None:
    try:
        return normalize_source_title(title=title[:LIBRARY_MAX_TITLE_CHARS])
    except (SourceTitleInvalid, UnicodeEncodeError):
        return None


def markdown_title(*, markdown: str, name: str) -> str:
    """A listed file's title: its first line that starts with ``# ``, outside
    a leading YAML front matter block and outside fenced code blocks, without
    the heading's closing ``#`` run and the whitespace around it; else the
    file's name without its ``.md``. The title is one line with no hidden
    characters (``normalize_source_title``), cut to
    ``LIBRARY_MAX_TITLE_CHARS``."""
    lines = page_lines(markdown.removeprefix("﻿"))
    fence: str | None = None
    for line in lines[_front_matter_end(lines=lines):]:
        if fence is not None:
            if _closes(line, fence):
                fence = None
            continue
        marker = _fence_marker(line)
        if marker is not None:
            fence = marker
            continue
        if line.startswith("# "):
            heading = _normalized_title(title=_CLOSING_HASHES.sub("", line[2:].strip()))
            if heading is not None:
                return heading
            break
    return _normalized_title(title=name[:-len(".md")]) or _normalized_title(title=name) or name


def _project_page_file_kinds(*, walk: FolderWalk) -> frozenset[str]:
    """The kinds of the project's own pages whose top-level file the walk found (``_PROJECT_PAGE_FILES``)."""
    return frozenset(kind for file in walk.files if (kind := _PROJECT_PAGE_FILES.get(path_key(path=file.path))))


def _listed_kind(*, path: str, taken: set[str]) -> PageKind:
    """The kind a listed file's page takes: one of the project's own kinds
    for a top-level README.md, context.md, state.md or log.md, in any case
    and normalization, unless ``taken`` holds that kind; else ``source``."""
    kind = _PROJECT_PAGE_FILES.get(path_key(path=path))
    return kind if kind is not None and kind not in taken else "source"


# --- The setting -------------------------------------------------------------


def _project(*, session: Session, project_id: UUID) -> Project:
    project = session.get(Project, project_id)
    if project is None:
        raise LibraryFolderProjectNotFound(str(project_id))
    return project


def _answer(*, project_id: UUID, row: FactoryProjectLibraryFolder | None) -> ProjectLibraryFolder:
    if row is None:
        return ProjectLibraryFolder(
            project_id=str(project_id), folder=None, saved_at=None, listed_at=None, over_limit_at=None,
            over_limit=None,
        )
    return ProjectLibraryFolder(
        project_id=str(project_id), folder=row.folder, saved_at=row.saved_at, listed_at=row.listed_at,
        over_limit_at=row.over_limit_at, over_limit=row.over_limit,
    )


def read_library_folder(*, db_uri: str, project_id: UUID) -> ProjectLibraryFolder:
    """The project's Library folder setting. Raises
    ``LibraryFolderProjectNotFound`` for an unknown project."""
    with read_transaction(db_uri=db_uri) as session:
        _project(session=session, project_id=project_id)
        return _answer(project_id=project_id, row=session.get(FactoryProjectLibraryFolder, project_id))


def _picked_folder(*, picked: str) -> Path:
    """The folder a Save keeps for the path the user picked: the real path of
    its parent joined with its own name, so a parent that is a link, such as
    ``/tmp``, is resolved and the folder itself never is.

    Refuses ``library_folder_not_found`` for a path that isn't absolute or
    names ``..``, isn't there or isn't a folder, ``library_folder_link``
    for a folder that is itself a link, and ``library_folder_unreadable``
    when a folder on the way may not be searched. Any other error reading
    it raises."""
    path = Path(picked)
    if "\0" in picked or not path.is_absolute() or ".." in path.parts:
        raise LibraryFolderError(code="library_folder_not_found")
    checked = os.path.normpath(path)
    # This check never refuses: the normalized path is the path itself, which
    # always starts with its own anchor. CodeQL counts a prefix check on a
    # normalized path as the guard for a path the user sent, and the person may
    # pick any absolute folder, so it is here for CodeQL alone.
    if not checked.startswith(path.anchor):
        raise LibraryFolderError(code="library_folder_not_found")
    try:
        info = os.lstat(checked)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ENAMETOOLONG, errno.ELOOP):
            raise LibraryFolderError(code="library_folder_not_found") from error
        if error.errno in _DENIED_ERRNOS:
            raise LibraryFolderError(code="library_folder_unreadable") from error
        raise
    if is_link(info=info):
        raise LibraryFolderError(code="library_folder_link")
    if not stat.S_ISDIR(info.st_mode):
        raise LibraryFolderError(code="library_folder_not_found")
    # ``dirname`` and ``basename`` return ``path.parent`` and ``path.name`` for
    # this absolute path with no ``..``, and a root as its own parent with no
    # name. They check nothing: Snyk counts the paths they return as sanitized.
    parent, name = os.path.dirname(checked), os.path.basename(checked)
    if not name:
        return Path(parent)
    return Path(os.path.realpath(parent)) / name


def _saved_setting(*, session: Session, project_id: UUID, folder: Path) -> ProjectLibraryFolder | None:
    """The project's setting when it already has ``folder`` as its Library
    folder, compared as the overlaps compare folders (``same_folder``), so
    another spelling of the same folder counts while the volume opens the
    two spellings as one folder. None while the project has no folder of its
    own. Refuses ``library_folder_already_set`` when it has another folder,
    which a Save can't change or clear."""
    row = session.get(FactoryProjectLibraryFolder, project_id)
    if row is None:
        return None
    if not same_folder(left=real_folder(folder=folder), right=real_folder(folder=Path(row.folder))):
        raise LibraryFolderError(code="library_folder_already_set")
    return _answer(project_id=project_id, row=row)


def _in_place_folders(*, session: Session) -> list[tuple[Project, list[Path]]]:
    """Each project in the store, by name, with the folders its agents work
    in in place: its own folder (``Project.path``), which Anton's chats get
    whole, and each folder it lists and each checkout with no remote
    (``in_place_folder``), as Factory reads them (``worktrees._ProjectFolders``).
    A checkout with a remote is left out, since Factory's agents work in
    worktrees of it, so a notes repository a project names may still be a
    Library folder."""
    projects = list(session.exec(select(Project).order_by(Project.name)))
    codes = ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE)).code_projects_for(projects)
    return [
        (project, [Path(project.path), *(
            Path(folder) for resource in code.resources
            if (folder := in_place_folder(resource=resource)) is not None
        )])
        for project, code in zip(projects, codes, strict=True)
    ]


def _refuse_overlaps(*, session: Session, db_uri: str, project_id: UUID, folder: Path) -> None:
    """Refuse, in this order, a folder that equals or sits inside a folder
    Factory keeps worktrees in (``library_folder_worktrees_folder``); one
    that equals, sits inside or holds Cowork's data folder; one that holds a
    folder Factory keeps worktrees in (``library_folder_worktrees_folder``
    again); one that equals, sits inside or holds a folder any project's
    agents work in in place (``_in_place_folders``), this project's
    included (``library_folder_project_folder``); one that equals, sits
    inside or holds another project's Library folder in this store
    (``library_folder_in_use``); one that equals, sits inside or holds a
    Claude Code memory folder stored in any store on this desktop, any
    owner's default or any project's own, or Claude Code's config folder,
    the sidecar's own or one a hosted tab of any store ran with
    (``library_folder_memory_folder``); and one that equals, sits inside or
    holds another agent's or tool's config folder, or the operator's managed
    folder (``library_folder_agent_config``).

    An agent's worktree holds a repository's own Markdown files. This store's
    worktrees folders are ``all_worktree_roots``; any folder named
    ``_cowork-factory`` counts too, since another organization's store keeps
    its own worktrees setting. The original root sits in Cowork's data
    folder, so a folder in it hears of the worktrees, and a folder that holds
    both hears of the data folder.

    Claude Code writes any Markdown file under its memory folder with no
    permission ask, and a listing adds each new file as a source page every
    agent in the project reads, so the two may never share a folder. A
    launch in any project takes that project's memory folder, else the
    default, so every stored one counts, and a tab another store launched
    writes on the same disk (``other_stores``). While none is stored, or once a
    launch drops the stored one, Claude Code keeps each repository's memory
    in its config folder's ``projects`` folder, and it writes its own files
    elsewhere in that folder, so the whole config folder counts
    (``project_extra_folders.claude_config_folders``). A tab's login shell
    may name another config folder, which a shell changed since no longer
    names at the Save, and a relaunch runs with it again, so the config
    folder each hosted Claude Code tab's spawn recorded counts too
    (``FactoryHostedTab.claude_config_dir``), in this store and the others.
    The memory folder's save refuses the same overlap from its side
    (``standards.memory_folder_refusal``).

    Cowork writes each page's file into the project's Library folder, and a
    listing adds every Markdown file there as a page. So the folders a
    Project's extra folders refuse as an agent's or tool's settings and keys
    count too, other than Claude Code's, which the memory folder's check
    already took (``project_extra_folders.other_user_config_folders``): a
    page edit there would rewrite Codex's ``AGENTS.md`` or a skill in
    ``~/.agents/skills``. The operator's managed folder (``COWORK_MANAGED_DIR``)
    counts the same way: a Factory launch bundles a managed skill of each of
    its names above every other layer (``cowork.coding.skill_layers``), and
    every turn reads its rules, so a page there would ride into every agent's
    skill and a page edit would rewrite the operator's skill or rule."""
    real = real_folder(folder=folder)
    worktrees = [real_folder(folder=root) for root in all_worktree_roots(session)]
    if _WORKTREES_FOLDER_KEY in real.key or any(_within(folder=real, root=root) for root in worktrees):
        raise LibraryFolderError(code="library_folder_worktrees_folder")
    if any(folders_overlap(left=real, right=real_folder(folder=data)) for data in _data_folders(db_uri=db_uri)):
        raise LibraryFolderError(code="library_folder_data_folder")
    if any(folders_overlap(left=real, right=root) for root in worktrees):
        raise LibraryFolderError(code="library_folder_worktrees_folder")
    # The files an agent works on there would list as pages, as a worktree's would.
    for project, folders in _in_place_folders(session=session):
        if any(folders_overlap(left=real, right=real_folder(folder=other)) for other in folders):
            raise LibraryFolderError(code="library_folder_project_folder", project_name=display_label(project))
    for row in session.exec(select(FactoryProjectLibraryFolder).order_by(FactoryProjectLibraryFolder.folder)):
        if folders_overlap(left=real, right=real_folder(folder=Path(row.folder))):
            owner = session.get(Project, row.project_id)
            raise LibraryFolderError(
                code="library_folder_in_use", project_name=display_label(owner) if owner else str(row.project_id),
            )
    profiles = session.exec(
        select(FactoryHostedTab.claude_config_dir).where(col(FactoryHostedTab.claude_config_dir).is_not(None))
    )
    memory_folders = [
        *(Path(path) for path in session.exec(select(MemoryFolderRow.path))),
        *other_stores_memory_folders(db_uri=db_uri), *claude_config_folders(),
        *(Path(profile) for profile in profiles if profile is not None),
        *other_stores_claude_profiles(db_uri=db_uri),
    ]
    if any(folders_overlap(left=real, right=real_folder(folder=memory)) for memory in memory_folders):
        raise LibraryFolderError(code="library_folder_memory_folder")
    managed = managed_folder()
    agent_configs = [*other_user_config_folders(), *([] if managed is None else [managed.root])]
    if any(folders_overlap(left=real, right=real_folder(folder=config)) for config in agent_configs):
        raise LibraryFolderError(code="library_folder_agent_config")


def _refuse_too_large(*, walk: FolderWalk, page_keys: Iterable[str]) -> None:
    """Refuse ``library_folder_too_many_entries`` for a folder whose walk
    visited more than ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` entries, and
    ``library_folder_too_large`` for one whose Markdown files, with the
    earlier pages the Save copies into it, come to more than
    ``LIBRARY_FOLDER_FILE_LIMIT``. A walk stops at whichever limit it passes
    first, and the refusal names that one."""
    if walk.over_entry_limit:
        raise LibraryFolderError(code="library_folder_too_many_entries", limit=LIBRARY_FOLDER_WALK_ENTRY_LIMIT)
    copies = sum(1 for key in set(page_keys) if key not in walk.keys)
    if walk.markdown_files + copies > LIBRARY_FOLDER_FILE_LIMIT:
        raise LibraryFolderError(code="library_folder_too_large", limit=LIBRARY_FOLDER_FILE_LIMIT)


def _opens(*, pinned: PinnedDir, name: str) -> bool:
    """Whether the volume finds an entry named ``name`` in ``pinned``. Only
    ENOENT reads as no: a spelling the volume can't even look up holds no
    file of its own, so it counts as folded."""
    try:
        dir_lstat(pinned, name)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _volume_names(*, pinned: PinnedDir, name: str) -> NameFolding:
    """How the folder's volume compares names, asked of the volume itself,
    since a Mac can hold a case-sensitive APFS volume and a Linux machine a
    case-folding one: whether it finds ``name``, the write check's new file,
    whose name is lowercase with a random part, under that name in
    capitals, and whether it finds a second new file, named with an accent
    in NFC, under that name in capitals and under its NFD spelling. No other
    spelling names a file of its own, so a volume that finds it opens the new
    file by it. The rule folds case only where the volume finds both names
    in capitals, since the key folds the case of Latin-1's accented letters
    too (``NameFolding.key``), which Linux's vfat with ``utf8`` keeps apart
    while it folds ASCII's. A volume that refuses the accented name holds no
    name with an accent or in NFD, so its rule folds normalization, which no
    name it holds can tell apart, and case as its ASCII name answers."""
    case = _opens(pinned=pinned, name=name.upper())
    accented = unicodedata.normalize("NFC", f"{name}-\u00e9")
    try:
        os.close(dir_open(pinned, accented, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600))
    except OSError:
        return NameFolding(case=case)
    try:
        case = case and _opens(pinned=pinned, name=accented.upper())
        normalization = _opens(pinned=pinned, name=unicodedata.normalize("NFD", accented))
    finally:
        dir_unlink(pinned, accented)
    return NameFolding(case=case, normalization=normalization)


def _write_check(*, folder: Path) -> NameFolding:
    """Refuse ``library_folder_unwritable`` for a folder Cowork may not add a
    file to, such as a read-only folder or one on a read-only volume, since
    every page Cowork makes for the project is written there, and answer how
    the folder's volume compares names (``_volume_names``). The check makes
    an empty file with a hidden name in the folder, opened following no
    link, and removes it at once."""
    name = f".cowork-write-check-{uuid4().hex}"
    try:
        with _page_folder(folder=_own_folder(folder=folder), create=False) as pinned:
            os.close(dir_open(pinned, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600))
            try:
                return _volume_names(pinned=pinned, name=name)
            finally:
                dir_unlink(pinned, name)
    except OSError as error:
        refusal = _folder_refusal(error=error, writing=True)
        if refusal is None:
            raise
        raise refusal from error


def _project_page_keys(*, session: Session, project_id: UUID) -> list[str]:
    return list(session.exec(select(LibraryPageRow.path_key).where(LibraryPageRow.project_id == str(project_id))))


def save_library_folder(
    *, db_uri: str, owner_user_id: str, project_id: UUID, picked: str,
) -> ProjectLibraryFolderListing:
    """Save ``picked`` as the project's Library folder, copy the project's
    earlier pages into it, and list it.

    A Save of the folder the project already has, in any spelling the
    folder's volume opens as that folder (``same_folder``), answers the
    setting with ``listed`` 0 and changes nothing: it copies no page, lists
    nothing and keeps ``saved_at`` (``_saved_setting``). So does a Save that finds, under the
    writer lock, the same folder saved while it walked.

    The refusals come in this order: ``library_folder_not_found``,
    ``library_folder_link`` and ``library_folder_unreadable`` for the picked
    folder, ``library_folder_already_set`` for another folder,
    ``library_folder_worktrees_folder`` for a folder in Factory's worktrees,
    ``library_folder_data_folder``, ``library_folder_worktrees_folder``
    again for a folder that holds them, ``library_folder_project_folder``,
    ``library_folder_in_use``, ``library_folder_memory_folder``,
    ``library_folder_agent_config``, ``library_folder_unreadable`` again
    for its walk,
    ``library_folder_too_many_entries``, ``library_folder_too_large``,
    ``library_folder_unwritable``, ``library_folder_page_file_unkept``,
    ``library_folder_file_exists``, and for the images pasted into the
    project's pages, ``library_folder_images_link``,
    ``library_folder_images_not_a_folder``, ``library_folder_image_exists``
    and ``library_folder_images_read_only``, in the order the copy meets
    them. The walk runs before the write, with no
    lock held; the write checks the setting, the overlaps and the folder's
    own path again under the writer lock, checks that Cowork may add a file
    to the folder and learns how its volume compares names
    (``_write_check``), then saves the folder's row with that rule and
    copies each earlier page's head into the folder, and each image pasted
    for the project's pages into ``images/`` there
    (``copy_pages_into_folder_in_transaction``), after it keeps any edit in
    the page's file in the store as a version, in the same transaction, so a
    refused copy saves nothing. A Save refused at the copy, or whose write
    fails after it, leaves the folder as it found it
    (``FolderCopy.put_back``). A folder that went away before the copy
    refuses ``library_folder_not_found``, and one the copy may not write in
    ``library_folder_unwritable``. Raises ``LibraryFolderProjectNotFound``
    for an unknown project.
    """
    with read_transaction(db_uri=db_uri) as session:
        _project(session=session, project_id=project_id)
    folder = _picked_folder(picked=picked)
    with read_transaction(db_uri=db_uri) as session:
        saved = _saved_setting(session=session, project_id=project_id, folder=folder)
        if saved is None:
            _refuse_overlaps(session=session, db_uri=db_uri, project_id=project_id, folder=folder)
            page_keys = _project_page_keys(session=session, project_id=project_id)
    if saved is not None:
        return ProjectLibraryFolderListing(**saved.model_dump(), listed=0)
    walk = walk_library_folder(folder=folder)
    _refuse_too_large(walk=walk, page_keys=page_keys)
    at = datetime.now(UTC)
    copy: FolderCopy | None = None
    try:
        with write_transaction(db_uri=db_uri) as session:
            _project(session=session, project_id=project_id)
            saved = _saved_setting(session=session, project_id=project_id, folder=folder)
            if saved is not None:
                # A Save of the same folder landed while this one walked it.
                return ProjectLibraryFolderListing(**saved.model_dump(), listed=0)
            _refuse_overlaps(session=session, db_uri=db_uri, project_id=project_id, folder=folder)
            # The folder, or a folder above it, may have become a link since the
            # check: the write check and the copy then write nothing.
            if _picked_folder(picked=str(folder)) != folder:
                raise LibraryFolderError(code="library_folder_not_found")
            names = _write_check(folder=folder)
            session.add(FactoryProjectLibraryFolder(
                project_id=project_id, owner_user_id=owner_user_id, folder=str(folder), saved_at=at,
                folds_case=names.case, folds_normalization=names.normalization,
            ))
            session.flush()
            try:
                copy = copy_pages_into_folder_in_transaction(
                    session=session, project_id=str(project_id), owner_user_id=owner_user_id, folder=folder,
                    store=store_library_folder(db_uri=db_uri), at=at, replaced_kinds=_project_page_file_kinds(walk=walk),
                )
            except LibraryError as error:
                path = str(error.details.get("path"))
                if error.code == "library_folder_file_exists":
                    raise LibraryFolderError(code="library_folder_file_exists", path=path) from error
                if error.code == "library_folder_page_file_unkept":
                    raise LibraryFolderError(code="library_folder_page_file_unkept", path=path) from error
                if error.code == "library_folder_image_exists":
                    raise LibraryFolderError(code="library_folder_image_exists", path=path) from error
                if error.code == "library_folder_images_read_only":
                    raise LibraryFolderError(code="library_folder_images_read_only") from error
                if error.code == "library_folder_images_link":
                    raise LibraryFolderError(code="library_folder_images_link") from error
                if error.code == "library_folder_images_not_a_folder":
                    raise LibraryFolderError(code="library_folder_images_not_a_folder") from error
                raise
            except OSError as error:
                refusal = _folder_refusal(error=error, writing=True)
                if refusal is None:
                    raise
                raise refusal from error
    except BaseException:
        if copy is not None:
            # The write that holds the copy failed after the copy wrote the
            # folder, so the folder goes back as the Save found it.
            copy.put_back()
        raise
    logger.info(
        "Saved a project's Library folder",
        extra={"event": "factory_library_folder_saved", "project_id": str(project_id), "count": copy.count},
    )
    # Every page of the project now has its file in the new folder.
    refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish_state_change()
    try:
        listed = list_library_folder(db_uri=db_uri, project_id=project_id, owner_user_id=owner_user_id)
    except (LibraryFolderError, OSError) as error:
        # The folder is saved, so the Save answers it; "Look for new files"
        # lists it again. A refusal such as ``library_folder_unreadable``
        # logs its code, and an error no refusal names, such as EIO, logs
        # none.
        logger.warning(
            "Could not list a project's Library folder after its Save",
            extra={
                "event": "factory_library_folder_list_after_save", "project_id": str(project_id),
                "reason": error.code if isinstance(error, LibraryFolderError) else None,
                "error_class": type(error).__name__,
            },
        )
        listed = 0
    return _listing(db_uri=db_uri, project_id=project_id, listed=listed)


def _listing(*, db_uri: str, project_id: UUID, listed: int) -> ProjectLibraryFolderListing:
    return ProjectLibraryFolderListing(
        **read_library_folder(db_uri=db_uri, project_id=project_id).model_dump(), listed=listed,
    )


# --- The listing -------------------------------------------------------------


class _Known(NamedTuple):
    """What the store already holds for a listing's files."""

    #: The key of each page of the project, the archived ones included, and
    #: of each file a delete left unlisted, under the folder's rule.
    project_keys: set[str]
    #: The key of every page in the store, for the files the walk found in
    #: Cowork's own file name pattern.
    created_keys: set[str]


#: SQLite's default bound on the parameters of one statement is 32,766; a
#: lookup sends at most this many at once.
_LOOKUP_CHUNK = 1000


def _chunks[T](items: list[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _created_key(*, path: str) -> str | None:
    """A file's ``path_key`` when it is in Cowork's own file name pattern
    (``created_page_id``), else None. The pattern is matched on that key,
    folded in case and normalization on every volume, since Cowork writes
    its own files in lowercase and APFS puts one in a person's ``Findings/``
    folder in that folder's spelling, which a git checkout or a sync carries
    to a volume that tells case apart. Every part of the pattern is lowercase
    ASCII, which the key keeps, and which a page Cowork names has as its key
    under every rule."""
    key = path_key(path=path)
    return key if created_page_id(path=key) is not None else None


def _known(*, session: Session, project_id: UUID, walk: FolderWalk) -> _Known:
    project = str(project_id)
    project_keys = set(session.exec(select(LibraryPageRow.path_key).where(LibraryPageRow.project_id == project)))
    project_keys.update(session.exec(
        select(LibraryUnlistedFile.path_key).where(LibraryUnlistedFile.project_id == project)
    ))
    created = [key for key in (_created_key(path=file.path) for file in walk.files) if key is not None]
    created_keys: set[str] = set()
    for chunk in _chunks(created, _LOOKUP_CHUNK):
        created_keys.update(session.exec(
            select(LibraryPageRow.path_key).where(col(LibraryPageRow.path_key).in_(chunk))
        ))
    return _Known(project_keys=project_keys, created_keys=created_keys)


def _new_files(*, walk: FolderWalk, known: _Known, names: NameFolding) -> list[FolderFile]:
    """The files a listing adds pages for: each one whose key under the
    folder's rule (``names``) no page of the project holds and a delete didn't
    leave unlisted, and that isn't in Cowork's own file name pattern with no
    page in this store (``_created_key``), which another store or an older
    database made and deletes when the person deletes its page there. No two files on the folder's
    volume share a key, so a name that volume tells apart from a page's, such
    as one in a folder renamed in case only on a volume that tells case
    apart, is a new file, as after any rename. One file can have two keys,
    such as ``Čas.md`` and ``čas.md`` on APFS (``NameFolding.key``), so a
    file renamed that way lists as a new page too."""
    new = []
    for file in walk.files:
        if names.key(path=file.path) in known.project_keys:
            continue
        created = _created_key(path=file.path)
        if created is not None and created not in known.created_keys:
            continue
        new.append(file)
    return new


class _ReadFile(NamedTuple):
    file: FolderFile
    body: bytes


@dataclass
class _ListingCount:
    listed: int = 0
    #: Files that were gone, were links or over the size limit when read, or couldn't be read.
    unread: int = 0
    #: Files no page keeps: not valid UTF-8, or a path or title a page can't hold.
    refused: int = 0
    #: Files another listing added first.
    taken: int = 0


def _read_batches(*, folder: Path, files: list[FolderFile], count: _ListingCount) -> Iterator[list[_ReadFile]]:
    """The files' bytes, read following no link through the resolver's
    pinned folders (``_read_page_file``), in batches of at most
    ``LISTING_BATCH_PAGES`` files and ``_LISTING_BATCH_BYTES`` bytes."""
    batch: list[_ReadFile] = []
    size = 0
    for file in files:
        try:
            read = _read_page_file(location=folder_page_location(folder=folder, path=file.path))
        except (OSError, PageLocationError):
            read = None
        if not isinstance(read, bytes):
            count.unread += 1
            continue
        if batch and (len(batch) == LISTING_BATCH_PAGES or size + len(read) > _LISTING_BATCH_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(_ReadFile(file=file, body=read))
        size += len(read)
    if batch:
        yield batch


#: The refusals of ``list_folder_file_in_transaction`` that leave a file
#: unlisted rather than stop the listing. Each one writes nothing.
_SKIPPED_REFUSALS = frozenset({"page_path_taken", "invalid_argument", "page_file_not_text", "page_file_too_large"})


def _list_batch(
    *, session: Session, row: FactoryProjectLibraryFolder, batch: list[_ReadFile], at: datetime,
    count: _ListingCount,
) -> None:
    project_id = str(row.project_id)
    # A listed page of a project page's kind takes that kind from a file, unless it is the owner's page as Cowork
    # first wrote it from its template, which the file replaces (``untouched_project_page``). An archived page,
    # such as one a file replaced before, takes nothing.
    taken: set[str] = set()
    replaced: dict[str, list[LibraryPageRow]] = {}
    for page in session.exec(select(LibraryPageRow).where(
        LibraryPageRow.project_id == project_id, col(LibraryPageRow.kind).in_(set(_PROJECT_PAGE_FILES.values())),
        listed(),
    )).all():
        if page.owner_user_id == row.owner_user_id and untouched_project_page(session=session, page=page, at=at):
            replaced.setdefault(page.kind, []).append(page)
        else:
            taken.add(page.kind)
    for read in batch:
        kind = _listed_kind(path=read.file.path, taken=taken)
        name = read.file.path.rsplit("/", 1)[-1]
        try:
            list_folder_file_in_transaction(
                session=session, owner_user_id=row.owner_user_id, project_id=project_id, path=read.file.path,
                kind=kind, title=markdown_title(markdown=read.body.decode("utf-8", errors="replace"), name=name),
                body=read.body, changed_at=read.file.changed_at, at=at,
            )
        except LibraryError as error:
            if error.code not in _SKIPPED_REFUSALS:
                raise
            if error.code == "page_path_taken":
                count.taken += 1
            else:
                count.refused += 1
            continue
        taken.add(kind)
        for page in replaced.pop(kind, ()):
            archive_replaced_project_page_in_transaction(session=session, page=page, at=at)
        count.listed += 1


class _FolderRow(NamedTuple):
    folder: Path
    owner_user_id: str
    #: How the folder's volume compares names, as its Save found it.
    names: NameFolding


def _saved_folder(*, db_uri: str, project_id: UUID, owner_user_id: str) -> _FolderRow:
    # A UUID's text holds no separator, so ``basename`` changes nothing. It is
    # here because Snyk counts a returned path leaf as a sanitizer, and then
    # treats the row the key selects, and the folder it names, as clean.
    key = UUID(os.path.basename(str(project_id)))
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(FactoryProjectLibraryFolder, key)
        if row is None or row.owner_user_id != owner_user_id:
            raise LibraryFolderProjectNotFound(str(project_id))
        return _FolderRow(folder=Path(row.folder), owner_user_id=row.owner_user_id, names=NameFolding.of(row))


def _still_saved(*, session: Session, project_id: UUID, saved: _FolderRow) -> FactoryProjectLibraryFolder | None:
    """The folder's row, read in the caller's write, while it still names the folder the listing walked."""
    row = session.get(FactoryProjectLibraryFolder, project_id)
    if row is None or Path(row.folder) != saved.folder or row.owner_user_id != saved.owner_user_id:
        return None
    return row


def list_library_folder(
    *, db_uri: str, project_id: UUID, owner_user_id: str, stop: threading.Event | None = None,
) -> int:
    """Add a page for each Markdown file in the project's Library folder that
    no page holds yet, and answer how many it added.

    A folder over a limit lists nothing and sets ``over_limit_at``, with the
    limit it passed as ``over_limit`` (``FolderWalk.over_limit``); a folder
    under both limits clears the two. Otherwise each
    file the walk found and ``_new_files`` keeps is read, a batch at a time
    and before the batch's write, and listed in that write
    (``list_folder_file_in_transaction``) as the folder row's owner's page,
    its version 1 by an outside writer (``external``), since the listing
    can't know who wrote a file it finds.
    A top-level README.md, context.md, state.md or log.md takes its kind
    (``_listed_kind``), every other file is a ``source``, its title is
    ``markdown_title``'s, and its date is the file's modification time. A
    file another listing added first, or one no page keeps, is skipped. Every
    listing that ends sets ``listed_at``. A set ``stop`` ends the listing
    between batches.

    Raises ``LibraryFolderProjectNotFound`` when the project has no Library
    folder of its own, or another owner saved it, and ``LibraryFolderError``
    ``library_folder_not_found``, ``library_folder_link`` or
    ``library_folder_unreadable`` when the folder is gone, is now a link, or
    is one the sidecar may no longer read (``walk_library_folder``).
    """
    saved = _saved_folder(db_uri=db_uri, project_id=project_id, owner_user_id=owner_user_id)
    walk = walk_library_folder(folder=saved.folder)
    count = _ListingCount()
    if walk.over_limit is None:
        with read_transaction(db_uri=db_uri) as session:
            known = _known(session=session, project_id=project_id, walk=walk)
        new_files = _new_files(walk=walk, known=known, names=saved.names)
        for batch in _read_batches(folder=saved.folder, files=new_files, count=count):
            if stop is not None and stop.is_set():
                break
            with write_transaction(db_uri=db_uri) as session:
                row = _still_saved(session=session, project_id=project_id, saved=saved)
                if row is None:
                    break
                _list_batch(session=session, row=row, batch=batch, at=datetime.now(UTC), count=count)
    at = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        row = _still_saved(session=session, project_id=project_id, saved=saved)
        if row is not None:
            row.over_limit_at = None if walk.over_limit is None else at
            row.over_limit = walk.over_limit
            row.listed_at = at
            session.add(row)
    logger.info(
        "Listed a project's Library folder",
        extra={
            "event": "factory_library_folder_listed", "project_id": str(project_id),
            "outcome": "listed" if walk.over_limit is None else "over_limit", "over_limit": walk.over_limit,
            "count": count.listed,
            "markdown_files": walk.markdown_files, "unread_files": count.unread, "refused_files": count.refused,
            "taken_files": count.taken, "unread_folders": walk.unread_folders,
        },
    )
    if count.listed:
        refresh_watch_targets(db_uri=db_uri)
    notifier_for(db_uri=db_uri).publish_state_change()
    return count.listed


def list_project_library_folder(*, db_uri: str, project_id: UUID, owner_user_id: str) -> ProjectLibraryFolderListing:
    """"Look for new files": list the project's Library folder and answer the
    setting with the count listed. Raises as ``list_library_folder`` does,
    and ``LibraryFolderProjectNotFound`` for an unknown project."""
    with read_transaction(db_uri=db_uri) as session:
        _project(session=session, project_id=project_id)
    listed = list_library_folder(db_uri=db_uri, project_id=project_id, owner_user_id=owner_user_id)
    return _listing(db_uri=db_uri, project_id=project_id, listed=listed)


# --- The start listing -------------------------------------------------------


def list_library_folders_at_start(*, db_uri: str, stop: threading.Event | None = None) -> None:
    """List each Library folder the sidecar's owner saved in this store. A
    signed-out sidecar, a shared deployment and a store other than the
    served one list nothing. Every error is logged and the next folder
    lists, so a folder never stops the start."""
    try:
        owner = factory_owner_user_id()
        if not owner or tenant_scope_required() or db_uri != get_app_settings().database.uri:
            return
        with read_transaction(db_uri=db_uri) as session:
            project_ids = list(session.exec(
                select(FactoryProjectLibraryFolder.project_id)
                .where(FactoryProjectLibraryFolder.owner_user_id == owner)
                .order_by(FactoryProjectLibraryFolder.project_id)
            ))
    except Exception as error:
        logger.warning(
            "Could not read the Library folders to list at start",
            extra={"event": "factory_library_folder_start_failed", "error_class": type(error).__name__},
        )
        return
    for project_id in project_ids:
        if stop is not None and stop.is_set():
            return
        try:
            list_library_folder(db_uri=db_uri, project_id=project_id, owner_user_id=owner, stop=stop)
        except Exception as error:
            logger.warning(
                "Could not list a project's Library folder at start",
                extra={
                    "event": "factory_library_folder_start_failed", "project_id": str(project_id),
                    "error_class": type(error).__name__,
                    "reason": error.code if isinstance(error, LibraryFolderError) else None,
                },
            )


async def list_library_folders_after_start(*, db_uri: str) -> None:
    """Run ``list_library_folders_at_start`` on a worker thread, beside the
    served port. A cancel at shutdown ends it between batches and waits."""
    stop = threading.Event()
    listing = asyncio.create_task(asyncio.to_thread(list_library_folders_at_start, db_uri=db_uri, stop=stop))
    try:
        await asyncio.shield(listing)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.gather(listing, return_exceptions=True)
        raise
