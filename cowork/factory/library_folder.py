"""A project's own Library folder: the setting, the refusals a Save checks,
the walk of the folder's Markdown and image files and the listing that adds a
page for each file no page holds yet.

A project names a folder the user already keeps, such as a git repository of
notes, as its Library folder (``FactoryProjectLibraryFolder``). Each page's
file then lives at its own path there (``cowork.factory.library.library_roots``).
A Save copies the project's earlier pages into the folder and lists it; "Look
for new files" and every sidecar start list it again. The Library's own code
runs no git in the folder, and never deletes or moves a file there that it
didn't create. A folder that is, or sits inside, the checkout of a Project
repository with a remote may be a Library folder, and Factory's worktree
commands for that repository, such as ``git worktree add``, still run in that
checkout (``cowork.factory.worktrees``).
"""

from functools import partial
import asyncio
import errno
import hashlib
import logging
import os
import re
import stat
import threading
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, NamedTuple
from uuid import UUID, uuid4

from pathspec.patterns.gitignore.spec import _DIR_MARK, GitIgnoreSpecPattern
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, select

from cowork.coding.engines.codex_config import within
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_exists,
    dir_lstat,
    dir_open,
    dir_scandir,
    dir_unlink,
    dir_unlink_staged_links,
    open_pinned_child,
    read_bounded,
    staged_copies,
)
from cowork.common.private_stores import app_data_roots
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.db.session import sqlite_database_file
from cowork.factory.contract import (
    LIBRARY_FOLDER_FILE_LIMIT,
    LIBRARY_FOLDER_IMAGE_LIMIT,
    LIBRARY_FOLDER_WALK_ENTRY_LIMIT,
    LIBRARY_MAX_TITLE_CHARS,
    LIBRARY_SKIPPED_FILES_LIMIT,
    LibraryFolderClashKind,
    LibraryFolderLimit,
    LibraryFolderRefusal,
    LibrarySkipReason,
)
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.findings_section import _closes, _fence_marker, page_lines, section_headings
from cowork.factory.library import (
    PASTED_IMAGES_DIRNAME,
    FolderCopy,
    LibraryError,
    LibraryFolder,
    PageLocationError,
    _file_states,
    _is_text,
    _missing_folders,
    _own_folder,
    _page_folder,
    _page_snapshot,
    _sqlite_busy,
    _store_folder,
    _stored_path,
    _unread_file_state,
    copy_pages_into_folder_in_transaction,
    folder_page_location,
    hand_over_project_page_in_transaction,
    library_roots,
    linked_pasted_images,
    list_folder_file_in_transaction,
    made_by_a_listing,
    store_file_stamp,
    store_library_folder,
    untouched_project_page,
)
from cowork.factory.library_contracts import (
    IMAGE_KIND,
    LISTED_FILE_KINDS,
    PROJECT_NOTE_KINDS,
    NameFolding,
    ProjectNoteKind,
    SkippedFile,
    created_page_id,
    names_image_file,
    path_key,
)
from cowork.factory.library_folder_runs import (
    WATCHES_WAIT_SECONDS,
    LibraryFolderRun,
    Run,
    begin_run,
    drop_run,
    library_folder_run,
)
from cowork.factory.library_text_index import kick_text_index
from cowork.factory.library_watcher import WatchRefresh, refresh_watch_targets, wait_for_watch_targets
from cowork.factory.models import (
    AskRow,
    FactoryHostedTab,
    FactoryProjectExtraFolders,
    FactoryProjectLibraryFolder,
    LibraryPageRow,
    LibraryThreadRow,
    LibraryTrayNoteRow,
    LibraryTraySendRow,
    LibraryUnlistedFile,
    MemoryFolderRow,
    PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.other_stores import OtherStoresFolders, ProjectFolder, other_stores_folders
from cowork.factory.project_extra_folders import claude_config_folders, other_user_config_folders
from cowork.factory.source_page_body import SourceTitleInvalid, normalize_source_title
from cowork.factory.watch_inventory import FileStamp
from cowork.factory.watched_files import _check_parts, is_link
from cowork.factory.work_item_repositories import in_place_folder, in_place_kind
from cowork.factory.worktree_folder_settings import all_worktree_roots
from cowork.factory.worktree_roots import FACTORY_FOLDER
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction
from cowork.managed import managed_folder
from cowork.models.project import Project
from cowork.services.artifact_files import MAX_PATH_PARTS
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import display_label

logger = logging.getLogger(__name__)

#: The most pages one write transaction of a listing adds, so a large folder
#: never holds the writer for long, and a run's count of written pages moves
#: within a second.
LISTING_BATCH_PAGES = 100

#: A top-level file a Save may hand over as one of the project's own pages, by
#: its name in lowercase, and the kind it would take. No listing takes a kind:
#: only the person's hand-over at Save does (``ProjectLibraryFolderSave.hand_over``).
_PROJECT_PAGE_FILES: dict[str, ProjectNoteKind] = {
    "readme.md": "readme", "context.md": "context", "state.md": "state", "log.md": "log",
}
#: The spelling of each of ``_PROJECT_PAGE_FILES`` that a Save's plan offers
#: first, so where the volume tells case apart and the folder holds both
#: ``context.md`` and ``Context.md``, this spelling is the one offered.
_PROJECT_PAGE_SPELLINGS = frozenset({"README.md", "context.md", "state.md", "log.md"})

#: A first-level heading's opening, as CommonMark reads it: up to three spaces,
#: one ``#``, then a space or a tab.
_TITLE_OPENING = re.compile(r" {0,3}#[ \t]")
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
#: The keys of the folders Windows keeps at a drive's root, which a walk never
#: enters either: the Recycle Bin, which keeps each deleted file under a name
#: with no leading ``.``, and the volume's own records. An exFAT or FAT32
#: drive that Windows also uses, mounted on a Mac or a Linux machine, can be a
#: Library folder.
_WINDOWS_VOLUME_FOLDER_KEYS = frozenset(path_key(path=name) for name in ("$RECYCLE.BIN", "System Volume Information"))
#: The files whose patterns name what a walk leaves out, in the Library folder
#: and in each folder below it, in git's ``.gitignore`` syntax. A walk reads
#: both of one folder as one list in this order, so a ``.coworkignore``
#: pattern overrides a ``.gitignore`` pattern there.
IGNORE_FILE_NAMES = (".gitignore", ".coworkignore")
#: The most bytes a walk reads of one ignore file. A larger one counts as empty.
_IGNORE_FILE_MAX_BYTES = 1024 * 1024
#: The most wildcards one ignore pattern may hold: each ``*`` in a part, and
#: a ``**`` part as one (``_wildcards``). pathspec compiles a pattern to a
#: regular expression that backtracks, so a match of a long name takes time
#: that grows as a power of this count, and a pattern with more is left out.
#: Three keeps a match of a 255-character name within milliseconds and still
#: takes a line such as ``**/build/**/*.o``.
_IGNORE_PATTERN_MAX_WILDCARDS = 3
#: What reading an ignore file answers when the file names nothing the walk
#: can take: none there, a link the open refuses, or one the sidecar may not
#: read (``_DENIED_ERRNOS``). Any other error, such as EMFILE or EIO, is not
#: an empty file, and the walk counts the folder as one it couldn't read.
_IGNORE_FILE_EMPTY_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM})


# --- The answers and the refusals -------------------------------------------


class ProjectPageFile(BaseModel):
    """A file in a project's own Library folder that is one of the project's
    own pages, as the person handed it over at the Save."""

    path: str
    kind: ProjectNoteKind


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
    #: Each top-level file in the folder that is one of the project's own pages, which the person handed over at
    #: the Save, in ``PROJECT_NOTE_KINDS`` order (``_project_page_files``).
    project_page_files: list[ProjectPageFile] = Field(default_factory=list)
    #: The run over the folder that goes now, or the last one that ended in this sidecar: a Save, a Look or the
    #: start listing (``library_folder_runs``). None before the first.
    run: LibraryFolderRun | None = None


class ProjectLibraryFolderListing(ProjectLibraryFolder):
    """A Save's or a listing's answer: the setting, how many files the listing
    added as pages, and what it left out for a reason the person can see to.
    A listing of a folder over a limit lists nothing and leaves out nothing
    else, so both counts are 0 and ``skipped_files`` is empty beside
    ``over_limit``."""

    listed: int
    #: Markdown and image files the listing found but could not list: a Markdown file over the size limit, a name
    #: Cowork refuses, one it could not read, or an image past ``LIBRARY_FOLDER_IMAGE_LIMIT``. The exact count,
    #: however many ``skipped_files`` names.
    unlisted_files: int = 0
    #: Folders below the Library folder that the listing could not open or read, whose files it left out.
    unread_folders: int = 0
    #: The files ``unlisted_files`` counts, each with its reason, sorted by path, the images past
    #: ``LIBRARY_FOLDER_IMAGE_LIMIT`` after every other file: the first ``LIBRARY_SKIPPED_FILES_LIMIT`` of them.
    skipped_files: list[SkippedFile] = Field(default_factory=list)


class LibraryFolderListed(NamedTuple):
    """What one listing did, as ``ProjectLibraryFolderListing`` answers it."""

    listed: int = 0
    unlisted_files: int = 0
    unread_folders: int = 0
    skipped_files: tuple[SkippedFile, ...] = ()


#: A file's sha256, as a Save's plan names it.
_SHA256 = r"^[0-9a-f]{64}$"


class ProjectPageHandOver(BaseModel):
    """One top-level file the person hands over at Save as one of the
    project's own pages, as the Save's plan offered it."""

    model_config = ConfigDict(extra="forbid")

    #: The file's path as the plan named it: a top-level README.md, context.md, state.md or log.md, in any ASCII case.
    path: str = Field(max_length=16)
    #: The sha256 of the file's bytes as the plan read them; the Save takes the file only while it still holds them.
    sha256: str = Field(pattern=_SHA256)

    @field_validator("path")
    @classmethod
    def _a_project_page_name(cls, path: str) -> str:
        if path.lower() not in _PROJECT_PAGE_FILES:
            raise ValueError("a hand-over names a top-level README.md, context.md, state.md or log.md")
        return path

    @property
    def kind(self) -> ProjectNoteKind:
        return _PROJECT_PAGE_FILES[self.path.lower()]


class ProjectLibraryFolderSave(BaseModel):
    """A Save's body: the folder the user picked, and the top-level files of
    it they hand over as the project's own pages."""

    model_config = ConfigDict(extra="forbid")

    #: The picked folder's absolute path.
    folder: str = Field(max_length=4096)
    #: The files the person makes the project's own pages, at most one of each kind. Every other file lists as an
    #: ordinary page, and Factory makes its own page of each kind nobody handed over.
    hand_over: list[ProjectPageHandOver] = Field(default_factory=list, max_length=len(PROJECT_NOTE_KINDS))

    @model_validator(mode="after")
    def _one_file_per_kind(self) -> "ProjectLibraryFolderSave":
        kinds = [handed.kind for handed in self.hand_over]
        if len(set(kinds)) != len(kinds):
            raise ValueError("a Save hands over at most one file of each kind")
        return self


class ProjectLibraryFolderPlanRequest(BaseModel):
    """A plan's body: the folder the user picked, as a Save would send it."""

    model_config = ConfigDict(extra="forbid")

    #: The picked folder's absolute path.
    folder: str = Field(max_length=4096)


class ProjectPageFileOffer(BaseModel):
    """A top-level file a Save may hand over as one of the project's own
    pages, as the Save's plan found it."""

    path: str
    kind: ProjectNoteKind
    #: Whether the file holds any character other than whitespace (``holds_text``).
    holds_text: bool
    #: The sha256 of the bytes the plan read, which a hand-over sends back.
    sha256: str
    #: Whether the Save may take the file: the project has no page of the kind, or only Factory's template of it
    #: that nobody has written (``untouched_project_page``), which the hand-over replaces.
    may_take: bool
    #: The path of the project's page of the kind that stays when ``may_take`` is false, else None.
    project_page_path: str | None = None


class ProjectLibraryFolderPlan(BaseModel):
    """What a Save of a picked folder would take as the project's own pages,
    as the plan route answers it, before the Save writes anything."""

    #: One offer per kind, in ``PROJECT_NOTE_KINDS`` order. Empty for the folder the project already has.
    project_page_files: list[ProjectPageFileOffer]


#: The refusals whose detail names, as ``project_name``, the project whose folder overlaps the picked one; as
#: ``folder``, that folder as stored; as ``folder_kind``, what kind of folder it is (``LibraryFolderClashKind``); and
#: as ``this_project``, whether it is the saving project's own, in the served store.
LibraryFolderProjectRefusal = Literal["library_folder_project_folder", "library_folder_in_use"]
#: The refusals whose detail carries, as ``limit``, the limit the folder is over: ``LIBRARY_FOLDER_FILE_LIMIT`` for
#: ``library_folder_too_large`` and ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` for ``library_folder_too_many_entries``.
LibraryFolderLimitRefusal = Literal["library_folder_too_large", "library_folder_too_many_entries"]
#: The refusals whose detail names, as ``path``, a relative path in the folder: the file in the way for
#: ``library_folder_file_exists`` and ``library_folder_image_exists``, the page whose file can't be kept for
#: ``library_folder_page_file_unkept``, and the handed-over file that changed since the plan for
#: ``library_folder_project_pages_changed``.
LibraryFolderPathRefusal = Literal[
    "library_folder_file_exists", "library_folder_page_file_unkept", "library_folder_image_exists",
    "library_folder_project_pages_changed",
]
#: Every other refusal, whose detail is its code alone.
LibraryFolderPlainRefusal = Literal[
    "library_folder_not_found", "library_folder_link", "library_folder_data_folder", "library_folder_already_set",
    "library_folder_unreadable", "library_folder_unwritable", "library_folder_worktrees_folder",
    "library_folder_memory_folder", "library_folder_agent_config", "library_folder_images_read_only",
    "library_folder_images_link", "library_folder_images_not_a_folder", "library_folder_images_unreadable",
]


class _Refused(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LibraryFolderProjectRefused(_Refused):
    error: LibraryFolderProjectRefusal
    project_name: str
    folder: str
    folder_kind: LibraryFolderClashKind
    this_project: bool


class LibraryFolderLimitRefused(_Refused):
    error: LibraryFolderLimitRefusal
    limit: int


class LibraryFolderPathRefused(_Refused):
    error: LibraryFolderPathRefusal
    path: str


class LibraryFolderPlainRefused(_Refused):
    error: LibraryFolderPlainRefusal


#: A refused Save or listing, as a 409's ``detail``: its code, and the extras that code carries, which desktop
#: requires. Mirrored in cowork's src/shared/factory-contract.ts as a union keyed on ``error``.
LibraryFolderRefused = Annotated[
    LibraryFolderProjectRefused | LibraryFolderLimitRefused | LibraryFolderPathRefused | LibraryFolderPlainRefused,
    Field(discriminator="error"),
]
LIBRARY_FOLDER_REFUSED: TypeAdapter[LibraryFolderRefused] = TypeAdapter(LibraryFolderRefused)


class LibraryFolderError(Exception):
    """Why a Save or a listing was refused. A refusal leaves the project's
    Library folder setting as it was. A code given without the extra it
    carries, or with one it doesn't, raises ``ValidationError`` here, so a
    raise site that drops one fails its tests rather than answering a body
    desktop can't read (``LibraryFolderRefused``)."""

    def __init__(
        self, *, code: LibraryFolderRefusal, project_name: str | None = None, folder: str | None = None,
        folder_kind: LibraryFolderClashKind | None = None, this_project: bool | None = None, limit: int | None = None,
        path: str | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        extras = {
            "project_name": project_name, "folder": folder, "folder_kind": folder_kind, "this_project": this_project,
            "limit": limit, "path": path,
        }
        self.detail: LibraryFolderRefused = LIBRARY_FOLDER_REFUSED.validate_python(
            {"error": code, **{name: value for name, value in extras.items() if value is not None}},
        )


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


def real_folders_overlap(*, left: RealFolder, right: RealFolder) -> bool:
    """Whether two folders are one folder, or one holds the other, by the
    Library folder's rule (``RealFolder``). Both ways are asked, since a
    path's length tells nothing of its depth on disk when it is another path
    to a folder. A Project's extra folders compare by file identity alone
    (``project_extra_folders.folders_overlap``)."""
    return _within(folder=left, root=right) or _within(folder=right, root=left)


def overlaps_a_folder(*, folder: Path, folders: Iterable[Path]) -> bool:
    """Whether ``folder`` equals, sits inside or holds any of ``folders``, by
    the Library folder's rule (``real_folders_overlap``)."""
    real = real_folder(folder=folder)
    return any(real_folders_overlap(left=real, right=real_folder(folder=other)) for other in folders)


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
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        # A PostgreSQL store keeps its data on another machine: only its Library folder is here.
        return (library, *app_data_roots())
    return (database.expanduser().absolute().parent, library, *app_data_roots())


# --- The walk ----------------------------------------------------------------


@dataclass(frozen=True)
class FolderFile:
    """A Markdown or an image file a walk found, which a listing may add as a page."""

    #: Its path in the folder, ``/``-separated, in the spelling it has on disk.
    path: str
    #: Its last change, as its modification time gives it.
    changed_at: datetime
    #: Its stamp as the watcher takes it, from an lstat of its name: a page
    #: listed from the file keeps it, so the watcher's first look reads nothing.
    stamp: FileStamp

    @classmethod
    def from_stat(cls, *, path: str, info: os.stat_result) -> "FolderFile":
        return cls(path=path, changed_at=_file_time(ns=info.st_mtime_ns), stamp=FileStamp.from_stat(info=info))


@dataclass
class FolderWalk:
    """What a walk of a Library folder found."""

    #: The Markdown files a page may hold (``folder_page_location``), sorted by path.
    files: list[FolderFile] = field(default_factory=list)
    #: The image files a page may hold (``names_image_file``), in scan order. They count toward no Markdown
    #: number here, since a Save hands over, copies and refuses by its Markdown files alone.
    images: list[FolderFile] = field(default_factory=list)
    #: Every image file found, the ones past ``LIBRARY_FOLDER_IMAGE_LIMIT`` included.
    image_files: int = 0
    #: The path of each image the walk met past ``LIBRARY_FOLDER_IMAGE_LIMIT``. The scan's order picks them, so a
    #: listing tells the ones that have a page already from the ones it leaves out (``_new_files``).
    images_over_limit: list[str] = field(default_factory=list)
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
    #: Markdown and image files counted that no page can hold: a name a page's path
    #: can't take (``name``), or one whose modification time can't be read
    #: (``unreadable``).
    skipped: list[SkippedFile] = field(default_factory=list)
    #: Folders on another volume than the Library folder's, which the walk
    #: leaves out (``_Walker._enters``).
    other_volume_folders: int = 0
    #: The path of each Markdown and image file the folder's ignore files name, which
    #: the walk neither counts nor lists (``_ignored``).
    ignored_files: list[str] = field(default_factory=list)
    #: The path of each folder the folder's ignore files name, which the walk
    #: never enters, so nothing below it counts or lists.
    ignored_folders: list[str] = field(default_factory=list)
    #: Whether a set stop ended the walk before it visited every entry.
    stopped: bool = False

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
#: What writing a file on a volume that is full or over the user's quota answers.
_FULL_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT})
#: What writing in a folder Cowork may not write answers: ``_DENIED_ERRNOS``,
#: EROFS for a folder on a read-only volume, and ``_FULL_ERRNOS``.
_UNWRITABLE_ERRNOS = _DENIED_ERRNOS | {errno.EROFS} | _FULL_ERRNOS


def _folder_refusal(*, error: OSError, writing: bool) -> "LibraryFolderError | None":
    """The refusal an error opening, reading or (with ``writing``) writing
    in a Library folder gives: ``library_folder_link`` for a link,
    ``library_folder_not_found`` for a folder that isn't there or isn't a
    folder, ``library_folder_unreadable`` for one the sidecar may not read,
    and ``library_folder_unwritable`` for a write in one it may not write or
    on a volume that is full or over the user's quota
    (``_UNWRITABLE_ERRNOS``). None for any other error, which raises."""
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


def _skipped(*, path: str, reason: LibrarySkipReason) -> SkippedFile:
    """A skipped file, its path shown as valid Unicode: a name that isn't
    valid UTF-8 on disk comes from the folder's listing with lone
    surrogates, which no answer can encode, so each of its bytes shows as
    U+FFFD."""
    return SkippedFile(path=os.fsencode(path).decode("utf-8", errors="replace"), reason=reason)


def walk_skips_folder(*, name: str) -> bool:
    """Whether a walk of a Library folder leaves out a folder named ``name``
    and everything below it: a name that starts with ``.``, such as ``.git``
    and a volume's ``.Trashes``, ``node_modules`` (``_SKIPPED_FOLDER``), the
    folder Factory keeps worktrees in, in any case
    (``_WORKTREES_FOLDER_KEY``), and Windows' ``$RECYCLE.BIN`` and
    ``System Volume Information``, in any case
    (``_WINDOWS_VOLUME_FOLDER_KEYS``)."""
    if name.startswith(".") or name == _SKIPPED_FOLDER:
        return True
    key = path_key(path=name)
    return key == _WORKTREES_FOLDER_KEY or key in _WINDOWS_VOLUME_FOLDER_KEYS


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _file_time(*, ns: int) -> datetime:
    """A file's modification time, in nanoseconds since the epoch, as a time
    in UTC to the microsecond. It doesn't go through the platform's own
    conversion, which refuses a time before 1970 on Windows. A time before
    year 1 or after year 9999, which btrfs, ZFS, tmpfs and ntfs3 can keep,
    becomes the earliest or the latest time a ``datetime`` holds."""
    try:
        return _EPOCH + timedelta(microseconds=ns // 1000)
    except OverflowError:
        return (datetime.min if ns < 0 else datetime.max).replace(tzinfo=UTC)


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


class _IgnoreLevel(NamedTuple):
    """The patterns of one folder's ignore files (``IGNORE_FILE_NAMES``),
    which match paths relative to that folder."""

    #: How many folders below the Library folder the ignore files sit.
    depth: int
    #: The patterns in the order the files give them, each as pathspec
    #: compiles it for ``GitIgnoreSpec``: ``include`` is False for a ``!``
    #: pattern.
    patterns: tuple[GitIgnoreSpecPattern, ...]


def _wildcards(*, line: str) -> int:
    """How many wildcards a pattern line holds, as pathspec compiles them:
    a ``**`` part is one, and every other ``*`` is one each, since pathspec
    compiles ``a**b`` to two. An escaped ``\\*`` counts too, which only
    ever counts more."""
    return sum(1 if part == "**" else part.count("*") for part in line.split("/"))


def _ignore_patterns(*, lines: Iterable[str]) -> tuple[GitIgnoreSpecPattern, ...]:
    """The patterns of ``lines``, one per line, without blank lines and
    comments. A line git can't read as a pattern, such as a lone ``!`` or a
    range from a higher character to a lower one such as ``[z-a]``, is left
    out, as git leaves it out, and the other lines still count. A line with
    more than ``_IGNORE_PATTERN_MAX_WILDCARDS`` wildcards is left out too.

    A pattern that ends with ``/**/`` names every folder below the folder
    before it, but pathspec also names that folder itself, so it is read as
    the same pattern ending with ``/**/*/``, which names exactly the folders
    below, as git does. Unescaped spaces at a line's end, which git drops,
    don't hide that ending."""
    patterns = []
    for line in lines:
        if _wildcards(line=line) > _IGNORE_PATTERN_MAX_WILDCARDS:
            continue
        trimmed = line.rstrip(" ")
        if trimmed.endswith("/**/"):
            line = f"{trimmed}*/"
        try:
            pattern = GitIgnoreSpecPattern(line)
        except (ValueError, re.error):
            continue
        if pattern.include is not None:
            patterns.append(pattern)
    return tuple(patterns)


def _ignore_lines(*, pinned: PinnedDir, name: str) -> list[str]:
    """The lines of the ignore file ``name`` in ``pinned``, opened following
    no link. A link, anything but a regular file, a file over
    ``_IGNORE_FILE_MAX_BYTES``, and one the sidecar may not open or read
    (``_IGNORE_FILE_EMPTY_ERRNOS``) count as empty, so the walk leaves
    nothing out for them. Any other error raises, so a passing failure such
    as EMFILE never lists what the file names. A UTF-8 byte order mark at
    the start is dropped, as git drops it."""
    try:
        # On Windows the open follows a link, so the lstat refuses one there.
        if not stat.S_ISREG(dir_lstat(pinned, name).st_mode):
            return []
        fd = dir_open(pinned, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _IGNORE_FILE_MAX_BYTES:
                return []
            body = b"".join(read_bounded(fd, info.st_size))
        finally:
            os.close(fd)
    except FileNotFoundError:
        return []
    except OSError as error:
        if error.errno not in _IGNORE_FILE_EMPTY_ERRNOS:
            raise
        logger.debug(
            "Read an unreadable ignore file in a Library folder as empty",
            extra={"error_class": type(error).__name__},
        )
        return []
    return body.decode("utf-8-sig", errors="replace").splitlines()


def _names_itself(*, pattern: GitIgnoreSpecPattern, path: str, folder: bool) -> bool:
    """Whether ``pattern`` names the entry at ``path`` itself, as git reads
    it, and not only a folder above it. pathspec compiles a pattern to match
    a whole path, so a match also counts each path below a folder the
    pattern names, and marks where that folder ends with the ``_DIR_MARK``
    group. A folder's path is matched with a ``/`` after it, so a pattern
    that ends with ``/`` names only a folder: the pattern names the folder
    when that mark is the folder's own ``/``. A match with no mark names the
    entry, as ``docs/**`` names everything below ``docs``, unless it ends on
    the folder's own ``/``, as ``docs/**`` matches ``docs/``, which git
    never reads as ``docs`` itself. The search goes on past a mark on an
    earlier ``/``, for ``**/``, which names every folder."""
    subject = f"{path}/" if folder else path
    match = pattern.regex.search(subject)
    while match is not None:
        if match.groupdict().get(_DIR_MARK) is None:
            return not (folder and match.end() == len(subject))
        if folder and match.end() == len(subject):
            return True
        match = pattern.regex.search(subject, match.start() + 1)
    return False


def _ignored(*, levels: tuple[_IgnoreLevel, ...], parts: tuple[str, ...], name: str, folder: bool) -> bool:
    """Whether the ignore files of ``levels``, those of each folder from the
    Library folder down to the one at ``parts``, name the entry ``name``
    there, by git's rules: the deepest folder whose patterns name the entry
    decides, and among one folder's patterns the last one that names it
    does, so a ``!`` pattern brings the entry back (``_names_itself``). A
    file below a folder the patterns name can't come back, since the walk
    never enters that folder."""
    for level in reversed(levels):
        relative = "/".join((*parts[level.depth:], name))
        for pattern in reversed(level.patterns):
            if _names_itself(pattern=pattern, path=relative, folder=folder):
                return bool(pattern.include)
    return False


class _Walker:
    """One walk of a Library folder, which follows no link and opens no
    file but the ignore files (``IGNORE_FILE_NAMES``)."""

    def __init__(
        self, *, folder: Path, device: int, managed: _FolderId | None, stop: threading.Event | None,
        found: FolderWalk | None = None,
    ) -> None:
        self.folder = folder
        #: The device number of the Library folder's volume, where its Save learned how names compare.
        self.device = device
        #: The operator's managed folder, which the walk never enters wherever it meets it.
        self.managed = managed
        #: Set at shutdown, which ends the walk at its next entry or folder.
        self.stop = stop
        #: What the walk found, which a run's GET reads while the walk counts.
        self.found = FolderWalk() if found is None else found

    def _stopped(self) -> bool:
        """Whether a set stop ends the walk, which the walk then records."""
        if self.stop is not None and self.stop.is_set():
            self.found.stopped = True
        return self.found.stopped

    def _enters(self, *, pinned: PinnedDir, name: str) -> bool:
        """Whether the walk enters the folder ``name`` in ``pinned``: one on
        the Library folder's own volume, whose rule (``NameFolding``) the
        folder's Save learned, that isn't the operator's managed folder on
        disk, by any path. A folder on another volume mounted below the
        Library folder, such as a network share or a disk image, is left out
        and counted, so every listed file sits on the volume its key's rule
        came from. The ids come from an lstat of the name, not from the
        scanned entry: on Windows, an entry's stat comes from the folder's
        listing, which reports ``st_dev`` and ``st_ino`` as 0."""
        info = dir_lstat(pinned, name)
        if info.st_dev != self.device:
            self.found.other_volume_folders += 1
            return False
        return self.managed is None or _FolderId(device=info.st_dev, inode=info.st_ino) != self.managed

    def walk(self, *, pinned: PinnedDir, parts: tuple[str, ...], levels: tuple[_IgnoreLevel, ...] = ()) -> None:
        folders: list[str] = []
        try:
            # An ignore file the walk can't read for a reason other than
            # ``_IGNORE_FILE_EMPTY_ERRNOS`` keeps its folder out, as an
            # unreadable folder is, rather than listing what it names.
            patterns = _ignore_patterns(
                lines=[line for name in IGNORE_FILE_NAMES for line in _ignore_lines(pinned=pinned, name=name)],
            )
            if patterns:
                levels = (*levels, _IgnoreLevel(depth=len(parts), patterns=patterns))
            with dir_scandir(pinned) as scan:
                for entry in scan:
                    try:
                        go_on = self._visit(pinned=pinned, entry=entry, parts=parts, levels=levels, folders=folders)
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
            if self._stopped():
                return
            try:
                child = open_pinned_child(pinned, name)
            except OSError:
                # Gone, swapped for a link, or unreadable since the scan.
                self.found.unread_folders += 1
                continue
            try:
                self.walk(pinned=child, parts=(*parts, name), levels=levels)
            finally:
                child.close()
            if self.found.over_limit is not None or self.found.stopped:
                return

    def _visit(
        self, *, pinned: PinnedDir, entry: os.DirEntry[str], parts: tuple[str, ...],
        levels: tuple[_IgnoreLevel, ...], folders: list[str],
    ) -> bool:
        """Count one entry, and keep a folder to enter or a Markdown or an
        image file to list, unless the ignore files of ``levels`` name it
        (``_ignored``), which the walk records. An image past
        ``LIBRARY_FOLDER_IMAGE_LIMIT`` is recorded and the walk goes on.
        False once the walk is over a limit of its own or a set stop ends
        it."""
        found = self.found
        if self._stopped():
            return False
        found.entries += 1
        if found.entries > LIBRARY_FOLDER_WALK_ENTRY_LIMIT:
            return False
        name = entry.name
        if name.startswith(".") or entry.is_symlink() or entry.is_junction():
            return True
        path = "/".join((*parts, name))
        if entry.is_dir(follow_symlinks=False):
            # A file below this folder needs one part more.
            if walk_skips_folder(name=name) or len(parts) + 2 > MAX_PATH_PARTS or not _listable_name(name=name):
                return True
            if _ignored(levels=levels, parts=parts, name=name, folder=True):
                found.ignored_folders.append(path)
            elif self._enters(pinned=pinned, name=name):
                folders.append(name)
            return True
        image = names_image_file(path=name)
        if not (image or name.lower().endswith(".md")) or not entry.is_file(follow_symlinks=False):
            return True
        if _ignored(levels=levels, parts=parts, name=name, folder=False):
            found.ignored_files.append(path)
            return True
        if image:
            found.image_files += 1
            if found.image_files > LIBRARY_FOLDER_IMAGE_LIMIT:
                found.images_over_limit.append(path)
                return True
        else:
            found.markdown_files += 1
            if found.markdown_files > LIBRARY_FOLDER_FILE_LIMIT:
                return False
            found.keys.add(path_key(path=path))
        if not _listable_name(name=name):
            found.skipped.append(_skipped(path=path, reason="name"))
            return True
        try:
            folder_page_location(folder=self.folder, path=path)
        except PageLocationError:
            found.skipped.append(_skipped(path=path, reason="name"))
            return True
        try:
            # An lstat of the name, as the watcher stamps a file (``child_stamp``), not the scanned entry, whose stat
            # on Windows comes from the folder's listing with ``st_dev`` and ``st_ino`` as 0.
            info = dir_lstat(pinned, name)
        except OSError:
            found.skipped.append(_skipped(path=path, reason="unreadable"))
            return True
        (found.images if image else found.files).append(FolderFile.from_stat(path=path, info=info))
        return True


def walk_library_folder(
    *, folder: Path, stop: threading.Event | None = None, found: FolderWalk | None = None,
) -> FolderWalk:
    """Every Markdown file and every image file (``names_image_file``) in
    ``folder`` that a page may hold, without opening one but the folder's
    ignore files.

    The walk opens ``folder`` and each folder below it following no link
    (``_page_folder``), and skips every link and junction, file or folder,
    every name that starts with ``.``, each folder named exactly
    ``node_modules``, each folder named ``_cowork-factory`` in any case,
    where Factory keeps worktrees, and Windows' ``$RECYCLE.BIN`` and
    ``System Volume Information`` (``walk_skips_folder``), each folder on
    another volume than ``folder``'s, such as a share or a disk image
    mounted below it (``_Walker._enters``), the operator's managed folder
    (``COWORK_MANAGED_DIR``) wherever it meets it, as its volume tells it
    apart (``_managed_folder_id``), every file whose name ends neither with
    ``.md`` in any case nor as an image's does, and every path
    ``folder_page_location`` refuses.
    It also leaves out each Markdown file, image file and folder that the
    ``.gitignore`` and ``.coworkignore`` files of ``folder`` and of the
    folders below it name, by git's rules (``_ignored``), and records each
    one's path (``FolderWalk.ignored_files`` and
    ``FolderWalk.ignored_folders``). It reads each folder's ignore files
    before it lists that folder, following no link, and never enters a
    folder they name. It reads no ``.git/info/exclude``, no global excludes
    file and no git setting, and runs no git, so its patterns match names
    in the case they have, whatever ``core.ignorecase`` says. Each file's
    date is its modification time (``_file_time``). A Save
    refuses a folder that is, sits
    inside or holds the managed folder, but ``COWORK_MANAGED_DIR`` can name a
    folder inside a saved one later. From then on the walk keeps that folder
    out, so a listing after it is named never adds its files as pages. A page
    that a listing made from a file there before stays a ``source`` page.
    When ``COWORK_MANAGED_DIR`` later names ``folder`` itself or a folder
    that holds it, the walk starts in the managed folder and meets none to
    keep out, so the operator's files there list as pages too. No agent
    writes a page that a listing made but the project's current coordinator,
    and it only a top-level context.md, state.md or log.md that is the
    project's Context, State or Log (``_write_project_page``), which is never
    a file the managed folder's rules and skills are read from
    (``memory/rules.md``, ``memory/lessons.md`` and
    ``skills/<name>/SKILL.md``); ``write_page`` refuses every other with
    ``not_your_page``. The walk counts each Markdown file it doesn't skip
    as a link, a hidden name or a name the ignore files give, those under a
    name a page can't hold included, and stops once it has counted
    ``LIBRARY_FOLDER_FILE_LIMIT`` + 1 or visited more than
    ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` entries
    (``FolderWalk.over_limit``). It counts a file under a name a
    page can't hold, or whose modification time it can't read, among
    ``skipped``. The walk takes image stamps in scan order up to
    ``LIBRARY_FOLDER_IMAGE_LIMIT``, then keeps only the later images' paths
    (``FolderWalk.images_over_limit``) and goes on for Markdown files.
    ``_new_files`` decides which new images fit. A set
    ``stop`` ends the walk at its next entry or
    folder (``FolderWalk.stopped``). ``found`` is an empty record the walk
    fills as it goes, so a run's GET can count the files found so far.

    Raises ``LibraryFolderError`` ``library_folder_not_found`` when the
    folder isn't there or isn't a folder, ``library_folder_link`` when it is
    a link, and ``library_folder_unreadable`` when the sidecar may not open
    or read it (``_folder_refusal``). Any other error opening or reading the
    folder itself or its ignore files raises; a folder below it that can't
    be read, or whose ignore files can't be read for a reason other than
    ``_IGNORE_FILE_EMPTY_ERRNOS``, is left out and counted.
    """
    managed = _managed_folder_id()
    try:
        with _page_folder(folder=_own_folder(folder=folder), create=False) as pinned:
            info = os.fstat(pinned.fd) if pinned.fd is not None else pinned.path.lstat()
            walker = _Walker(folder=folder, device=info.st_dev, managed=managed, stop=stop, found=found)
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


def front_matter_end(*, lines: list[str]) -> int:
    """The index of the first line after a leading YAML front matter block,
    which opens with ``---`` on the first line and closes at the next ``---``
    or ``...``. 0 when the file has none, or one that never closes."""
    if not lines or lines[0].rstrip() != "---":
        return 0
    for index in range(1, len(lines)):
        if lines[index].rstrip() in ("---", "..."):
            return index + 1
    return 0


def _text_lines(*, lines: list[str]) -> Iterator[int]:
    """The index of each line of a page outside a leading YAML front matter
    block (``front_matter_end``) and outside fenced code blocks and their
    fence lines."""
    fence: str | None = None
    for index in range(front_matter_end(lines=lines), len(lines)):
        line = lines[index]
        if fence is not None:
            if _closes(line, fence):
                fence = None
            continue
        marker = _fence_marker(line)
        if marker is not None:
            fence = marker
            continue
        yield index


def title_line(*, lines: list[str]) -> int | None:
    """The index of a page's title line: its first level-one heading that matches
    ``_TITLE_OPENING``, outside a leading YAML front matter block (``front_matter_end``)
    and outside fenced code blocks. None when it has none."""
    return next((index for index in _text_lines(lines=lines) if _TITLE_OPENING.match(lines[index])), None)


def heading_line(*, lines: list[str], heading: str) -> int | None:
    """Find a findings section or the project's exact log heading outside examples."""
    if heading.startswith("## "):
        return next((index for index, name in section_headings(lines=lines) if name == heading), None)
    return next((index for index in _text_lines(lines=lines) if lines[index] == heading), None)


def _normalized_title(*, title: str) -> str | None:
    try:
        return normalize_source_title(title=title[:LIBRARY_MAX_TITLE_CHARS])
    except (SourceTitleInvalid, UnicodeEncodeError):
        return None


def markdown_title(*, markdown: str, name: str) -> str:
    """A listed file's title: its title line (``title_line``) without the
    heading's opening (``_TITLE_OPENING``), its closing ``#`` run and the
    whitespace around it; else the file's name without its ``.md``. The
    title is one line with no hidden characters (``normalize_source_title``),
    cut to ``LIBRARY_MAX_TITLE_CHARS``."""
    lines = page_lines(markdown.removeprefix("﻿"))
    index = title_line(lines=lines)
    opening = None if index is None else _TITLE_OPENING.match(lines[index])
    if opening is not None:
        heading = _normalized_title(title=_CLOSING_HASHES.sub("", opening.string[opening.end():].strip()))
        if heading is not None:
            return heading
    return _normalized_title(title=name[:-len(".md")]) or _normalized_title(title=name) or name


def holds_text(*, body: bytes) -> bool:
    """Whether a file holds text a hand-over would give to Factory's writers:
    any character other than whitespace once a leading byte order mark is
    left out. Front matter counts, since a Context or State save replaces
    it. Bytes that aren't UTF-8 count too, though no page keeps them."""
    return bool(body.removeprefix(b"\xef\xbb\xbf").decode("utf-8", errors="replace").strip())


def _project_page_candidates(*, walk: "FolderWalk") -> list[FolderFile]:
    """The top-level files a Save may hand over as the project's own pages:
    a README.md, context.md, state.md or log.md in any ASCII case, no other
    spelling, such as a long s for the s of ``state.md``, and at most one
    file of each kind. Where the folder holds the name in more than one case,
    the spelling ``_PROJECT_PAGE_SPELLINGS`` names is the one, else the first
    in the walk's order. In ``PROJECT_NOTE_KINDS`` order."""
    found: dict[ProjectNoteKind, FolderFile] = {}
    for file in walk.files:
        kind = _PROJECT_PAGE_FILES.get(file.path.lower())
        if kind is None:
            continue
        if kind not in found or (file.path in _PROJECT_PAGE_SPELLINGS and found[kind].path not in _PROJECT_PAGE_SPELLINGS):
            found[kind] = file
    return [found[kind] for kind in PROJECT_NOTE_KINDS if kind in found]


# --- The setting -------------------------------------------------------------


def _project(*, session: Session, project_id: UUID) -> Project:
    project = session.get(Project, project_id)
    if project is None:
        raise LibraryFolderProjectNotFound(str(project_id))
    return project


def _project_page_files(*, session: Session, project_id: UUID) -> list[ProjectPageFile]:
    """Each of the project's own pages whose file is one the person handed
    over from the folder (``made_by_a_listing``), rather than a page Cowork
    made, in ``PROJECT_NOTE_KINDS`` order. A page an older build's listing
    took from a top-level file counts the same."""
    pages = session.exec(select(LibraryPageRow).where(
        LibraryPageRow.project_id == str(project_id), col(LibraryPageRow.kind).in_(PROJECT_NOTE_KINDS),
        LibraryPageRow.file_origin == "folder",
    )).all()
    taken = {page.kind: page.path for page in pages if made_by_a_listing(page=page)}
    return [ProjectPageFile(path=taken[kind], kind=kind) for kind in PROJECT_NOTE_KINDS if kind in taken]


def _answer(*, session: Session, project_id: UUID) -> ProjectLibraryFolder:
    row = session.get(FactoryProjectLibraryFolder, project_id)
    if row is None:
        return ProjectLibraryFolder(
            project_id=str(project_id), folder=None, saved_at=None, listed_at=None, over_limit_at=None,
            over_limit=None,
        )
    return ProjectLibraryFolder(
        project_id=str(project_id), folder=row.folder, saved_at=row.saved_at, listed_at=row.listed_at,
        over_limit_at=row.over_limit_at, over_limit=row.over_limit,
        project_page_files=_project_page_files(session=session, project_id=project_id),
    )


def read_library_folder(*, db_uri: str, project_id: UUID) -> ProjectLibraryFolder:
    """The project's Library folder setting, with its run in this sidecar
    (``library_folder_run``). Raises ``LibraryFolderProjectNotFound`` for an
    unknown project."""
    with read_transaction(db_uri=db_uri) as session:
        _project(session=session, project_id=project_id)
        answer = _answer(session=session, project_id=project_id)
    return answer.model_copy(update={"run": library_folder_run(db_uri=db_uri, project_id=str(project_id))})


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


def _names_folder(*, picked: str, folder: Path) -> bool:
    """Whether the path the user picked names ``folder``, compared as the
    overlaps compare folders (``same_folder``), with no check of the picked
    path's own entry: a link to ``folder`` names it too. A path that isn't
    absolute, names ``..`` or holds a NUL names no folder, as
    ``_picked_folder`` finds no folder for it."""
    path = Path(picked)
    if "\0" in picked or not path.is_absolute() or ".." in path.parts:
        return False
    checked = os.path.normpath(path)
    # This check never fails: the normalized path is the path itself, which
    # always starts with its own anchor. CodeQL counts a prefix check on a
    # normalized path as the guard for a path the user sent, as in
    # ``_picked_folder``, so it is here for CodeQL alone.
    if not checked.startswith(path.anchor):
        return False
    return same_folder(left=real_folder(folder=Path(checked)), right=real_folder(folder=folder))


def _saved_setting(*, session: Session, project_id: UUID, picked: str) -> ProjectLibraryFolder | None:
    """The project's setting when ``picked`` names the Library folder it
    already has (``_names_folder``), so another spelling of the same folder
    counts while the volume opens the two spellings as one folder. None
    while the project has no folder of its own. Refuses
    ``library_folder_already_set`` when it has another folder, which a Save
    can't change or clear, before any check of the picked path, so a pick
    that is gone, is a link or isn't a path at all hears that the project
    has its folder, rather than to pick another."""
    row = session.get(FactoryProjectLibraryFolder, project_id)
    if row is None:
        return None
    if not _names_folder(picked=picked, folder=Path(row.folder)):
        raise LibraryFolderError(code="library_folder_already_set")
    return _answer(session=session, project_id=project_id)


def _in_place_folders(*, session: Session, project_id: UUID | None) -> list[ProjectFolder]:
    """Each folder a project in this store has its agents work in in place,
    by project name: its own folder (``Project.path``), which Anton's chats
    get whole, and each folder it lists and each checkout with no remote
    (``in_place_folder``), as Factory reads them (``worktrees._ProjectFolders``).
    A checkout with a remote is left out, since Factory's agents work in
    worktrees of it, so a notes repository a project names may still be a
    Library folder. The Library's own code runs no git there, while Factory's
    worktree commands for that repository, such as ``git worktree add``,
    still run in its checkout.

    ``project_id``'s own folder is left out, so a project may keep its
    Library in its own Location (``None``, for a project not made yet,
    leaves none out): its agents' edits there list as outside
    versions, as they do in the project's own extra folders. A folder it
    lists still counts, since Factory's agents work there in place and the
    folder's own check refuses a Library folder from its side
    (``ProjectRepositoryService._refuse_a_library_folder``). Deleting a
    project removes only a folder Cowork made for it in the projects root
    (``ProjectService.delete_project``), and that root is one of Cowork's
    data folders (``private_stores``), which the data-folder refusal takes
    first, so no Library folder sits where a delete removes it."""
    projects = list(session.exec(select(Project).order_by(Project.name)))
    codes = ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE)).code_projects_for(projects)
    folders = []
    for project, code in zip(projects, codes, strict=True):
        listed: list[tuple[str, LibraryFolderClashKind]] = [
            (folder, in_place_kind(resource=resource)) for resource in code.resources
            if (folder := in_place_folder(resource=resource)) is not None
        ]
        own: tuple[tuple[str, LibraryFolderClashKind], ...] = (
            () if project.id == project_id else ((project.path, "location"),)
        )
        folders += [
            ProjectFolder(folder=Path(folder), project_name=display_label(project), kind=kind, project_id=project.id)
            for folder, kind in (*own, *listed)
        ]
    return folders


def _project_name(*, session: Session, project_id: UUID) -> str:
    """The name the project's window shows, or its id for a row whose project is gone."""
    project = session.get(Project, project_id)
    return display_label(project) if project is not None else str(project_id)


def _other_projects_extra_folders(*, session: Session, project_id: UUID | None) -> list[ProjectFolder]:
    """Each extra folder another project in this store lists, by that
    project's name: its agents read and write there unasked. This project's
    own extra folders are left out, since the person grants its agents a
    folder its own Library folder may be, hold or sit inside. With no
    ``project_id``, as for a project not yet created, every project's count."""
    statement = select(FactoryProjectExtraFolders)
    if project_id is not None:
        statement = statement.where(col(FactoryProjectExtraFolders.project_id) != project_id)
    rows = session.exec(statement)
    return [
        ProjectFolder(
            folder=Path(folder), project_name=_project_name(session=session, project_id=row.project_id), kind="extra",
            project_id=row.project_id,
        )
        for row in rows for folder in row.folders
    ]


def _library_folders(*, session: Session) -> list[ProjectFolder]:
    """Each project's own Library folder in this store, as saved, by project name."""
    rows = session.exec(select(FactoryProjectLibraryFolder).order_by(FactoryProjectLibraryFolder.folder))
    return [
        ProjectFolder(
            folder=Path(row.folder), project_name=_project_name(session=session, project_id=row.project_id),
            kind="library", project_id=row.project_id,
        )
        for row in rows
    ]


def _refuse_overlaps(
    *, session: Session, db_uri: str, project_id: UUID, folder: Path, others: OtherStoresFolders,
) -> None:
    """Refuse, in this order, a folder that equals or sits inside a folder
    Factory keeps worktrees in (``library_folder_worktrees_folder``); one
    that equals, sits inside or holds Cowork's data folder; one that holds a
    folder Factory keeps worktrees in (``library_folder_worktrees_folder``
    again); one that equals, sits inside or holds a folder a project's agents
    work in unasked (``library_folder_project_folder``); one that equals,
    sits inside or holds another project's Library folder, in this store or
    another store of this build (``library_folder_in_use``); one that equals,
    sits inside or holds a Claude Code memory folder stored in any store of
    this build, any owner's default or any project's own, or Claude Code's
    config folder, the sidecar's own or one a hosted tab of any store of this
    build ran with (``library_folder_memory_folder``); and one that equals,
    sits inside or holds another agent's or tool's config folder, or the
    operator's managed folder (``library_folder_agent_config``). ``others``
    holds the other stores' folders (``other_stores.other_stores_folders``),
    which the Save reads once, before its first transaction, since this
    store's lock doesn't guard them.

    An agent's worktree holds a repository's own Markdown files. This store's
    worktrees folders are ``all_worktree_roots``; any folder named
    ``_cowork-factory`` counts too, since another organization's store keeps
    its own worktrees setting. The original root sits in Cowork's data
    folder, so a folder in it hears of the worktrees, and a folder that holds
    both hears of the data folder.

    A project's agents work unasked in the folders it has them work in in
    place (``_in_place_folders``), this project's included, and in another
    project's extra folders, in this store and the other stores of this build.
    This project's own folder doesn't count, so a project may keep its
    Library in its own Location, as ``_in_place_folders`` says.
    The files they work on would list as this project's pages, as a
    worktree's would, and a page edit would rewrite a file in their work.
    This project's own extra folders are the person's own grant to its
    agents, so its Library folder may be, hold or sit inside one, as a
    Project's extra folders accept their project's own Library folder
    (``project_extra_folders``). A chat's working folder
    (``ConversationFolder``) counts as none of these either: the person picks
    it for one chat in their own window.

    Two projects on one Library folder would each list a shared file and keep
    its versions apart, so another project's Library folder counts in every
    store of this build, and the refusal names that project as its store's
    window shows it (``other_stores.OTHER_STORE_PROJECT`` where that store
    holds no name).

    Both refusals name the folder that clashed, as stored, and its kind
    (``LibraryFolderClashKind``), and say whether it is this project's own,
    which only a folder of this store's project can be: another store's
    project ids mean nothing here, and another project's Library folder is
    never this project's.

    Claude Code writes any Markdown file under its memory folder with no
    permission ask, and a listing adds each new file as a source page every
    agent in the project reads, so the two may never share a folder. A
    launch in any project takes that project's memory folder, else the
    default, so every stored one counts, and a tab another store of this
    build launched writes on the same disk (``other_stores``). While none is
    stored, or once a launch drops the stored one, Claude Code keeps each
    repository's memory in its config folder's ``projects`` folder, and it
    writes its own files elsewhere in that folder, so the whole config folder
    counts (``project_extra_folders.claude_config_folders``). A tab's login
    shell may name another config folder, which a shell changed since no
    longer names at the Save, and a relaunch runs with it again, so the config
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
    if any(real_folders_overlap(left=real, right=real_folder(folder=data)) for data in _data_folders(db_uri=db_uri)):
        raise LibraryFolderError(code="library_folder_data_folder")
    if any(real_folders_overlap(left=real, right=root) for root in worktrees):
        raise LibraryFolderError(code="library_folder_worktrees_folder")
    agents_work = [
        *_in_place_folders(session=session, project_id=project_id),
        *_other_projects_extra_folders(session=session, project_id=project_id),
        *others.project_folders, *others.extra_folders,
    ]
    for each in agents_work:
        if real_folders_overlap(left=real, right=real_folder(folder=each.folder)):
            raise LibraryFolderError(
                code="library_folder_project_folder", project_name=each.project_name, folder=str(each.folder),
                folder_kind=each.kind, this_project=each.project_id == project_id,
            )
    for each in (*_library_folders(session=session), *others.library_folders):
        if real_folders_overlap(left=real, right=real_folder(folder=each.folder)):
            raise LibraryFolderError(
                code="library_folder_in_use", project_name=each.project_name, folder=str(each.folder),
                folder_kind=each.kind, this_project=False,
            )
    profiles = session.exec(
        select(FactoryHostedTab.claude_config_dir).where(col(FactoryHostedTab.claude_config_dir).is_not(None))
    )
    memory_folders = [
        *(Path(path) for path in session.exec(select(MemoryFolderRow.path))),
        *others.memory_folders, *claude_config_folders(),
        *(Path(profile) for profile in profiles if profile is not None),
        *others.claude_profiles,
    ]
    if any(real_folders_overlap(left=real, right=real_folder(folder=memory)) for memory in memory_folders):
        raise LibraryFolderError(code="library_folder_memory_folder")
    managed = managed_folder()
    agent_configs = [*other_user_config_folders(), *([] if managed is None else [managed.root])]
    if any(real_folders_overlap(left=real, right=real_folder(folder=config)) for config in agent_configs):
        raise LibraryFolderError(code="library_folder_agent_config")


class _SaveCopy(NamedTuple):
    """What a Save's copy may add to the picked folder, read before its walk
    (``copy_pages_into_folder_in_transaction``)."""

    #: The path of each of the project's pages, the archived ones included, by its key.
    paths: dict[str, str]
    #: The name of each pasted image that a page's head links, which the copy puts in ``images/``.
    images: set[str]


def _save_copy(*, session: Session, project_id: UUID) -> _SaveCopy:
    pages = session.exec(select(LibraryPageRow).where(LibraryPageRow.project_id == str(project_id))).all()
    return _SaveCopy(
        paths={page.path_key: page.path for page in pages}, images=linked_pasted_images(session=session, pages=pages),
    )


def _copy_entries(*, folder: Path, copied: list[str], images: set[str]) -> int:
    """How many entries the Save's copy adds to ``folder``: the file of each
    page whose path ``copied`` holds, each folder on the way to one that
    isn't there (``_missing_folders``), and, while the project has a pasted
    image to copy, ``images/`` when it isn't there and each image of
    ``images`` it lacks. Each folder is opened following no link. A file, a
    link or a folder the sidecar may not open where a folder should be, and
    a path the folder can't hold, add no folder for a page, and count
    ``images/`` and every image as added, and the copy then refuses it by
    what is wrong with it."""
    made: set[LibraryFolder] = set()
    for path in copied:
        try:
            made.update(_missing_folders(folder=folder_page_location(folder=folder, path=path).folder))
        except (OSError, PageLocationError):
            continue
    added = len(copied) + len(made)
    if not images:
        return added
    target = _own_folder(folder=folder).below(PASTED_IMAGES_DIRNAME)
    try:
        missing = _missing_folders(folder=target)
        if missing:
            return added + len(missing) + len(images)
        with _page_folder(folder=target, create=False) as pinned:
            return added + sum(1 for name in images if not dir_exists(pinned, name))
    except OSError:
        return added + 1 + len(images)


def _refuse_too_large(*, folder: Path, walk: FolderWalk, copy: _SaveCopy) -> None:
    """Refuse ``library_folder_too_many_entries`` for a folder whose walk
    visited more than ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` entries, or whose
    entries come to more than that with what the Save's copy adds
    (``_copy_entries``), and ``library_folder_too_large`` for one whose
    Markdown files, with the earlier pages the copy adds, come to more than
    ``LIBRARY_FOLDER_FILE_LIMIT``. So the Save's own listing, and every
    listing after it, finds the folder under both limits. A page whose key
    the walk counted is in the folder already, and the copy adds nothing for
    it. A walk stops at whichever limit it passes first, and the refusal
    names that one. Were the copy to take the folder past both, the refusal
    names the entries, as ``FolderWalk.over_limit`` does."""
    if walk.over_entry_limit:
        raise LibraryFolderError(code="library_folder_too_many_entries", limit=LIBRARY_FOLDER_WALK_ENTRY_LIMIT)
    copied = [path for key, path in copy.paths.items() if key not in walk.keys]
    if walk.over_limit is None and (
        walk.entries + _copy_entries(folder=folder, copied=copied, images=copy.images) > LIBRARY_FOLDER_WALK_ENTRY_LIMIT
    ):
        raise LibraryFolderError(code="library_folder_too_many_entries", limit=LIBRARY_FOLDER_WALK_ENTRY_LIMIT)
    if walk.markdown_files + len(copied) > LIBRARY_FOLDER_FILE_LIMIT:
        raise LibraryFolderError(code="library_folder_too_large", limit=LIBRARY_FOLDER_FILE_LIMIT)


#: What the name of each file a write check makes starts with (``_write_check``).
_WRITE_CHECK_PREFIX = ".cowork-write-check-"
#: The whole name of a file a write check makes, its accented twin's
#: (``_volume_names``) included, in NFC.
_WRITE_CHECK_NAME = re.compile(re.escape(_WRITE_CHECK_PREFIX) + "[0-9a-f]{32}(?:-\u00e9)?")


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


#: What making a file answers on a volume that can't hold its name: EILSEQ for
#: a byte sequence the volume refuses, and EINVAL, as Linux's vfat answers a
#: character its character set lacks.
_REFUSED_NAME_ERRNOS = frozenset({errno.EILSEQ, errno.EINVAL})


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
    while it folds ASCII's. A volume that refuses the accented name
    (``_REFUSED_NAME_ERRNOS``) holds no name with an accent or in NFD, so its
    rule folds normalization, which no name it holds can tell apart, and case
    as its ASCII name answers. Any other error making that file, such as a
    full volume or a quota, raises, since it tells nothing of the names."""
    case = _opens(pinned=pinned, name=name.upper())
    accented = unicodedata.normalize("NFC", f"{name}-\u00e9")
    try:
        os.close(dir_open(pinned, accented, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600))
    except OSError as error:
        if error.errno not in _REFUSED_NAME_ERRNOS:
            raise
        return NameFolding(case=case)
    try:
        case = case and _opens(pinned=pinned, name=accented.upper())
        normalization = _opens(pinned=pinned, name=unicodedata.normalize("NFD", accented))
    finally:
        dir_unlink(pinned, accented)
    return NameFolding(case=case, normalization=normalization)


def _write_check(*, folder: Path) -> NameFolding:
    """Refuse ``library_folder_unwritable`` for a folder Cowork may not add a
    file to, such as a read-only folder, one on a read-only volume or one on
    a full volume, since every page Cowork makes for the project is written
    there, and answer how the folder's volume compares names
    (``_volume_names``). The check makes an empty file with a hidden name in
    the folder (``_WRITE_CHECK_NAME``), opened following no link, and
    removes it at once."""
    name = f"{_WRITE_CHECK_PREFIX}{uuid4().hex}"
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


def _refused_path(error: LibraryError) -> str:
    """The relative path a copy's refusal names (``LibraryFolderPathRefused``). Each raise in the copy
    (``copy_pages_into_folder_in_transaction``) passes it; one that doesn't raises ``TypeError`` rather than
    naming a file "None"."""
    path = error.details.get("path")
    if not isinstance(path, str):
        raise TypeError(f"{error.code} names no path") from error
    return path


class _CopyRefusal(NamedTuple):
    """A refusal of ``copy_pages_into_folder_in_transaction`` that a Save answers under the same code."""

    code: LibraryFolderRefusal
    #: Whether the refusal names the path in the way, or the page's path, as ``path``.
    names_path: bool = False


#: Each refusal a Save's copy answers, by its code.
_COPY_REFUSALS: dict[str, _CopyRefusal] = {refusal.code: refusal for refusal in (
    _CopyRefusal(code="library_folder_file_exists", names_path=True),
    _CopyRefusal(code="library_folder_page_file_unkept", names_path=True),
    _CopyRefusal(code="library_folder_image_exists", names_path=True),
    _CopyRefusal(code="library_folder_images_read_only"),
    _CopyRefusal(code="library_folder_images_link"),
    _CopyRefusal(code="library_folder_images_not_a_folder"),
    _CopyRefusal(code="library_folder_images_unreadable"),
)}


class _CheckedPick(NamedTuple):
    """A picked folder that passed a Save's checks before its write."""

    folder: Path
    others: OtherStoresFolders
    to_copy: _SaveCopy
    walk: FolderWalk


def _check_pick(
    *, db_uri: str, project_id: UUID, picked: str, found: FolderWalk | None = None,
) -> ProjectLibraryFolder | _CheckedPick:
    """A Save's checks before its write, which its plan runs too, so the plan
    refuses what the Save would, in the same order: the setting
    (``_saved_setting``), the picked folder (``_picked_folder``), the
    overlaps (``_refuse_overlaps``), then the walk, with no lock held, and
    the size limits (``_refuse_too_large``). Answers the project's setting
    when ``picked`` names the folder it already has. The walk fills
    ``found`` as it goes (``walk_library_folder``)."""
    with read_transaction(db_uri=db_uri) as session:
        _project(session=session, project_id=project_id)
        saved = _saved_setting(session=session, project_id=project_id, picked=picked)
        if saved is not None:
            return saved
        folder = _picked_folder(picked=picked)
        others = other_stores_folders(db_uri=db_uri)
        _refuse_overlaps(session=session, db_uri=db_uri, project_id=project_id, folder=folder, others=others)
        to_copy = _save_copy(session=session, project_id=project_id)
    walk = walk_library_folder(folder=folder, found=found)
    _refuse_too_large(folder=folder, walk=walk, copy=to_copy)
    return _CheckedPick(folder=folder, others=others, to_copy=to_copy, walk=walk)


class _ReadCandidate(NamedTuple):
    """A top-level file a Save may hand over, as one read found it."""

    file: FolderFile
    kind: ProjectNoteKind
    body: bytes
    changed_at: datetime
    sha256: str


def _read_candidate(*, folder: Path, file: FolderFile) -> _ReadCandidate | None:
    """``file``'s bytes, read following no link as a page's first read reads
    them (``_page_snapshot``), or None for a file no page could keep: gone, a
    link, over the size limit, not valid UTF-8, or one the sidecar can't
    read."""
    try:
        snapshot = _page_snapshot(location=folder_page_location(folder=folder, path=file.path))
    except (OSError, PageLocationError):
        return None
    if snapshot is None or not isinstance(snapshot.body, bytes) or not _is_text(body=snapshot.body):
        return None
    return _ReadCandidate(
        file=file, kind=_PROJECT_PAGE_FILES[file.path.lower()], body=snapshot.body,
        changed_at=file.changed_at if snapshot.modified_ns is None else _file_time(ns=snapshot.modified_ns),
        sha256=hashlib.sha256(snapshot.body).hexdigest(),
    )


def _held_page(*, session: Session, project_id: UUID, kind: ProjectNoteKind) -> LibraryPageRow | None:
    """The project's page of ``kind``, its first by creation, which a
    hand-over of that kind replaces only while it is untouched
    (``untouched_project_page``)."""
    return session.exec(select(LibraryPageRow).where(
        LibraryPageRow.project_id == str(project_id), LibraryPageRow.kind == kind,
    ).order_by(col(LibraryPageRow.created_at), LibraryPageRow.page_id)).first()


def plan_library_folder(*, db_uri: str, project_id: UUID, picked: str) -> ProjectLibraryFolderPlan:
    """What a Save of ``picked`` would offer to take as the project's own
    pages, writing nothing: each top-level README.md, context.md, state.md
    and log.md (``_project_page_candidates``) that a page could keep, with
    whether it holds text (``holds_text``), the sha256 a hand-over sends back,
    and whether the Save may take it. It may while the project has no page of
    that kind, or only Factory's template that nobody has written
    (``untouched_project_page``), so a hand-over ends the same whether the
    coordinator started before the Save or not. Otherwise the offer names
    the page that stays. Refuses as the Save's checks before its write do
    (``_check_pick``). A folder the project already has offers nothing,
    since its Save changes nothing."""
    checked = _check_pick(db_uri=db_uri, project_id=project_id, picked=picked)
    if isinstance(checked, ProjectLibraryFolder):
        return ProjectLibraryFolderPlan(project_page_files=[])
    reads = [
        read for file in _project_page_candidates(walk=checked.walk)
        if (read := _read_candidate(folder=checked.folder, file=file)) is not None
    ]
    offers = []
    store = store_library_folder(db_uri=db_uri)
    with read_transaction(db_uri=db_uri) as session:
        for read in reads:
            page = _held_page(session=session, project_id=project_id, kind=read.kind)
            may_take = page is None or untouched_project_page(session=session, page=page, store=store)
            offers.append(ProjectPageFileOffer(
                path=read.file.path, kind=read.kind, holds_text=holds_text(body=read.body), sha256=read.sha256,
                may_take=may_take, project_page_path=None if may_take or page is None else page.path,
            ))
    return ProjectLibraryFolderPlan(project_page_files=offers)


class _Taking(NamedTuple):
    """What a Save's hand-over takes, checked in its write."""

    reads: list[_ReadCandidate]
    #: The untouched templates the handed-over files replace.
    templates: list[LibraryPageRow]


def _check_hand_over(
    *, session: Session, project_id: UUID, folder: Path, walk: FolderWalk, hand_over: Sequence[ProjectPageHandOver],
    store: Path,
) -> _Taking:
    """Read each handed-over file again in the Save's write, under the writer
    lock, and check that it is still what the plan offered: a candidate of
    the Save's walk (``_project_page_candidates``), holding the bytes whose
    sha256 the hand-over sends, while its kind has no page or only an
    untouched template. Refuses ``library_folder_project_pages_changed``,
    naming the first file that fails, so the window plans the Save again."""
    candidates = {file.path: file for file in _project_page_candidates(walk=walk)}
    reads: list[_ReadCandidate] = []
    templates: list[LibraryPageRow] = []
    for handed in hand_over:
        file = candidates.get(handed.path)
        read = None if file is None else _read_candidate(folder=folder, file=file)
        page = _held_page(session=session, project_id=project_id, kind=handed.kind)
        if (read is None or read.sha256 != handed.sha256
                or (page is not None and not untouched_project_page(session=session, page=page, store=store))):
            raise LibraryFolderError(code="library_folder_project_pages_changed", path=handed.path)
        reads.append(read)
        if page is not None:
            templates.append(page)
    return _Taking(reads=reads, templates=templates)


def save_library_folder(
    *, db_uri: str, owner_user_id: str, project_id: UUID, picked: str,
    hand_over: Sequence[ProjectPageHandOver] = (),
) -> ProjectLibraryFolder:
    """Save ``picked`` as the project's Library folder, copy the project's
    earlier pages into it, answer the saved setting, and list the folder on
    a thread of its own, whose run the setting's ``run`` reports
    (``library_folder_runs``).

    The Save starts its run before it walks the folder, so the folder's GET
    counts the files the walk finds while the request goes. Every refusal
    below comes before the write commits, so the request answers it and the
    run is dropped. Once the write commits, the run's thread lists the
    folder, then waits for the file watcher to watch its pages, and the run
    ends ``listed``, or ``failed`` with the phase it stopped in, the pages
    its writes committed and its refusal. A failed listing leaves the
    folder saved, and "Look for new files" lists the rest.

    While a run over the project's folder goes, a Save starts nothing and
    answers the setting with that run, so a second window never walks the
    folder twice.

    A Save of the folder the project already has, in any spelling the
    folder's volume opens as that folder (``same_folder``), answers the
    setting and changes nothing: it copies no page, lists
    nothing and keeps ``saved_at`` (``_saved_setting``). So does a Save that finds, under the
    writer lock, the same folder saved while it walked.

    The refusals come in this order: ``library_folder_already_set`` for a
    project that has another folder, before any check of the picked path,
    ``library_folder_not_found``, ``library_folder_link`` and
    ``library_folder_unreadable`` for the picked folder,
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
    them, beside ``library_folder_images_unreadable`` for an image in the
    store the sidecar may not read. The walk runs before the write, with no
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
    ``library_folder_unwritable``. The size refusals count what the copy
    adds (``_refuse_too_large``).

    ``hand_over`` names the top-level files the person makes the project's
    own pages, as the Save's plan offered them (``plan_library_folder``).
    The write checks each one again (``_check_hand_over``), then deletes the
    untouched template each replaces before the copy, so the copy never
    writes it, and after the copy makes each file the project's page of its
    kind, with the hand-over as its version 2
    (``hand_over_project_page_in_transaction``). A file that changed since
    the plan refuses ``library_folder_project_pages_changed``, before
    anything else in the write. The Save then lists the folder from its own
    walk (``list_library_folder``), so it walks the folder once, and every
    other file lists as an ordinary page. Only a Save that copied a pasted
    image into the folder walks it again for its listing, since that image
    lists as any other does (``Run.walk_again``). Raises
    ``LibraryFolderProjectNotFound`` for an unknown project.
    """
    run = begin_run(db_uri=db_uri, project_id=str(project_id), kind="save")
    if run is None:
        return read_library_folder(db_uri=db_uri, project_id=project_id)
    try:
        saved = _save_and_copy(
            db_uri=db_uri, owner_user_id=owner_user_id, project_id=project_id, picked=picked, hand_over=hand_over,
            run=run,
        )
    except BaseException:
        drop_run(db_uri=db_uri, project_id=str(project_id), run=run)
        raise
    if saved is not None:
        drop_run(db_uri=db_uri, project_id=str(project_id), run=run)
        return saved.model_copy(update={"run": library_folder_run(db_uri=db_uri, project_id=str(project_id))})
    if run.walk_again:
        # The copy changed what the walk would find. Keep reporting finding, with no total, until the new walk ends.
        run.walk = FolderWalk()
    else:
        # The walk's files, until the listing learns which of them are new, so the answer already reads as a listing.
        run.count.total = len(run.walk.files) + len(run.walk.images)
    run.thread = threading.Thread(
        target=_list_after_save, name="library-folder-save", daemon=True,
        kwargs={"db_uri": db_uri, "project_id": project_id, "owner_user_id": owner_user_id, "run": run},
    )
    run.thread.start()
    return read_library_folder(db_uri=db_uri, project_id=project_id)


def _save_and_copy(
    *, db_uri: str, owner_user_id: str, project_id: UUID, picked: str, hand_over: Sequence[ProjectPageHandOver],
    run: Run,
) -> ProjectLibraryFolder | None:
    """A Save's checks, walk and write (``save_library_folder``). Answers the
    setting when the project already has the picked folder, and None once
    the write saved it, with the walk in ``run.walk``, and ``run.walk_again``
    set when the copy put a pasted image in the folder after it."""
    from cowork.factory.library_purge import drop_untouched_project_page_in_transaction, remove_dropped_store_file

    checked = _check_pick(db_uri=db_uri, project_id=project_id, picked=picked, found=run.walk)
    if isinstance(checked, ProjectLibraryFolder):
        return checked
    folder, others, walk = checked.folder, checked.others, checked.walk
    at = datetime.now(UTC)
    copy: FolderCopy | None = None
    try:
        with write_transaction(db_uri=db_uri) as session:
            _project(session=session, project_id=project_id)
            saved = _saved_setting(session=session, project_id=project_id, picked=picked)
            if saved is not None:
                # A Save of the same folder landed while this one walked it.
                return saved
            _refuse_overlaps(session=session, db_uri=db_uri, project_id=project_id, folder=folder, others=others)
            # The folder, or a folder above it, may have become a link since the
            # check: the write check and the copy then write nothing.
            if _picked_folder(picked=str(folder)) != folder:
                raise LibraryFolderError(code="library_folder_not_found")
            names = _write_check(folder=folder)
            store = store_library_folder(db_uri=db_uri)
            taking = _check_hand_over(
                session=session, project_id=project_id, folder=folder, walk=walk, hand_over=hand_over, store=store,
            )
            dropped = [
                drop_untouched_project_page_in_transaction(session=session, page=template, store=store)
                for template in taking.templates
            ]
            session.add(FactoryProjectLibraryFolder(
                project_id=project_id, owner_user_id=owner_user_id, folder=str(folder), saved_at=at,
                folds_case=names.case, folds_normalization=names.normalization,
            ))
            session.flush()
            try:
                copy = copy_pages_into_folder_in_transaction(
                    session=session, project_id=str(project_id), folder=folder, store=store, at=at,
                )
            except LibraryError as error:
                copy_refusal = _COPY_REFUSALS.get(error.code)
                if copy_refusal is None:
                    raise
                path = _refused_path(error) if copy_refusal.names_path else None
                raise LibraryFolderError(code=copy_refusal.code, path=path) from error
            except OSError as error:
                refusal = _folder_refusal(error=error, writing=True)
                if refusal is None:
                    raise
                raise refusal from error
            for read in taking.reads:
                try:
                    hand_over_project_page_in_transaction(
                        session=session, owner_user_id=owner_user_id, project_id=str(project_id),
                        path=read.file.path, kind=read.kind, title=_read_title(read=read), body=read.body,
                        changed_at=read.changed_at, at=at,
                    )
                except LibraryError as error:
                    raise LibraryFolderError(
                        code="library_folder_project_pages_changed", path=read.file.path,
                    ) from error
    except BaseException:
        if copy is not None:
            # The write that holds the copy failed after the copy wrote the
            # folder, so the folder goes back as the Save found it.
            copy.put_back()
        raise
    copy.log_kept_edits()
    run.walk_again = bool(copy.images)
    for template in dropped:
        # Called through a partial, as the Close route calls transition (lifecycle_routes._transition): the file
        # it removes is the dropped template page's own store file, never a path the Save's request names.
        remove = partial(remove_dropped_store_file, dropped=template)
        remove()
    logger.info(
        "Saved a project's Library folder",
        extra={
            "event": "factory_library_folder_saved", "project_id": str(project_id), "count": copy.count,
            "handed_over": len(hand_over), "templates_dropped": len(dropped),
        },
    )
    return None


def _list_after_save(*, db_uri: str, project_id: UUID, owner_user_id: str, run: Run) -> None:
    """A saved folder's run, on its own thread: list the folder from the
    Save's walk, or from a new one when the copy added a pasted image
    (``Run.walk_again``), then wait for the file watcher to watch its pages. A
    failure ends the run ``failed`` and leaves the folder saved, since its
    write committed; "Look for new files" lists it again. A project deleted
    meanwhile drops its run."""
    try:
        # Every page of the project now has its file in the new folder.
        copied = refresh_watch_targets(db_uri=db_uri)
        notifier_for(db_uri=db_uri).publish_state_change()
        # The Save's own walk, so the folder is walked once. Besides pasted images,
        # the copy wrote only the project's own pages, which the listing never lists
        # again, and a file added since the walk lists at the next listing. A pasted
        # image lists now, and a new walk finds it by the folder's ignore files.
        listed = list_library_folder(
            db_uri=db_uri, project_id=project_id, owner_user_id=owner_user_id, stop=run.stop,
            walk=None if run.walk_again else run.walk, run=run,
        )
        if run.count.stopped:
            # The sidecar's shutdown stopped the listing; its start listing lists the rest.
            run.fail(reason=None)
            return
        run.waiting_for_watches = True
        _wait_for_watches(refreshes=(copied, run.count.watch_refresh), run=run, project_id=project_id)
        run.ended = listed
    except LibraryFolderProjectNotFound:
        drop_run(db_uri=db_uri, project_id=str(project_id), run=run)
    except Exception as error:
        # A refusal such as ``library_folder_unreadable`` logs its code, and an
        # error no refusal names, such as EIO, or a batch's write that SQLite
        # refuses on a full disk or a writer another process holds past the
        # busy timeout, logs none. A failed refresh of the watch or wake of the
        # windows ends the run the same way.
        reason = error.code if isinstance(error, LibraryFolderError) else None
        logger.warning(
            "Could not list a project's Library folder after its Save",
            extra={
                "event": "factory_library_folder_list_after_save", "project_id": str(project_id),
                "reason": reason, "error_class": type(error).__name__, "phase": run.phase(),
                "listed": run.count.committed,
            },
        )
        run.fail(reason=reason)
    finally:
        # Once the run has stopped, never during it, so the Save reads no file's text. A failed run's committed
        # batches have pages too.
        kick_text_index(db_uri=db_uri)
        try:
            # The windows read the run's end from the folder's GET.
            notifier_for(db_uri=db_uri).publish_state_change()
        except Exception as error:
            logger.warning(
                "Could not wake the windows after a Library folder's run",
                extra={"event": "factory_library_folder_run_wake_failed", "error_class": type(error).__name__},
            )


def _wait_for_watches(*, refreshes: tuple[WatchRefresh | None, ...], run: Run, project_id: UUID) -> None:
    """Wait for the newest watcher refresh the Save asked for, which covers
    the ones before it. A wait that times out ends the run anyway and logs
    it, so a stuck watcher never holds the row on its watches line."""
    asked = [refresh for refresh in refreshes if refresh is not None]
    if not asked:
        return
    newest = max(asked, key=lambda refresh: refresh.ticket)
    if not wait_for_watch_targets(refresh=newest, timeout=WATCHES_WAIT_SECONDS, stop=run.stop):
        logger.warning(
            "The Library folder's watches were not set up before its Save's run ended",
            extra={"event": "factory_library_folder_watches_not_ready", "project_id": str(project_id)},
        )


def _listing(*, db_uri: str, project_id: UUID, listed: LibraryFolderListed) -> ProjectLibraryFolderListing:
    return ProjectLibraryFolderListing(
        **read_library_folder(db_uri=db_uri, project_id=project_id).model_dump(), **listed._asdict(),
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
    #: The path of each page of the project, the archived ones included, and
    #: of each file a delete left unlisted, by its ``path_key``, for a file
    #: the volume opens under a spelling the folder's rule keys apart
    #: (``_one_file``).
    project_paths: dict[str, list[str]]
    #: All the project's image pages, including missing and archived ones. A delete's unlisted path holds no page.
    images: int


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
    project_keys: set[str] = set()
    project_paths: dict[str, list[str]] = {}
    images = 0
    for key, path, kind in session.exec(select(
        LibraryPageRow.path_key, LibraryPageRow.path, LibraryPageRow.kind,
    ).where(LibraryPageRow.project_id == project)):
        project_keys.add(key)
        project_paths.setdefault(path_key(path=path), []).append(path)
        if kind == IMAGE_KIND:
            images += 1
    for key, path in session.exec(select(LibraryUnlistedFile.path_key, LibraryUnlistedFile.path).where(
        LibraryUnlistedFile.project_id == project,
    )):
        project_keys.add(key)
        project_paths.setdefault(path_key(path=path), []).append(path)
    created = [key for key in (_created_key(path=file.path) for file in walk.files) if key is not None]
    created_keys: set[str] = set()
    for chunk in _chunks(created, _LOOKUP_CHUNK):
        created_keys.update(session.exec(
            select(LibraryPageRow.path_key).where(col(LibraryPageRow.path_key).in_(chunk))
        ))
    return _Known(project_keys=project_keys, created_keys=created_keys, project_paths=project_paths, images=images)


def _entry(*, folder: Path, path: str) -> os.stat_result | None:
    """An lstat of ``path`` in the Library folder ``folder``, through folders
    opened following no link, or None when the sidecar finds no entry there:
    a name that isn't there, a file or a link where a folder should be, a
    path the folder can't hold, or any other error, such as a folder on the
    way that it may not open or a network volume's I/O error."""
    try:
        location = folder_page_location(folder=folder, path=path)
        with _page_folder(folder=location.folder, create=False) as pinned:
            return dir_lstat(pinned, location.name)
    except (OSError, PageLocationError):
        return None


def _one_file(*, folder: Path, path: str, others: list[str]) -> bool:
    """Whether the volume opens ``path`` and one of ``others`` as one file,
    as APFS opens ``Заметки.md`` and ``заметки.md``, or ``Čas.md`` and
    ``čas.md``, which the folder's rule keys apart (``NameFolding.key``).
    Each name is looked up following no link (``_entry``). A volume that
    keeps two spellings as two files, as HFS+ keeps ``Straße.md`` and
    ``Strasse.md``, or as ext4 keeps ``Čas.md`` and ``čas.md``, gives them
    two inode numbers, and a volume that reports 0 for every file answers
    no. A name the sidecar can't look up matches nothing, so one file's
    lookup never ends the listing, and the file lists as any new file does."""
    found = _entry(folder=folder, path=path)
    if found is None or found.st_ino == 0:
        return False
    for other in others:
        held = _entry(folder=folder, path=other)
        if held is not None and os.path.samestat(found, held):
            return True
    return False


def _is_new(*, folder: Path, path: str, known: _Known, names: NameFolding) -> bool:
    """Whether a listing adds a page for the file at ``path``: its key under
    the folder's rule (``names``) is one no page of the project holds and a
    delete didn't leave unlisted, and it isn't in Cowork's own file name
    pattern with no page in this store (``_created_key``), which another
    store or an older database made and deletes when the person deletes its
    page there. No two files on the folder's volume share a key, so a name that volume tells
    apart from a page's, such as one in a folder renamed in case only on a
    volume that tells case apart, is a new file, as after any rename. One
    file can have two keys, such as ``Čas.md`` and ``čas.md`` on APFS
    (``NameFolding.key``), so a file whose key no page holds, but whose
    ``path_key`` a page's path or an unlisted file's shares, is no new file
    where the volume opens the two names as one file (``_one_file``)."""
    if names.key(path=path) in known.project_keys:
        return False
    created = _created_key(path=path)
    if created is not None and created not in known.created_keys:
        return False
    others = known.project_paths.get(path_key(path=path))
    return not (others and _one_file(folder=folder, path=path, others=others))


class _NewFiles(NamedTuple):
    """What a listing takes up of a walk."""

    #: The files it adds pages for (``_is_new``), in the walk's order, the images after every Markdown file.
    files: list[FolderFile]
    #: The path of each new image it leaves out, since the project holds as many images as it takes.
    images_left_out: list[str]


def _new_files(*, folder: Path, walk: FolderWalk, known: _Known, names: NameFolding) -> _NewFiles:
    """The walk's files a listing adds pages for, and the images it leaves
    out for ``LIBRARY_FOLDER_IMAGE_LIMIT``. Every retained image keeps its
    place, even if the walk didn't see it. A file a delete left unlisted
    takes no place. If the walk stamped such a file among its first images,
    there may be room for a later one whose name alone the walk kept. Take
    its stamp now, through the same pinned lookup as ``_one_file``."""
    def new(*, path: str) -> bool:
        return _is_new(folder=folder, path=path, known=known, names=names)

    room = max(0, LIBRARY_FOLDER_IMAGE_LIMIT - known.images)
    images = [file for file in walk.images if new(path=file.path)]
    left_out = [file.path for file in images[room:]]
    images = images[:room]
    for path in walk.images_over_limit:
        if not new(path=path):
            continue
        if len(images) == room:
            left_out.append(path)
            continue
        if not _listable_name(name=path.rsplit("/", 1)[-1]):
            walk.skipped.append(_skipped(path=path, reason="name"))
            continue
        info = _entry(folder=folder, path=path)
        if info is None or is_link(info=info) or not stat.S_ISREG(info.st_mode):
            walk.skipped.append(_skipped(path=path, reason="unreadable"))
            continue
        images.append(FolderFile.from_stat(path=path, info=info))
    return _NewFiles(
        files=[*(file for file in walk.files if new(path=file.path)), *images],
        images_left_out=left_out,
    )


@dataclass
class _ListingCount:
    #: The files the listing takes up, once ``_new_files`` has picked them; None while the walk goes.
    total: int | None = None
    #: The files of ``total`` taken up so far, before their batch's write: put in a batch or skipped. The run's
    #: ``done`` counts them, so it reaches ``total`` before the run waits for its watches.
    prepared: int = 0
    listed: int = 0
    #: The pages whose batch's write committed.
    committed: int = 0
    #: Files over the size limit by the walk's stat, which the listing never opens.
    unread: list[SkippedFile] = field(default_factory=list)
    #: Files no page keeps: a path or title a page can't hold.
    refused: list[SkippedFile] = field(default_factory=list)
    #: Files another listing added first.
    taken: int = 0
    #: Whether a set stop ended the listing before its last batch's write.
    stopped: bool = False
    #: The watcher refresh the listing asked for after it added or deleted pages (``refresh_watch_targets``).
    watch_refresh: WatchRefresh | None = None


def _batches(
    *, files: list[FolderFile], count: _ListingCount, stop: threading.Event | None,
) -> Iterator[list[FolderFile]]:
    """The files to list, in batches of at most ``LISTING_BATCH_PAGES``, from
    the walk alone: no file is opened. A file whose walk found it over the
    size limit a page's first read refuses (``_unread_file_state``) is
    skipped as ``too_large``; an image has no such limit, since no first
    read takes it. A set ``stop`` ends the batches before the
    next file and drops the batch so far."""
    batch: list[FolderFile] = []
    for file in files:
        if stop is not None and stop.is_set():
            count.stopped = True
            return
        count.prepared += 1
        if not names_image_file(path=file.path) and _unread_file_state(stamp=file.stamp) == "too_large":
            count.unread.append(_skipped(path=file.path, reason="too_large"))
            continue
        batch.append(file)
        if len(batch) == LISTING_BATCH_PAGES:
            yield batch
            batch = []
    if batch:
        yield batch


#: The refusal of ``list_folder_file_in_transaction`` that leaves a file
#: unlisted rather than stop the listing, with the reason the answer names it
#: by. It writes nothing. ``page_path_taken`` leaves a file unlisted too, but
#: another listing added it first, so it is no skip.
_SKIPPED_REFUSALS: Mapping[str, LibrarySkipReason] = {"invalid_argument": "name"}


def _list_batch(
    *, session: Session, row: FactoryProjectLibraryFolder, batch: list[FolderFile], at: datetime,
    count: _ListingCount,
) -> None:
    project_id = str(row.project_id)
    for file in batch:
        name = file.path.rsplit("/", 1)[-1]
        image = names_image_file(path=name)
        # An image's title keeps its suffix, so ``shot.png`` and ``shot.jpg`` read apart. It is the name on one line
        # with no hidden character, as a note's title is (``_normalized_title``).
        title = (_normalized_title(title=name) or name) if image else markdown_title(markdown="", name=name)
        try:
            list_folder_file_in_transaction(
                session=session, owner_user_id=row.owner_user_id, project_id=project_id, path=file.path,
                kind=IMAGE_KIND if image else "source", title=title, body=None,
                changed_at=file.changed_at, at=at, stamp=file.stamp,
            )
        except LibraryError as error:
            if error.code == "page_path_taken":
                count.taken += 1
                continue
            reason = _SKIPPED_REFUSALS.get(error.code)
            if reason is None:
                raise
            count.refused.append(_skipped(path=file.path, reason=reason))
            continue
        count.listed += 1


def _read_title(*, read: _ReadCandidate) -> str:
    """A handed-over file's page title (``markdown_title``)."""
    name = read.file.path.rsplit("/", 1)[-1]
    return markdown_title(markdown=read.body.decode("utf-8", errors="replace"), name=name)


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


def _refresh_image_dates(
    *, db_uri: str, project_id: UUID, saved: _FolderRow, walk: FolderWalk, stop: threading.Event | None,
) -> None:
    """Look also updates dates in folders whose watch stopped. Use the walk
    to skip unchanged dates. A known image past the walk's limit has no
    stamp there, so check it too. Recheck candidates under the writer so
    an older walk can't overwrite a newer watcher update."""
    if not walk.image_files:
        return
    modified = {file.path: file.stamp.modified for file in walk.images}
    # A case-only rename can leave the page under another spelling even
    # outside NameFolding's alphabet. Fold only to choose paths to recheck.
    folded = {path_key(path=path) for path in modified}
    folded.update(path_key(path=path) for path in walk.images_over_limit)
    active = (
        LibraryPageRow.project_id == str(project_id), LibraryPageRow.kind == IMAGE_KIND,
        LibraryPageRow.file_origin == "folder", col(LibraryPageRow.trashed_at).is_(None),
    )
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(
            LibraryPageRow.page_id, LibraryPageRow.path, LibraryPageRow.file_mtime_ns,
        ).where(*active))
        changed = [
            page_id for page_id, path, last in rows
            if (modified[path] != last if path in modified else path_key(path=path) in folded)
        ]
    for ids in _chunks(changed, LISTING_BATCH_PAGES):
        if stop is not None and stop.is_set():
            return
        with write_transaction(db_uri=db_uri) as session:
            if _still_saved(session=session, project_id=project_id, saved=saved) is None:
                return
            pages = session.exec(select(LibraryPageRow).where(*active, col(LibraryPageRow.page_id).in_(ids))).all()
            stamps: dict[str, FileStamp] = {}
            states = _file_states(roots=library_roots(session=session, db_uri=db_uri), pages=pages, stamps=stamps)
            for page in pages:
                if page.page_id not in states and (stamp := stamps.get(page.page_id)) is not None:
                    store_file_stamp(session=session, page=page, stamp=stamp)


def _ignored_page_ids(*, db_uri: str, project_id: UUID, walk: FolderWalk, names: NameFolding) -> list[str]:
    """The id of each listed page of the project (``LISTED_FILE_KINDS``), not
    archived, whose path is a file the walk found the folder's ignore files
    name, or sits below a folder they name (``FolderWalk.ignored_files`` and
    ``FolderWalk.ignored_folders``). Paths compare by their keys under the
    folder's rule (``names``), as a page's path does
    (``LibraryPageRow.path_key``)."""
    files = {names.key(path=path) for path in walk.ignored_files}
    folders = {names.key(path=path) for path in walk.ignored_folders}
    if not files and not folders:
        return []
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(LibraryPageRow.page_id, LibraryPageRow.path_key).where(
            LibraryPageRow.project_id == str(project_id), col(LibraryPageRow.kind).in_(LISTED_FILE_KINDS),
            LibraryPageRow.file_origin == "folder", col(LibraryPageRow.trashed_at).is_(None),
        )).all()
    ignored = []
    for page_id, key in rows:
        parts = key.split("/")
        if key in files or any("/".join(parts[:depth]) in folders for depth in range(1, len(parts))):
            ignored.append(page_id)
    return ignored


def _listed_only(*, session: Session, page_ids: list[str]) -> list[LibraryPageRow]:
    """The pages among ``page_ids`` that hold nothing of Cowork's own, read
    in the caller's write: a ``source`` or an image page a listing made
    (``made_by_a_listing``) that isn't archived, whose every version is an
    outside writer's (``external``), the file as its first read found it and
    each outside edit the watcher kept, or that has no version yet, with no
    save or restore by the person and no agent's write, no writer, no work item, no reminder, no Docs
    copy, no set-aside file, no tray note or highlight, no send, no
    comment and no open ask, its own or one that lets an agent update it."""
    pages = [page for page in session.exec(select(LibraryPageRow).where(
        col(LibraryPageRow.page_id).in_(page_ids), col(LibraryPageRow.kind).in_(LISTED_FILE_KINDS),
        LibraryPageRow.file_origin == "folder", col(LibraryPageRow.trashed_at).is_(None),
        col(LibraryPageRow.writer_session_id).is_(None), col(LibraryPageRow.work_item_id).is_(None),
        col(LibraryPageRow.remind_later).is_(None), col(LibraryPageRow.docs_artifact_id).is_(None),
        col(LibraryPageRow.set_aside_root).is_(None), LibraryPageRow.open_asks == 0,
    )).all() if made_by_a_listing(page=page)]
    ids = [page.page_id for page in pages]
    if not ids:
        return []
    kept = {
        *session.exec(select(PageVersionRow.page_id).where(
            col(PageVersionRow.page_id).in_(ids), col(PageVersionRow.actor)["kind"].as_string() != "external",
        )),
        *session.exec(select(LibraryTrayNoteRow.page_id).where(col(LibraryTrayNoteRow.page_id).in_(ids))),
        *session.exec(select(LibraryTraySendRow.page_id).where(col(LibraryTraySendRow.page_id).in_(ids))),
        *session.exec(select(LibraryThreadRow.page_id).where(col(LibraryThreadRow.page_id).in_(ids))),
        *session.exec(select(AskRow.page_id).where(col(AskRow.page_id).in_(ids), AskRow.state == "open")),
        *session.exec(select(AskRow.update_page_id).where(
            col(AskRow.update_page_id).in_(ids), AskRow.state == "open",
        )),
    }
    return [page for page in pages if page.page_id not in kept]


def _remove_ignored_listed_pages(
    *, db_uri: str, project_id: UUID, saved: _FolderRow, walk: FolderWalk, stop: threading.Event | None,
) -> int:
    """Delete each page a listing made from a file that the folder's ignore
    files now name, while the page holds nothing of Cowork's own
    (``_listed_only``), and answer how many went. An image loses only its
    row. A note goes by Delete's own path for a page whose file is the
    person's (``delete_page``). Both leave the file byte for byte and
    record no unlisted file, so a file that stops being ignored is a new
    file to the next listing. Every other page stays, including one the
    person or an agent saved, one with a note, a
    send, a comment or an open ask, a project note (README, Context, State
    or Log) and an archived page, which waits for the person's Restore or
    Delete for good. The pages are read again in each write, a batch of at
    most ``LISTING_BATCH_PAGES`` at a time, while the folder's row still
    names the folder the walk walked (``_still_saved``). A page whose delete
    fails is logged and stays. A set ``stop`` ends the deletes before the
    next batch."""
    from cowork.factory.library_purge import delete_page

    removed = 0
    for chunk in _chunks(_ignored_page_ids(db_uri=db_uri, project_id=project_id, walk=walk, names=saved.names),
                         LISTING_BATCH_PAGES):
        if stop is not None and stop.is_set():
            break
        with write_transaction(db_uri=db_uri) as session:
            if _still_saved(session=session, project_id=project_id, saved=saved) is None:
                break
            for page in _listed_only(session=session, page_ids=chunk):
                if page.kind == IMAGE_KIND and page.head_version == 0 and page.pending_version is None:
                    # An image page never publishes a version. There is no staged write to recover, so don't
                    # scan and sync the same folder once for each image in it (library_purge._remove_page_file).
                    session.delete(page)
                    removed += 1
                    continue
                try:
                    with session.begin_nested():
                        delete_page(session=session, page=page, marked=None, record_unlisted=False)
                except (OSError, PageLocationError) as error:
                    logger.warning(
                        "Could not remove a listed page whose file the Library folder's ignore files name",
                        extra={
                            "event": "factory_library_folder_ignored_page_kept", "page_id": page.page_id,
                            "error_class": type(error).__name__,
                        },
                    )
                    continue
                removed += 1
    return removed


def list_library_folder(
    *, db_uri: str, project_id: UUID, owner_user_id: str, stop: threading.Event | None = None,
    walk: FolderWalk | None = None, run: Run | None = None,
) -> LibraryFolderListed:
    """Add a page for each Markdown and each image file in the project's
    Library folder that no page holds yet, and answer how many it added and
    what it left out.

    A folder over a limit lists nothing and sets ``over_limit_at``, with the
    limit it passed as ``over_limit`` (``FolderWalk.over_limit``); a folder
    under both limits clears the two. Otherwise each
    file the walk found and ``_new_files`` keeps is listed, a batch at a
    time (``_batches``), as the folder row's owner's page
    (``list_folder_file_in_transaction``), from the walk alone: the listing
    opens no Markdown file and no image. The page has no version until
    Cowork first reads its file (``head_version`` 0), and keeps the file's
    stamp from the walk, so the watcher's first look reads nothing either.
    Every file is a ``source``, a top-level README.md, context.md, state.md
    or log.md too: only the person's hand-over at Save makes one of those the
    project's own page (``_take_handed_over``). Its title is its file's
    name (``markdown_title`` with no text) until its first read gives it the
    file's first heading, and its date is the file's modification time as
    the walk found it. An image is an ``image`` page instead, which never
    has a version, and its title is its file name with its suffix, on one
    line with no hidden character. A Markdown file
    the walk found over the size limit is skipped, and so is a file another
    listing added first, or one no page keeps. Every listing that ends sets
    ``listed_at``. ``walk`` is a Save's own walk of the folder, which the
    listing takes instead of walking the folder again. ``run`` is the run
    whose GET reports the listing: the walk fills its ``walk`` and the
    listing its ``count`` as they go.

    Every listing whose walk ends, one over a limit too, first deletes each
    page a listing made from a file that the folder's ignore files now
    name, while nothing of Cowork's own is on it, and leaves the file where
    it is (``_remove_ignored_listed_pages``). The watcher's targets are
    refreshed after a listing that added or deleted a page.

    A set ``stop`` ends the walk at its next entry or folder, the batches
    before their next file, and the deletes before their next batch. A listing whose walk it ends writes nothing,
    since that walk can't tell whether the folder is over a limit. One it
    ends after the walk keeps each batch it wrote, writes no other, and
    leaves ``listed_at`` as it was, since files are left unlisted until the
    next listing.

    The answer counts the pages added (``listed``), the files found
    that no page could be made for (``unlisted_files``): a name a page can't
    hold, a Markdown file over the size limit, one whose stamp the walk
    couldn't take, or a new image past ``LIBRARY_FOLDER_IMAGE_LIMIT``, and the
    folders below that couldn't be read
    (``unread_folders``). ``skipped_files`` names the first
    ``LIBRARY_SKIPPED_FILES_LIMIT`` of the files ``unlisted_files`` counts,
    by path, each with its reason, and the images past their limit come
    after every other file. A file that isn't valid UTF-8, one the
    sidecar can't open and a link that replaced a file since the walk are
    listed, and answer their reason at their first read
    (``library._unread_refusal``). A file another listing added first is in
    neither. A folder over a limit answers all three counts as 0 and names
    no file.

    Raises ``LibraryFolderProjectNotFound`` when the project has no Library
    folder of its own, and ``LibraryFolderError``
    ``library_folder_not_found``, ``library_folder_link`` or
    ``library_folder_unreadable`` when the folder is gone, is now a link, or
    is one the sidecar may no longer read (``walk_library_folder``).
    """
    saved = _saved_folder(db_uri=db_uri, project_id=project_id, owner_user_id=owner_user_id)
    if walk is None:
        walk = walk_library_folder(folder=saved.folder, stop=stop, found=None if run is None else run.walk)
    count = _ListingCount() if run is None else run.count
    count.stopped = walk.stopped
    # Capacity includes every image page the project keeps. Free only the places the ignore rules actually removed.
    removed = 0 if walk.stopped else _remove_ignored_listed_pages(
        db_uri=db_uri, project_id=project_id, saved=saved, walk=walk, stop=stop,
    )
    images_left_out: list[str] = []
    if not walk.stopped and walk.over_limit is None:
        # Start has its own metadata check (capture_outside_edits). Save has no previous listing.
        if run is None or run.kind == "look":
            _refresh_image_dates(db_uri=db_uri, project_id=project_id, saved=saved, walk=walk, stop=stop)
        with read_transaction(db_uri=db_uri) as session:
            known = _known(session=session, project_id=project_id, walk=walk)
        new_files, images_left_out = _new_files(folder=saved.folder, walk=walk, known=known, names=saved.names)
        count.total = len(new_files)
        for batch in _batches(files=new_files, count=count, stop=stop):
            if stop is not None and stop.is_set():
                count.stopped = True
                break
            with write_transaction(db_uri=db_uri) as session:
                row = _still_saved(session=session, project_id=project_id, saved=saved)
                if row is None:
                    break
                _list_batch(session=session, row=row, batch=batch, at=datetime.now(UTC), count=count)
            count.committed = count.listed
    if not walk.stopped:
        at = datetime.now(UTC)
        with write_transaction(db_uri=db_uri) as session:
            row = _still_saved(session=session, project_id=project_id, saved=saved)
            if row is not None:
                row.over_limit_at = None if walk.over_limit is None else at
                row.over_limit = walk.over_limit
                if not count.stopped:
                    row.listed_at = at
                session.add(row)
    if count.stopped:
        outcome = "stopped"
    else:
        outcome = "listed" if walk.over_limit is None else "over_limit"
    logger.info(
        "Listed a project's Library folder",
        extra={
            "event": "factory_library_folder_listed", "project_id": str(project_id),
            "outcome": outcome, "over_limit": walk.over_limit,
            "count": count.listed,
            "markdown_files": walk.markdown_files, "image_files": walk.image_files, "unread_files": len(count.unread),
            "refused_files": len(count.refused), "taken_files": count.taken, "unread_folders": walk.unread_folders,
            "unlisted_walk_files": len(walk.skipped), "other_volume_folders": walk.other_volume_folders,
            "ignored_files": len(walk.ignored_files), "ignored_folders": len(walk.ignored_folders),
            "removed_ignored_pages": removed,
        },
    )
    if count.listed or removed:
        count.watch_refresh = refresh_watch_targets(db_uri=db_uri)
    if not walk.stopped:
        notifier_for(db_uri=db_uri).publish_state_change()
    if walk.over_limit is not None:
        return LibraryFolderListed()
    skipped = sorted([*walk.skipped, *count.unread, *count.refused], key=lambda file: file.path)
    over_limit = [
        _skipped(path=path, reason="too_many_images")
        for path in sorted(images_left_out)[:LIBRARY_SKIPPED_FILES_LIMIT]
    ]
    return LibraryFolderListed(
        listed=count.listed, unlisted_files=len(skipped) + len(images_left_out), unread_folders=walk.unread_folders,
        skipped_files=(*skipped, *over_limit)[:LIBRARY_SKIPPED_FILES_LIMIT],
    )


def list_project_library_folder(*, db_uri: str, project_id: UUID, owner_user_id: str) -> ProjectLibraryFolderListing:
    """"Look for new files": list the project's Library folder and answer the
    setting with what the listing did (``LibraryFolderListed``). The listing
    is a run (``library_folder_runs``), so the folder's GET counts it while
    the request goes. While another run over the folder goes, it lists
    nothing and answers that run. Raises as ``list_library_folder`` does,
    and ``LibraryFolderProjectNotFound`` for an unknown project; the
    request answers a refusal, so its run is dropped."""
    with read_transaction(db_uri=db_uri) as session:
        _project(session=session, project_id=project_id)
    run = begin_run(db_uri=db_uri, project_id=str(project_id), kind="look")
    if run is None:
        return _listing(db_uri=db_uri, project_id=project_id, listed=LibraryFolderListed())
    try:
        listed = list_library_folder(db_uri=db_uri, project_id=project_id, owner_user_id=owner_user_id, run=run)
    except BaseException:
        drop_run(db_uri=db_uri, project_id=str(project_id), run=run)
        # A failed listing's committed batches have pages too.
        kick_text_index(db_uri=db_uri)
        raise
    run.ended = listed
    kick_text_index(db_uri=db_uri)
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
        run = begin_run(db_uri=db_uri, project_id=str(project_id), kind="start")
        if run is None:
            # A Look or a Save that came first lists the folder.
            continue
        try:
            listed = list_library_folder(
                db_uri=db_uri, project_id=project_id, owner_user_id=owner, stop=stop, run=run,
            )
        except Exception as error:
            if isinstance(error, LibraryFolderProjectNotFound):
                drop_run(db_uri=db_uri, project_id=str(project_id), run=run)
            else:
                run.fail(reason=error.code if isinstance(error, LibraryFolderError) else None)
            logger.warning(
                "Could not list a project's Library folder at start",
                extra={
                    "event": "factory_library_folder_start_failed", "project_id": str(project_id),
                    "error_class": type(error).__name__,
                    "reason": error.code if isinstance(error, LibraryFolderError) else None,
                },
            )
            # A failed listing's committed batches have pages too.
            kick_text_index(db_uri=db_uri)
            continue
        if run.count.stopped:
            run.fail(reason=None)
        else:
            run.ended = listed
        kick_text_index(db_uri=db_uri)


async def list_library_folders_after_start(*, db_uri: str) -> None:
    """Run ``list_library_folders_at_start`` on a worker thread, beside the
    served port. A cancel at shutdown sets the listing's stop, which ends a
    walk at its next entry, the reads before their next file and the writes
    between batches, and waits for it."""
    stop = threading.Event()
    listing = asyncio.create_task(asyncio.to_thread(list_library_folders_at_start, db_uri=db_uri, stop=stop))
    try:
        await asyncio.shield(listing)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.gather(listing, return_exceptions=True)
        raise


# --- What a killed write leaves ------------------------------------------------


def _lone_file(*, pinned: PinnedDir, name: str) -> bool:
    """Whether ``name`` in ``pinned`` is a regular file with no other name."""
    try:
        info = dir_lstat(pinned, name)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _remove_leftovers_in(
    *, session: Session, pinned: PinnedDir, place: Path, names: Mapping[str, str | None], top: bool,
) -> None:
    """Settle the staged copies of ``names`` in the pinned folder at ``place``.
    Each name maps to its page ID or, for a pasted image, None. A page's
    staged copy can hold an edit displaced by a swap. Apply Delete's check
    to it, reading version digests only for pages that have a staged file.
    A staged name that is a second link to the published file can go too
    (``dir_unlink_staged_links``). At the Library folder's ``top``, remove
    write checks in either normalization."""
    from cowork.factory.library_purge import _settle_staged_copy, _written_versions

    with dir_scandir(pinned) as scan:
        entries = [entry.name for entry in scan]
    staged = staged_copies(entries, of=names)
    for entry, name in staged.items():
        if not _lone_file(pinned=pinned, name=entry):
            continue
        page_id = names[name]
        if page_id is None:
            dir_unlink(pinned, entry)
        else:
            _settle_staged_copy(
                folder=pinned, place=place, staged=entry, name=name, page_id=page_id,
                stored=_written_versions(session=session, page_id=page_id),
            )
    for name in set(staged.values()):
        try:
            dir_unlink_staged_links(pinned, name)
        except FileNotFoundError:
            continue
    if top:
        for entry in entries:
            if (_WRITE_CHECK_NAME.fullmatch(unicodedata.normalize("NFC", entry))
                    and _lone_file(pinned=pinned, name=entry)):
                dir_unlink(pinned, entry)


def _stored_image_names(*, store: Path, project_id: str) -> list[str]:
    """The name of each entry in the project's ``images/`` in the store's
    Library folder, where a paste stored each image a copy may stage in the
    project's own Library folder. No names while that folder isn't there."""
    try:
        with _page_folder(folder=_store_folder(store=store, project_id=project_id).below(PASTED_IMAGES_DIRNAME),
                          create=False) as pinned, dir_scandir(pinned) as scan:
            return [entry.name for entry in scan]
    except FileNotFoundError:
        return []


def _remove_leftover_files_in_transaction(*, session: Session, store: Path, project_id: UUID) -> int:
    """Remove what a killed write left in the project's own Library folder
    (``remove_leftover_files_at_start``), in the caller's write, and answer
    how many of its folders could not be read. The folders are each one
    that holds a page's file, with the names of the pages there, the
    Library folder itself, and its ``images/`` with each image the store
    holds for the project. An image's page adds no name, since Cowork writes
    only the pasted images among them, whose staged copies hold nothing of
    the person's. A folder that isn't there holds nothing to remove."""
    row = session.get(FactoryProjectLibraryFolder, project_id)
    if row is None:
        return 0
    folder = Path(row.folder)
    own = _own_folder(folder=folder)
    folders: dict[LibraryFolder, dict[str, str | None]] = {own: {}}
    for page in session.exec(select(LibraryPageRow).where(
        LibraryPageRow.project_id == str(project_id), LibraryPageRow.kind != IMAGE_KIND,
    )):
        try:
            location = folder_page_location(folder=folder, path=_stored_path(page=page))
        except PageLocationError:
            continue
        folders.setdefault(location.folder, {})[location.name] = page.page_id
    for image in _stored_image_names(store=store, project_id=str(project_id)):
        folders.setdefault(own.below(PASTED_IMAGES_DIRNAME), {}).setdefault(image, None)
    unread = 0
    for place, names in folders.items():
        try:
            with _page_folder(folder=place, create=False) as pinned:
                _remove_leftovers_in(session=session, pinned=pinned, place=place.path(), names=names, top=place == own)
        except FileNotFoundError:
            continue
        except OSError:
            unread += 1
    return unread


def remove_leftover_files_at_start(*, db_uri: str) -> None:
    """At start, after ``recover_pending_pages``: remove from each project's
    own Library folder the hidden files a sidecar killed inside a write left
    there, which no listing and no watcher shows, and which git lists as
    new files: a page's staged copy beside the page's file
    (``dir_atomic_write``), a pasted image's staged copy in ``images/``
    (``_copy_pasted_image``), and a write check's files at the folder's top
    level (``_write_check``). A Save killed inside its write leaves its files
    in a folder it never saved, so they go at the first start after a later
    Save of that folder. Only names Cowork alone makes go: a staged copy of
    a page's own name, or of an image the store holds for the project
    (``is_staged_copy``), and a write check's name in either normalization.
    A page's staged file goes only if it matches a session or user version.
    Otherwise it gets a visible kept name beside the page's file, even for
    pages such as Log that the user can't delete.

    Each project's folder is swept in a write of its own, under the writer
    lock that every publish and every write check holds, so the sweep never
    removes another sidecar's file in the middle of its write. A folder that
    can't be read, an error of the sweep and a writer another process holds
    are logged, the next start tries again, and the start goes on."""
    store = store_library_folder(db_uri=db_uri)
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            project_ids = reader.exec(
                select(FactoryProjectLibraryFolder.project_id).order_by(FactoryProjectLibraryFolder.project_id)
            ).all()
        for project_id in project_ids:
            try:
                with writer.begin():
                    unread = _remove_leftover_files_in_transaction(session=writer, store=store, project_id=project_id)
            except Exception as error:
                logger.warning(
                    "Could not remove what a killed write left in a project's Library folder",
                    extra={
                        "event": "factory_library_folder_leftovers_failed", "project_id": str(project_id),
                        "error_class": type(error).__name__,
                    },
                )
                if isinstance(error, OperationalError) and _sqlite_busy(error=error):
                    return
                continue
            if unread:
                logger.warning(
                    "Could not read every folder of a project's Library folder for what a killed write left",
                    extra={
                        "event": "factory_library_folder_leftovers_unread", "project_id": str(project_id),
                        "unread_folders": unread,
                    },
                )
