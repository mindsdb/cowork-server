"""The folders the other stores of this build keep, which a folder setting in the served store may not overlap.

One build on a desktop serves several stores, each in a sidecar of its own: each account's root and each
organization's store in that root's ``ORGS_FOLDER``. The account that owns the build's shared home keeps its root
there, and every other account keeps its root in the shared home's ``ACCOUNTS_FOLDER`` (cowork's
src/main/account-data.ts). A Claude Code tab that any of them launched writes into the memory folder its store keeps,
each store's agents work in its projects' folders and extra folders, and each store's start lists its projects'
Library folders, all on one disk. So a Library folder here and a memory folder, a project's folder or another Library
folder there, or the other way round, would still share a folder, and one organization's agent memory or agents' work
would list as another's project pages. A Library folder's Save reads every other store's memory folders, the config
folder each of its hosted Claude Code tabs ran with, and its projects' folders, extra folders and Library folders
(``other_stores_folders``). Claude Code's memory folder, a Project's extra folders, a project's own folder and the
folders and checkouts a project lists read every other store's Library folders (``other_stores_library_folders``).

Only this build's stores count: the ones under the shared home its desktop main names (``_home``). Another build's
home, such as the one ``COWORK_DEV_HOME`` names for a build from source beside the installed app's ``~/.cowork``,
holds stores no check here reads.

A quarantine bucket other than the one the spawning desktop process makes is never served again
(``records_delete.OtherStore.never_served``): no tab launches from it and no start lists its folders, so it is left
out. A store whose database can't be read is left out with a warning, and a launch checks its stored memory folder
again (``standards.effective_memory_folder``). A store whose lineage hasn't made a table or a column yet holds none
of its folders, and says nothing.
"""

import logging
import os
import sqlite3
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple
from uuid import UUID

import sqlalchemy as sa
from pydantic import TypeAdapter
from sqlalchemy.pool import NullPool
from sqlmodel import SQLModel, col, select

from cowork.coding.project_models import ProjectResource
from cowork.common.paths import cowork_home, shared_cowork_home
from cowork.db.session import sqlite_database_file
from cowork.factory.backup import read_only_uri
from cowork.factory.contract import (
    ACCOUNTS_FOLDER,
    ORGS_FOLDER,
    QUARANTINE_PREFIX,
    STORE_DATABASE,
    LibraryFolderClashKind,
)
from cowork.factory.dialect import is_postgresql_uri
from cowork.factory.environment import process_quarantine_bucket
from cowork.factory.models import (
    FactoryHostedTab,
    FactoryProjectExtraFolders,
    FactoryProjectLibraryFolder,
    MemoryFolderRow,
)
from cowork.factory.store_folders import store_folders
from cowork.factory.work_item_repositories import in_place_folder, in_place_kind
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.services.projects import display_label

logger = logging.getLogger(__name__)

#: How a refusal names another store's project whose name that store doesn't hold, such as a store whose lineage
#: hasn't made the projects table's name columns yet.
OTHER_STORE_PROJECT = "a project in another account or organization"

_RESOURCE: TypeAdapter[ProjectResource] = TypeAdapter(ProjectResource)


class ProjectFolder(NamedTuple):
    """A folder a project keeps, and the project's name as its window shows it (``display_label``)."""

    folder: Path
    project_name: str
    #: What kind of folder it is, which a Save's overlap refusal names (``LibraryFolderClashKind``).
    kind: LibraryFolderClashKind
    #: The project's id in the served store; None for another store's project, whose id means nothing here.
    project_id: UUID | None


@dataclass
class OtherStoresFolders:
    """The folders a Library folder's Save reads from the other stores, each store's database opened once."""

    #: Every Claude Code memory folder they keep, any owner's default or any project's own, as stored.
    memory_folders: list[Path] = field(default_factory=list)
    #: The config folder each of their hosted Claude Code tabs ran with, as its spawn recorded it
    #: (``FactoryHostedTab.claude_config_dir``).
    claude_profiles: list[Path] = field(default_factory=list)
    #: Every project's own Library folder, as saved.
    library_folders: list[ProjectFolder] = field(default_factory=list)
    #: Where every project's agents work in place: its own folder, each folder it lists and each checkout with no
    #: remote (``work_item_repositories.in_place_folder``).
    project_folders: list[ProjectFolder] = field(default_factory=list)
    #: Every project's extra folders, which its agents read and write (``FactoryProjectExtraFolders``).
    extra_folders: list[ProjectFolder] = field(default_factory=list)


@dataclass(frozen=True, eq=False)
class _Query:
    """One read of another store: the table and the columns it needs, which that store's lineage may not have made
    yet, and the statement. Each is a module constant, and a store's rows are keyed by it (``_Rows``)."""

    model: type[SQLModel]
    columns: frozenset[str]
    statement: sa.Select[Any]


#: The rows each query read from one store, keyed by the query.
_Rows = dict[_Query, list[sa.Row[Any]]]


_NAMES = _Query(
    Project, frozenset({"id", "name", "display_name"}), select(Project.id, Project.name, Project.display_name),
)
_LIBRARY = _Query(
    FactoryProjectLibraryFolder, frozenset({"project_id", "folder"}),
    select(FactoryProjectLibraryFolder.project_id, FactoryProjectLibraryFolder.folder),
)
_MEMORY = _Query(MemoryFolderRow, frozenset({"path"}), select(MemoryFolderRow.path))
_PROFILES = _Query(
    FactoryHostedTab, frozenset({"claude_config_dir"}),
    select(FactoryHostedTab.claude_config_dir).where(col(FactoryHostedTab.claude_config_dir).is_not(None)),
)
_PROJECT_PATHS = _Query(Project, frozenset({"id", "path"}), select(Project.id, Project.path))
_RESOURCES = _Query(
    ProjectRepository, frozenset({"project_id", "resource", "position"}),
    select(ProjectRepository.project_id, ProjectRepository.resource).order_by(col(ProjectRepository.position)),
)
_EXTRA = _Query(
    FactoryProjectExtraFolders, frozenset({"project_id", "folders"}),
    select(FactoryProjectExtraFolders.project_id, FactoryProjectExtraFolders.folders),
)


def _home() -> Path:
    """The build's shared home: ``COWORK_SHARED_HOME`` for a second account's sidecar, else this sidecar's home."""
    return shared_cowork_home() or cowork_home()


def _store_label(*, folder: Path) -> str:
    """How a log line names a store: its folder from the shared home, such as ``.``, ``orgs/<id>`` or
    ``accounts/<id>/orgs/<id>``. An account's or an organization's id, never a secret."""
    try:
        return folder.relative_to(_home()).as_posix()
    except ValueError:
        return folder.name


def _unread(*, error: Exception, folder: Path) -> None:
    logger.warning(
        "Another store's folders could not be read, so this overlap check leaves them out",
        extra={"event": "factory_other_store_unread", "error_class": type(error).__name__,
               "store_folder": _store_label(folder=folder)},
    )


def _served_folders(*, folder: Path) -> list[Path]:
    """Each store folder in ``folder`` that a desktop process may serve, as desktop main lists them
    (``store_folders``): none that is a quarantine bucket no process serves again."""
    bucket = process_quarantine_bucket()
    return [
        entry for entry in store_folders(folder=folder, unlisted=lambda error, at: _unread(error=error, folder=at))
        if not entry.name.startswith(QUARANTINE_PREFIX) or entry.name == bucket
    ]


def _identity(*, file: Path) -> tuple[int, int] | None:
    """The regular file ``file`` on disk, or None when it isn't one."""
    try:
        found = os.stat(file)
    except OSError:
        return None
    return (found.st_dev, found.st_ino) if stat.S_ISREG(found.st_mode) else None


def _other_databases(*, db_uri: str) -> list[Path]:
    """Each of this build's stores' databases but the served one, once each: the shared home's, each account root's in
    its ``ACCOUNTS_FOLDER``, this sidecar's own root's, and each organization's in a root's ``ORGS_FOLDER``."""
    home = _home()
    # This sidecar's own root is the shared home unless a second account's sidecar runs it, so it is listed once.
    roots = list(dict.fromkeys([home, *_served_folders(folder=home / ACCOUNTS_FOLDER), cowork_home()]))
    served = sqlite_database_file(db_uri=db_uri)
    seen = {_identity(file=served)} if served is not None else set()
    databases = []
    for root in roots:
        for store in (root, *_served_folders(folder=root / ORGS_FOLDER)):
            database = store / STORE_DATABASE
            identity = _identity(file=database)
            if identity is not None and identity not in seen:
                seen.add(identity)
                databases.append(database)
    return databases


def _read(*, database: Path, queries: Sequence[_Query]) -> _Rows:
    """The rows each of ``queries`` reads from ``database``, on one read-only connection, keyed by the query. No rows
    for a query whose table or columns the store's lineage hasn't made yet."""
    engine = sa.create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(read_only_uri(database=database), uri=True, check_same_thread=False),
        poolclass=NullPool,
    )
    try:
        with engine.connect() as connection:
            found = sa.inspect(connection)
            tables = set(found.get_table_names())
            made = {
                table: {column["name"] for column in found.get_columns(table)}
                for table in {query.model.__tablename__ for query in queries} if table in tables
            }
            return {
                query: list(connection.execute(query.statement))
                if query.columns <= made.get(query.model.__tablename__, set()) else []
                for query in queries
            }
    finally:
        engine.dispose()


def _each_store[T](*, db_uri: str, queries: Sequence[_Query], take: Callable[[_Rows], T]) -> list[T]:
    """What ``take`` makes of each other store's rows for ``queries``. A store that can't be read, or whose rows
    ``take`` can't read, is left out with a warning. A PostgreSQL ``db_uri`` is cowork-server's own store, which is
    none of a desktop build's stores, so it has no other stores and reads no SQLite file under the shared home."""
    if is_postgresql_uri(db_uri):
        return []
    taken = []
    for database in _other_databases(db_uri=db_uri):
        try:
            taken.append(take(_read(database=database, queries=queries)))
        except (OSError, ValueError, sqlite3.Error, sa.exc.SQLAlchemyError) as error:
            _unread(error=error, folder=database.parent)
    return taken


def _namer(rows: list[sa.Row[Any]]) -> Callable[[UUID], str]:
    """The name each project's window shows, by its id, from a store's ``_NAMES`` rows; ``OTHER_STORE_PROJECT`` for
    one the store holds no name for."""
    names = {row.id: display_label(row) for row in rows}
    return lambda project_id: names.get(project_id, OTHER_STORE_PROJECT)


def _named(
    rows: list[sa.Row[Any]], *, name: Callable[[UUID], str], kind: LibraryFolderClashKind,
) -> list[ProjectFolder]:
    return [
        ProjectFolder(folder=Path(folder), project_name=name(project_id), kind=kind, project_id=None)
        for project_id, folder in rows
    ]


#: The queries ``_library_folders`` reads its rows from.
_LIBRARY_QUERIES = (_NAMES, _LIBRARY)


def _library_folders(rows: _Rows) -> list[ProjectFolder]:
    return _named(rows[_LIBRARY], name=_namer(rows[_NAMES]), kind="library")


def other_stores_library_folders(*, db_uri: str) -> list[ProjectFolder]:
    """Every project's own Library folder the other stores of this build keep, as saved, with its project's name."""
    return [folder for store in _each_store(db_uri=db_uri, queries=_LIBRARY_QUERIES, take=_library_folders)
            for folder in store]


#: The queries ``_save_folders`` reads its rows from.
_SAVE_QUERIES = (_NAMES, _LIBRARY, _MEMORY, _PROFILES, _PROJECT_PATHS, _RESOURCES, _EXTRA)


def _save_folders(rows: _Rows) -> OtherStoresFolders:
    name = _namer(rows[_NAMES])
    resources = [(project_id, _RESOURCE.validate_python(stored)) for project_id, stored in rows[_RESOURCES]]
    in_place = [
        (project_id, folder, in_place_kind(resource=resource)) for project_id, resource in resources
        if (folder := in_place_folder(resource=resource)) is not None
    ]
    return OtherStoresFolders(
        memory_folders=[Path(path) for (path,) in rows[_MEMORY]],
        claude_profiles=[Path(profile) for (profile,) in rows[_PROFILES]],
        library_folders=_named(rows[_LIBRARY], name=name, kind="library"),
        project_folders=[
            *_named(rows[_PROJECT_PATHS], name=name, kind="location"),
            *(
                ProjectFolder(folder=Path(folder), project_name=name(project_id), kind=kind, project_id=None)
                for project_id, folder, kind in in_place
            ),
        ],
        extra_folders=[
            ProjectFolder(folder=Path(folder), project_name=name(project_id), kind="extra", project_id=None)
            for project_id, folders in rows[_EXTRA] for folder in folders
        ],
    )


def other_stores_folders(*, db_uri: str) -> OtherStoresFolders:
    """Every folder of the other stores of this build that a Library folder may not overlap
    (``OtherStoresFolders``)."""
    found = OtherStoresFolders()
    for store in _each_store(db_uri=db_uri, queries=_SAVE_QUERIES, take=_save_folders):
        found.memory_folders += store.memory_folders
        found.claude_profiles += store.claude_profiles
        found.library_folders += store.library_folders
        found.project_folders += store.project_folders
        found.extra_folders += store.extra_folders
    return found
