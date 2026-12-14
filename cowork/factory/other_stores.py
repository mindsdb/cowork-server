"""The folders the other stores on this desktop keep, which a folder setting in the served store may not overlap.

One OS user's desktop serves several stores, each in a sidecar of its own: each account's root and each
organization's store in that root's ``ORGS_FOLDER``. The account that owns the desktop's shared home keeps its root
there, and every other account keeps its root in the shared home's ``ACCOUNTS_FOLDER`` (cowork's
src/main/account-data.ts). A Claude Code tab that any of them launched writes into the memory folder its store keeps,
and each store's start lists its projects' Library folders, all on one disk. So a Library folder here and a memory
folder there, or the other way round, would still share a folder, and one organization's agent memory would list as
another's project pages. A Library folder's Save reads every other store's memory folders and the config folder each
of its hosted Claude Code tabs ran with, and Claude Code's memory folder reads every other store's Library folders.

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
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.pool import NullPool
from sqlmodel import SQLModel, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.common.paths import cowork_home, shared_cowork_home
from cowork.db.session import sqlite_database_file
from cowork.factory.backup import read_only_uri
from cowork.factory.contract import ACCOUNTS_FOLDER, ORGS_FOLDER, QUARANTINE_PREFIX, STORE_DATABASE
from cowork.factory.environment import process_quarantine_bucket
from cowork.factory.models import FactoryHostedTab, FactoryProjectLibraryFolder, MemoryFolderRow

logger = logging.getLogger(__name__)


def _home() -> Path:
    """The desktop's shared home: ``COWORK_SHARED_HOME`` for a second account's sidecar, else this sidecar's home."""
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
    """Each folder in ``folder`` that a desktop process may serve, sorted: a real folder, not a link or a junction,
    other than a quarantine bucket no process serves again. None while ``folder`` isn't there."""
    bucket = process_quarantine_bucket()
    try:
        if not folder.is_dir():
            return []
        return [
            entry for entry in sorted(folder.iterdir())
            if (not entry.name.startswith(QUARANTINE_PREFIX) or entry.name == bucket)
            and not entry.is_symlink() and not entry.is_junction() and entry.is_dir()
        ]
    except OSError as error:
        _unread(error=error, folder=folder)
        return []


def _identity(*, file: Path) -> tuple[int, int] | None:
    """The regular file ``file`` on disk, or None when it isn't one."""
    try:
        found = os.stat(file)
    except OSError:
        return None
    return (found.st_dev, found.st_ino) if stat.S_ISREG(found.st_mode) else None


def _other_databases(*, db_uri: str) -> list[Path]:
    """Each store's database on this desktop but the served one, once each: the shared home's, each account root's in
    its ``ACCOUNTS_FOLDER``, this sidecar's own root's, and each organization's in a root's ``ORGS_FOLDER``."""
    home = _home()
    roots = [home, *_served_folders(folder=home / ACCOUNTS_FOLDER), cowork_home()]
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


def _values(*, database: Path, model: type[SQLModel], column: str, query: SelectOfScalar[str]) -> list[str]:
    """What ``query`` reads from ``database`` on a read-only connection, or nothing while the store's factory lineage
    hasn't made ``model``'s table or its ``column``."""
    engine = sa.create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(read_only_uri(database=database), uri=True, check_same_thread=False),
        poolclass=NullPool,
    )
    try:
        with engine.connect() as connection:
            found = sa.inspect(connection)
            if not found.has_table(model.__tablename__) or column not in {
                made["name"] for made in found.get_columns(model.__tablename__)
            }:
                return []
            return list(connection.execute(query).scalars())
    finally:
        engine.dispose()


def _other_stores_folders(
    *, db_uri: str, model: type[SQLModel], column: str, query: SelectOfScalar[str],
) -> list[Path]:
    folders: list[Path] = []
    for database in _other_databases(db_uri=db_uri):
        try:
            folders += [Path(folder) for folder in _values(database=database, model=model, column=column, query=query)]
        except (OSError, sqlite3.Error, sa.exc.SQLAlchemyError) as error:
            _unread(error=error, folder=database.parent)
    return folders


def other_stores_memory_folders(*, db_uri: str) -> list[Path]:
    """Every Claude Code memory folder the other stores on this desktop keep, any owner's default or any project's
    own, as stored."""
    return _other_stores_folders(db_uri=db_uri, model=MemoryFolderRow, column="path", query=select(MemoryFolderRow.path))


def other_stores_claude_profiles(*, db_uri: str) -> list[Path]:
    """The config folder each hosted Claude Code tab of the other stores on this desktop ran with, as its spawn
    recorded it (``FactoryHostedTab.claude_config_dir``)."""
    return _other_stores_folders(
        db_uri=db_uri, model=FactoryHostedTab, column="claude_config_dir",
        query=select(FactoryHostedTab.claude_config_dir).where(col(FactoryHostedTab.claude_config_dir).is_not(None)),
    )


def other_stores_library_folders(*, db_uri: str) -> list[Path]:
    """Every project's own Library folder the other stores on this desktop keep, as saved."""
    return _other_stores_folders(
        db_uri=db_uri, model=FactoryProjectLibraryFolder, column="folder", query=select(FactoryProjectLibraryFolder.folder),
    )
