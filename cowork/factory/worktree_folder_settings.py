"""The folders a person chooses for new Factory worktrees on this computer."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from sqlalchemy import JSON, column, inspect, table
from sqlmodel import Session, col, select

from cowork.coding.engines.codex_config import within
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.models import FactoryProjectLibraryFolder, FactoryProjectWorktreeFolder, FactoryWorktree
from cowork.factory.worktree_roots import (
    FACTORY_FOLDER,
    WorktreeFolderError,
    check_existing_manager_dirs,
    checked_pick,
    legacy_root,
    validate_pick,
)
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.setting import Setting
from cowork.services.projects import ProjectService


class WorktreeFolderWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folder: str | None


class WorktreeFolderSetting(BaseModel):
    folder: str | None
    default_folder: str | None


def _default_key(owner: str) -> str:
    # Factory owns this sidecar setting. The generic settings API and environment importer
    # expose only registered UserSettings keys, so writes always pass the Factory checks.
    return _DEFAULT_PREFIX + sha256(owner.encode()).hexdigest()


_DEFAULT_PREFIX = "factory_worktrees_folder."


def saved_worktree_roots(session: Session) -> list[Path]:
    """The worktrees root each saved choice makes, every owner's default and every Project's own: the chosen
    folder's ``FACTORY_FOLDER``, present or not."""
    defaults = session.exec(select(Setting.value).where(
        Setting.scope.is_(None), col(Setting.key).startswith(_DEFAULT_PREFIX, autoescape=True),
    ))
    chosen = session.exec(select(FactoryProjectWorktreeFolder.folder))
    return [Path(folder) / FACTORY_FOLDER for folder in (*defaults, *chosen)]


def _default(session: Session, owner: str) -> Setting | None:
    return session.exec(select(Setting).where(Setting.scope.is_(None), Setting.key == _default_key(owner))).one_or_none()


def _settings(session: Session, owner: str, project: UUID | None) -> WorktreeFolderSetting:
    stored = _default(session, owner)
    default = stored.value if stored else None
    if project is None:
        return WorktreeFolderSetting(folder=default, default_folder=default)
    row = session.get(FactoryProjectWorktreeFolder, (owner, project))
    return WorktreeFolderSetting(folder=row.folder if row else None, default_folder=default)


def get_setting(*, db_uri: str, owner: str, project: UUID | None) -> WorktreeFolderSetting:
    with read_transaction(db_uri=db_uri) as session:
        if project is not None:
            ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project)
        return _settings(session, owner, project)


def saved_extra_folders(session: Session) -> list[str]:
    """Extra-folder grants in this store. Stores preceding their migration have none."""
    if not inspect(session.connection()).has_table("factory_project_extra_folders"):
        return []
    extra = table("factory_project_extra_folders", column("folders", JSON))
    return [folder for folders in session.execute(select(extra.c.folders)).scalars() for folder in folders]


def _check_extra_folders(session: Session, picked: Path) -> None:
    managed = picked / FACTORY_FOLDER
    for folder in saved_extra_folders(session):
        try:
            path = Path(folder).resolve()
        except (OSError, RuntimeError):
            raise WorktreeFolderError(
                "worktrees_folder_overlap",
                "Cowork can’t check an extra folder. Check the folders listed in Project settings.",
            ) from None
        if within(path=managed, roots=[path]) or within(path=path, roots=[managed]):
            raise WorktreeFolderError(
                "worktrees_folder_overlap",
                "Choose a folder outside the extra folders listed in Project settings.",
            )


def _check_library_folders(session: Session, picked: Path) -> None:
    # A Project's own Library folder is listed and watched at any depth, so a worktree in it would
    # list the repository's Markdown files as the person's pages. The Library folder's Save refuses
    # the same overlap from its side, as ``library_folder_worktrees_folder`` (``cowork.factory.library_folder``).
    from cowork.factory.library_folder import overlaps_a_folder

    folders = session.exec(select(FactoryProjectLibraryFolder.folder)).all()
    if overlaps_a_folder(folder=picked / FACTORY_FOLDER, folders=(Path(folder) for folder in folders)):
        raise WorktreeFolderError(
            "worktrees_folder_library",
            "Choose a worktrees folder outside each Project’s Library folder.",
        )


def all_worktree_roots(session: Session) -> list[Path]:
    """Every folder Factory keeps worktrees in for this store: the original root under the
    account home, the ``_cowork-factory`` folder of each chosen default and Project folder
    (``saved_worktree_roots``), and the root each worktree not yet removed recorded, which an
    earlier setting may have chosen, as ``project_extra_folders.overlap_folders`` reads them."""
    recorded = session.exec(
        select(FactoryWorktree.root_path)
        .where(col(FactoryWorktree.removed_at).is_(None), col(FactoryWorktree.root_path).is_not(None))
        .distinct()
    ).all()
    return [legacy_root(), *saved_worktree_roots(session), *(Path(root) for root in recorded if root is not None)]


def save_setting(*, db_uri: str, owner: str, project: UUID | None, folder: str | None) -> WorktreeFolderSetting:
    picked = validate_pick(folder) if folder is not None else None
    with write_transaction(db_uri=db_uri) as session:
        if project is not None:
            ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project)
        if picked is not None:
            _check_extra_folders(session, picked)
            _check_library_folders(session, picked)
        if project is None:
            stored = _default(session, owner)
            if picked is None:
                if stored is not None:
                    session.delete(stored)
            else:
                stored = stored or Setting(key=_default_key(owner), value=str(picked))
                stored.value = str(picked)
                session.add(stored)
        elif picked is None:
            existing = session.get(FactoryProjectWorktreeFolder, (owner, project))
            if existing is not None:
                session.delete(existing)
        else:
            session.merge(FactoryProjectWorktreeFolder(owner_user_id=owner, project_id=project, folder=str(picked)))
        session.flush()
        return _settings(session, owner, project)


def _unavailable(override: bool):
    from cowork.factory.worktrees import WorktreeRefused

    if override:
        return WorktreeRefused(
            "worktrees_folder_project_unavailable",
            "This project’s worktrees folder is missing or can’t hold worktrees. Choose another in Project settings.",
        )
    return WorktreeRefused(
        "worktrees_folder_default_unavailable",
        "Your worktrees folder is missing or can’t hold worktrees. Choose another in Settings › Factory › Work.",
    )


@contextmanager
def folder_at_start(*, db_uri: str, owner: str, project_id: str | None) -> Iterator[Path]:
    """Keep the chosen setting's source until all of this preparation's directories have been opened."""
    from cowork.factory.worktrees import WorktreeLocationUnavailable

    try:
        project = UUID(project_id) if project_id else None
    except ValueError:
        project = None
    with read_transaction(db_uri=db_uri) as session:
        settings = _settings(session, owner, project)
        override = settings.folder if project is not None else None
        folder = override or settings.default_folder
        root = legacy_root()
        if folder is not None:
            try:
                picked = checked_pick(folder)
                root = picked / FACTORY_FOLDER
                check_existing_manager_dirs(root)
                _check_extra_folders(session, picked)
                _check_library_folders(session, picked)
            except WorktreeFolderError as error:
                raise _unavailable(bool(override)) from error
    try:
        yield root
    except WorktreeLocationUnavailable as error:
        # An old worktree can still live under a previous setting. Direct the user to the
        # current setting only if it actually controls the directory that failed.
        if folder is None or root != error.root:
            raise
        raise _unavailable(bool(override)) from error


def effective_root(*, db_uri: str, owner: str, project_id: str | None) -> Path:
    with folder_at_start(db_uri=db_uri, owner=owner, project_id=project_id) as root:
        return root
