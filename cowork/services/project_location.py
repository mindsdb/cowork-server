"""The folders New project refuses as a new project's Location.

A project's chats and agents work in its Location in place and edit its files without asking, so a Location may
not be, hold or sit inside a folder with the person's agent settings or keys, one where Cowork keeps its own data,
or one where another project's agents already work. Each check reuses the list another folder pick already refuses:
the Extra folders row's agent config folders (``project_extra_folders``), the folders with Cowork's own data that
no chat's working folder or Library folder may overlap (``private_stores.app_data_roots``), and the folders the
Library folder's Save compares (``library_folder._refuse_overlaps``)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import inspect
from sqlmodel import Session

from cowork.coding.engines.codex_config import within
from cowork.common.private_stores import app_data_roots
from cowork.factory.library_folder import (
    _in_place_folders,
    _other_projects_extra_folders,
    real_folder,
    real_folders_overlap,
)
from cowork.factory.models import FactoryProjectExtraFolders, FactoryProjectWorktreeFolder, FactoryWorktree
from cowork.factory.other_stores import OtherStoresFolders, ProjectFolder
from cowork.factory.project_extra_folders import claude_config_folders, folders_overlap, other_user_config_folders
from cowork.factory.worktree_folder_settings import all_worktree_roots
from cowork.schemas.projects import ProjectLocationRefusal


class ProjectLocationRefused(ValueError):
    """Create's refusal of the folder a new project would take as its Location. Create stores nothing."""

    def __init__(self, *, code: ProjectLocationRefusal, folder: Path, project_name: str | None = None) -> None:
        self.code = code
        self.folder = folder
        super().__init__(_reason(code=code, folder=folder, project_name=project_name))


def _reason(*, code: ProjectLocationRefusal, folder: Path, project_name: str | None) -> str:
    if code is ProjectLocationRefusal.agent_config:
        why = (
            "is, holds or sits inside a folder with your agents' settings or keys, such as ~/.ssh or ~/.claude, "
            "and a project's agents edit files in its Location without asking"
        )
    elif code is ProjectLocationRefusal.cowork_data:
        why = "is, holds or sits inside a folder where Cowork keeps its own data and keys, such as ~/.anton"
    elif project_name is None:
        why = "is, holds or sits inside a folder where Factory keeps worktrees"
    else:
        why = f"is, holds or sits inside a folder where the project '{project_name}' has its agents work"
    return f"Cowork can't use '{folder}' as this project's Location: it {why}. Choose another folder."


def _has_factory_tables(*, session: Session) -> bool:
    """Whether the store holds the Factory tables that name extra folders and worktree roots. A store a sidecar
    with no Factory migrations made holds none, so no project in it lists one."""
    tables = inspect(session.connection())
    return all(
        tables.has_table(model.__tablename__)
        for model in (FactoryProjectExtraFolders, FactoryProjectWorktreeFolder, FactoryWorktree)
    )


def refuse_location(*, session: Session, folder: Path, others: OtherStoresFolders) -> None:
    """Raise ``ProjectLocationRefused`` for ``folder``, already resolved, when a new project may not take it as its
    Location. The checks run in this order: an agent config or key folder, Cowork's own data
    (``app_data_roots``), a folder where a project's agents work in place in this store or another store of this
    build (``others``, read before the store's writer lock), and a folder Factory keeps worktrees in."""
    if folders_overlap(path=folder, folders=[*claude_config_folders(), *other_user_config_folders()]):
        raise ProjectLocationRefused(code=ProjectLocationRefusal.agent_config, folder=folder)
    data = [root.expanduser().resolve() for root in app_data_roots()]
    if within(path=folder, roots=data) or any(within(path=root, roots=(folder,)) for root in data):
        raise ProjectLocationRefused(code=ProjectLocationRefusal.cowork_data, folder=folder)
    real = real_folder(folder=folder)
    factory = _has_factory_tables(session=session)
    agents_work: list[ProjectFolder] = [
        *_in_place_folders(session=session, project_id=None),
        *(_other_projects_extra_folders(session=session, project_id=None) if factory else []),
        *others.project_folders, *others.extra_folders,
    ]
    for each in agents_work:
        if real_folders_overlap(left=real, right=real_folder(folder=each.folder)):
            raise ProjectLocationRefused(
                code=ProjectLocationRefusal.project_folder, folder=folder, project_name=each.project_name,
            )
    roots = all_worktree_roots(session) if factory else []
    if any(real_folders_overlap(left=real, right=real_folder(folder=root)) for root in roots):
        raise ProjectLocationRefused(code=ProjectLocationRefusal.project_folder, folder=folder)
