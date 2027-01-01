from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import logging
import os
import re
import secrets
import threading
from pathlib import Path
from uuid import UUID, uuid4

import sqlalchemy as sa

from cowork.common.logger import log_context
from cowork.common.paths import (
    PinnedDir,
    dir_mkdir,
    dir_rename,
    dir_rmdir,
    dir_rmtree,
    pinned_dir,
    safe_join,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import (
    ScopedSession,
    TenantScope,
    scoped_storage_root,
    tenant_scope_required,
    unsafe_unscoped_session,
)
from cowork.models.project import Project
from cowork.services.project_access import is_org_general
from cowork.services.shared_resources import RESOURCE_LOCK_TIMEOUT_SECONDS
from cowork.turnqueue.redis_client import SYNC_CALL_BUDGET_S, redis_deadline

if TYPE_CHECKING:
    from cowork.coding.project_models import ProjectResource
    from cowork.factory.other_stores import OtherStoresFolders, ProjectFolder
    from cowork.services.skills import ProjectReferenceRewrite

logger = logging.getLogger(__name__)


GENERAL_PROJECT = "general"
GENERAL_PROJECT_ID = UUID("00000000-0000-0000-0000-000000000001")

# Name prefix of the hidden project each side of a model comparison runs in.
# Reserved by construction: `_sanitize_name` strips leading `-._`, so no
# project a person names can start with it, and only
# `create_comparison_sandbox` bypasses the sanitizer. The prefix is the whole
# marker -- no column -- because every reader that must tell a sandbox apart
# (the filesystem artifact scan, the publish path) sees a directory name, not
# a row.
COMPARISON_SANDBOX_PREFIX = "_comparison-"


# Name prefix of a person's built-in private project (ENG-4943), one per
# person in an org. It read as "General" until ENG-5823 and now reads as
# "My workspace" (OWN_DEFAULT_LABEL); its person may rename the label, never
# the slug. Reserved like COMPARISON_SANDBOX_PREFIX: `_sanitize_name` strips a
# leading `_`, so only `ProjectService.ensure_own_default` makes one. It
# answers to `general` wherever a project is named for its default, such as
# a skill scoped to `general` (cowork.services.skills._used_in).
OWN_GENERAL_PREFIX = "_general-"


def is_own_general(name: str | None) -> bool:
    """Whether a project name is a person's built-in private project."""
    return bool(name) and name.startswith(OWN_GENERAL_PREFIX)


def is_comparison_sandbox(name: str | None) -> bool:
    """Whether a project name belongs to a model-comparison side."""
    return bool(name) and name.startswith(COMPARISON_SANDBOX_PREFIX)


def path_in_comparison_sandbox(path: Path | str) -> bool:
    """Whether any component of `path` is a comparison sandbox's directory.

    Any component rather than a fixed depth: artifacts sit at
    `<project>/.anton/artifacts` for a project and deeper for a legacy
    conversation workspace, and callers hand in either. A folder the user chose
    that happens to be named like a sandbox reads as one, which only ever
    refuses something (publishing); it never grants anything.
    """
    return any(part.startswith(COMPARISON_SANDBOX_PREFIX) for part in Path(path).parts)

# The local deployment's project-name namespace, mirroring the distributed
# lock an org create takes on `SKILL_PROJECT_REFERENCES`. `projects.name` has
# no unique index, so every name allocation is a read with nothing behind it,
# and `mkdir` only arbitrates one allocated create against another.
#
# Process-local is enough only because it is taken exactly where the
# distributed lock is not: on the single-process desktop sidecar. Do not reuse
# it on a cloud path, where replicas would each hold their own.
_LOCAL_NAME_LOCK = threading.Lock()

# Bounded on purpose. The locked region stats paths the user chose, and a
# chosen folder on a mount that has gone away blocks in the kernel. Unbounded,
# one dead mount would wedge every create and rename in the process; the
# endpoints are sync, so the waiters would also hold anyio threadpool slots.
_NAME_LOCK_TIMEOUT_SECONDS = RESOURCE_LOCK_TIMEOUT_SECONDS

_NAME_DISALLOWED = re.compile(r"[^A-Za-z0-9._-]+")
_NAME_HYPHEN_RUNS = re.compile(r"-{2,}")
_WIN_RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_NAME_MAX_LEN = 48
_NAME_FALLBACK = "untitled-project"
_DISPLAY_NAME_MAX_LEN = 255


def display_label(project: "Project") -> str:
    """The name a person reads for this project.

    The ONE place that answers "which field do we show". `display_name` holds
    what the user typed; it is NULL on every row created before that column
    existed, and those fall back to the slug so they render exactly as they
    always have (ENG-1676).

    Never use this to address anything. `name` is the directory, the URL
    segment and the lookup key, and it stays that way.
    """
    # getattr, not attribute access: the harness passes project-shaped objects
    # (SimpleNamespace in tests, and any caller predating the column), and a
    # label helper must not be the thing that raises.
    label = getattr(project, "display_name", None)
    if label:
        return label
    if is_own_general(project.name):
        # A built-in project's slug is an id, never something to read.
        from cowork.services.project_access import OWN_DEFAULT_LABEL

        return OWN_DEFAULT_LABEL
    return project.name


def _rename_rewrites_skill_store(scope: TenantScope) -> bool:
    """Whether a project rename under ``scope`` rewrites the project names in
    the scope's skill store.

    Skills name their projects by name, and a name is unique only inside one
    partition. Where skills stay shared while projects are each person's own,
    one store's skill names every person's same-named project, so rewriting
    it for one person's rename would take the skill from everyone else's: the
    store is left alone, and the renamed project loses the skill until
    someone scopes it again. Everywhere else the store a rename rewrites is
    no wider than the project's own partition. With projects shared and
    skills personal that is the renamer's own store, and other people's
    skills keep the old project name.

    A deployment that trusts identity headers decides from its own list, not
    from the scope: the operator view (LOCAL_SCOPE) partitions nothing, yet
    its rename of a base project would still rewrite the one shared store.
    """
    settings = get_app_settings()
    if settings.trust_identity_headers:
        personal = settings.personal_resources
        return not (
            PersonalResource.PROJECTS in personal and PersonalResource.SKILLS not in personal
        )
    return not (
        scope.partitioned_for(PersonalResource.PROJECTS)
        and not scope.partitioned_for(PersonalResource.SKILLS)
    )


def projects_root(*, scope: TenantScope | None) -> Path:
    """The projects root for ``scope``: org- or person-keyed where projects
    are partitioned, the unkeyed root otherwise. The one expression for the
    projects store, so ProjectService's own root, the artifact scan and the
    workspace-path resolver can never key it differently."""
    return scoped_storage_root(
        Path(get_app_settings().project.root_dir), scope, store="projects"
    )


class ProjectNotFoundError(ValueError):
    """The requested project is absent from the caller's scoped view."""


class ProjectNameLockBusyError(Exception):
    """The project-name lock could not be taken in time.

    Deliberately not a `ValueError`: the endpoints map that to 400, and this is
    a retryable 503. Nothing about the request is wrong.
    """


class ProjectPathNotAllowedError(ValueError):
    """A caller chose a project folder on a deployment that does not allow one."""


def library_folder_overlap(*, folder: str | Path, project_name: str, removes_a_remote: bool = False) -> str:
    """Why a project can't take `folder`, which equals, sits inside or holds
    the own Library folder of the project `project_name`
    (`LibraryFolderOwners`). With `removes_a_remote`, the
    change only removes a checkout's remote, so the text says why that
    matters and what the person can do instead."""
    overlap = f"'{folder}' is the Library folder of the project '{project_name}', sits inside it, or holds it."
    if removes_a_remote:
        return f"{overlap} A checkout with no remote is where agents work in place, so keep its remote."
    return f"{overlap} Choose another folder."


class LibraryFolderOwners:
    """The projects whose own Factory Library folder a folder equals, sits
    inside or holds: in this store, and in the other stores of this build
    (``cowork.factory.other_stores``). A project's chats and agents work in
    its own folder in place, and Factory's agents in each folder it lists and
    each checkout with no remote, so the files they work on would list as the
    Library folder's project's pages, as a worktree's would. A project refuses
    such a folder, and the Library folder's Save refuses the same overlap from
    its side (``cowork.factory.library_folder``). Both compare folders as
    their volume opens them (``real_folders_overlap``), so on a volume that
    tells case apart ``Notes`` neither is nor holds ``notes``.

    A comparison reads the disk, and a saved Library folder may sit on a slow
    share, so each pair of folders is compared once per instance. The other
    stores are read once per instance (``read_other_stores``), since this
    store's lock doesn't guard them. A caller that must check under the
    store's writer lock reads the other stores, and checks each folder it
    knows of, before it takes the lock, so the check under the lock reads the
    disk only for a row saved since."""

    def __init__(self, session: ScopedSession) -> None:
        self.session = session
        self._others: list[ProjectFolder] | None = None
        self._overlaps: dict[tuple[str, str], bool] = {}

    def read_other_stores(self, *, found: list[ProjectFolder] | None = None) -> list[ProjectFolder]:
        """The other stores' Library folders, read once per instance. A
        caller that checks a folder under this store's writer lock calls this
        before it takes the lock. A caller that has read the other stores
        already (``other_stores.other_stores_folders``) passes their Library
        folders as ``found``, so no store is read twice."""
        from cowork.factory.other_stores import other_stores_library_folders

        if self._others is None and found is not None:
            self._others = found
        if self._others is None:
            url = self.session.get_bind().url.render_as_string(hide_password=False)
            self._others = other_stores_library_folders(db_uri=url)
        return self._others

    def _saved(self) -> list[ProjectFolder]:
        from cowork.factory.models import FactoryProjectLibraryFolder
        from cowork.factory.other_stores import ProjectFolder

        others = self.read_other_stores()
        self.session.reach_factory_rows()
        rows = self.session.exec(
            self.session.select(FactoryProjectLibraryFolder).order_by(FactoryProjectLibraryFolder.folder)
        ).all()
        here = []
        for row in rows:
            owner = self.session.get(Project, row.project_id)
            name = display_label(owner) if owner else str(row.project_id)
            here.append(ProjectFolder(
                folder=Path(row.folder), project_name=name, kind="library", project_id=row.project_id,
            ))
        return [*here, *others]

    def _overlap(self, *, path: Path, saved: Path) -> bool:
        from cowork.factory.library_folder import real_folder, real_folders_overlap

        key = (str(path), str(saved))
        if key not in self._overlaps:
            self._overlaps[key] = real_folders_overlap(left=real_folder(folder=path), right=real_folder(folder=saved))
        return self._overlaps[key]

    def owner(self, *, path: Path) -> str | None:
        """The name of the first project whose own Library folder ``path``
        equals, sits inside or holds, or None when it overlaps none."""
        from cowork.factory.models import FactoryProjectLibraryFolder

        if not self.session.has_table(FactoryProjectLibraryFolder):
            return None
        for saved in self._saved():
            if self._overlap(path=path, saved=saved.folder):
                return saved.project_name
        return None


class ProjectInUseError(Exception):
    """Another person still has conversations or schedules in a shared project.

    Not a `ValueError`, which the endpoints map to 400: the request is fine,
    and the endpoint answers 409 until those rows are gone.
    """


@dataclass
class ProjectRenameStage:
    """Filesystem changes held open until the project transaction commits."""

    project_id: UUID
    old_name: str
    new_name: str
    old_path: Path
    new_path: Path
    skill_rewrites: list["ProjectReferenceRewrite"]
    directory_moved: bool = False
    skill_rewrites_applied: bool = False


def partition_of(scope: TenantScope) -> str | None:
    """The partition of the shared root that holds `scope`'s projects, or None
    when its projects are not kept per person."""
    if not scope.partitioned_for(PersonalResource.PROJECTS) or scope.org_id is None:
        return None
    return str(scope.org_id)


#: The shared root with its links resolved, by the value configured for it.
_RESOLVED_SHARED_ROOTS: dict[str, Path] = {}


def resolve_shared_root() -> Path:
    """Resolve the configured shared root's links and keep the answer for
    `resolved_shared_root`. File store work: the lifespan runs it once on the
    file store's threads, before the port binds, so a database unit that
    checks a project's partition makes no file store call. A shared root
    whose link changes while the server runs keeps its startup answer."""
    configured = get_app_settings().storage.shared_root
    resolved = Path(os.path.realpath(configured))
    _RESOLVED_SHARED_ROOTS[configured] = resolved
    return resolved


def resolved_shared_root() -> Path:
    """The shared root `resolve_shared_root` resolved at startup, as
    `sits_in_another_partition` compares against it. Resolved here only when
    the configured value changed since, as a test's does. A check over every
    project reads it once and passes it in."""
    resolved = _RESOLVED_SHARED_ROOTS.get(get_app_settings().storage.shared_root)
    return resolved if resolved is not None else resolve_shared_root()


def sits_in_another_partition(
    path: str, *, partition: str | None, shared_root: Path | None = None
) -> bool:
    """Whether a project folder at `path` sits in a partition of the shared
    root other than `partition`, the caller's (partition_of).

    Rows are stored resolved (`_project_path`), so a project recorded while
    the person's partition folder was a link to someone else's, which agent
    code from before the code sandbox could leave, names that person's
    folder, and still names it once the link is gone. No folder on that path
    is a link any more, so a walk that refuses links can't tell it apart.
    It compares against the shared root resolved at startup
    (`resolved_shared_root`), or `shared_root` when a check over every
    project passes it in, so it does no file store work and a database unit
    may run it.
    """
    if partition is None:
        return False
    root_parts = (shared_root or resolved_shared_root()).parts
    # The first folder below the shared root, compared by parts,
    # case-sensitive: on POSIX paths the same answer as Path.relative_to,
    # without its walk over every parent. A partition needs an org, so this
    # runs only in MindsHub mode, never on the desktop.
    parts = Path(path).parts
    if len(parts) <= len(root_parts) or parts[: len(root_parts)] != root_parts:
        return False
    name = parts[len(root_parts)]
    try:
        is_partition = str(UUID(name)) == name
    except ValueError:
        return False
    return is_partition and name != partition


class ProjectService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session
        #: The projects whose own Library folder an adopted folder, or a
        #: folder a new project lists, overlaps. A caller that stages a
        #: project's folders hands this to its ``ProjectRepositoryService``,
        #: so the other stores are read once.
        self.library_folders = LibraryFolderOwners(session)

    def ensure_general_for_scope(self) -> Project | None:
        """The caller's default project, provisioned on demand.

        Desktop keeps the seeded GENERAL row, re-pointed when the projects root
        has moved since it was seeded, and so does a personal scope that keeps
        projects shared. Org mode gives each org its own row and directory, and
        a personal scope that keeps projects per person gives each person's
        partition its own: one seeded id can't serve N tenants (the first org
        claimed it, the rest got None → 404). `uq_projects_default_per_org`
        holds one per org_id. Idempotent — called on every request.

        In MindsHub mode this is the org's General, shared with everyone; a
        person's default is their own (`ensure_default_for_caller`, ENG-4943).
        """
        scope = self.session.scope
        if not scope.partitioned_for(PersonalResource.PROJECTS) or scope.org_id is None:
            project = self.session.get(Project, GENERAL_PROJECT_ID)
            if project is not None:
                # Defensive, and keyed off the deployment rather than this
                # branch: no caller reaches here on an org deployment today,
                # but this row is NULL-org, so re-pointing it from a local
                # scope would write it outside every org partition.
                if get_app_settings().tenancy_mode != "org":
                    self._repoint_if_stale(project, keep_populated=False)
                self.ensure_dir_exists(project)
            return project

        existing = self.get_project_by_name_or_none(GENERAL_PROJECT)
        if existing is not None:
            self._repoint_if_stale(existing)
            self.ensure_dir_exists(existing)
            return existing

        path = self._project_path(GENERAL_PROJECT)
        self._mkdir_in_root(path, exist_ok=True)
        self._insert_general_if_absent(path)
        return self.get_project_by_name_or_none(GENERAL_PROJECT)

    def ensure_default_for_caller(self) -> Project | None:
        """The caller's default project: in MindsHub mode the private project
        they picked, else their built-in "My workspace" (`ensure_own_default`,
        ENG-4943, ENG-5823); elsewhere, and for work with no person in scope,
        the deployment's or org's General (`ensure_general_for_scope`)."""
        if self._per_person():
            return self.ensure_own_default()
        return self.ensure_general_for_scope()

    def _per_person(self) -> bool:
        """Whether projects are each person's own until shared (ENG-4943):
        MindsHub mode, for a person."""
        from cowork.services.project_access import visibility_applies

        return visibility_applies(self.session.scope)

    def own_default_or_none(self) -> Project | None:
        """The person's current default project (ENG-5823): the private
        project they picked, else their built-in one. None until either is
        provisioned."""
        from cowork.services.project_access import own_default_row

        row = own_default_row(self.session, self.session.scope.user_id)
        return self.session.get(Project, row.project_id) if row is not None else None

    def builtin_personal_or_none(self, owner_user_id: str | None = None) -> Project | None:
        """A person's built-in "My workspace" (the caller's, unless
        `owner_user_id` names another), found by its reserved slug prefix and
        its owner, whether or not it is their default."""
        from cowork.models.project_access import ProjectAccess

        owner = owner_user_id or self.session.scope.user_id
        if not owner:
            return None
        return self.session.exec(
            self.session.select(Project)
            .join(ProjectAccess, ProjectAccess.project_id == Project.id)  # type: ignore[arg-type]
            .where(
                ProjectAccess.owner_user_id == owner,  # type: ignore[arg-type]
                Project.name.startswith(OWN_GENERAL_PREFIX, autoescape=True),  # type: ignore[union-attr]
            )
            .order_by(Project.created_at)  # type: ignore[arg-type]
        ).first()

    def ensure_own_default(self, *, make_dir: bool = True) -> Project:
        """The person's current default project, with their built-in "My
        workspace" provisioned if it is missing. The built-in project becomes
        the default only when the person has none, as on first use or once
        the default they picked was deleted (ENG-5823)."""
        current = self.own_default_or_none()
        builtin = current if current is not None and is_own_general(current.name) else None
        if builtin is None:
            builtin = self.builtin_personal_or_none() or self._provision_builtin_personal(
                make_dir=make_dir, as_default=current is None
            )
        if current is None:
            current = self._default_to_builtin(builtin)
        if make_dir:
            self.ensure_dir_exists(current)
        return current

    def _default_to_builtin(self, builtin: Project) -> Project:
        """Make `builtin` the caller's default when they have none; the loser
        of a race adopts the winner's default."""
        from cowork.services.project_access import stage_default

        current = self.own_default_or_none()
        if current is not None:
            return current
        try:
            stage_default(self.session, builtin, self.session.scope.user_id)
            self.session.commit()
        except sa.exc.IntegrityError:
            self.session.rollback()
            current = self.own_default_or_none()
            if current is None:
                raise
            return current
        return builtin

    def _provision_builtin_personal(self, *, make_dir: bool, as_default: bool) -> Project:
        """The person's built-in project, made on first use: a private project
        read as "My workspace", in a folder of its own (`_general-<id>`: names
        stay unique per org on disk). Made the default when `as_default`;
        `uq_project_access_default_per_owner` holds one per person, so the
        loser of a race adopts the winner's row.

        With `make_dir` off this is database work only, as a listing's
        database unit may do: the row is written with the path its folder
        will have, and the folder is made on first use (`ensure_dir_exists`,
        or a turn's artifacts folder), as for any project that lost its
        directory."""
        from cowork.models.project_access import ProjectAccess
        from cowork.services.project_access import OWN_DEFAULT_LABEL

        user_id = self.session.scope.user_id
        # The reserved prefix keeps every other create off this name, so the
        # database read is enough to pick it; the access row's index settles
        # the same person's concurrent first requests.
        name = self._unique_name(f"{OWN_GENERAL_PREFIX}{user_id.replace('-', '')[:12]}")
        path = self._project_path(name) if make_dir else self._project_path_without_io(name)
        project = Project(
            name=name,
            display_name=OWN_DEFAULT_LABEL,
            path=str(path),
            is_active=False,
            created_by=user_id,
        )
        try:
            self.session.add(project)
            self.session.flush()
            self.session.add(
                ProjectAccess(project_id=project.id, owner_user_id=user_id, is_default=as_default)
            )
            self.session.commit()
        except sa.exc.IntegrityError:
            self.session.rollback()
            winner = self.builtin_personal_or_none()
            if winner is None:
                raise
            return winner
        if make_dir:
            self._mkdir_in_root(path, exist_ok=True)
        return project

    def _project_path_without_io(self, name: str) -> Path:
        """`_project_path`'s answer without touching the file store: the
        projects root under the shared root resolved at startup
        (`resolved_shared_root`) instead of resolving it now. Only for a name
        this service chose."""
        if not name or _NAME_DISALLOWED.search(name) or name in {".", ".."}:
            raise ValueError("Invalid project name")
        root = self._root_dir()
        configured = Path(get_app_settings().storage.shared_root)
        try:
            root = resolved_shared_root() / root.relative_to(configured)
        except ValueError:
            pass
        return root / name

    def set_default_project(self, project_id: UUID) -> Project:
        """Make a project the caller's default for new tasks (ENG-5823): one
        they own that only they can see, never the org's General
        (project_access.refuse_default_change raises DefaultProjectRefused
        otherwise). The old default's flag is cleared and the new one set in
        one transaction."""
        from cowork.services.project_access import (
            DEFAULT_UNAVAILABLE,
            DefaultProjectRefused,
            lock_project_row,
            refuse_default_change,
            stage_default,
        )

        if not self._per_person():
            raise DefaultProjectRefused(DEFAULT_UNAVAILABLE, 404)
        # Provisions the built-in project first, so it is there to fall back
        # to. It may commit, so it comes before the lock below.
        self.ensure_own_default(make_dir=False)
        # Before anything reads its access row: a sharing save of the same
        # project takes the same lock (_save_project_sharing), so the check
        # below and the save never interleave on PostgreSQL.
        lock_project_row(self.session, project_id)
        project = self.get_project(project_id)
        refuse_default_change(self.session, project)
        try:
            stage_default(self.session, project, self.session.scope.user_id)
            self.session.commit()
        except sa.exc.IntegrityError:
            # Another PUT of the same person's default committed first
            # (uq_project_access_default_per_owner): theirs stands, and the
            # caller reads the resulting state.
            self.session.rollback()
            return self.own_default_or_none() or project
        except Exception:
            self.session.rollback()
            raise
        return project

    def _stage_default_fallback(self, project: Project) -> None:
        """When `project` is someone's default, give the default back to their
        built-in project, in the transaction that deletes it (ENG-5823). The
        old flag is cleared and flushed first, for the unique index."""
        from cowork.services.project_access import access_rows

        row = access_rows(self.session, [project.id]).get(project.id)
        if row is None or not row.is_default:
            return
        row.is_default = False
        self.session.add(row)
        self.session.flush()
        builtin = self.builtin_personal_or_none(row.owner_user_id)
        if builtin is None or builtin.id == project.id:
            # Provisioned, as the default, on the person's next request.
            return
        builtin_row = access_rows(self.session, [builtin.id]).get(builtin.id)
        if builtin_row is not None:
            builtin_row.is_default = True
            self.session.add(builtin_row)

    def default_project_id(self) -> UUID | None:
        """Id of the caller's default project — never the fixed constant.

        Org rows carry their own uuid, so `GENERAL_PROJECT_ID` resolves to None in
        org mode (the seeded row keeps org_id NULL) and every "no project given"
        caller 404'd. Provisions on first use, so it doubles as the bootstrap.
        """
        project = self.ensure_default_for_caller()
        return project.id if project is not None else None

    def _insert_general_if_absent(self, path: Path) -> None:
        """Insert this org's default project unless it already has one.

        Separate method so the no-duplicate property is testable — the caller's
        pre-check would short-circuit before the insert.
        """
        scope = self.session.scope
        # NOT EXISTS narrows the race; `uq_projects_default_per_org` settles it —
        # on Postgres both replicas can pass the check at READ COMMITTED (only
        # SQLite serialises writes). The caller re-reads, so the loser adopts the
        # winner's row. Core insert, not session.add, so created_by is written
        # explicitly rather than stamped by the flush hook: the member who first
        # reaches the org provisions General and becomes its recorded creator,
        # which is what makes its instructions editable without an admin. Rename
        # and delete stay refused for every role, creator included.
        raw = unsafe_unscoped_session(self.session)  # bootstrap op, not query path
        try:
            self._execute_general_insert(raw, path, scope.org_id, scope.user_id)
        except sa.exc.IntegrityError:
            raw.rollback()

    @staticmethod
    def _insert_stmt(raw):
        """Dialect insert with ON CONFLICT DO NOTHING where supported.

        Preferred over catching IntegrityError: on Postgres a failed insert aborts
        the transaction, so the loser would have to roll back work the request may
        still need. Unknown dialects fall back to a plain insert — the caller's
        IntegrityError handler still covers them.
        """
        name = raw.get_bind().dialect.name
        if name == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as dialect_insert
        elif name == "sqlite":
            from sqlalchemy.dialects.sqlite import insert as dialect_insert
        else:
            return sa.insert(Project)
        return dialect_insert(Project)

    def _execute_general_insert(
        self, raw, path: Path, org_id: str | None, created_by: str | None
    ) -> None:
        stmt = self._insert_stmt(raw).from_select(
            ["id", "name", "path", "is_active", "org_id", "created_by"],
            sa.select(
                # type_ is required: a bare literal binds as String and skips
                # the Uuid column's bind processor, so the id is stored in a
                # shape no other lookup matches ("Project not found").
                sa.literal(uuid4(), type_=sa.Uuid()),
                sa.literal(GENERAL_PROJECT),
                sa.literal(str(path)),
                # Active: it is the org's only project at this point, and
                # get_active_project raises when nothing is active.
                sa.literal(True),
                sa.literal(org_id),
                sa.literal(created_by),
            ).where(
                ~sa.exists().where(
                    Project.name == GENERAL_PROJECT,  # type: ignore[arg-type]
                    Project.org_id == org_id,  # type: ignore[arg-type]
                )
            ),
        )
        if hasattr(stmt, "on_conflict_do_nothing"):
            stmt = stmt.on_conflict_do_nothing()
        raw.execute(stmt)
        raw.commit()

    def _in_scoped_root(self, path: Path) -> bool:
        """Whether `path` sits directly in the caller's projects root.

        Shared by _repoint_if_stale and ensure_dir_exists, which had the same
        containment block with the comparison inverted.
        """
        try:
            return path.resolve().parent == self._root_dir().resolve()
        except OSError:
            return False

    def _repoint_if_stale(
        self, project: Project, *, keep_populated: bool = True
    ) -> None:
        """Move a row whose path sits outside the caller's projects root.

        Such a path is one ensure_dir_exists won't recreate, so the row resolves
        to a missing directory forever: an org row seeded before org-keying, or
        the desktop `general` row after the projects root moves.

        `keep_populated` leaves a path holding content where it is, so an org's
        work is never swapped for an empty directory; an unreadable path counts
        as holding content. Local deployments pass False, because a turn
        recreates `skills/` under the row's path on every run, so that path is
        never empty once the project has been used.
        """
        current = Path(project.path)
        if self._in_scoped_root(current):
            return  # already inside the current root
        known_empty = False
        try:
            known_empty = not current.is_dir() or not any(current.iterdir())
        except OSError:
            pass  # unreadable counts as holding content, never as empty
        if keep_populated and not known_empty:
            return  # real content — leave it where it is
        new_path = str(self._project_path(project.name))
        # Core UPDATE, not session.add: the flush hook stamps created_by on any row
        # where it is None, which would attribute the org's system project to
        # whoever happened to trigger the heal.
        raw = unsafe_unscoped_session(self.session)
        raw.execute(
            sa.update(Project).where(Project.id == project.id).values(path=new_path)  # type: ignore[arg-type]
        )
        raw.commit()
        raw.refresh(project)
        logger.info("re-pointed %r off a stale path: %s", project.name, current)
        if not known_empty:
            # The whole workspace moves with the row, not just artifacts:
            # instructions, memory and skills all resolve from this path.
            logger.warning(
                "%r no longer reads its artifacts, memory or instructions from "
                "%s; that directory was left in place",
                project.name,
                current,
            )

    def ensure_dir_exists(self, project: Project) -> None:
        """Recreate a missing directory for a project the caller owns.

        Public because any project can lose its directory (a fresh pod, a wiped
        volume), not just the default one — see project_files._project_dir.

        The row is authoritative; a missing dir is unprovisioned state, not a
        reason to 404 an org out of its own project. Scoped root only, so a
        stale path from another deployment is left alone.
        """
        if Path(project.path).is_dir():
            return
        # Rebuild the target from the (sanitized, containment-checked) name rather
        # than mkdir-ing the stored string, so the value reaching the filesystem
        # is always one _project_path produced — never a raw DB/HTTP value. Only
        # create it when it matches what the row already claims, so a stale or
        # foreign path is left alone rather than silently re-homed here.
        try:
            safe = self._project_path(project.name)
        except ValueError:
            return
        if safe.resolve() != Path(project.path).resolve():
            return
        if self.session.scope.org_mode:
            # A file upload may have inventoried a new personal project
            # just before a failed return removed it. Never recreate a
            # retired path from that snapshot. Hold the row through mkdir.
            current = self.session.select(Project).where(
                Project.id == project.id,
                Project.name == project.name,
                Project.path == project.path,
            ).with_for_update()
            if self.session.exec(current).first() is None:
                return
        self._mkdir_in_root(safe, exist_ok=True)
        logger.info("provisioned missing project directory: %s", safe)

    def _root_dir(self) -> Path:
        """Projects root, org-keyed in org mode (same helper as skills/memory).

        Without the org segment all tenants shared one directory: two orgs using
        the same project name collided, and the second create hit an existing
        dir — a cross-org existence oracle.
        """
        return projects_root(scope=self.session.scope)

    # --- Symlink-safe filesystem ops on the projects root -------------------
    #
    # _project_path proves a path is contained, but the proof expires the moment
    # it returns: the caller's mkdir/rename/rmtree makes the kernel walk the
    # path again, and the agent can replace a component in between. Its pod
    # mounts this org's subtree read-write, so it can swap `projects` itself for
    # a symlink into another org and redirect the operation.
    #
    # These pin the root by descriptor once, with O_NOFOLLOW so opening it can't
    # traverse a symlink either, and act relative to that descriptor. The kernel
    # then resolves only the final component, against the inode we opened, so
    # there is nothing left to swap. Safe because _project_path already
    # guarantees a project dir is a DIRECT child of root.

    @contextmanager
    def _root_fd(self) -> "Iterator[PinnedDir]":
        """A handle for the projects root, refusing to follow a symlink (POSIX)."""
        with pinned_dir(self._root_dir(), create=True, nofollow_base=True) as d:
            yield d

    def _child_name(self, path: Path) -> str:
        """The single component *path* adds to the projects root.

        Refuses anything that is not a direct child, so a caller cannot smuggle
        a nested or absolute path into an operation that assumes one level:
        dir_fd only makes the FINAL component safe.
        """
        root = self._root_dir()
        if path.parent != root and path.parent.resolve() != root.resolve():
            raise ValueError(f"{path} is not a direct child of the projects root")
        return path.name

    def _mkdir_in_root(self, path: Path, *, exist_ok: bool = False) -> None:
        with self._root_fd() as root:
            try:
                dir_mkdir(root, self._child_name(path))
            except FileExistsError:
                if not exist_ok:
                    raise

    def _trusted_project_root(self, path: Path) -> tuple[Path, str]:
        """Return the trusted direct-child root and name for ``path``.

        Org rows may still point at the old unkeyed projects root. Both that
        root and the current org root are server configuration, but neither may
        be resolved here: following a swapped root symlink would turn the
        containment check into the cross-tenant traversal it is meant to stop.
        """
        absolute = Path(os.path.abspath(path))
        path_parent = Path(os.path.abspath(absolute.parent))
        canonical_parent = Path(os.path.realpath(path_parent.parent)) / path_parent.name
        roots = (self._root_dir(), Path(get_app_settings().project.root_dir))
        for candidate in roots:
            configured = Path(os.path.abspath(candidate))
            # Resolve stable ancestors (for macOS /var -> /private/var), but
            # append the agent-writable projects-root component without
            # following it. ``pinned_dir(..., nofollow_base=True)`` can then
            # reject a swapped root symlink at use time.
            root = Path(os.path.realpath(configured.parent)) / configured.name
            if canonical_parent == root and absolute.name not in {"", ".", ".."}:
                return root, absolute.name
        raise ValueError(f"{path} is not a direct child of a trusted projects root")

    def _rename_in_root(self, old: Path, new: Path) -> None:
        """Rename between trusted project roots without re-walking either path."""
        source_root, source_name = self._trusted_project_root(old)
        destination_root, destination_name = self._trusted_project_root(new)
        if source_root == destination_root:
            with pinned_dir(source_root, nofollow_base=True) as root:
                dir_rename(root, source_name, root, destination_name)
            return
        with pinned_dir(
            source_root,
            nofollow_base=True,
        ) as source, pinned_dir(
            destination_root,
            create=True,
            nofollow_base=True,
        ) as destination:
            dir_rename(source, source_name, destination, destination_name)

    def discard_allocated_dir(self, path: Path) -> None:
        """Undo allocation on rollback only if the new directory is still empty."""
        try:
            with self._root_fd() as root:
                dir_rmdir(root, self._child_name(path))
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove the empty project folder %s after rollback", path)

    def _rmtree_in_root(self, path: Path) -> None:
        with self._root_fd() as root:
            dir_rmtree(root, self._child_name(path))

    def _project_path(self, name: str) -> Path:
        # Containment guard: a project dir is always a direct child of the
        # projects root, regardless of what sanitization produced. Validate
        # the name before building the path, then re-check the result.
        root = self._root_dir().resolve()
        if not name or _NAME_DISALLOWED.search(name):
            raise ValueError("Invalid project name")
        candidate = Path(name)
        if (
            candidate.is_absolute()
            or len(candidate.parts) != 1
            or candidate.name in {"", ".", ".."}
        ):
            raise ValueError("Invalid project name")
        # safe_join rejects anything that escapes root; the parent re-check keeps
        # a project dir a *direct* child of the projects root.
        path = safe_join(root, candidate.name)
        if path.parent != root or path == root:
            raise ValueError("Invalid project name")
        return path

    # TODO: Move this. This should only be done when using Anton.
    def _scaffold(self, target: Path) -> None:
        anton_dir = target / ".anton"
        anton_dir.mkdir(parents=True, exist_ok=True)
        (anton_dir / "anton.md").touch()

    def _unique_name(self, base: str, *, exclude: str | None = None) -> str:
        existing = {
            p.name
            for p in self.session.exec(self.session.select(Project)).all()
            if p.name != exclude
        }
        if base not in existing:
            return base
        i = 2
        while True:
            candidate = f"{base}-{i}"
            if candidate not in existing:
                return candidate
            i += 1

    def _display_base(self, raw: str | None, fallback: str) -> str:
        """The label to start from, before de-duplication.

        Whitespace-only input does NOT become NULL: that would quietly expose
        the slug on a project the user just created, and NULL is reserved for
        "predates the column". Such input resolves through the existing
        empty-name fallback instead, and we store the label that produced.
        """
        cleaned = (raw or "").strip()
        return cleaned[:_DISPLAY_NAME_MAX_LEN] if cleaned else fallback

    def _unique_display_name(
        self, base: str, *, exclude_id: UUID | None = None, owner_id: str | None = None
    ) -> str:
        """`base`, or `base 2` / `base 3` when another project already reads that way.

        Compared against the RESOLVED label of every other project, so a new
        project typed literally `My-Project` still collides with an existing
        slug-labelled `My-Project`. Space-separated, unlike `_unique_name`'s
        hyphen: this suffix is read by humans, not used as a path.

        Known limitation, accepted. This is a read-then-write with no unique
        constraint behind it, so two concurrent creates of the same name can
        both pick the unsuffixed label. `_unique_name` has the same shape but
        `mkdir` settles it; there is no equivalent backstop for a label, and
        adding one means a unique index and a failure path on a column that
        addresses nothing. The cost of losing the race is two rows reading the
        same way in the sidebar -- which is where every non-Latin project
        already was before this ticket -- and renaming either one fixes it.
        """
        rows = self.session.exec(self.session.select(Project)).all()
        if self._per_person():
            # Labels may repeat across owners (ENG-4943): only the owner's
            # own projects are compared (`owner_id`, a renamed project's
            # creator; else the caller, who creates it).
            owner = owner_id or self.session.scope.user_id
            rows = [p for p in rows if p.created_by == owner]
        taken = {(p.display_name or p.name) for p in rows if p.id != exclude_id}
        if base not in taken:
            return base
        i = 2
        while True:
            # Leave room for the suffix rather than overflowing the column.
            candidate = f"{base[: _DISPLAY_NAME_MAX_LEN - len(str(i)) - 1]} {i}"
            if candidate not in taken:
                return candidate
            i += 1

    @contextmanager
    def _name_namespace_lock(self) -> Iterator[None]:
        """Serialise a name allocation against every other one in this process.

        Skipped in org mode, where the create and rename endpoints already hold
        `coordination_lock(SKILL_PROJECT_REFERENCES, "all")` across replicas.
        Keyed on the scope rather than on whether a folder was chosen: the
        colliding pair need not both be adoptions. An adoption holding `notes`
        before its commit does not stop an allocated create taking the same
        name, because adoption is refused inside the projects root and so
        creates nothing for `mkdir` to trip over.

        Bounded acquire, matching `shared_resources._process_lock`: a caller
        that cannot get the name in time is told to retry rather than parked
        behind a stat that may never return.
        """
        if self.session.scope.org_mode:
            yield
            return
        if not _LOCAL_NAME_LOCK.acquire(timeout=_NAME_LOCK_TIMEOUT_SECONDS):
            raise ProjectNameLockBusyError(
                "Project names are busy right now; retry the request"
            )
        try:
            yield
        finally:
            _LOCAL_NAME_LOCK.release()

    def _sanitize_name(self, name: str) -> str:
        raw = (name or "").strip()
        cleaned = _NAME_DISALLOWED.sub("-", raw)
        cleaned = _NAME_HYPHEN_RUNS.sub("-", cleaned)
        cleaned = cleaned.strip("-._")
        if len(cleaned) > _NAME_MAX_LEN:
            cleaned = cleaned[:_NAME_MAX_LEN].rstrip("-._")
        if not cleaned:
            cleaned = _NAME_FALLBACK
        if cleaned.lower() in _WIN_RESERVED:
            cleaned = f"{cleaned}-x"
        return cleaned

    def list_org_projects(self) -> list[Project]:
        """Every project in scope, whoever can see it. For work on the
        partition itself (names, folders, give-back), never to answer a
        person."""
        return list(self.session.exec(self.session.select(Project)).all())

    def list_projects(self) -> list[Project]:
        """Every project in scope the person can see, comparison sandboxes
        included (cowork.services.project_access.visible_projects).

        Lookups need the sandboxes. Anything that shows projects to a person
        uses `list_visible_projects`; work on the whole partition (filesystem
        inventories, give-back) uses `list_org_projects`.
        """
        from cowork.services.project_access import visible_projects

        return visible_projects(self.session, self.list_org_projects())

    def list_visible_projects(self) -> list[Project]:
        """The projects a person sees in lists: everything but comparison sandboxes."""
        return [p for p in self.list_projects() if not is_comparison_sandbox(p.name)]

    def create_comparison_sandbox(self, label: str) -> Project:
        """A hidden project for one side of a model comparison.

        Named `_comparison-<hex>` so the name is collision-free without the
        name-allocation lock and reads as a sandbox wherever only the
        directory is visible. `label` is what the Compare screen shows.
        """
        name = f"{COMPARISON_SANDBOX_PREFIX}{secrets.token_hex(12)}"
        path = self._project_path(name)
        self._mkdir_in_root(path)
        project = Project(
            name=name,
            display_name=(label.strip() or name)[:_DISPLAY_NAME_MAX_LEN],
            path=str(path),
            is_active=False,
        )
        self.session.add(project)
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            self._rmtree_in_root(path)
            raise
        return project

    def _visible(self, project: Project | None) -> Project | None:
        """``project`` when the person can see it (ENG-4943): one they can't
        is not found, as a missing one is."""
        if project is None or not self._per_person():
            return project
        from cowork.services.project_access import is_visible

        return project if is_visible(self.session, project) else None

    def get_project(self, project_id: UUID) -> Project:
        project = self._visible(self.session.get(Project, project_id))
        if project is None:
            raise ProjectNotFoundError("Project not found")
        return project

    def get_project_by_name(self, name: str) -> Project:
        project = self.get_project_by_name_or_none(name)
        if project is None:
            raise ProjectNotFoundError("Project not found")
        return project

    def get_project_by_name_or_none(self, name: str) -> Project | None:
        # Ordered: `.first()` on an unordered select picks an arbitrary row, so a
        # pre-index duplicate would resolve differently per call. Oldest wins,
        # matching the migration's de-dupe.
        return self._visible(
            self.session.exec(
                self.session.select(Project)
                .where(Project.name == name)
                .order_by(Project.created_at, Project.id)
            ).first()
        )

    def get_or_provision_by_name_or_none(self, name: str) -> Project | None:
        """Resolve a name, provisioning the org's default on a `general` miss.

        `general` is lazily created per org, so a plain by-name lookup can 404 before the
        org's first `GET /projects/` provisions its row. Every other name stays exact.
        In MindsHub mode `general` here is the person's built-in "My workspace"
        (ENG-4943), whichever project they picked as their default (ENG-5823): a
        reference by that name keeps its target, as a skill scoped to `general` does
        (cowork.services.skills._used_in). Only work naming no project goes to the
        picked default (`default_project_id`). The org's General is addressed by its
        id like any shared project.
        The single home for this self-heal: callers that must not auto-provision stay on
        the plain primitives, and it can't fold into those (`ensure_general_for_scope`
        calls `get_project_by_name_or_none`, so self-healing there would recurse).
        """
        if name == GENERAL_PROJECT:
            if not self._per_person():
                return self.ensure_general_for_scope()
            # Provisions the built-in project when it is missing.
            self.ensure_own_default(make_dir=False)
            builtin = self.builtin_personal_or_none()
            if builtin is not None:
                self.ensure_dir_exists(builtin)
            return builtin
        return self.get_project_by_name_or_none(name)

    def get_or_provision_by_name(self, name: str) -> Project:
        """`get_or_provision_by_name_or_none`, raising when the name is genuinely missing."""
        project = self.get_or_provision_by_name_or_none(name)
        if project is None:
            raise ProjectNotFoundError("Project not found")
        return project

    def _allocate_project_dir(self, base: str) -> tuple[str, Path]:
        """Claim a directory by creating it, bumping the name on collision."""
        candidate = self._unique_name(base)
        for attempt in range(2, 52):
            path = self._project_path(candidate)
            try:
                self._mkdir_in_root(path)  # raises if it already exists
                return candidate, path
            except FileExistsError:
                candidate = self._unique_name(f"{base}-{attempt}")
        raise ValueError("Could not allocate a project directory")

    def directory_is_external(self, project: Project) -> bool:
        """Whether this project's directory sits outside the projects root.

        True only for a folder the user chose. Artifact discovery, skill link
        distribution and rename all find projects by scanning that root, so
        they need this to know when to consult the row instead.

        Always False in org mode and inside a personal partition's projects.
        A folder can only be adopted where projects are not partitioned, so a
        path outside the partition-keyed root there is a stale or
        pre-partition row -- `_repoint_if_stale`'s job, not a chosen folder.

        False too for any row with an org_id, whatever the scope reading it.
        Such a row was created in an org or a person's partition, where
        adoption is refused (`_adopt_project_dir`), so the operator view
        (LOCAL_SCOPE) sees its directory under that partition's own root, not
        a folder somebody chose; reading it as one would list that person's
        artifacts in the operator view's list
        (`artifact_roots._adopted_root`).
        """
        if (
            get_app_settings().tenancy_mode == "org"
            or self.session.scope.partitioned_for(PersonalResource.PROJECTS)
            or project.org_id is not None
        ):
            return False
        try:
            # `.parent` first, then resolve: `Path.resolve()` resolves the
            # final component too, so resolving and then taking the parent is
            # a different question. A project directory that is itself a
            # symlink elsewhere is still a direct child of the root, and
            # renaming it renames the link -- the comparison `_in_scoped_root`
            # makes. Resolving the leaf would reclassify it as chosen and
            # refuse a rename that works today.
            parent = Path(project.path).parent.resolve(strict=False)
            root = self._root_dir().resolve(strict=False)
        except (OSError, RuntimeError):
            return False
        return parent != root

    def _within_root(self, path: Path) -> bool:
        try:
            root = self._root_dir().resolve(strict=False)
        except (OSError, RuntimeError):
            return False
        return path == root or root in path.parents

    def _path_in_use(self, path: Path) -> bool:
        for project in self.session.exec(self.session.select(Project)).all():
            try:
                if Path(project.path).resolve(strict=False) == path:
                    return True
            except (OSError, RuntimeError):
                continue
        return False

    def _republish_library_pages_in_the_store(self, project_id: UUID) -> None:
        """Mark each Factory Library page Cowork made in the project's own
        Library folder as waiting for its publish, before the delete's
        cascade takes the folder's row. Each such page then has its file in
        the store's Library folder again, where a page copied at the folder's
        Save still has its file from before the Save. The mark makes the next
        open, list or start write the head there
        (`cowork.factory.library.publish_pending_page`), where the
        outside-change check would keep that older file as an `external`
        version on top of the head. A page whose file the Save found at its
        path, which the person's file there makes `file_origin` `folder`,
        counts too: Cowork made it in the store, where its file lives from now
        on, so it takes `file_origin` `cowork` again, and the person's file in
        the folder stays as it is. A page a listing made from the folder fits
        no place in the store, so the Library leaves it out instead
        (`cowork.factory.library.made_by_a_listing`)."""
        from cowork.factory.library import made_by_a_listing
        from cowork.factory.models import FactoryProjectLibraryFolder, LibraryPageRow

        if (
            not self.session.has_table(FactoryProjectLibraryFolder)
            or self.session.get(FactoryProjectLibraryFolder, project_id) is None
        ):
            return
        pages = self.session.select(LibraryPageRow).where(
            LibraryPageRow.project_id == str(project_id), LibraryPageRow.head_version > 0,
        )
        for page in self.session.exec(pages).all():
            if made_by_a_listing(page=page):
                continue
            page.pending_version = page.head_version
            page.file_origin = "cowork"
            self.session.add(page)

    def _forget_unlisted_library_files(self, project_id: UUID) -> None:
        """Delete the project's records of the files in its own Library
        folder whose listed pages were deleted (`library_unlisted_files`),
        which only that folder's listing reads. The table keys them by the
        project's id with no foreign key, so the delete's cascade leaves them,
        and no listing of the folder runs for the project again."""
        from cowork.factory.models import LibraryUnlistedFile

        if not self.session.has_table(LibraryUnlistedFile):
            return
        unlisted = self.session.select(LibraryUnlistedFile).where(LibraryUnlistedFile.project_id == str(project_id))
        for row in self.session.exec(unlisted).all():
            self.session.delete(row)

    def _adopt_project_dir(
        self, base: str, path: Path, *, location_others: OtherStoresFolders | None = None,
    ) -> tuple[str, Path]:
        """Take a folder the user already has, creating nothing.

        With ``location_others``, the other stores' folders New project's
        create read before the name lock, the folder must also pass
        ``project_location.refuse_location``. Code mode's create and the
        legacy import pass none and keep their own rules.

        The tenancy refusal comes before any filesystem access on purpose: an
        org deployment does not run on the caller's machine, so statting a
        path it chose would answer whether that server path exists. A
        deployment that trusts identity headers refuses for the same reason,
        whoever asks and whatever it keeps per person: a person's adopted
        server folder would sit outside their projects root, and skill links
        reach no adopted folder there (skill_links._external_project_dirs).
        """
        if tenant_scope_required():
            raise ProjectPathNotAllowedError(
                "Choosing a project folder is not available on this deployment"
            )
        try:
            resolved = path.expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError("Choose an existing local folder") from exc
        if not resolved.is_dir():
            raise ValueError("Choose an existing local folder")
        # Inside the root a chosen folder can equal _project_path() for another
        # row, and delete_project would re-derive a match and rmtree it.
        if self._within_root(resolved):
            raise ValueError("Choose a folder outside the Cowork projects directory")
        if self._path_in_use(resolved):
            raise ValueError("Another project already uses this folder")
        if location_others is not None:
            from cowork.services.project_location import refuse_location

            refuse_location(session=unsafe_unscoped_session(self.session), folder=resolved, others=location_others)
        if (owner := self.library_folders.owner(path=resolved)) is not None:
            raise ValueError(library_folder_overlap(folder=resolved, project_name=owner))
        # Refused rather than bumped to `<name>-2`. The allocated path can
        # safely bump because `mkdir` arbitrates a concurrent pair; adoption
        # creates nothing, so it has no such backstop and `projects` has no
        # unique index on `name` to settle it. A duplicate `name` is not a
        # cosmetic problem: it is the lookup key, and `get_project_by_name` is
        # a `.first()` on an unordered select.
        #
        # Serialised by `_name_namespace_lock`, held from here through the
        # insert. SQLite serialises the writes but never re-evaluates this
        # read, so unguarded a concurrent pair both see the name free and both
        # commit it.
        if self._unique_name(base) != base:
            raise ValueError(
                f"A project called {base!r} already exists. Rename it, or "
                "choose a different name for this folder."
            )
        return base, resolved

    def stage_project_create(
        self, name: str, *, project_id: UUID | None = None, path: Path | None = None,
        allow_name_collision: bool = False, location_others: OtherStoresFolders | None = None,
    ) -> Project:
        """Allocate a Project in the caller's transaction and name namespace lock."""
        sanitized = self._sanitize_name(name)
        if sanitized == GENERAL_PROJECT:
            sanitized = f"{GENERAL_PROJECT}-2"
        if path is not None:
            if allow_name_collision:
                sanitized = self._unique_name(sanitized)
            final_name, project_dir = self._adopt_project_dir(sanitized, path, location_others=location_others)
        else:
            final_name, project_dir = self._allocate_project_dir(sanitized)
        try:
            project = Project(
                id=project_id or uuid4(), name=final_name,
                display_name=self._unique_display_name(self._display_base(name, final_name)),
                path=str(project_dir), is_active=False,
            )
            self.session.add(project)
        except Exception:
            if path is None:
                self.discard_allocated_dir(project_dir)
            raise
        return project

    def create_project(
        self,
        name: str,
        *,
        project_id: UUID | None = None,
        path: Path | None = None,
        repositories: list[ProjectResource] | None = None,
    ) -> Project:
        from cowork.services.project_repositories import ProjectRepositoryService

        repository_service = ProjectRepositoryService(self.session, library_folders=self.library_folders)
        # The Library folder checks read the other stores and the disk, so they run before the name lock and before
        # the INSERT takes this store's writer lock. The checks under those locks then compare only a Library folder
        # saved since. A deployment that refuses a chosen folder (`_adopt_project_dir`) reads nothing for one.
        location_others = None
        if path is not None and not tenant_scope_required():
            from cowork.factory.other_stores import other_stores_folders

            location_others = other_stores_folders(
                db_uri=self.session.get_bind().url.render_as_string(hide_password=False),
            )
            self.library_folders.read_other_stores(found=location_others.library_folders)
        repository_service.compare_library_folders(repositories or [])
        with self._name_namespace_lock():
            project = self.stage_project_create(
                name, project_id=project_id, path=path, location_others=location_others,
            )
            project_dir = Path(project.path)
            final_name = project.name
            try:
                if repositories:
                    from cowork.coding.project_models import repository_connections

                    repository_service.stage_resources(project, repositories)
                    chosen = repository_connections(repositories, [])
                    if chosen:
                        project.code_connections = [connection.model_dump() for connection in chosen]
                self.session.commit()
            except Exception:
                self.session.rollback()
                if path is None:
                    self.discard_allocated_dir(project_dir)
                raise

        # Skill symlink distribution only runs where skills and projects stay
        # unpartitioned (skill_links.links_apply_to; see SkillService).
        from cowork.services.skill_links import links_apply_to

        if links_apply_to(self.session.scope):
            try:
                from cowork.services.skill_links import reconcile_project
                from cowork.services.skills import SkillService

                reconcile_project(
                    project_dir,
                    SkillService(self.session.scope).list_skills(),
                    project_name=final_name,
                )
            except Exception:
                # These links are derived desktop state and the row is already
                # committed, so a failure here must not answer 500 for a
                # project that exists — the name is taken by then, so the
                # client cannot even retry. A folder the user chose can hold a
                # real `skills/<slug>` directory or be read-only, which is
                # exactly how this now fails. Same treatment as rename.
                logger.exception(
                    "Could not reconcile desktop skill links for the project",
                    extra=log_context(project_id=project.id),
                )

        return project

    def resolve_display_label(self, project: Project, name: str) -> str:
        """The label this project would read as after being renamed to `name`.

        Exposed so the endpoint can tell a label-only rename from a true no-op
        without reimplementing the resolution. `_sanitize_name` is lossy for
        exactly the input ENG-1676 is about, so a rename can leave the slug
        untouched and still change what every member sees.
        """
        return self._unique_display_name(
            self._display_base(name, project.name),
            exclude_id=project.id,
            owner_id=project.created_by,
        )

    def resolve_update_name(self, project: Project, name: str) -> str:
        """Return the canonical collision-resolved name for an update."""
        if not self.session.scope.partitioned and not tenant_scope_required() and self.directory_is_external(project):
            # The label can change without moving a user-owned folder or its slug.
            return project.name
        sanitized = self._sanitize_name(name)
        if sanitized == GENERAL_PROJECT and project.name != GENERAL_PROJECT:
            sanitized = f"{GENERAL_PROJECT}-2"
        return self._unique_name(sanitized, exclude=project.name)

    def _stage_project_rename(
        self,
        project: Project,
        final_name: str,
        *,
        skill_rewrites: list["ProjectReferenceRewrite"] | None = None,
    ) -> ProjectRenameStage:
        from cowork.services.skills import SkillService

        old_name = project.name
        old_path = Path(project.path)
        new_path = self._project_path(final_name)
        skill_service = SkillService(self.session.scope)
        if not _rename_rewrites_skill_store(self.session.scope):
            rewrites = []
        elif skill_rewrites is not None:
            rewrites = skill_rewrites
        else:
            rewrites = skill_service.prepare_project_reference_rewrites(
                old_name,
                final_name,
            )
        stage = ProjectRenameStage(
            project_id=project.id,
            old_name=old_name,
            new_name=final_name,
            old_path=old_path,
            new_path=new_path,
            skill_rewrites=rewrites,
        )
        try:
            if old_path.exists():
                # The org's root may not exist yet for a legacy row. The
                # destination remains pinned inside the scoped root.
                self._rename_in_root(old_path, new_path)
                stage.directory_moved = True
            skill_service.apply_project_reference_rewrites(rewrites)
            stage.skill_rewrites_applied = True
            project.name = final_name
            project.path = str(new_path)
            self.session.add(project)
        except Exception:
            self.session.rollback()
            try:
                self.rollback_project_rename(stage)
            except Exception:
                # The stage's id: the rollback expired `project`, and reading
                # its id would query the database again.
                logger.exception(
                    "Could not fully restore the project after rename staging failed",
                    extra=log_context(project_id=stage.project_id),
                )
            raise
        return stage

    def rollback_project_rename(self, stage: ProjectRenameStage) -> None:
        """Restore every filesystem component of an uncommitted rename."""
        first_error: Exception | None = None
        if stage.skill_rewrites_applied:
            from cowork.services.skills import SkillService

            try:
                SkillService(self.session.scope).restore_project_reference_rewrites(
                    stage.skill_rewrites
                )
                stage.skill_rewrites_applied = False
            except Exception as exc:
                first_error = exc
                logger.exception(
                    "Could not restore skill references for the project",
                    extra=log_context(project_id=stage.project_id),
                )
        if stage.directory_moved:
            try:
                self._rename_in_root(stage.new_path, stage.old_path)
                stage.directory_moved = False
            except Exception as exc:
                first_error = first_error or exc
                logger.exception(
                    "Could not restore the directory for the project",
                    extra=log_context(project_id=stage.project_id),
                )
        if first_error is not None:
            raise RuntimeError(
                "Project rename compensation was incomplete"
            ) from first_error

    def _apply_active_selection(
        self,
        project: Project,
        is_active: bool | None,
    ) -> None:
        if is_active is None:
            return
        if self._per_person():
            # Each person's own selection (ENG-4943); the org-wide flag stays.
            from cowork.services.project_access import stage_selection

            stage_selection(self.session, project, is_active)
            return
        if is_active:
            for other in self.session.exec(self.session.select(Project)).all():
                if other.id != project.id and other.is_active:
                    other.is_active = False
                    self.session.add(other)
        project.is_active = is_active

    def stage_project_update(
        self,
        project_id: UUID,
        *,
        resolved_name: str | None,
        is_active: bool | None,
        # No default on purpose. Both endpoint branches call this, and only one
        # of them passed a label -- so an org rename moved the directory and
        # rewrote every skill reference while `display_name` stayed frozen at
        # the old name. Requiring it makes that omission a TypeError instead of
        # a stale label, and matches the two parameters above.
        display_label: str | None,
        skill_rewrites: list["ProjectReferenceRewrite"] | None = None,
    ) -> tuple[Project, ProjectRenameStage | None]:
        """Stage a project update without committing its DB transaction.

        `display_label` is the raw name the user typed, not the slug. It is a
        separate parameter because `resolved_name` has already been through
        `_sanitize_name`, which is lossy for exactly the input ENG-1676 is
        about: every Cyrillic name sanitizes to `untitled-project`.
        """
        project = self._visible(self.session.get(Project, project_id))
        if project is None:
            raise ProjectNotFoundError("Project not found")
        stage = None
        try:
            if resolved_name is not None and resolved_name != project.name:
                if is_org_general(project):
                    raise ValueError("Cannot rename the General project")
                if is_own_general(project.name):
                    # Its label is renamed; its folder never moves (ENG-5823).
                    raise ValueError("Cannot move the folder of your built-in project")
                if self.directory_is_external(project):
                    # Refused here rather than inside the move: _rename_in_root
                    # would raise "not a direct child of a trusted projects
                    # root", which is true and unusable as a message.
                    raise ValueError(
                        "This project points at a folder you chose, so it cannot "
                        "be renamed. Rename the folder instead."
                    )
                stage = self._stage_project_rename(
                    project,
                    resolved_name,
                    skill_rewrites=skill_rewrites,
                )
            if display_label is not None:
                # Outside the rename branch on purpose: two different names can
                # sanitize to the same slug -- every pair of Cyrillic names
                # does -- and the user still renamed the project, so the label
                # must follow even when nothing moved on disk (ENG-1676).
                project.display_name = self._unique_display_name(
                    self._display_base(display_label, project.name),
                    exclude_id=project.id,
                    owner_id=project.created_by,
                )
            self._apply_active_selection(project, is_active)
            self.session.add(project)
            self.session.flush()
        except Exception:
            self.session.rollback()
            if stage is not None:
                try:
                    self.rollback_project_rename(stage)
                except Exception:
                    logger.exception(
                        "Could not fully restore the project after update staging failed",
                        extra=log_context(project_id=project_id),
                    )
            raise
        return project, stage

    def commit_staged_project_update(
        self,
        project: Project,
        stage: ProjectRenameStage | None,
    ) -> Project:
        """Commit a staged update and compensate its filesystem on failure."""
        self._commit_staged_project_update(project, stage)
        self.reconcile_renamed_project_links(project, stage)
        return project

    def _commit_staged_project_update(
        self,
        project: Project,
        stage: ProjectRenameStage | None,
    ) -> None:
        """Commit the staged rows, undoing the staged filesystem move on failure.

        After a committed rename, published page owners follow the moved
        directory, so their links survive it.
        """
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            if stage is not None:
                try:
                    self.rollback_project_rename(stage)
                except Exception:
                    # The stage's id: the rollback expired `project`, and
                    # reading its id would query the database again.
                    logger.exception(
                        "Could not fully restore the project after commit failed",
                        extra=log_context(project_id=stage.project_id),
                    )
            raise
        if stage is not None and stage.directory_moved:
            from cowork.services.published_page_ownership import rekey_published_page_paths

            rekey_published_page_paths(stage.old_path, stage.new_path)

    def reconcile_renamed_project_links(
        self,
        project: Project,
        stage: ProjectRenameStage | None,
    ) -> None:
        """Re-point desktop skill links at a renamed project's directory.

        Separate from the commit so a caller holding the name lock can release
        it first. This walks every project row and writes a symlink per enabled
        skill, none of which needs the name reserved once the row is committed.
        Skipped wherever skills or projects are partitioned
        (skill_links.links_apply_to).
        """
        from cowork.services.skill_links import links_apply_to

        if stage is None or not links_apply_to(self.session.scope):
            return
        # These links are derived desktop state, so a reconciliation failure
        # is logged after the canonical project/skill commit rather than
        # turning a successful rename into a false API failure.
        try:
            from cowork.services.skill_links import reconcile_project
            from cowork.services.skills import SkillService

            skill_service = SkillService(self.session.scope)
            skill_service.finalize_project_reference_rewrites(stage.skill_rewrites)
            reconcile_project(
                stage.new_path,
                skill_service.list_skills(),
                project_name=stage.new_name,
            )
        except Exception:
            logger.exception(
                "Could not reconcile desktop links for the renamed project",
                extra=log_context(project_id=project.id),
            )

    def update_project(
        self,
        project_id: UUID,
        name: str | None = None,
        is_active: bool | None = None,
    ) -> Project:
        project = self.get_project(project_id)
        # A rename allocates a name the same way a create does, so it takes the
        # same lock. Only when one is being resolved: an is_active toggle
        # touches no name and should not queue behind an unrelated create.
        guard = self._name_namespace_lock() if name is not None else nullcontext()
        with guard:
            resolved_name = (
                self.resolve_update_name(project, name) if name is not None else None
            )
            if is_own_general(project.name):
                # A rename of the built-in project is its label alone (ENG-5823).
                resolved_name = None
            updated, stage = self.stage_project_update(
                project_id,
                resolved_name=resolved_name,
                is_active=is_active,
                display_label=name,
            )
            self._commit_staged_project_update(updated, stage)
        # Outside the lock, for the reason `create_project` keeps its own
        # reconcile outside: the row is committed, so the name is no longer
        # in question, and this part is filesystem work.
        self.reconcile_renamed_project_links(updated, stage)
        return updated

    def delete_project(
        self,
        project_id: UUID,
        *,
        before_commit: Callable[[], None] | None = None,
    ) -> bool:
        project = self._visible(self.session.get(Project, project_id))
        if project is None:
            return False
        if is_org_general(project):
            raise ValueError("Cannot delete the General project")
        if is_own_general(project.name):
            raise ValueError("Cannot delete your built-in project")
        self._refuse_while_others_use(project_id)
        # Cascade to the project's conversations FIRST (ENG-701). Deleting a
        # project used to only rmtree its dir + drop the row, orphaning every
        # conversation in it — and their messages, events, task objects, and
        # uploaded attachments (whose bytes live OUTSIDE the project dir, so the
        # rmtree never reached them). There's no DB-level FK cascade. Deleting
        # each conversation cleans all of that up (incl. attachments), and does
        # it while the conversation still exists so the cleanup is safe.
        from cowork.models.conversation import Conversation
        from cowork.services.conversations import ConversationService
        from cowork.services.task_objects import TaskObjectService

        conv_svc = ConversationService(self.session)
        conv_ids = [
            c.id
            for c in self.session.exec(
                self.session.select(Conversation).where(
                    Conversation.project_id == project_id
                )
            ).all()
        ]
        conversation_stages = []
        try:
            TaskObjectService(self.session).delete_for_project(project_id)
            for cid in conv_ids:
                # Owner-agnostic: a project is org-shared and may hold several
                # members' conversations. Fetch org-scoped (session.get validates
                # org, not owner) and stage the row directly. No attachment or
                # workspace bytes are removed until the project/audit commit.
                conv = self.session.get(Conversation, cid)
                if conv is None:
                    continue
                conversation_stages.append(
                    # A project delete is the org-wide cascade, so it is the one
                    # caller allowed to drop every member's attachment rows.
                    conv_svc.stage_delete_conversation_row(
                        conv, include_org_attachments=True
                    )
                )
        except Exception:
            # Atomicity is stricter than the old skip-on-error behavior. A
            # failed child stage rolls back every earlier child and aborts the
            # project delete, so no surviving conversation becomes a ghost.
            self.session.rollback()
            raise
        # rmtree only a path re-derived from the sanitized name inside the
        # org-keyed root (same rebuild-and-compare as ensure_dir_exists). The
        # stored string can be stale (pre-org-keying) or tampered, and deleting
        # it verbatim would rmtree an arbitrary directory. A mismatched dir is
        # left behind instead — an orphaned directory beats a wrong-target rm.
        path = Path(project.path)
        staged_path: Path | None = None
        kept_folder: Path | None = None
        try:
            safe = self._project_path(project.name)
        except ValueError:
            safe = None
        if path.exists():
            if safe is not None and safe.resolve() == path.resolve():
                staged_path = self._root_dir() / (f".delete-{project.id}-{uuid4().hex}")
                try:
                    self._rename_in_root(path, staged_path)
                except Exception:
                    self.session.rollback()
                    raise
            elif self.directory_is_external(project):
                # The expected outcome for a folder the user chose, not an
                # anomaly: it is theirs, so the project row goes and the
                # directory stays. `directoryIsExternal` tells the client to
                # say so before it asks for confirmation.
                logger.info(
                    "delete_project: %r points at a folder outside the projects "
                    "root; leaving it in place",
                    project.name,
                )
                kept_folder = path
            else:
                logger.warning(
                    "delete_project: stored path %s does not match the derived "
                    "project path; leaving the directory in place",
                    project.path,
                )
        try:
            if project.is_active and not self._per_person():
                # By name, not the fixed id: an org's default row has its own
                # uuid. Keep this selection change in the project-delete commit.
                general = self.get_project_by_name_or_none(GENERAL_PROJECT)
                if general is not None and not general.is_active:
                    general.is_active = True
                    self.session.add(general)
            # Deleting someone's default gives it back to their built-in
            # project (ENG-5823).
            self._stage_default_fallback(project)
            if before_commit is not None:
                before_commit()
            # After before_commit, which can end a transaction, and with it the reach.
            self.session.reach_factory_rows()
            self._republish_library_pages_in_the_store(project_id)
            self._forget_unlisted_library_files(project_id)
            self.session.delete(project)
            from cowork.factory.models import FactoryBranchVolume, KindOfWorkRow, MemoryFolderRow

            if self.session.has_table(KindOfWorkRow):
                # Flush the deletion before reading overrides. On SQLite a concurrent Factory
                # settings write then either finishes first or sees a missing project, since
                # the flush takes the one write lock. PostgreSQL orders the two by no such
                # lock, so there a write that began first can leave its override behind.
                self.session.flush()
                overrides = self.session.select(KindOfWorkRow).where(KindOfWorkRow.project_id == str(project_id))
                for override in self.session.exec(overrides).all():
                    self.session.delete(override)
            if self.session.has_table(MemoryFolderRow):
                self.session.flush()
                folders = self.session.select(MemoryFolderRow).where(MemoryFolderRow.project_key == str(project_id))
                for folder in self.session.exec(folders).all():
                    self.session.delete(folder)
            if self.session.has_table(FactoryBranchVolume):
                # The project's work items stay open, so no close would ever date their branches' volumes.
                from cowork.factory.branch_volumes import KEEP_FOR

                now = datetime.now(UTC)
                volumes = self.session.select(FactoryBranchVolume).where(
                    FactoryBranchVolume.project_id == str(project_id), FactoryBranchVolume.state == "kept",
                    FactoryBranchVolume.delete_after.is_(None))
                for volume in self.session.exec(volumes).all():
                    volume.delete_after, volume.updated_at = now + KEEP_FOR, now
                    self.session.add(volume)
            self.session.commit()
        except Exception:
            self.session.rollback()
            if staged_path is not None and staged_path.exists():
                try:
                    self._rename_in_root(staged_path, path)
                except Exception:
                    logger.exception(
                        "Could not restore the project directory after delete failed",
                        extra=log_context(project_id=project_id),
                    )
            raise
        # On the Redis stream backend each conversation's stream cleanup calls
        # Redis (streaming.discard_conversation). One deadline for them all
        # holds the delete for one call budget while Redis does not answer,
        # not one per conversation. Once it passes, each later call fails at
        # once without reaching Redis (redis_client._refuse_a_passed_deadline).
        with redis_deadline(budget_s=SYNC_CALL_BUDGET_S):
            for conversation_stage in conversation_stages:
                conv_svc.finalize_staged_conversation_delete(
                    conversation_stage,
                    cleanup_project_files=staged_path is None,
                )
        try:
            from cowork.services.memory import remove_project_memory_tiers

            remove_project_memory_tiers(scope=self.session.scope, project_id=project_id)
        except Exception:
            # Committed already, like the tombstone below: a tier left behind
            # goes with `cowork.ops.memory clear`, never with a retry. A
            # person's tier left behind is listed nowhere; the deployment's
            # stays in every person's Memories listing while memory is shared,
            # until that clear.
            logger.exception(
                "Could not remove the deleted project's memory tiers",
                extra=log_context(project_id=project_id),
            )
        if kept_folder is not None:
            # After the commit, so no fan-out that reads the project rows
            # (skill_links._all_projects) links into the folder again.
            from cowork.services.skill_links import links_apply_to, remove_store_links

            try:
                if links_apply_to(self.session.scope):
                    remove_store_links(project_dir=kept_folder)
            except Exception:
                # Committed already: a link left behind must not turn the
                # delete into a 500 the client retries against a missing row.
                logger.exception(
                    "Could not remove skill links from the deleted project's folder",
                    extra=log_context(project_id=project_id),
                )
        if staged_path is not None and staged_path.exists():
            try:
                self._rmtree_in_root(staged_path)
            except Exception:
                # The row and required audit already committed together. A
                # hidden tombstone is safe to reap later and must not turn the
                # successful delete into a retry that records another event.
                logger.exception(
                    "Could not finalize staged project directory deletion: %s",
                    staged_path,
                )
        return True

    def _refuse_while_others_use(self, project_id: UUID) -> None:
        """Raise ProjectInUseError while this project holds a conversation or
        schedule of another partition's.

        A person's delete reaches only rows their scope can delete. The
        scoped select misses another partition's conversations, which the
        ``conversations.project_id`` foreign key then refuses; and the schedules
        cascade loads another partition's schedule, which the flush hook
        refuses. This covers a shared project another person still uses, and a
        personal project the operator view wrote into (a NULL-org row an
        ``is_distinct_from`` catches). The read goes through the unscoped
        session, since the scoped one can't see those rows.

        The project row is locked FOR UPDATE first, in the delete's own
        transaction, so a concurrent create of a schedule or conversation
        under it blocks on the foreign key until this delete commits or rolls
        back: without the lock that child row is created between the check and
        the cascade and is silently removed by ON DELETE CASCADE.
        """
        scope = self.session.scope
        if not scope.personal:
            return
        from cowork.models.conversation import Conversation
        from cowork.models.schedule import Schedule

        raw = unsafe_unscoped_session(self.session)
        # FOR UPDATE, not FOR NO KEY UPDATE: a child insert's foreign-key check
        # takes FOR KEY SHARE, which only FOR UPDATE conflicts with. SQLite
        # drops it, so nothing changes there.
        raw.execute(sa.select(Project.id).where(Project.id == project_id).with_for_update())
        for model, resource in (
            (Conversation, PersonalResource.CONVERSATIONS),
            (Schedule, PersonalResource.SCHEDULES),
        ):
            if not scope.partitioned_for(resource):
                continue
            others = raw.execute(
                sa.select(model.id)
                .where(model.project_id == project_id)
                .where(model.org_id.is_distinct_from(scope.org_id))
                .limit(1)
            ).first()
            if others is not None:
                raise ProjectInUseError(
                    "Other people still have conversations or schedules in this "
                    "project. It can be deleted once theirs are gone."
                )

    def get_active_project(self) -> Project:
        project = self.session.exec(
            self.session.select(Project).where(Project.is_active)
        ).first()
        if project is None:
            raise ValueError("No active project")
        return project
