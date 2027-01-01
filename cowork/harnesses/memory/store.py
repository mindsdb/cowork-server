"""
This module defines the memory stores for canonical slot files on disk.
"""

import errno
import functools
import logging
import os
import re
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from anton.core.memory.hippocampus import writer_lock_name

from cowork.common.paths import (
    PinnedDir,
    O_NOFOLLOW,
    O_NONBLOCK,
    dir_atomic_write,
    dir_fsync,
    dir_lstat,
    dir_open,
    dir_scandir,
    dir_unlink,
    opened_subdir_nofollow,
    pinned_dir,
    cowork_home,
)
from cowork.common.private_project import first_entry_not_the_users, pinned_project, private_project_folder
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import LOCAL_SCOPE, TenantScope, scoped_user_storage_root
from cowork.db.session import sqlite_database_file
from cowork.factory.memory_slot_files import slot_file_text, slot_version_bytes, version_folder
from cowork.harnesses.memory.policy import memory_shared
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, MemorySlot, SLOT_REGISTRY, StandardSlot, VersionedSlot

PROJECT_SLOTS = (MemorySlot.RULES, MemorySlot.LESSONS)

# Inside a global tier, on a deployment that trusts identity headers: one
# folder per project that tier has memory for (NestedProjectMemoryStore).
PROJECT_TIERS_DIRNAME = "projects"

# Inside the desktop's global tier: one folder per repository host, holding a
# folder per repository path (RepositoryMemoryStore).
REPOSITORY_TIERS_DIRNAME = "repositories"

# The filesystem store name for memory, shared so every reference keys it the
# same (scoped_user_storage_root here and remove_project_memory_tiers).
MEMORY_STORE = "memory"

# Every slot filename is a fixed, hardcoded value in the registry; a slot id is a
# validated `MemorySlot` enum. `_filename` re-checks the resolved name against
# this closed set (and rejects any separator) so the value reaching os.open /
# os.unlink is provably one of a handful of constants, never attacker-shaped.
_KNOWN_SLOT_FILENAMES = frozenset(spec.filename for spec in SLOT_REGISTRY.values())

_log = logging.getLogger(__name__)

# A compaction holds a slot's writer lock only for one file replace. A holder
# that keeps it longer is stuck (a hung NFS client), and the editor's caller
# holds a database lock while it waits.
MEMORY_SLOT_LOCK_TIMEOUT = 5.0
_LOCK_RETRY_SECONDS = 0.05


class MemorySlotBusyError(TimeoutError):
    """A memory slot's writer lock was not free within MEMORY_SLOT_LOCK_TIMEOUT."""


@contextmanager
def _slot_writer(*, root: PinnedDir, name: str, wait: bool = True) -> Iterator[None]:
    """Take Anton's writer lock for Factory's version writer.

    It takes the same lock file as ``MemoryStore._writer_lock``, which
    ``write``, ``restore_exact`` and ``delete`` use, but with no time bound:
    ``wait=False`` fails at once, so a publication answers 503 rather than
    waiting, and ``wait=True`` blocks for a migration.
    """
    if os.name == "nt":
        yield
        return
    import fcntl

    descriptor = dir_open(root, writer_lock_name(name), os.O_WRONLY | os.O_CREAT | O_NOFOLLOW | O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError("Memory slot writer lock is unavailable")
        fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield
    finally:
        os.close(descriptor)


def _undo_text_mode_double_cr(text: str) -> str:
    """Collapse the ``\\r\\r\\n`` that Windows slots got before ENG-2950.

    Slot descriptors were opened in CRT text mode then: the text layer wrote
    CRLF and the CRT added another CR. The old text-mode read hid the extra
    CR; binary descriptors expose it, and universal newlines would read every
    line break as two. The sequence is never written on purpose, so reading it
    back as CRLF restores what the old read returned.
    """
    return text.replace("\r\r\n", "\r\n")


_LINE_BREAK = re.compile(r"\r\r\n|\r\n|\r")


@functools.cache
def _warn_tier_refused(root: str, reason: str) -> None:
    """Warn, once per folder and case, that the desktop's global memory tier holds an entry that isn't the user's."""
    _log.warning(
        "Cowork won't use the global memory folder while an entry in it isn't yours; remove it and try again",
        extra={"event": "memory_folder_refused", "reason": reason},
    )


@dataclass(frozen=True)
class SlotRead:
    """One slot as a caller found it on disk.

    ``exists`` says the slot name is taken, ``readable`` that its bytes decoded.
    A slot that exists but cannot be read — a symlink squatting the name,
    non-UTF-8 bytes, a permission error — is neither missing nor empty, and
    authorization has to tell those three apart.
    """

    exists: bool
    readable: bool
    content: str


class MemoryStore:
    def __init__(
        self,
        root: Path,
        *,
        nofollow_base: Path | None = None,
        nofollow_tail: tuple[str, ...] = (),
        private_project: bool = False,
        users_home_folder: bool = False,
    ) -> None:
        self._root = root
        # When set, slot I/O opens the store directory by walking
        # `nofollow_base`/<tail> with O_NOFOLLOW, so a symlink planted at any
        # agent-reachable component (e.g. `<project>/.anton/memory`) cannot
        # redirect a read/write/delete into another org. When unset, `_root` is
        # trusted (cowork-controlled, e.g. the per-user global store under
        # COWORK_HOME, which the pod mounts read-only).
        self._nofollow_base = nofollow_base
        self._nofollow_tail = nofollow_tail
        self._private_project = private_project
        # The desktop's global tier: a folder in the home from before the
        # upgrade, used only while every entry in it is the user's.
        self._users_home_folder = users_home_folder

    @property
    def root(self) -> Path:
        """Resolved slot directory: the same layout anton's Hippocampus reads."""
        return self._root

    def _validate_slot(self, slot_id: MemorySlot) -> None:
        return

    def slot_id(self, name: str) -> VersionedSlot:
        """The slot ``name`` names in this store, for Factory's version writer. Raises ValueError for any other."""
        return MemorySlot(name)

    def _filename(self, slot_id: MemorySlot | str) -> str:
        slot_id = MemorySlot(slot_id) if isinstance(slot_id, str) else slot_id
        self._validate_slot(slot_id)
        name = SLOT_REGISTRY[slot_id].filename
        # Allowlist the resolved filename before it reaches a filesystem sink: it
        # is always a fixed registry constant, so anything else (or a separator)
        # is a bug, not a path to honour.
        if (
            name not in _KNOWN_SLOT_FILENAMES
            or os.sep in name
            or (os.altsep and os.altsep in name)
        ):
            raise ValueError(f"invalid memory slot filename: {name!r}")
        # basename strips any directory component, guaranteeing a bare filename
        # reaches os.open / os.unlink (it is one already; this is belt-and-braces
        # and the sanitiser static analysis recognises for CWE-23).
        return os.path.basename(name)

    @contextmanager
    def _root_fd(self, *, create: bool) -> Iterator[PinnedDir]:
        """A handle for the store root. With a nofollow base, no symlink in the
        `.anton`/`memory` chain can redirect the caller; slot files are then
        opened O_NOFOLLOW relative to it.

        A desktop project's store is read, as it is written, only through
        private_project_folder, so a read never reaches a slot another account
        put in an older `.anton`. A read makes neither folder: a store with
        none raises FileNotFoundError, as a missing store does.

        The desktop's global tier is a folder the user had before the
        upgrade, which an older build left open to other accounts where the
        umask allowed it. It is used only while every entry in it is the
        user's (first_entry_not_the_users); otherwise each use raises
        PrivateFolderRefused naming the entry, which a read takes as an
        unreadable slot and a write as a refusal, logged once."""
        if self._nofollow_base is not None:
            if self._private_project:
                with pinned_project(self._nofollow_base) as project:
                    with private_project_folder(project, memory=True, create=create) as d:
                        yield d
                return
            with opened_subdir_nofollow(
                self._nofollow_base, *self._nofollow_tail, create=create
            ) as d:
                yield d
            return
        with pinned_dir(self._root, create=create) as d:
            if self._users_home_folder:
                self._refuse_entries_not_the_users()
            yield d

    def _refuse_entries_not_the_users(self) -> None:
        """Raise PrivateFolderRefused, logged once, while an entry in the desktop's global tier isn't the user's (first_entry_not_the_users)."""
        found = first_entry_not_the_users(self._root)
        if found is not None:
            refusal = found.refusal()
            _warn_tier_refused(str(self._root), refusal.reason)
            raise refusal

    def read(self, slot_id: MemorySlot | str) -> str:
        name = self._filename(slot_id)
        try:
            raw = slot_file_text(self, name)
            # Universal newlines, as ``newline=None`` would have applied, with
            # the legacy \r\r\n read as one break (see _undo_text_mode_double_cr).
            return _LINE_BREAK.sub("\n", raw)
        except OSError:
            # Missing dir/file, or a symlink squatting the slot (O_NOFOLLOW ->
            # ELOOP): no readable slot content.
            return ""

    def read_checked(self, slot_id: MemorySlot | str) -> tuple[bool, str]:
        """Return verified existence and content, propagating unsafe/read errors.

        Authorization must distinguish a missing slot from a legacy slot that
        exists but cannot currently be read. Treating both as empty would let a
        member claim and overwrite an unreadable shared resource.
        """
        name = self._filename(slot_id)
        try:
            return True, _undo_text_mode_double_cr(slot_file_text(self, name))
        except FileNotFoundError:
            return False, ""

    def read_version_bytes(self, *, slot: VersionedSlot, limit: int) -> bytes | None:
        """Capture the exact file for versioning. Only absence means no file."""
        return slot_version_bytes(self, self._filename(slot), limit)

    @contextmanager
    def version_writer(self, *, slot: VersionedSlot, wait: bool = False) -> Iterator[None]:
        """Keep an Anton or Cowork writer out of Factory's compare-and-replace."""
        name = self._filename(slot)
        with version_folder(self, create=True) as root, _slot_writer(root=root, name=name, wait=wait):
            yield

    def publish_version_bytes(self, *, slot: VersionedSlot, body: bytes | None, create_only: bool = False) -> None:
        """Publish the committed bytes, refusing to replace a newly occupied slot on first Save."""
        if create_only and body is None:
            raise ValueError("A create-only publication requires file content")
        name = self._filename(slot)
        with version_folder(self, create=True) as root:
            if body is None:
                try:
                    dir_unlink(root, name)
                except FileNotFoundError:
                    pass
                else:
                    dir_fsync(root)
            else:
                dir_atomic_write(root, name, content=body, mode=0o600, create_only=create_only)

    def read_state(self, slot_id: MemorySlot | str) -> SlotRead:
        """Classify a slot instead of failing when it cannot be read.

        ``read_checked`` propagates a read failure so a write can fail closed on
        a slot whose authorship it cannot establish. Deletes, existence checks
        and responses need that same fact without an unhandled error, so they
        ask here: an unreadable slot comes back present with no content, never
        as a missing one.
        """
        try:
            exists, content = self.read_checked(slot_id)
        except (OSError, UnicodeError):
            return SlotRead(
                exists=self._name_is_taken(slot_id),
                readable=False,
                content="",
            )
        return SlotRead(exists=exists, readable=True, content=content)

    def modified_at(self, slot_id: MemorySlot | str) -> datetime | None:
        """UTC mtime of the slot file, or None when there is no regular one.

        Stats through the same pinned, no-follow handle as the content helpers,
        so a symlink squatting the slot name reports nothing rather than the
        mtime of whatever it points at.
        """
        try:
            st = self._lstat_slot(slot_id)
        except OSError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        return datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)

    def _name_is_taken(self, slot_id: MemorySlot | str) -> bool:
        """Whether anything at all holds the slot name, symlinks included."""
        try:
            self._lstat_slot(slot_id)
        except OSError:
            return False
        return True

    def _lstat_slot(self, slot_id: MemorySlot | str) -> os.stat_result:
        name = self._filename(slot_id)
        with self._root_fd(create=False) as root:
            return dir_lstat(root, name)

    @staticmethod
    @contextmanager
    def _writer_lock(root: PinnedDir, name: str) -> Iterator[None]:
        """Hold the lock anton's Hippocampus takes before it rewrites or appends
        to slot ``name``, so a background compaction can neither replace this
        write nor bring back what this delete removed."""
        if sys.platform == "win32":
            # No fcntl here, and anton's own lock is a no-op on Windows too.
            yield
            return
        # Imported here: the desktop sidecar also runs on Windows.
        import fcntl

        # O_NOFOLLOW as for the slot itself. Opened for writing because flock
        # on NFS (EFS) is emulated with a write lock, which needs a writable fd.
        try:
            lock_fd = dir_open(
                root,
                writer_lock_name(name),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_NOFOLLOW,
                0o600,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                # A symlink squatting the lock name: the caller's own concern
                # (test_a_link_at_the_lock_name_is_refused), not a busy lock.
                raise
            # ENOSPC/EMFILE/etc: the same "unavailable" the caller sees when
            # the lock is held, not an unhandled 500.
            raise MemorySlotBusyError(
                "This memory is being rewritten; try again in a moment"
            ) from exc
        try:
            deadline = time.monotonic() + MEMORY_SLOT_LOCK_TIMEOUT
            while True:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise MemorySlotBusyError(
                            "This memory is being rewritten; try again in a moment"
                        ) from None
                    time.sleep(_LOCK_RETRY_SECONDS)
            yield
        finally:
            os.close(lock_fd)

    def write(self, slot_id: MemorySlot | str, content: str) -> None:
        name = self._filename(slot_id)
        content = content.rstrip() + "\n"
        self._write_bytes(name, content.replace("\n", os.linesep).encode("utf-8"))

    def _write_bytes(self, name: str, payload: bytes) -> None:
        """Write ``payload`` as the slot file ``name``, creating the store folder.

        A desktop project's store, and the desktop's global tier, replace the
        slot with a new 0600 file, and refuse anything at the name but a
        regular file. Every other store truncates the slot file in place,
        refusing a link at the name.
        """
        with self._root_fd(create=True) as root, self._writer_lock(root, name):
            if self._private_project or self._users_home_folder:
                # Replace the entry so even an existing hard link can't direct
                # private memory into a file outside this store. The global
                # tier's slots have fixed names in a folder an older build
                # left open to other accounts, which could have given one a
                # second name there.
                try:
                    existing = dir_lstat(root, name)
                except FileNotFoundError:
                    pass
                else:
                    if not stat.S_ISREG(existing.st_mode) or getattr(existing, "st_reparse_tag", 0) & 0x20000000:
                        raise PermissionError("Expected a regular project memory file")
                dir_atomic_write(root, name, content=payload)
                return
            # O_NOFOLLOW refuses a symlink squatting the slot name (writing
            # through it would land in another org); a real slot file opens
            # normally and is truncated.
            sfd = dir_open(
                root,
                name,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_NOFOLLOW,
                0o600,
            )
            with open(sfd, "wb") as f:
                f.write(payload)

    def restore_exact(
        self,
        slot_id: MemorySlot | str,
        content: str | bytes,
        *,
        existed: bool,
    ) -> None:
        """Restore a pre-mutation snapshot without normalizing its bytes.

        This is intentionally separate from ``write`` and only for failure
        compensation: normal writes retain Anton's canonical trailing-newline
        behavior, while rollback must reproduce the exact prior UTF-8 file.
        The same pinned, no-follow open protects every path component.
        """
        if not existed:
            self.delete(slot_id)
            return
        name = self._filename(slot_id)
        payload = content.encode("utf-8") if isinstance(content, str) else content
        self._write_bytes(name, payload)

    def delete(self, slot_id: MemorySlot | str) -> None:
        name = self._filename(slot_id)
        with ExitStack() as stack:
            try:
                root = stack.enter_context(self._root_fd(create=False))
            except OSError:
                return
            try:
                dir_lstat(root, name)
            except OSError:
                # Nothing to delete: skip the lock, so a slot that never
                # existed leaves no lock file of its own behind.
                return
            # Outside the quiet return: a lock that cannot be taken must fail
            # the delete, not report a slot cleared that compaction may restore.
            stack.enter_context(self._writer_lock(root, name))
            try:
                st = dir_lstat(root, name)
                if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode):
                    dir_unlink(root, name)
            except OSError:
                return


class GlobalMemoryStore(MemoryStore):
    """The ``global`` memory scope: identity, personal rules, cross-project lessons.

    Per-(org, user) in org mode, not per-org: anton overwrites identity by key, so
    a shared tier would let one member's turn replace another's (ADR-0002).
    In org mode an explicit ``root`` is inert — org-first resolution wins.

    On the desktop (protect_desktop_project_dirs) the tier, ``~/.cowork/memory``
    by default, is used only while every entry in it is the user's own
    (MemoryStore._root_fd). A desktop turn checks it the same way before
    anton reads it (check_the_users_folder in the anton harness's
    _build_turn_session).
    """

    def __init__(
        self, root: Path | None = None, scope: TenantScope | None = None
    ) -> None:
        settings = get_app_settings()
        base = (
            root.expanduser()
            if root is not None
            else Path(settings.memory.root_dir).expanduser()
        )
        super().__init__(
            scoped_user_storage_root(base, scope, store=MEMORY_STORE),
            users_home_folder=settings.protect_desktop_project_dirs,
        )

    def list_slots(self) -> list[MemorySlot]:
        return list(SLOT_REGISTRY.keys())


#: The folder that holds the user's standards, one file per ``StandardSlot``.
STANDARDS_DIRNAME = "standards"
_KNOWN_STANDARD_FILENAMES = frozenset(spec.filename for spec in STANDARD_REGISTRY.values())


def standards_folder() -> Path:
    """Beside the database that holds the standards' versions, as the Library's folder is: ``<Cowork home>/standards``
    on the desktop's own store, and in the organization's own store folder on a desktop that switches
    organizations, so a file and its history never sit in different stores. A PostgreSQL store has no
    folder of its own, so its standards sit in ``<Cowork home>/standards``."""
    database = sqlite_database_file(db_uri=get_app_settings().database.uri)
    if database is None:
        return cowork_home() / STANDARDS_DIRNAME
    return database.parent / STANDARDS_DIRNAME


class StandardsStore(MemoryStore):
    """The user's standards, global only: ``standards_folder()/<kind>.md``.

    The folder is Cowork's own, as the global memory tier's is, so the root is
    trusted and only the slot file is opened without following links. Factory's
    version writer is the only writer; it takes the same per-file writer lock a
    memory slot's writers take.
    """

    def __init__(self) -> None:
        super().__init__(standards_folder())

    def slot_id(self, name: str) -> StandardSlot:
        return StandardSlot(name)

    def _filename(self, slot_id: VersionedSlot | str) -> str:
        name = STANDARD_REGISTRY[StandardSlot(slot_id)].filename
        if name not in _KNOWN_STANDARD_FILENAMES or os.sep in name or (os.altsep and os.altsep in name):
            raise ValueError(f"invalid standard filename: {name!r}")
        return os.path.basename(name)


class ProjectMemoryStore(MemoryStore):
    """The ``project`` memory scope: rules and lessons shared by everyone in the
    org who works in this project."""

    def __init__(self, project_path: Path) -> None:
        # `.anton` and `memory` sit under the agent-writable project tree, so pin
        # the store by an O_NOFOLLOW walk from the (trusted) project dir rather
        # than trusting the resolved path.
        super().__init__(
            Path(project_path) / ".anton" / "memory",
            nofollow_base=Path(project_path),
            nofollow_tail=(".anton", "memory"),
            private_project=get_app_settings().protect_desktop_project_dirs,
        )

    def _validate_slot(self, slot_id: MemorySlot) -> None:
        if slot_id not in PROJECT_SLOTS:
            raise ValueError(
                f"{slot_id.value} is not supported for project-scoped memory."
            )


class NestedProjectMemoryStore(ProjectMemoryStore):
    """A project tier inside a global tier: ``<global tier>/projects/<project id>/``.

    On a deployment that trusts identity headers a person's project memory
    never sits in the project's ``.anton/memory``, which the agent's code can
    write: it lives under the person's own global tier where memory is per
    person, and under the deployment's where it is shared
    (project_memory_store). The walk from the global tier down is O_NOFOLLOW,
    as for a project's own store: the agent's code runs as the server's user
    and could plant a link in that chain.
    """

    def __init__(self, *, global_root: Path, project_id: UUID | str) -> None:
        self._global_root = Path(global_root)
        tail = (PROJECT_TIERS_DIRNAME, str(UUID(str(project_id))))
        MemoryStore.__init__(
            self,
            self._global_root.joinpath(*tail),
            nofollow_base=self._global_root,
            nofollow_tail=tail,
        )

    @contextmanager
    def _root_fd(self, *, create: bool) -> Iterator[PinnedDir]:
        # The global tier is created on first use, like the store above it.
        if create:
            self._global_root.mkdir(parents=True, exist_ok=True)
        with super()._root_fd(create=create) as d:
            yield d


class RepositoryMemoryStore(MemoryStore):
    """A repository tier inside a global tier: ``<global tier>/repositories/<host>/<path>/``.

    It holds one slot, ``lessons``: the facts agents learned about the
    repository, which every Cowork project that names the repository shares.
    The walk from the global tier down is O_NOFOLLOW, as for
    NestedProjectMemoryStore. The caller checks each name in ``parts``
    (cowork.factory.repository_memory.repository_parts).
    """

    def __init__(self, *, global_root: Path, parts: tuple[str, ...]) -> None:
        self._global_root = Path(global_root)
        tail = (REPOSITORY_TIERS_DIRNAME, *parts)
        MemoryStore.__init__(
            self,
            self._global_root.joinpath(*tail),
            nofollow_base=self._global_root,
            nofollow_tail=tail,
        )

    def _validate_slot(self, slot_id: MemorySlot) -> None:
        if slot_id is not MemorySlot.LESSONS:
            raise ValueError(f"{slot_id.value} is not supported for repository memory.")

    @contextmanager
    def _root_fd(self, *, create: bool) -> Iterator[PinnedDir]:
        if create:
            self._global_root.mkdir(parents=True, exist_ok=True)
        with super()._root_fd(create=create) as d:
            yield d


def reads_deployment_tiers(*, scope: TenantScope) -> bool:
    """Whether ``scope`` reads the deployment's own memory tiers rather than one
    person's: only where COWORK_PERSONAL_RESOURCES leaves out memory
    (memory_shared), which makes those tiers one store that every scope there
    reads, the operator view included. Where memory is per person the operator
    view keeps each project's ``.anton/memory``, as on the desktop."""
    return memory_shared() and not scope.partitioned_for(PersonalResource.MEMORY)


def deployment_memory_store() -> GlobalMemoryStore:
    """The deployment's own global tier, the operator view's, which holds the
    deployment's project tiers in ``projects/``."""
    return GlobalMemoryStore(scope=LOCAL_SCOPE)


def deployment_memory_root() -> Path:
    """Where the deployment's own global tier is (deployment_memory_store)."""
    return deployment_memory_store().root


def project_tier_ids(*, global_root: Path) -> list[UUID]:
    """The ids of the project tiers in ``global_root``'s ``projects/`` folder.

    Only a real folder named by a canonical UUID counts; anything else there,
    a link included, is skipped. The walk into ``projects/`` refuses a link in
    its place and raises. An empty list when the folder is missing.
    """
    try:
        with (
            opened_subdir_nofollow(global_root, PROJECT_TIERS_DIRNAME) as projects,
            dir_scandir(projects) as entries,
        ):
            names = [entry.name for entry in entries if entry.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return []
    ids: list[UUID] = []
    for name in names:
        try:
            project_id = UUID(name)
        except ValueError:
            continue
        if str(project_id) == name:
            ids.append(project_id)
    return sorted(ids, key=str)


def nested_project_memory_store(
    *, scope: TenantScope | None, project_id: UUID | str
) -> NestedProjectMemoryStore:
    """The project tier for ``project_id`` inside ``scope``'s global tier.

    The one place that builds such a tier: project_memory_store calls it when
    a project row is at hand, and the shared listing and the operator's print
    call it with a tier id alone.
    """
    return NestedProjectMemoryStore(
        global_root=GlobalMemoryStore(scope=scope).root, project_id=project_id
    )


def project_memory_store(
    *, scope: TenantScope | None, project_path: Path, project_id: UUID | str
) -> ProjectMemoryStore:
    """The project tier ``scope`` reads and writes for one project row.

    On a deployment that trusts identity headers a person's tier sits inside a
    global tier (nested_project_memory_store): their own where memory is per
    person, whether or not their projects are personal, and the deployment's
    where memory is shared, for every scope there, the operator view included
    (reads_deployment_tiers). Everyone else keeps the project's
    ``.anton/memory``: the operator view where memory is per person, hosted
    org mode (shared per project there) and the desktop. The one resolver for
    the in-process turn, the memory API and a person's reset, so they can
    never disagree on where project memory is. A remote turn keeps memory in
    the project's own folder and is refused where identity headers are trusted
    (cowork.server.create_app), so it never reaches these tiers; the tier
    deletion (remove_project_memory_tiers) derives its own paths from the same
    user_store_segments layout.
    """
    if scope is not None and (
        (scope.personal and scope.partitioned_for(PersonalResource.MEMORY))
        or reads_deployment_tiers(scope=scope)
    ):
        return nested_project_memory_store(scope=scope, project_id=project_id)
    return ProjectMemoryStore(Path(project_path))
