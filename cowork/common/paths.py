"""The filesystem root for all cowork state.

Every piece of cowork state — the SQLite database, uploaded files, projects,
skills, memory, streams, the connector vault, the master key, the ``.env`` —
lives under a single data root. Pointing that root elsewhere isolates an
entire install: preview/stable desktop builds set ``COWORK_HOME`` to
``~/.cowork-<kind>`` so their state never collides with a user's production
``~/.cowork`` (ENG-324). Production leaves it unset and gets ``~/.cowork``.

Every default path in the codebase MUST derive from :func:`cowork_home` (via
the settings classes or directly) — a path that hardcodes ``~/.cowork`` would
silently leak across builds and defeat the isolation.

With ``COWORK_HOME`` unset, the home depends on how the server was started. The
desktop app always sets it except on prod, which runs an installed wheel, so a
*source* run with it unset bypassed the app (a bare ``uv run cowork-server``,
``cowork-dev-setup``, a ``.venv`` binary). Defaulting such a run to ``~/.cowork``
migrated the production database ahead of the installed app more than once, so a
source checkout defaults to ``~/.cowork-dev`` with a warning instead. An
installed wheel keeps ``~/.cowork``.
"""

import errno
import logging
import os
import shutil
import stat
import time
import tomllib
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import BinaryIO

from cowork.common.launch_environment import launch_value

logger = logging.getLogger(__name__)

_DEFAULT_HOME = Path.home() / ".cowork"
_DEV_HOME = Path.home() / ".cowork-dev"

_IS_WINDOWS = os.name == "nt"

# ``O_DIRECTORY`` / ``O_NOFOLLOW`` are POSIX-only and simply absent from ``os``
# on Windows (referencing ``os.O_DIRECTORY`` there raises AttributeError). They
# exist so a directory-relative open refuses to traverse a symlink an untrusted
# agent pod could plant on shared multi-tenant storage — the org-mode threat
# model (Linux, EFS mounted read-write into each pod). Windows only ever runs
# ``tenancy_mode="local"`` (a single-user desktop sidecar), where no such pod
# exists and nobody but the local user can plant a link, so degrading these to
# 0 there drops a defence that has nothing left to defend. See ``PinnedDir``.
O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# Windows returns a CRT text-mode descriptor from ``os.open`` unless
# ``O_BINARY`` is set: reads turn CRLF into LF and stop at 0x1A, writes turn
# LF into CRLF. The built-in ``open()`` always sets it; raw descriptors get it
# from ``open_fd`` (ENG-2950). 0 on POSIX, where there is no text mode.
O_BINARY = getattr(os, "O_BINARY", 0)
# ``O_NONBLOCK`` is POSIX-only too. An open with it never waits on a FIFO at
# the path; Windows has no FIFOs a path can name, so 0 there loses nothing.
O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
# POSIX-only: an open of a terminal device never makes it the server's
# controlling terminal. 0 on Windows, which has no such terminals.
O_NOCTTY = getattr(os, "O_NOCTTY", 0)
# Linux only: a descriptor that names a directory without opening it for
# reading, so the open checks no permission. On NFS that is one ACCESS call
# fewer per folder, and dir_chmod_folder reaches a folder whose mode refuses
# its owner. 0 where the platform has none: dir_child_stat then opens the
# folder as open_pinned_child does, and dir_chmod_folder sets the mode by name.
O_PATH = getattr(os, "O_PATH", 0)

# Windows antivirus and indexers hold a just-written file open for a moment,
# and an unlink or rename of that file fails until they let go of it.
_HELD_FILE_ATTEMPTS = 5
_HELD_FILE_RETRY_S = 0.2


def _is_source_checkout(root: Path) -> bool:
    """True when *root* is a git checkout of cowork-server, not a built image.

    A checkout has the repo's ``pyproject.toml`` (``name = "cowork-server"``) and
    a ``.git`` entry (a directory, or a file in a worktree). The hosted Docker
    image also runs from a copy of the repo but deletes ``.git`` while building,
    and an installed wheel has neither, so both keep ``~/.cowork``.
    """
    pyproject = root / "pyproject.toml"
    if not (root / ".git").exists() or not pyproject.is_file():
        return False
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return data.get("project", {}).get("name") == "cowork-server"


@cache
def _running_from_source() -> bool:
    # paths.py → common → cowork → repo root. Cached: fixed for the process.
    return _is_source_checkout(Path(__file__).resolve().parents[2])


@cache
def _dev_home_fallback() -> Path:
    """Return ``~/.cowork-dev`` and warn once that we steered off production.

    Cached so a source run resolving paths many times logs the warning a single
    time rather than on every ``cowork_home()`` call.
    """
    logger.warning(
        "COWORK_HOME is unset while cowork-server runs from a source checkout; "
        "defaulting to the isolated dev home %s instead of production "
        "(~/.cowork). Set COWORK_HOME=~/.cowork to deliberately target "
        "production, or COWORK_HOME=~/.cowork-dev to silence this warning.",
        _DEV_HOME,
    )
    return _DEV_HOME


def uses_default_production_home() -> bool:
    """Only the implicit production fallback may inherit legacy Anton settings."""
    return not launch_value("COWORK_HOME") and not _running_from_source()


def cowork_home() -> Path:
    """Root directory for all cowork state (default ``~/.cowork``).

    Overridable via the ``COWORK_HOME`` env var, which desktop preview/stable
    builds set to isolate their data. Read on each call, from the live
    environment first so tests can monkeypatch it, then from the value a local
    launch captured before it removed the variable from the environment
    (``cowork.common.launch_environment``). The desktop app sets it before the
    server process starts, so it is stable for the lifetime of a real run.

    With ``COWORK_HOME`` unset, a source checkout gets ``~/.cowork-dev`` (with a
    warning) and an installed wheel keeps ``~/.cowork``; see the module docstring.
    """
    raw = launch_value("COWORK_HOME")
    if raw:
        return Path(raw).expanduser()
    if _running_from_source():
        return _dev_home_fallback()
    return _DEFAULT_HOME


def pod_local_only(local_path: Path, name: str) -> Path:
    """Relocate *local_path* off shared storage in org mode; a no-op otherwise.

    *local_path* is whatever a caller already computes for local (desktop)
    mode, normally something under ``cowork_home()``. In local mode this
    function returns it untouched, so desktop behaviour is exactly what it
    was before this function existed.

    In org mode, ``cowork_home()`` is EFS (``COWORK_HOME=/mnt/cowork-shared``),
    shared byte-for-byte across every replica and every organization. Three
    callers write under it with no org_id segment to key on: the connector
    probe's plaintext credential env files, publish's state.json (which holds
    publish_history), and the anton harness's temporary data-vault directory.
    Anything they write under ``cowork_home()`` therefore lands at the shared
    namespace root, readable by any organization's request, and, unlike the
    old ephemeral container disk, survives a pod restart.
    ``scoped_storage_root`` cannot fix this: it pivots on an org_id, and none
    of these three carry one, nor should they, since none of them are
    organization data.

    Org mode substitutes ``<pod_scratch_dir>/<name>`` instead, ignoring
    *local_path* entirely. ``pod_scratch_dir`` (see AppSettings) defaults to
    the container's own ``tempfile.gettempdir()``, which this plan never
    mounts shared storage onto, so it is always one pod's own disk and dies
    with the container the same way ``cowork_home()`` did before COWORK_HOME
    pointed at EFS.
    """
    from cowork.common.settings.app_settings import get_app_settings

    settings = get_app_settings()
    if settings.tenancy_mode != "org":
        return local_path
    return Path(settings.pod_scratch_dir) / name


@dataclass(frozen=True)
class PinnedDir:
    """A directory pinned for symlink-safe operations on its direct children.

    POSIX: ``fd`` is a directory descriptor (opened ``O_NOFOLLOW`` where the
    directory itself is agent-reachable). Every child operation passes
    ``dir_fd=fd``, so the kernel resolves the name against the pinned inode with
    nothing left to swap between check and use — the shared-EFS cross-tenant
    defence described on ``opened_subdir_nofollow``.

    Windows: there is no ``dir_fd`` (and no ``O_NOFOLLOW``/``O_DIRECTORY``), and
    the threat cannot arise — Windows only runs ``tenancy_mode="local"``, a
    single-user desktop with no pod planting links on shared storage. So ``fd``
    is ``None`` and each operation joins the child onto ``path``.

    Callers MUST go through the ``dir_*`` helpers below rather than read ``fd``
    or ``path`` directly, so the one platform branch stays in one place. Every
    child *name* passed to a helper must already be a validated single path
    component. Destructive helpers defensively repeat that direct-child check
    beside their filesystem sink.
    """

    fd: int | None
    path: Path

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)


def open_fd(
    path: str | os.PathLike,
    flags: int,
    mode: int = 0o777,
    *,
    dir_fd: int | None = None,
) -> int:
    """``os.open`` for a regular file, always in binary mode.

    Every raw ``os.open`` of a regular file in cowork-server goes through
    here, so bytes read and written through the descriptor match the bytes on
    disk on every platform.
    """
    return os.open(path, flags | O_BINARY, mode, dir_fd=dir_fd)


def read_bounded(fd: int, size: int, chunk_size: int = 1 << 16) -> Iterator[bytes]:
    """Yield at most *size* bytes from *fd*, stopping early at EOF.

    *size* is the ``fstat`` size taken when the descriptor was authorized: a
    file that grows afterwards is served as it was, one that shrinks ends
    early, and neither can make the read run on (ENG-2950).
    """
    remaining = size
    while remaining > 0 and (chunk := os.read(fd, min(remaining, chunk_size))):
        remaining -= len(chunk)
        yield chunk


def write_all(fd: int, data: bytes) -> None:
    """Write every byte of *data* to *fd*; a write that makes no progress is an error."""
    remaining = memoryview(data)
    while remaining:
        written = os.write(fd, remaining)
        if written == 0:
            raise OSError(errno.EIO, "write made no progress")
        remaining = remaining[written:]


def dir_open(d: PinnedDir, name: str, flags: int, mode: int = 0o777) -> int:
    """``os.open`` a child of *d*, returning a binary file descriptor."""
    if d.fd is not None:
        return open_fd(name, flags, mode, dir_fd=d.fd)
    return open_fd(d.path / name, flags, mode)


def dir_lstat(d: PinnedDir, name: str) -> os.stat_result:
    if d.fd is not None:
        return os.lstat(name, dir_fd=d.fd)
    return os.lstat(d.path / name)


def dir_stat(
    d: PinnedDir, name: str, *, follow_symlinks: bool = True
) -> os.stat_result:
    if d.fd is not None:
        return os.stat(name, dir_fd=d.fd, follow_symlinks=follow_symlinks)
    return os.stat(d.path / name, follow_symlinks=follow_symlinks)


def dir_child_stat(
    d: PinnedDir, name: str, child: str, *, follow_symlinks: bool = True
) -> os.stat_result:
    """``os.stat`` of *child* inside *name*, a direct child folder of *d*,
    refusing a link in place of *name* as open_pinned_child does: with
    ``O_PATH | O_NOFOLLOW | O_DIRECTORY`` where the platform has ``O_PATH``,
    which a link fails with ENOTDIR, else by opening the folder ``O_NOFOLLOW``
    after a no-follow stat says it is one. *child* is followed unless
    *follow_symlinks* is false, as dir_stat does."""
    if d.fd is not None and O_PATH:
        fd = os.open(name, O_PATH | O_NOFOLLOW | O_DIRECTORY | os.O_CLOEXEC, dir_fd=d.fd)
        try:
            return os.stat(child, dir_fd=fd, follow_symlinks=follow_symlinks)
        finally:
            os.close(fd)
    if not stat.S_ISDIR(dir_stat(d, name, follow_symlinks=False).st_mode):
        raise NotADirectoryError(name)
    folder = open_pinned_child(d, name)
    try:
        return dir_stat(folder, child, follow_symlinks=follow_symlinks)
    finally:
        folder.close()


def validated_child_name(name: str) -> str | None:
    """Return a single basename, refusing any input that would lose a prefix."""
    child = os.path.basename(name)
    if child != name or child in {"", ".", ".."} or "\\" in child or "\0" in child:
        return None
    return child


def is_child_name(name: str) -> bool:
    """Whether *name* names one direct child."""
    return validated_child_name(name) is not None


def dir_unlink(d: PinnedDir, name: str) -> None:
    child = validated_child_name(name)
    if child is None:
        raise ValueError("Unlink path must be a direct-child name")
    if d.fd is not None:
        os.unlink(child, dir_fd=d.fd)
    else:
        os.unlink(d.path / child)


def dir_replace(d: PinnedDir, source_name: str, destination_name: str) -> None:
    """Atomically replace one pinned direct child with another.

    ``dir_rename`` maps to ``os.rename``, which refuses an existing destination
    on Windows. A durable write always lands on a file that already exists, so
    that path needs ``os.replace`` instead, pinned the same way so the
    destination cannot be swapped for a link between the check and the write.
    """
    source = validated_child_name(source_name)
    destination = validated_child_name(destination_name)
    if source is None or destination is None:
        raise ValueError("Replace paths must be direct-child names")
    if d.fd is not None:
        os.replace(source, destination, src_dir_fd=d.fd, dst_dir_fd=d.fd)
    else:
        os.replace(d.path / source, d.path / destination)


def retry_while_file_is_held(*, operation: Callable[[], None]) -> None:
    """Run *operation*, an unlink or rename of a just-written file, and run it
    again after an OSError, up to five tries 0.2 s apart, so a scanner's brief
    hold on the file doesn't fail it.

    Raises the last OSError when every try failed.
    """
    for attempt in range(_HELD_FILE_ATTEMPTS):
        try:
            operation()
            return
        except OSError:
            if attempt == _HELD_FILE_ATTEMPTS - 1:
                raise
            time.sleep(_HELD_FILE_RETRY_S)


def dir_mkdir(d: PinnedDir, name: str, mode: int = 0o777) -> None:
    if d.fd is not None:
        os.mkdir(name, mode, dir_fd=d.fd)
    else:
        os.mkdir(d.path / name, mode)


def dir_rmdir(d: PinnedDir, name: str) -> None:
    child = validated_child_name(name)
    if child is None:
        raise ValueError("Directory removal path must be a direct-child name")
    if d.fd is not None:
        os.rmdir(child, dir_fd=d.fd)
    else:
        os.rmdir(d.path / child)


def dir_rmtree(d: PinnedDir, name: str) -> None:
    if not is_child_name(name):
        raise ValueError("Removal path must be a direct-child name")
    if d.fd is not None:
        shutil.rmtree(name, dir_fd=d.fd)
    else:
        shutil.rmtree(d.path / name)


def dir_rename(
    source: PinnedDir,
    source_name: str,
    destination: PinnedDir,
    destination_name: str,
) -> None:
    """Rename one pinned direct child to another pinned direct child."""
    if not (is_child_name(source_name) and is_child_name(destination_name)):
        raise ValueError("Rename paths must be direct-child names")
    if source.fd is not None and destination.fd is not None:
        os.rename(
            source_name,
            destination_name,
            src_dir_fd=source.fd,
            dst_dir_fd=destination.fd,
        )
    else:
        os.rename(
            source.path / source_name,
            destination.path / destination_name,
        )


def dir_link(d: PinnedDir, source_name: str, destination_name: str) -> None:
    """Give a pinned direct child a second name, refusing one that exists.

    Unlike ``rename``, which on POSIX replaces whatever holds the destination
    name, a link to an existing name fails with ``FileExistsError``: publishing
    a finished temporary file this way can never overwrite a file that
    appeared meanwhile. Raises ``OSError`` where the filesystem has no hard
    links."""
    for name in (source_name, destination_name):
        safe = os.path.basename(name)
        if safe != name or safe in {"", ".", ".."} or "\\" in safe or "\0" in safe:
            raise ValueError("Link paths must be direct-child names")
    if d.fd is not None:
        follow = {"follow_symlinks": False} if os.link in os.supports_follow_symlinks else {}
        os.link(source_name, destination_name, src_dir_fd=d.fd, dst_dir_fd=d.fd, **follow)
    else:
        os.link(d.path / source_name, d.path / destination_name)


def dir_chmod_folder(d: PinnedDir, name: str, *, mode: int) -> os.stat_result:
    """Set the mode of the folder *name* in *d* without opening it for
    reading, and never through a link, and return the stat of the folder
    whose mode was set, from before the change.

    A folder whose mode refuses its owner (``0o000``) refuses a read open, so
    ``fchmod`` can't reach it. Linux opens the name with ``O_PATH |
    O_NOFOLLOW | O_DIRECTORY``, which needs no read access and refuses a
    link, and sets the mode through ``/proc/self/fd``. Elsewhere the mode is
    set by name with ``follow_symlinks=False``, which changes a link swapped
    in after the check, never its target. Either way a caller that opens the
    folder afterwards compares ``st_dev`` and ``st_ino`` with the result to
    know it opened the same one. POSIX only: Windows has no ``dir_fd``."""
    if d.fd is None:
        raise NotImplementedError("folder modes are set relative to a pinned descriptor")
    if O_PATH:
        fd = os.open(name, O_PATH | O_NOFOLLOW | O_DIRECTORY, dir_fd=d.fd)
        try:
            info = os.fstat(fd)
            os.chmod(f"/proc/self/fd/{fd}", mode)
        finally:
            os.close(fd)
        return info
    info = os.lstat(name, dir_fd=d.fd)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), name)
    os.chmod(name, mode, dir_fd=d.fd, follow_symlinks=False)
    return info


def dir_scandir(d: PinnedDir) -> "Iterator[os.DirEntry[str]]":
    """Scan the direct entries of *d*. Entries expose ``.name``,
    ``.is_symlink()`` and ``.is_dir(follow_symlinks=False)`` on both platforms."""
    if d.fd is not None:
        return os.scandir(d.fd)
    return os.scandir(d.path)


def dir_fsync(d: PinnedDir) -> None:
    """Make a rename inside *d* durable across a host crash. Windows has no
    directory descriptor to sync, and keeps the atomic rename without it."""
    if d.fd is not None:
        os.fsync(d.fd)


def dir_atomic_write(
    d: PinnedDir, name: str, *, content: bytes, mode: int | None = None, create_mode: int = 0o600
) -> None:
    """Replace the child *name* of *d* with *content* in one durable step.

    The bytes go to a new file beside *name*, created with ``O_EXCL |
    O_NOFOLLOW`` so nothing planted at that name is written through, synced,
    and renamed over *name*. The rename acts on the name itself, so a link or a
    second name already there is replaced, never written through. The new file
    takes *mode* as its permission bits. Without it, the file is created with
    *create_mode* before the umask: private (0o600) by default, and 0o666 for
    the mode a plain ``open()`` gives.
    """
    with dir_atomic_writer(d, name, mode=mode, create_mode=create_mode) as stream:
        stream.write(content)


@contextmanager
def dir_atomic_writer(
    d: PinnedDir,
    name: str,
    *,
    mode: int | None = None,
    create_mode: int = 0o600,
    require_mode: bool = False,
    temp_prefix: str = ".",
    replace: Callable[[PinnedDir, str, str], None] = dir_replace,
) -> Iterator[BinaryIO]:
    """``dir_atomic_write`` for bytes written in parts: yield the new file beside *name*.

    When the block ends, the new file is synced and renamed over *name*, as
    ``dir_atomic_write`` says, with its *mode* or *create_mode*. When it
    raises, *name* keeps its old file and the new one is removed. The new
    file is named ``<temp_prefix><name>.<hex>.tmp``. ``replace`` renames it
    over *name*; a caller passes its own only for a file ``dir_replace``
    can't replace. Set *require_mode* when the volume is known to store
    permissions. In that case a failed or ignored mode change aborts the
    replacement before the caller copies any bytes.
    """
    if not is_child_name(name):
        raise ValueError("Write path must be a direct-child name")
    tmp = f"{temp_prefix}{name}.{uuid.uuid4().hex}.tmp"
    try:
        fd = dir_open(d, tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, create_mode)
        with os.fdopen(fd, "wb") as stream:
            # Windows keeps no permission bits beyond read-only.
            if mode is not None and d.fd is not None:
                try:
                    os.fchmod(stream.fileno(), mode)
                except OSError:
                    if require_mode:
                        raise
                if require_mode and stat.S_IMODE(os.fstat(stream.fileno()).st_mode) != mode:
                    raise OSError(errno.EIO, "The new file did not retain its requested permissions")
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        replace(d, tmp, name)
        try:
            dir_fsync(d)
        except OSError:
            # The file is durable and the rename atomic; a filesystem that
            # can't sync a folder only loses the rename's durability.
            pass
    finally:
        try:
            dir_unlink(d, tmp)
        except OSError:
            pass


def atomic_write_file(path: Path, *, content: bytes, mode: int | None = None, create_mode: int = 0o600) -> None:
    """``dir_atomic_write`` for the file at *path*, with its folder pinned.

    For a file a store writes by a fixed name: the bytes go to a new file
    under a unique name, which is renamed over *path*, so a link or a second
    name already at *path* is replaced, never written through. *mode* and
    *create_mode* are ``dir_atomic_write``'s.
    """
    with pinned_dir(path.parent) as folder:
        dir_atomic_write(folder, path.name, content=content, mode=mode, create_mode=create_mode)


def create_exclusively(path: Path, *, mode: int = 0o600) -> bool:
    """Make an empty file at *path* when nothing holds the name, and say whether it did.

    For an existence-only marker, or an empty file a store starts with. The
    create is exclusive and follows no link (``O_CREAT | O_EXCL |
    O_NOFOLLOW``), so whatever is already at the name, a link to nothing
    included, is left as it is and never written through. *mode* is the new
    file's mode before the umask.
    """
    try:
        os.close(open_fd(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, mode))
    except FileExistsError:
        return False
    return True


def open_pinned_child(d: PinnedDir, name: str, *, nofollow: bool = True) -> PinnedDir:
    """Descend into direct child directory *name* of *d*, returning a new
    ``PinnedDir`` the caller must ``close()``.

    POSIX opens it (``O_NOFOLLOW`` by default, refusing a planted link) relative
    to *d*'s descriptor; Windows just joins the path."""
    if d.fd is None:
        return PinnedDir(None, d.path / name)
    flags = os.O_RDONLY | O_DIRECTORY | (O_NOFOLLOW if nofollow else 0)
    return PinnedDir(os.open(name, flags, dir_fd=d.fd), d.path / name)


@contextmanager
def pinned_dir(
    base: Path | str, *, create: bool = False, nofollow_base: bool = False
) -> Iterator[PinnedDir]:
    """Yield a :class:`PinnedDir` for the trusted directory *base*.

    POSIX opens *base* as a directory descriptor (``O_NOFOLLOW`` when
    *nofollow_base*, for a base an agent could itself have swapped for a link);
    Windows carries *base* as a path with no descriptor. With *create*, *base*
    is ``mkdir``'d (parents included) first.
    """
    base = Path(base)
    if create:
        base.mkdir(parents=True, exist_ok=True)
    with pinned_existing_dir(base, nofollow_base=nofollow_base) as directory:
        yield directory


@contextmanager
def pinned_existing_dir(base: Path, *, nofollow_base: bool = False) -> Iterator[PinnedDir]:
    """Pin a directory without creating it or any missing parent.

    Windows callers hold a path and check it when opening the child.
    """
    if _IS_WINDOWS:
        yield PinnedDir(None, base)
        return
    fd = os.open(base, os.O_RDONLY | O_DIRECTORY | (O_NOFOLLOW if nofollow_base else 0))
    d = PinnedDir(fd, base)
    try:
        yield d
    finally:
        d.close()


@contextmanager
def opened_subdir_nofollow(
    base: Path | str, *names: str, create: bool = False
) -> Iterator[PinnedDir]:
    """Yield a :class:`PinnedDir` for ``base/<names...>``, opening every
    component below *base* with ``O_NOFOLLOW`` so no symlink in the chain can
    redirect the caller out of *base*'s tree.

    *base* is trusted (a cowork-server-created directory, e.g. a project dir)
    and is opened normally. Each *name* is opened ``O_NOFOLLOW``, so a symlink
    planted at any level (the agent's pod mounts its own subtree read-write and
    can swap a component for a link into another org) raises ``OSError``
    (``ELOOP``) instead of being traversed. With ``create=True`` each missing
    level is ``mkdir``'d first; the open is still ``O_NOFOLLOW``, so a link
    already squatting the name is refused, not followed.

    The caller acts relative to the yielded handle via the ``dir_*`` helpers,
    which on POSIX pass ``dir_fd`` so the kernel resolves against the pinned
    inode with nothing left to swap between check and use. This is the same
    defence ``ProjectService`` applies to the projects root, and closes the
    ``safe_join`` gap where a symlinked *base* has already escaped before the
    containment check runs.

    Windows has no ``dir_fd``/``O_NOFOLLOW`` and no shared-tenant threat (local
    desktop only), so the handle carries ``base/<names...>`` as a plain path,
    ``mkdir``'d level-by-level when *create*. A link planted mid-chain there
    would be traversed, but only the single local user could plant one.
    """
    base = Path(base)
    if _IS_WINDOWS:
        target = base.joinpath(*names)
        if create:
            target.mkdir(parents=True, exist_ok=True)
        yield PinnedDir(None, target)
        return
    fd = os.open(base, os.O_RDONLY | O_DIRECTORY)
    try:
        for name in names:
            if create:
                try:
                    os.mkdir(name, dir_fd=fd)
                except FileExistsError:
                    pass
            nxt = os.open(name, os.O_RDONLY | O_DIRECTORY | O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield PinnedDir(fd, base.joinpath(*names))
    finally:
        os.close(fd)


def makedirs_below_nofollow(base: Path, *, target: Path) -> None:
    """``target.mkdir(parents=True, exist_ok=True)``, refusing a symlink below
    *base*.

    For folders the server creates inside a folder the agent's code can
    write, such as a project's ``skills/`` and ``.anton/artifacts/``: every
    component from *base* down to *target* is created and opened with
    ``O_NOFOLLOW`` (``opened_subdir_nofollow``), so a planted link raises
    ``OSError`` instead of sending the server's mkdir elsewhere. *base* itself
    is trusted and created normally. A *target* outside *base* is created the
    plain way.
    """
    base.mkdir(parents=True, exist_ok=True)
    try:
        parts = target.relative_to(base).parts
    except ValueError:
        parts = ("..",)
    if ".." in parts:
        target.mkdir(parents=True, exist_ok=True)
        return
    with opened_subdir_nofollow(base, *parts, create=True):
        pass


def safe_join(base: Path | str, *parts: str) -> Path:
    """Join user-controlled *parts* onto *base*, guaranteeing containment.

    Two checks, both required:

    1. Lexical. Normalizes the result and rejects anything landing outside
       *base* (a ``..`` segment, an absolute component resetting the join, a
       name carrying a separator). Comparison is on whole path components, so
       *base* and a sibling like ``<base>-other`` are correctly unrelated.

    2. Symbolic. Resolves symlinks and re-checks. On shared storage the agent
       writes into its own org's tree but cowork-server reads every org's, so a
       link like ``<org_A>/x -> ../../<org_B>`` is a cross-tenant read if we
       only check the string. ``os.path.realpath`` on a path that does not exist
       yet resolves the existing prefix and leaves the rest literal, so callers
       that join before creating still work.

    Returns the RESOLVED path, not the lexical one. Returning the lexical path
    meant the caller acted on a different path from the one that was checked:
    every component was still a live symlink at use time, so the containment
    proof applied to a string nobody subsequently used. This does not make the
    join atomic. An attacker who can replace a component between this call and
    the caller's open or mkdir still redirects it, and closing that needs
    O_NOFOLLOW at the use site. It does remove the check-one-path-use-another
    mismatch, which is the part that made the guard misleading.
    """
    base_norm = os.path.normpath(str(base))
    target = os.path.normpath(os.path.join(base_norm, *parts))
    if os.path.commonpath([base_norm, target]) != base_norm:
        raise ValueError(f"path {target!r} escapes base directory {base_norm!r}")

    base_real = os.path.realpath(base_norm)
    target_real = os.path.realpath(target)
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise ValueError(
            f"path {target!r} resolves outside base directory {base_norm!r}"
        )

    return Path(target_real)


def safe_join_lexical(base: Path | str, *parts: str) -> Path:
    """Join user-controlled *parts* onto *base*, checking the string only.

    Same lexical check as :func:`safe_join` (normpath plus a whole-component
    ``commonpath`` comparison), but it stops there: it does NOT call
    ``os.path.realpath`` and does NOT reject a result that a symlink would
    resolve outside *base*. It gives no protection against reading through a
    symlink that escapes *base*; use :func:`safe_join` for that, and for
    every path this process is about to read.

    This exists for the one legitimate case where a resolved-outside-base
    result is correct, not a bug: computing the location of a symlink this
    process is about to create or remove, where the whole point is that the
    link's target lives outside its own directory. ``skill_links.py`` fans a
    canonical skill out to per-project ``skills/<slug>`` symlinks; each
    project's link legitimately resolves to the shared skill store, a sibling
    of the projects root, not a path under it. Passing that computation
    through :func:`safe_join` would resolve the existing symlink on every call
    after the first and raise, even though nothing is being read through it.
    """
    base_norm = os.path.normpath(str(base))
    target = os.path.normpath(os.path.join(base_norm, *parts))
    if os.path.commonpath([base_norm, target]) != base_norm:
        raise ValueError(f"path {target!r} escapes base directory {base_norm!r}")
    return Path(target)
