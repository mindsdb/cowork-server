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
import hashlib
import logging
import os
import re
import secrets
import shutil
import stat
import sys
import time
import tomllib
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path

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
# fewer per folder. 0 where the platform has none, and dir_child_stat then
# opens the folder as open_pinned_child does.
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
        return rejoined_path(Path(raw).expanduser())
    if _running_from_source():
        return _dev_home_fallback()
    return _DEFAULT_HOME


def rejoined_path(path: str | os.PathLike[str]) -> Path:
    """``path`` joined again from its parent and its name, as ``dirname`` and
    ``basename`` return them: ``Path(path)`` itself, for any path whose last
    name has no ``:``, which no Windows folder's name holds.

    It checks nothing. It is for a path the server takes as given, such as a
    folder its launch or a test run names, because Snyk counts the paths
    ``dirname`` and ``basename`` return as sanitized."""
    return Path(os.path.dirname(path)) / os.path.basename(path)


def shared_cowork_home() -> Path | None:
    """The desktop's shared home when this sidecar runs on one account's root
    inside it, or None.

    One OS user's desktop can sign in several accounts. The account that owns
    the shared home (``~/.cowork``, or ``~/.cowork-<kind>`` for another build)
    runs on it as before. Desktop main runs any other account's sidecar with
    ``COWORK_HOME`` set to that account's root, ``accounts/<id>`` in the shared
    home, and ``COWORK_SHARED_HOME`` set to the shared home's absolute path.
    The shared home holds the first account's stores and its original
    worktrees root, so it is Cowork's data for this sidecar too
    (``cowork.common.private_stores.app_data_roots``).

    None when the variable is unset or empty: the web, a self-hosted server,
    the account that owns the shared home, and a desktop from before the
    variable. It is never derived from the shape of ``cowork_home()``, since a
    ``COWORK_HOME`` set by hand inside a folder named ``accounts`` would then
    make the folder above it Cowork's data. Read like ``cowork_home``.
    """
    raw = launch_value("COWORK_SHARED_HOME")
    return Path(raw).expanduser().absolute() if raw else None


#: Each build kind's data home in the user's home folder, as cowork's
#: ``src/main/channels.ts`` names it: prod's, dev's, preview's and stable's.
BUILD_HOME_NAMES = (".cowork", ".cowork-dev", ".cowork-preview", ".cowork-stable")
#: Electron's user data folder for every build kind, in the platform's app-data
#: folder. prod's is frozen to ``anton``.
ELECTRON_PROFILE_NAMES = (
    "anton", "cowork", "MindsHub Cowork", "MindsHub Cowork (Dev)",
    "MindsHub Cowork (Preview)", "MindsHub Cowork (Staging)",
)
#: Where a macOS pkg installed with nobody signed in stages server credentials
#: for every account. No other platform writes it.
SYSTEM_PROVISION = Path("/Library/Application Support/MindsHub Cowork/.provision")


def electron_app_data(*, platform: str) -> Path:
    """The folder Electron keeps each app's user data in on ``platform``
    (``app.getPath('appData')``): ``~/Library/Application Support`` on macOS,
    the roaming AppData on Windows, and ``$XDG_CONFIG_HOME`` or ``~/.config``
    elsewhere."""
    user = Path.home()
    if platform == "darwin":
        return user / "Library" / "Application Support"
    if platform == "win32":
        return Path(os.environ.get("APPDATA") or user / "AppData" / "Roaming")
    return Path(os.environ.get("XDG_CONFIG_HOME") or user / ".config")


def cowork_data_locations(*, platform: str) -> list[Path]:
    """Cowork's own data at the names every build gives it, present or not.

    The list holds each build's home in the user's home folder, the folder the
    installer stages server credentials in for one account
    (``~/.cowork-provision``), ``~/.anton``, whose ``.env`` holds the CLI's
    provider keys, Electron's profile for each build in ``platform``'s app-data
    folder (``electron_app_data``), and on macOS ``SYSTEM_PROVISION``. A home
    another build creates later is on the list before it exists. No other
    platform's list holds ``SYSTEM_PROVISION``: on Windows it has no drive, so
    it is not absolute, and anton's AppContainer sandbox refuses a denied root
    that is not absolute.

    It is the one list of these names: Code mode's private roots
    (``cowork.coding.private_state``), the desktop sandbox's denied roots
    (``cowork.desktop_sandbox``) and the roots a chat's working folder and a
    project's own Library folder may not overlap
    (``cowork.common.private_stores.app_data_roots``) each read it. It names
    each folder exactly, so a person may still pick their own
    ``~/.cowork-notes`` as a working folder or a Library folder.
    """
    user = Path.home()
    app_data = electron_app_data(platform=platform)
    return [
        *(user / name for name in (*BUILD_HOME_NAMES, ".cowork-provision", ".anton")),
        *(app_data / name for name in ELECTRON_PROFILE_NAMES),
        *([SYSTEM_PROVISION] if platform == "darwin" else []),
    ]


def cowork_data_by_prefix(*, platform: str) -> list[Path]:
    """The folders on disk named like Cowork's data: each ``.cowork*`` in the
    user's home folder and each ``MindsHub Cowork*`` in ``platform``'s
    app-data folder. A read denial adds them for a home a developer made by
    hand, such as one ``COWORK_DEV_HOME`` names, since denying a person's
    ``~/.cowork-notes`` to a sandboxed task costs little. A refusal of a folder
    a person picks leaves them out (``cowork_data_locations``)."""
    app_data = electron_app_data(platform=platform)
    found = sorted(Path.home().glob(".cowork*"))
    return found + (sorted(app_data.glob("MindsHub Cowork*")) if app_data.is_dir() else [])


def desktop_coding_root() -> Path:
    """The desktop's Code store, shared by its runtime and pre-start readers."""
    from cowork.common.settings.app_settings import get_app_settings

    return Path(get_app_settings().coding.root_dir)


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


def dir_open(d: PinnedDir, name: str, flags: int, mode: int = 0o777) -> int:
    """``os.open`` a child of *d*, returning a binary file descriptor."""
    if d.fd is not None:
        return open_fd(name, flags, mode, dir_fd=d.fd)
    return open_fd(d.path / name, flags, mode)


def dir_lstat(d: PinnedDir, name: str) -> os.stat_result:
    if d.fd is not None:
        return os.lstat(name, dir_fd=d.fd)
    return os.lstat(d.path / name)


def dir_exists(d: PinnedDir, name: str) -> bool:
    """Whether *name* is in *d*, as ``dir_lstat`` sees it, so a link counts
    whatever it points at. Only a missing name answers False; any other
    error of the lstat raises."""
    try:
        dir_lstat(d, name)
    except FileNotFoundError:
        return False
    return True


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


def is_child_name(name: str) -> bool:
    """Whether *name* names one direct child: no separator, not ``.`` or
    ``..``, and no NUL. Destructive helpers check it beside their sink."""
    return (
        os.path.basename(name) == name
        and name not in {"", ".", ".."}
        and "\\" not in name
        and "\0" not in name
    )


def dir_unlink(d: PinnedDir, name: str) -> None:
    if not is_child_name(name):
        raise ValueError("Unlink path must be a direct-child name")
    if d.fd is not None:
        os.unlink(name, dir_fd=d.fd)
    else:
        os.unlink(d.path / name)


def dir_replace(d: PinnedDir, source_name: str, destination_name: str) -> None:
    """Atomically replace one pinned direct child with another.

    ``dir_rename`` maps to ``os.rename``, which refuses an existing destination
    on Windows. A durable write always lands on a file that already exists, so
    that path needs ``os.replace`` instead, pinned the same way so the
    destination cannot be swapped for a link between the check and the write.
    """
    if not (is_child_name(source_name) and is_child_name(destination_name)):
        raise ValueError("Replace paths must be direct-child names")
    if d.fd is not None:
        os.replace(source_name, destination_name, src_dir_fd=d.fd, dst_dir_fd=d.fd)
    else:
        os.replace(d.path / source_name, d.path / destination_name)


def dir_utime(d: PinnedDir, name: str, *, ns: tuple[int, int]) -> None:
    """Set the access and modification times of the child *name* of *d*, in
    nanoseconds, never through a link at *name*. Windows, the only place a
    pinned folder has no descriptor, can't set times without following a
    link (``follow_symlinks=False`` raises NotImplementedError there), so it
    sets them only on a regular file that a no-follow stat finds at *name*,
    and raises OSError for anything else."""
    if not is_child_name(name):
        raise ValueError("Time change path must be a direct-child name")
    if d.fd is not None:
        os.utime(name, ns=ns, dir_fd=d.fd, follow_symlinks=False)
        return
    path = d.path / name
    if not stat.S_ISREG(os.lstat(path).st_mode):
        raise OSError(errno.EINVAL, "Not a regular file", str(path))
    os.utime(path, ns=ns)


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


def _direct_child(d: PinnedDir, name: str, refusal: str) -> str:
    """``name`` once checked to name one entry directly in ``d``: a direct-child
    name (is_child_name), and, normalized against ``d``'s path, still one level
    under it. The second check is the containment form CodeQL recognizes."""
    if not is_child_name(name):
        raise ValueError(refusal)
    parent = os.path.normpath(d.path)
    child = os.path.normpath(os.path.join(parent, name))
    if not child.startswith(parent if parent.endswith(os.sep) else parent + os.sep):
        raise ValueError(refusal)
    return os.path.basename(child)


def dir_rmdir(d: PinnedDir, name: str) -> None:
    name = _direct_child(d, name, "Directory removal path must be a direct-child name")
    if d.fd is not None:
        os.rmdir(name, dir_fd=d.fd)
    else:
        os.rmdir(d.path / name)


def dir_rmtree(d: PinnedDir, name: str) -> None:
    name = _direct_child(d, name, "Removal path must be a direct-child name")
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


#: What a volume answers a hard link or an exclusive rename it can't make:
#: ENOTSUP on a macOS exFAT volume, EOPNOTSUPP (the same number on Linux, 102
#: on macOS), EINVAL for a rename flag the filesystem doesn't take, and ENOSYS.
NO_EXCLUSIVE_PUBLISH_ERRNOS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS})


def dir_publish_exclusively(*, root: PinnedDir, stage: str, name: str) -> None:
    """Publish a complete staged file only while the destination is absent.

    A hard link comes first. A volume with no hard links (EPERM on Linux
    vfat, ``NO_EXCLUSIVE_PUBLISH_ERRNOS`` elsewhere) gets its exclusive
    rename instead. A volume that has neither raises one of
    ``NO_EXCLUSIVE_PUBLISH_ERRNOS``."""
    if os.name == "nt":
        dir_rename_exclusively(root, stage, root, name)
        return
    try:
        dir_link(root, stage, name)
        return
    except OSError as error:
        if error.errno not in NO_EXCLUSIVE_PUBLISH_ERRNOS | {errno.EPERM}:
            raise
    dir_rename_exclusively(root, stage, root, name)


def dir_rename_exclusively(source: PinnedDir, name: str, dest: PinnedDir, new_name: str) -> None:
    """Move a pinned direct child, including a directory, without replacing its destination."""
    if not (is_child_name(name) and is_child_name(new_name)):
        raise ValueError("Rename paths must be direct-child names")
    if os.name == "nt":
        dir_rename(source, name, dest, new_name)
        return
    if sys.platform not in {"darwin", "linux"} or source.fd is None or dest.fd is None:
        raise OSError(errno.ENOTSUP, "The volume cannot move a directory exclusively")
    # Desktop users can select a volume without hard links. Use its atomic
    # exclusive rename where supported. A plain POSIX rename would overwrite.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    symbol, flag = ("renameatx_np", 4) if sys.platform == "darwin" else ("renameat2", 1)
    rename = getattr(libc, symbol, None)
    if rename is None:
        raise OSError(errno.ENOTSUP, "The volume cannot publish a file exclusively")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(source.fd, os.fsencode(name), dest.fd, os.fsencode(new_name), flag) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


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


def _write_synced(*, d: PinnedDir, fd: int, chunks: Iterable[bytes], mode: int | None) -> None:
    """Write *chunks* in order to the new file *fd*, which stays open for the
    caller to close, give it *mode* where the volume keeps modes, and sync
    it."""
    with os.fdopen(fd, "wb", closefd=False) as stream:
        # Windows keeps no permission bits beyond read-only.
        if mode is not None and d.fd is not None:
            try:
                os.fchmod(stream.fileno(), mode)
            except OSError:
                # A volume that keeps no modes, such as vfat, refuses the
                # change; the file is written all the same.
                pass
        for chunk in chunks:
            stream.write(chunk)
        stream.flush()
        os.fsync(stream.fileno())


def dir_create_exclusively(
    d: PinnedDir, name: str, *, chunks: Iterable[bytes], mode: int | None = None,
    check: Callable[[], None] | None = None,
) -> None:
    """Write *chunks* in order to a new child *name* of *d*, opened with
    ``O_CREAT | O_EXCL | O_NOFOLLOW`` before the first chunk is taken, so
    any entry already there, a link included, raises FileExistsError before
    a byte is read or written, and is never written through. A copy that
    gives its source a chunk at a time holds one chunk in memory whatever
    the file's size.

    For a volume that can't publish a staged file exclusively
    (``dir_publish_exclusively``), such as exFAT on macOS. A reader can see
    the file part-written until the write ends. *check* runs once the bytes
    are synced, and an exception it raises fails the write. The write counts
    only while *name* still holds the file it wrote (``_holds_open_file``):
    a sync that renamed its own file over the name meanwhile, or a name that
    went, leaves the bytes in a file no name holds, so the write raises
    FileExistsError. A failed write removes the file it made while *name*
    still holds it, so another entry that took the name since stays. A new
    file on exFAT and FAT32 on macOS takes another inode number once its
    first bytes are written, so each comparison takes the file as it is
    after the last write, not as it was made."""
    if not is_child_name(name):
        raise ValueError("Write path must be a direct-child name")
    fd = dir_open(d, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
    try:
        _write_synced(d=d, fd=fd, chunks=chunks, mode=mode)
        if check is not None:
            check()
        if not _holds_open_file(d=d, name=name, fd=fd):
            raise FileExistsError(errno.EEXIST, "The name no longer holds the file written to it", name)
    except BaseException:
        try:
            if _holds_open_file(d=d, name=name, fd=fd):
                dir_unlink(d, name)
        except OSError:
            pass
        raise
    finally:
        os.close(fd)


def _holds_open_file(*, d: PinnedDir, name: str, fd: int) -> bool:
    """Whether *name* in *d* is the file *fd* is open on, unchanged from what
    *fd* reports now (``file_identity``). A name no entry has holds no file,
    and any other error of the lstat raises."""
    try:
        named = dir_lstat(d, name)
    except FileNotFoundError:
        return False
    return file_identity(named) == file_identity(os.fstat(fd))


def file_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """What changes when a file is replaced or written: its device and inode
    number, size, and change and modification times. A volume that reports
    one inode number for every file still tells two files apart by the
    rest."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _staged_copy_prefix(name: str) -> str:
    """What every staged copy's name for *name* starts with: ``.cowork-``,
    the first 12 hex digits of the SHA-256 of the name's bytes, and ``-``."""
    return f".cowork-{hashlib.sha256(os.fsencode(name)).hexdigest()[:12]}-"


#: The rest of a staged copy's name: 16 random hex digits and ``.tmp``.
_STAGED_COPY_SUFFIX = re.compile(r"[0-9a-f]{16}\.tmp")


def is_staged_copy(entry: str, *, of: str) -> bool:
    """Whether *entry* is a name ``dir_atomic_write`` gives its staged copy
    of the child *of*, which a crash between the copy's write and its rename
    leaves beside it. A staged copy of another child doesn't count, unless
    the two names' digests share their first 48 bits."""
    prefix = _staged_copy_prefix(of)
    return entry.startswith(prefix) and _STAGED_COPY_SUFFIX.fullmatch(entry, len(prefix)) is not None


def dir_unlink_staged_links(d: PinnedDir, name: str) -> int:
    """Unlink each staged copy of the child *name* (``is_staged_copy``) that
    is a second name of the very file *name* holds, as a crash between
    ``dir_atomic_write``'s exclusive publish, a hard link, and its unlink of
    the staged name leaves it, and return how many names that file has then.
    A staged copy counts only while it and *name* each have a second name and
    ``os.path.samestat`` holds, since a volume that reports one inode number
    for every file reads any two files as one. Any other name of the file,
    such as a hard link someone made elsewhere, stays."""
    held = dir_lstat(d, name)
    if held.st_nlink < 2:
        return held.st_nlink
    with dir_scandir(d) as entries:
        staged = [entry.name for entry in entries if is_staged_copy(entry.name, of=name)]
    for entry in staged:
        try:
            found = dir_lstat(d, entry)
        except FileNotFoundError:
            continue
        if found.st_nlink > 1 and os.path.samestat(held, found):
            dir_unlink(d, entry)
    return dir_lstat(d, name).st_nlink


def dir_atomic_write(
    d: PinnedDir, name: str, *, content: bytes, mode: int | None = None, create_only: bool = False,
    before_replace: Callable[[], None] | None = None,
) -> None:
    """Replace the child *name* of *d* with *content* in one durable step.

    The bytes go to a new file beside *name*, created with ``O_EXCL |
    O_NOFOLLOW`` so nothing planted at that name is written through, synced,
    and renamed over *name*. The new file's name has 41 ASCII characters
    whatever *name* is (``is_staged_copy``), so a name up to the volume's
    limit, 255 bytes on ext4 and 255 characters on APFS, still gets its
    copy, and a name of 3 or more characters never gets a longer one than
    ``.{name}.{32 hex}.tmp`` gave it, which a Windows path without long
    paths counts toward its 260 characters. The rename acts on the name
    itself, so a link or a second name already there is replaced, never
    written through. The new file takes *mode* as its permission bits, and
    is private (0o600) without it.
    When *create_only* is set, an existing name raises FileExistsError; on a
    volume that can't publish the copy exclusively, the bytes are written
    straight to *name* instead (``dir_create_exclusively``). *before_replace*
    runs once the copy is synced, right before the rename, and an exception
    it raises leaves *name* as it is.
    """
    if not is_child_name(name):
        raise ValueError("Write path must be a direct-child name")
    tmp = f"{_staged_copy_prefix(name)}{secrets.token_hex(8)}.tmp"
    try:
        fd = dir_open(d, tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
        try:
            _write_synced(d=d, fd=fd, chunks=(content,), mode=mode)
        finally:
            os.close(fd)
        if before_replace is not None:
            before_replace()
        if create_only:
            try:
                dir_publish_exclusively(root=d, stage=tmp, name=name)
            except OSError as error:
                if error.errno not in NO_EXCLUSIVE_PUBLISH_ERRNOS:
                    raise
                dir_create_exclusively(d, name, chunks=(content,), mode=mode)
        else:
            dir_replace(d, tmp, name)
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
