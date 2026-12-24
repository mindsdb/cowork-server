"""The file steps of adopting a conversation's staged new artifacts.

The pod's code writes the staging folder, so it is read as hostile input
(artifact_staging_read). Each function opens the staging folder again from
the trusted project folder and works only through the descriptors of that
chain. They run on the file store's threads; artifact_adopt calls them and
writes the owner row between the checks and the move.
"""
from __future__ import annotations

import errno
import os
import re
import stat
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from anton.core.artifacts import staging_contract as sc
from anton.core.artifacts.models import ARTIFACT_ID_LEN, ARTIFACT_ID_SLUG_PREFIX_LEN, canonical_artifact_id

from cowork.common.paths import (
    O_NOCTTY,
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_rename,
    dir_rmdir,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
    opened_subdir_nofollow,
    read_bounded,
)
from cowork.services.artifact_lock import held_lock_file, release_lock_file, take_lock_file
from cowork.services.artifact_metadata import encode_metadata_document
from cowork.services.artifact_staging_read import (
    LINK_ERRNOS,
    METADATA,
    UNREADABLE_PATH_ERRNOS,
    StagedFile,
    StagedListing,
    StagingRefused,
    StagingTooLarge,
    is_staged_slug,
    opened_artifacts_root,
    opened_staging,
    read_json_object,
    staging_names,
    walk_staged,
)

#: A staged or shared metadata.json is read up to this size, and a new
#: artifact's is written only below it.
METADATA_MAX_BYTES = 4 * 1024 * 1024
LOCK_BUSY = "busy"
_NAME_MAX_CHARS = 120
_CANONICAL_ID = re.compile(rf"^[0-9a-f]{{{ARTIFACT_ID_LEN}}}$")
InspectionReason = Literal["invalid_id", "too_large"]

#: A refused staged folder is moved to `<conversation workspace>/<KEPT_DIRNAME>/<slug>`.
KEPT_DIRNAME = "not-saved-artifacts"
_KEPT_MAX_SUFFIX = 100

#: A new artifact is built under this hidden name in the shared root, then renamed into place.
NEW_PREFIX = ".commit-new-"
#: A hidden folder this old belongs to no running adoption.
TMP_MAX_AGE_S = 600
#: `<artifacts>/.commit-id-<id prefix>.lock`: held while a new artifact's id is
#: checked and the artifact moved into place, so two creates of one id take turns.
ID_LOCK_PREFIX = ".commit-id-"
ID_LOCK_WAIT_S = 5.0
#: The lock is held for milliseconds; one this old was left by a stopped server.
ID_LOCK_STALE_S = 60.0
#: A build touches its hidden folder this often, well inside TMP_MAX_AGE_S.
_BUILD_TOUCH_S = 60.0


class StagedChanged(Exception):
    """The staged folder changed while it was copied: the pod still writes it."""


class SlugTaken(Exception):
    """An artifact took the slug in the shared root before the rename."""


@dataclass(frozen=True)
class AdoptLock:
    """The token this adoption wrote into the conversation's lock file."""

    token: bytes


@dataclass(frozen=True)
class Inspection:
    """What adopting one staged slug meets before its owner row is written."""

    status: Literal["ready", "exists", "refused"]
    name: str
    reason: InspectionReason | None = None
    #: The staged files' bytes, metadata.json included: a pass's byte limit counts them.
    total_bytes: int = 0
    #: The checked id of a "ready" folder.
    artifact_id: str | None = None


def _remove_child(parent: PinnedDir, name: str) -> None:
    """Remove a folder with what it holds, or a file or link itself."""
    try:
        found = dir_lstat(parent, name)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(found.st_mode):
        dir_rmtree(parent, name)
    else:
        dir_unlink(parent, name)


def take_adopt_lock(project_path: Path, conversation_id: UUID) -> AdoptLock | Literal["busy"] | None:
    """Take the conversation's adoption lock, ``<staging>/.adopt.lock``. None
    when the conversation has no staging folder or no staged slug in it;
    LOCK_BUSY while another adoption holds a lock younger than
    sc.ADOPT_LOCK_STALE_S. Raises StagingRefused for a link on the way to the
    staging folder."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is None or not _holds_slug_folder(staging):
            return None
        token = take_lock_file(staging, sc.ADOPT_LOCK_NAME, timeout=0, stale_s=sc.ADOPT_LOCK_STALE_S)
        return LOCK_BUSY if token is None else AdoptLock(token)


def refresh_adopt_lock(project_path: Path, conversation_id: UUID) -> None:
    """Keep a long pass's lock from going stale."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is not None:
            os.utime(sc.ADOPT_LOCK_NAME, dir_fd=staging.fd, follow_symlinks=False)


def release_adopt_lock(project_path: Path, conversation_id: UUID, lock: AdoptLock) -> None:
    """Remove the lock while it is still ``lock``'s: one that went stale and
    another adoption took over stays with it."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is not None:
            release_lock_file(staging, sc.ADOPT_LOCK_NAME, lock.token)


def _is_slug_folder(staging: PinnedDir, name: str) -> bool:
    if not is_staged_slug(name):
        return False
    try:
        return stat.S_ISDIR(dir_lstat(staging, name).st_mode)
    except FileNotFoundError:
        return False


def _slug_folders(staging: PinnedDir) -> list[str]:
    with dir_scandir(staging) as entries:
        names = sorted(entry.name for entry in entries)
    return [name for name in names if _is_slug_folder(staging, name)]


def _holds_slug_folder(staging: PinnedDir) -> bool:
    with dir_scandir(staging) as entries:
        return any(_is_slug_folder(staging, entry.name) for entry in entries)


def staged_slugs(project_path: Path, conversation_id: UUID) -> list[str]:
    """The real folders of the staging folder named like slugs, sorted."""
    with opened_staging(project_path, conversation_id) as staging:
        return [] if staging is None else _slug_folders(staging)


def staging_present(project_path: Path, conversation_id: UUID) -> bool:
    """Whether the staging folder holds a staged slug. A link on the way
    counts: the adoption then logs it as failed."""
    try:
        with opened_staging(project_path, conversation_id) as staging:
            return staging is not None and _holds_slug_folder(staging)
    except StagingRefused:
        return True


def remove_staged(project_path: Path, conversation_id: UUID, slug: str) -> bool:
    """Remove the staged ``slug``. True when it was a folder that held any
    entry: something was written there that the shared root will not get."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is None:
            return False
        held = _holds_entries(staging, slug)
        _remove_child(staging, slug)
        return held


def keep_refused(project_path: Path, conversation_id: UUID, slug: str) -> str | None:
    """Move the refused staged ``slug`` into the conversation workspace's
    KEPT_DIRNAME folder, under ``slug`` or, when taken, ``slug-<n>``. Returns
    the name it got there; None when the staged folder is gone. Raises
    OSError or StagingRefused when it can't be moved; it then stays staged."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is None or not _is_slug_folder(staging, slug):
            return None
        # The pod writes the workspace too: every component is opened without following a link.
        with opened_subdir_nofollow(
            project_path, *staging_names(conversation_id)[:2], KEPT_DIRNAME, create=True,
        ) as kept:
            for n in range(_KEPT_MAX_SUFFIX):
                name = slug if n == 0 else f"{slug}-{n}"
                try:
                    # Claims the name: rename replaces an empty folder silently,
                    # so it may land only on the one made here.
                    dir_mkdir(kept, name, 0o755)
                except FileExistsError:
                    continue
                try:
                    dir_rename(staging, slug, kept, name)
                except OSError:
                    try:
                        dir_rmdir(kept, name)
                    except OSError:
                        pass
                    raise
                return name
    raise FileExistsError(f"no free name for {slug} in {KEPT_DIRNAME}")


def _holds_entries(staging: PinnedDir, slug: str) -> bool:
    folder = _open_staged_folder(staging, slug)
    if folder is None:
        return False
    try:
        with dir_scandir(folder) as entries:
            return any(True for _ in entries)
    finally:
        folder.close()


def display_name(meta: dict | None, slug: str) -> str:
    """The name a "Not saved" line shows: the staged ``name``, else the slug."""
    name = meta.get("name") if isinstance(meta, dict) else None
    if not isinstance(name, str) or not name.strip():
        return slug
    # The pod's code writes the name: one line, bounded, before it reaches the reply.
    return " ".join(name.split())[:_NAME_MAX_CHARS]


def new_artifact_metadata(staged: dict) -> dict:
    """A new artifact's metadata.json: the staged copy, whose id was checked,
    without ``title`` and ``stableId``, which only this server sets."""
    return {key: value for key, value in staged.items() if key not in ("title", "stableId")}


def _encoded_metadata(document: dict) -> bytes:
    """metadata.json's bytes. Raises StagingTooLarge past
    METADATA_MAX_BYTES, which the next read would refuse, and StagingRefused
    for a document that can't be written."""
    try:
        content = encode_metadata_document(document)
    except ValueError as exc:
        raise StagingRefused("metadata.json can't be written") from exc
    if len(content) > METADATA_MAX_BYTES:
        raise StagingTooLarge(f"metadata.json would be larger than {METADATA_MAX_BYTES} bytes")
    return content


def _open_staged_folder(staging: PinnedDir, slug: str) -> PinnedDir | None:
    """The staged folder, or None when it is gone or no longer a folder."""
    try:
        return open_pinned_child(staging, slug)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            return None
        raise


def _slug_taken(root: PinnedDir, slug: str) -> bool:
    """Whether the shared root holds an artifact at ``slug``: a folder with a
    metadata.json, or anything that is not a real folder. A folder without
    metadata.json holds none: kubelet makes an empty one for a mount whose
    artifact was deleted, and an interrupted adoption leaves one."""
    try:
        found = dir_lstat(root, slug)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(found.st_mode):
        return True
    folder = open_pinned_child(root, slug)
    try:
        dir_lstat(folder, METADATA)
    except FileNotFoundError:
        return False
    finally:
        folder.close()
    return True


def _check_new_id(slug: str, staged_metadata: dict | None) -> None:
    """A new artifact's id must be canonical and match the id suffix anton
    put on its slug, `<name>-<id[:8]>`, or `<name>-<id[:8]>-<n>` after a
    name collision: the pod must not give it another artifact's id."""
    artifact_id = staged_metadata.get("id") if isinstance(staged_metadata, dict) else None
    canonical = isinstance(artifact_id, str) and _CANONICAL_ID.fullmatch(artifact_id)
    if not (canonical and _named_for(slug, artifact_id[:ARTIFACT_ID_SLUG_PREFIX_LEN])):
        raise StagingRefused("the new artifact's id does not match its folder name")


def _named_for(name: str, prefix: str) -> bool:
    """Whether ``name`` carries the id suffix ``prefix`` the way anton names
    a folder: `<name>-<prefix>` or `<name>-<prefix>-<n>`."""
    parts = name.split("-")
    # An id prefix of digits only looks like a counter: compare it as it stands first.
    plain = len(parts) > 1 and parts[-1] == prefix
    counted = len(parts) > 2 and parts[-1].isdigit() and parts[-2] == prefix
    return plain or counted


def _id_taken(root: PinnedDir, slug: str, artifact_id: str) -> bool:
    """Whether another folder of the shared root holds ``artifact_id``. Only
    folders named for that id are read. A candidate that is a link, whose
    metadata.json can't be read, or whose id is not a full one counts as
    holding it; a folder without metadata.json holds no artifact."""
    prefix = artifact_id[:ARTIFACT_ID_SLUG_PREFIX_LEN]
    with dir_scandir(root) as entries:
        names = sorted(entry.name for entry in entries if entry.name != slug and _named_for(entry.name, prefix))
    for name in names:
        try:
            found = dir_lstat(root, name)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(found.st_mode):
            return True
        if not stat.S_ISDIR(found.st_mode):
            continue
        folder = open_pinned_child(root, name)
        try:
            held = read_json_object(folder, METADATA, METADATA_MAX_BYTES)
        except StagingRefused:
            return True
        finally:
            folder.close()
        if held is None:
            continue
        try:
            if canonical_artifact_id(str(held.get("id"))) == artifact_id:
                return True
        except ValueError:
            # No id, or a short legacy one that anton widens from the same eight characters.
            return True
    return False


def inspect_staged(project_path: Path, conversation_id: UUID, slug: str) -> Inspection | None:
    """The checks adopting ``slug`` must pass before its owner row is
    written: the slug is free, the id is the new artifact's own and unique,
    and the folder is within the limits. None when the staged folder is gone
    or no longer a folder."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is None:
            return None
        staged = _open_staged_folder(staging, slug)
        if staged is None:
            return None
        try:
            return _inspect(project_path, staged, slug)
        finally:
            staged.close()


def _inspect(project_path: Path, staged: PinnedDir, slug: str) -> Inspection:
    unreadable: InspectionReason | None = None
    try:
        meta = read_json_object(staged, METADATA, METADATA_MAX_BYTES)
    except StagingTooLarge:
        meta, unreadable = None, "too_large"
    except StagingRefused:
        meta, unreadable = None, "invalid_id"
    name = display_name(meta, slug)
    with opened_artifacts_root(project_path) as root:
        if _slug_taken(root, slug):
            return Inspection("exists", name)
        if unreadable is not None:
            return Inspection("refused", name, reason=unreadable)
        try:
            _check_new_id(slug, meta)
        except StagingRefused:
            return Inspection("refused", name, reason="invalid_id")
        if _id_taken(root, slug, meta["id"]):
            return Inspection("refused", name, reason="invalid_id")
    try:
        _encoded_metadata(new_artifact_metadata(meta))
        listing = walk_staged(staged)
    except StagingTooLarge:
        return Inspection("refused", name, reason="too_large")
    except StagingRefused:
        return Inspection("refused", name, reason="invalid_id")
    return Inspection(
        "ready", name, total_bytes=sum(found.size for found in listing.files.values()), artifact_id=meta["id"],
    )


class _OpenDirs:
    """Folders below ``root`` opened one component at a time without
    following a link. The chain of the folder last asked for stays open:
    walk_staged lists files folder by folder, so each folder of a copy is
    opened once."""

    def __init__(self, root: PinnedDir, *, create: bool = False) -> None:
        self._root = root
        self._create = create
        self._names: list[str] = []
        self._dirs: list[PinnedDir] = []

    def __enter__(self) -> _OpenDirs:
        return self

    def __exit__(self, *exc_info) -> None:
        self._close_below(0)

    def get(self, parts: tuple[str, ...]) -> PinnedDir | None:
        """``root/<parts...>``, made with ``create``; None when a component
        is missing. Raises OSError (ELOOP or ENOTDIR) for a link or a
        non-folder on the way. The result stays this object's to close."""
        kept = 0
        while kept < min(len(parts), len(self._names)) and parts[kept] == self._names[kept]:
            kept += 1
        self._close_below(kept)
        for name in parts[kept:]:
            parent = self._dirs[-1] if self._dirs else self._root
            if self._create:
                try:
                    dir_mkdir(parent, name, 0o755)
                except FileExistsError:
                    pass
            try:
                child = open_pinned_child(parent, name)
            except FileNotFoundError:
                if self._create:
                    raise
                return None
            self._names.append(name)
            self._dirs.append(child)
        return self._dirs[-1] if self._dirs else self._root

    def _close_below(self, depth: int) -> None:
        while len(self._dirs) > depth:
            self._names.pop()
            self._dirs.pop().close()


def _staged_parent(staged: _OpenDirs, parts: tuple[str, ...]) -> PinnedDir | Literal["special"] | None:
    """The open folder of the staged path ``parts``: "special" for a link, a
    special file or an unreadable folder on the way; None when missing."""
    try:
        return staged.get(parts[:-1])
    except OSError as exc:
        if exc.errno in UNREADABLE_PATH_ERRNOS:
            return "special"
        raise


def _staged_stat(staged: _OpenDirs, parts: tuple[str, ...]) -> os.stat_result | None:
    """The stat of the regular file ``parts`` in the staged folder; None for
    anything else: missing, a folder, a link, a special or unreadable path."""
    parent = _staged_parent(staged, parts)
    if not isinstance(parent, PinnedDir):
        return None
    try:
        found = dir_lstat(parent, parts[-1])
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in UNREADABLE_PATH_ERRNOS:
            return None
        raise
    return found if stat.S_ISREG(found.st_mode) else None


def _unchanged_since(staged: _OpenDirs, parts: tuple[str, ...], info: StagedFile) -> bool:
    found = _staged_stat(staged, parts)
    return found is not None and found.st_size == info.size and found.st_mtime_ns == info.mtime_ns


def _copy_in(
    staged: _OpenDirs, parts: tuple[str, ...], target: PinnedDir, name: str, listed: StagedFile,
) -> StagedFile | str | None:
    """Copy one staged file into ``target/<name>`` from a descriptor opened
    without following a link, with the file's permission bits, at most the
    ``listed`` size the walk counted against the limits. Returns its stat at
    the copy, "special" (also for a file that can't be read), or None when it
    is gone. Raises StagedChanged when its size is no longer the listed one."""
    parent = _staged_parent(staged, parts)
    if not isinstance(parent, PinnedDir):
        return parent
    try:
        fd = dir_open(parent, parts[-1], os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in UNREADABLE_PATH_ERRNOS:
            return "special"
        raise
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode):
            return "special"
        if found.st_size != listed.size:
            raise StagedChanged("/".join(parts))
        mode = stat.S_IMODE(found.st_mode) & 0o777
        out = dir_open(target, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
        with os.fdopen(out, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            for chunk in read_bounded(fd, listed.size):
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        return StagedFile(found.st_size, found.st_mtime_ns, mode)
    finally:
        os.close(fd)


def _walk_shape(listing: StagedListing) -> tuple[dict[str, tuple[int, int]], set[str], set[str]]:
    files = {relpath: (found.size, found.mtime_ns) for relpath, found in listing.files.items()}
    return files, set(listing.dirs), set(listing.skipped)


def _check_walk_unchanged(staged: PinnedDir, listing: StagedListing) -> None:
    """Walk the staged folder again after the copy. The folder is removed
    after the move, so a path that appeared, went away or changed since the
    first walk would be lost: raise StagedChanged and leave it staged."""
    try:
        again = walk_staged(staged)
    except StagingTooLarge as exc:
        raise StagedChanged("the staged folder grew past its limits") from exc
    if _walk_shape(again) != _walk_shape(listing):
        raise StagedChanged("the staged folder changed during the copy")


def _drop_stale_new(root: PinnedDir) -> None:
    """Remove hidden folders of new artifacts older than TMP_MAX_AGE_S, left
    by a server that stopped while it built one."""
    now = time.time()
    with dir_scandir(root) as entries:
        names = [entry.name for entry in entries if entry.name.startswith(NEW_PREFIX)]
    for name in names:
        try:
            if now - dir_lstat(root, name).st_mtime > TMP_MAX_AGE_S:
                _remove_child(root, name)
        except OSError:
            continue


def _id_lock(root: PinnedDir, prefix: str) -> AbstractContextManager[Callable[[], bool]]:
    """Hold `.commit-id-<prefix>.lock` in the shared root. Raises
    TimeoutError when another create holds it past ID_LOCK_WAIT_S; takes
    over a lock older than ID_LOCK_STALE_S."""
    return held_lock_file(root, f"{ID_LOCK_PREFIX}{prefix}.lock", timeout=ID_LOCK_WAIT_S, stale_s=ID_LOCK_STALE_S)


def _place(root: PinnedDir, hidden: str, slug: str) -> str | None:
    """Rename the built folder to ``slug``. A folder without metadata.json
    standing there is moved aside; returns its hidden name, which the caller
    removes. An artifact or anything but a folder there raises SlugTaken."""
    try:
        dir_rename(root, hidden, root, slug)
        return None
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
            raise
    if _slug_taken(root, slug):
        raise SlugTaken(slug)
    aside = f"{NEW_PREFIX}{uuid.uuid4().hex}"
    dir_rename(root, slug, root, aside)
    dir_rename(root, hidden, root, slug)
    return aside


def _build_and_place(
    staged: PinnedDir, root: PinnedDir, slug: str, artifact_id: str, listing: StagedListing, content: bytes,
) -> tuple[str, ...]:
    """Build the new artifact under a hidden name, then move it into place in
    one rename and write its metadata.json last: listings take a folder for
    an artifact only once it holds metadata.json. Returns the skipped paths."""
    hidden = f"{NEW_PREFIX}{uuid.uuid4().hex}"
    dir_mkdir(root, hidden, 0o755)
    touched = time.monotonic()
    skipped = list(listing.skipped)
    placed = False
    try:
        building = open_pinned_child(root, hidden)
        try:
            with _OpenDirs(staged) as staged_dirs, _OpenDirs(building, create=True) as building_dirs:
                for relpath, listed in listing.files.items():
                    if relpath == METADATA:
                        continue
                    parts = tuple(relpath.split("/"))
                    result = _copy_in(staged_dirs, parts, building_dirs.get(parts[:-1]), parts[-1], listed)
                    if time.monotonic() - touched >= _BUILD_TOUCH_S:
                        # A build that writes only into subfolders still looks alive to _drop_stale_new.
                        os.utime(hidden, dir_fd=root.fd, follow_symlinks=False)
                        touched = time.monotonic()
                    if result is None:
                        raise StagedChanged(relpath)
                    if result == "special":
                        skipped.append(relpath)
                        continue
                    if not _unchanged_since(staged_dirs, parts, listed):
                        raise StagedChanged(relpath)
            _check_walk_unchanged(staged, listing)
        finally:
            building.close()
        aside = None
        try:
            with _id_lock(root, artifact_id[:ARTIFACT_ID_SLUG_PREFIX_LEN]):
                if _id_taken(root, slug, artifact_id):
                    raise StagingRefused("another artifact already has this id")
                aside = _place(root, hidden, slug)
                placed = True
                folder = open_pinned_child(root, slug)
                try:
                    dir_atomic_write(folder, METADATA, content=content, mode=0o644)
                finally:
                    folder.close()
        finally:
            # Outside the id lock: a large folder would hold it past ID_LOCK_STALE_S.
            if aside is not None:
                try:
                    dir_rmtree(root, aside)
                except OSError:
                    # _drop_stale_new removes it on a later pass.
                    pass
    finally:
        if not placed:
            try:
                dir_rmtree(root, hidden)
            except OSError:
                pass
    return tuple(sorted(set(skipped)))


def move_staged(
    project_path: Path, conversation_id: UUID, slug: str, *, artifact_id: str, drop_stale: bool = True,
) -> tuple[str, ...]:
    """Adopt the staged folder ``slug`` into the shared root and remove it
    from staging; with ``drop_stale``, first remove hidden folders stopped
    servers left there. ``artifact_id`` is the id the checks before the move
    passed. Returns the staged paths that were skipped: links,
    special and unreadable files, paths past the depth limit. Raises StagingTooLarge
    or StagingRefused for a refusal, SlugTaken when an artifact took the
    slug, StagedChanged when the pod changed the staged folder (its id
    included) since the checks or during the copy, and
    TimeoutError or OSError for a failure; the staged folder then stays."""
    with opened_staging(project_path, conversation_id) as staging:
        if staging is None:
            raise FileNotFoundError(slug)
        staged = _open_staged_folder(staging, slug)
        if staged is None:
            raise FileNotFoundError(slug)
        try:
            meta = read_json_object(staged, METADATA, METADATA_MAX_BYTES)
            _check_new_id(slug, meta)
            if meta["id"] != artifact_id:
                raise StagedChanged("the staged id changed after the checks")
            content = _encoded_metadata(new_artifact_metadata(meta))
            listing = walk_staged(staged)
            with opened_artifacts_root(project_path) as root:
                if drop_stale:
                    _drop_stale_new(root)
                skipped = _build_and_place(staged, root, slug, meta["id"], listing, content)
        finally:
            staged.close()
        try:
            _remove_child(staging, slug)
        except OSError:
            # The artifact is in place; the next pass finds the slug taken and
            # drops the copy, and, the copy not being empty, its answer says
            # "already exists". Rare: the file store failed right after the copy.
            pass
    return skipped
