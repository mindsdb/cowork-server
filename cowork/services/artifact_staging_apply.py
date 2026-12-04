"""Commit one staged artifact into the project's shared root.

The caller has already decided the turn's user may write the artifact
(artifact_commit). Here the files to write and delete are chosen, copied out
of the staging folder into a temporary folder inside the artifact's
``.revisions``, which no listing, publish or pod reads and which sits on the
same file system, and then put in place under the artifact's lock:
deletions first, then one rename per file. Nothing is ever written into an
existing file of the shared root: a link or a second name standing there is
replaced, never written through. A server stopped halfway leaves some files
new; the next commit of the same slug completes the rest.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from anton.core.artifacts import staging_contract as sc
from anton.core.artifacts.models import canonical_artifact_id

from cowork.common.logger import log_context
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_open,
    dir_rename,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
    read_bounded,
)
from cowork.services.artifact_journal import opened_journal
from cowork.services.artifact_lock import artifact_lock
from cowork.services.artifact_staging_metadata import merge_metadata
from cowork.services.artifact_staging_read import (
    LINK_ERRNOS,
    METADATA,
    CommitState,
    StagedBase,
    StagedFile,
    StagingRefused,
    UNREADABLE_PATH_ERRNOS,
    TargetRefused,
    hash_file,
    open_chain,
    opened_artifacts_root,
    read_json_object,
    read_state,
    split_relpath,
    walk_staged,
    write_state,
)

logger = logging.getLogger(__name__)

TMP_DIRNAME = "commit-tmp"
#: A temporary folder this old belongs to no running commit.
TMP_MAX_AGE_S = 600
#: A new artifact is built under this hidden name in the shared root, then renamed into place.
NEW_PREFIX = ".commit-new-"
#: `<artifacts>/.commit-id-<id[:8]>.lock`: held while a new artifact's id is
#: checked and the artifact moved into place, so two creates of one id take turns.
ID_LOCK_PREFIX = ".commit-id-"
ID_LOCK_WAIT_S = 5.0
#: The lock is held for milliseconds; one this old was left by a stopped server.
ID_LOCK_STALE_S = 60.0
#: artifact_lock takes a lock older than 30 s for a crashed holder's.
LOCK_REFRESH_S = 5.0


@dataclass(frozen=True)
class PathLists:
    changed: tuple[str, ...]
    deleted: tuple[str, ...]


@dataclass(frozen=True)
class Applied:
    status: Literal["saved", "unchanged"]
    skipped: tuple[str, ...] = ()
    #: The artifact's content (every file but metadata.json) differs from the
    #: base, the content the turn started from.
    content_changed: bool = False


class ArtifactGone(Exception):
    """The artifact's folder left the shared root while the turn ran."""


@dataclass
class _Plan:
    write: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    delete: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    take_metadata: bool = False


@dataclass(frozen=True)
class _Copied:
    relpath: str
    parts: tuple[str, ...]
    tmp_name: str
    digest: str
    staged: StagedFile


@dataclass
class _Done:
    written: dict[str, str] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    same: dict[str, str] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    metadata_written: bool = False
    #: The shared metadata.json holds the turn's keys: written now, or already equal.
    metadata_saved: bool = False


def _bad_path(slug: str, relpath: object) -> None:
    logger.warning(
        "artifact commit was asked for a path it refuses",
        extra={"event": "artifact_staging_bad_path", **log_context(artifact_slug=slug)},
    )


def _staged_stat(staged: PinnedDir, parts: tuple[str, ...]) -> os.stat_result | str | None:
    """The stat of a regular file in the staged folder; "dir" for a folder;
    "special" for a link, a special file, a path below a link, or one that
    can't be read; None when missing. A shared file whose path is missing or
    a folder in staging may be deleted; one whose path is "special" may not."""
    try:
        parent = open_chain(staged, parts[:-1])
    except OSError as exc:
        if exc.errno in UNREADABLE_PATH_ERRNOS:
            return "special"
        raise
    if parent is None:
        return None
    try:
        try:
            found = dir_lstat(parent, parts[-1])
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in UNREADABLE_PATH_ERRNOS:
                return "special"
            raise
        if stat.S_ISREG(found.st_mode):
            return found
        return "dir" if stat.S_ISDIR(found.st_mode) else "special"
    finally:
        parent.close()


def _may_delete(found: os.stat_result | str | None) -> bool:
    return found is None or found == "dir"


def _plan(slug: str, staged: PinnedDir, reference: CommitState, lists: PathLists | None) -> _Plan:
    plan = _Plan(take_metadata=lists is None)
    if lists is None:
        listing = walk_staged(staged)
        plan.skipped.extend(listing.skipped)
        for relpath in listing.files:
            if relpath == METADATA:
                continue
            parts = tuple(relpath.split("/"))
            found = hash_file(staged, parts)
            if found is None:
                plan.skipped.append(relpath)
                continue
            if reference.files.get(relpath) != found[0]:
                plan.write.append((relpath, parts))
        skipped = set(listing.skipped)
        for relpath in reference.files:
            parts = tuple(relpath.split("/"))
            if relpath == METADATA or relpath in listing.files:
                continue
            # A skipped folder (a link, unreadable) hides what it holds: nothing below it is deleted.
            if any("/".join(parts[:depth]) in skipped for depth in range(1, len(parts) + 1)):
                continue
            plan.delete.append((relpath, parts))
        return plan
    total = 0
    for relpath in dict.fromkeys(lists.changed):
        if relpath == METADATA:
            plan.take_metadata = True
            continue
        parts = split_relpath(relpath)
        if parts is None:
            _bad_path(slug, relpath)
            continue
        found = _staged_stat(staged, parts)
        if found is None or found == "dir":
            continue
        if found == "special":
            plan.skipped.append(relpath)
            continue
        plan.write.append((relpath, parts))
        total += found.st_size
        if len(plan.write) > sc.COMMIT_MAX_FILES:
            raise StagingRefused(f"more than {sc.COMMIT_MAX_FILES} files")
        if total > sc.COMMIT_MAX_BYTES:
            raise StagingRefused(f"more than {sc.COMMIT_MAX_BYTES} bytes")
    for relpath in dict.fromkeys(lists.deleted):
        if relpath == METADATA:
            continue
        parts = split_relpath(relpath)
        if parts is None:
            _bad_path(slug, relpath)
            continue
        if _may_delete(_staged_stat(staged, parts)):
            plan.delete.append((relpath, parts))
    return plan


def _target_parent(folder: PinnedDir, parts: tuple[str, ...], *, create: bool) -> PinnedDir | None:
    try:
        return open_chain(folder, parts[:-1], create=create)
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise TargetRefused("/".join(parts[:-1])) from exc
        raise


def _shared_kind(folder: PinnedDir, parts: tuple[str, ...]) -> str:
    """"missing", "dir" or "other" (a file, a link, a special file) for one
    path of the shared artifact folder."""
    parent = _target_parent(folder, parts, create=False)
    if parent is None:
        return "missing"
    try:
        try:
            found = dir_lstat(parent, parts[-1])
        except FileNotFoundError:
            return "missing"
        return "dir" if stat.S_ISDIR(found.st_mode) else "other"
    finally:
        parent.close()


def _blocked(folder: PinnedDir, parts: tuple[str, ...], deleted: set[str]) -> bool:
    """Whether a link or a file stands where a folder of ``parts`` goes, other
    than a file this commit deletes first."""
    for depth in range(1, len(parts)):
        prefix = parts[:depth]
        kind = _shared_kind(folder, prefix)
        if kind == "missing":
            return False
        if kind == "other":
            return "/".join(prefix) not in deleted
    return False


def _check_targets(folder: PinnedDir, plan: _Plan) -> None:
    """Before anything moves: refuse the artifact when a write would go below
    a link or a file, and drop a deletion below one (nothing there is the
    artifact's to delete)."""
    deleted = {relpath for relpath, _parts in plan.delete}
    for relpath, parts in plan.write:
        try:
            blocked = _blocked(folder, parts, deleted)
        except TargetRefused:
            blocked = True
        if blocked:
            raise TargetRefused(relpath)
    kept = []
    for relpath, parts in plan.delete:
        try:
            blocked = _blocked(folder, parts, set())
        except TargetRefused:
            blocked = True
        if not blocked:
            kept.append((relpath, parts))
    plan.delete[:] = kept


def _unchanged_since(staged: PinnedDir, parts: tuple[str, ...], info: StagedFile) -> bool:
    found = _staged_stat(staged, parts)
    return isinstance(found, os.stat_result) and found.st_size == info.size and found.st_mtime_ns == info.mtime_ns


def _still_staged(staging: PinnedDir, slug: str) -> bool:
    """The staged folder and its manifest marker are both still there: a
    deletion never runs for a slug anton already dropped."""
    try:
        if not stat.S_ISDIR(dir_lstat(staging, slug).st_mode):
            return False
        manifest = open_pinned_child(staging, sc.MANIFEST_DIRNAME)
        try:
            return stat.S_ISREG(dir_lstat(manifest, slug).st_mode)
        finally:
            manifest.close()
    except OSError:
        return False


#: _merged_metadata's answer for a shared metadata.json it can't read.
_UNREADABLE = "unreadable"


def _encoded_metadata(merged: dict) -> bytes:
    """metadata.json's bytes. Raises StagingRefused for a document that can't
    be written or would pass sc.STATE_FILE_MAX_BYTES: past that size the next
    commit could no longer read it."""
    try:
        content = (json.dumps(merged, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    except (UnicodeEncodeError, ValueError, RecursionError) as exc:
        raise StagingRefused("metadata.json can't be written") from exc
    if len(content) > sc.STATE_FILE_MAX_BYTES:
        raise StagingRefused(f"metadata.json would be larger than {sc.STATE_FILE_MAX_BYTES} bytes")
    return content


def _merged_metadata(folder: PinnedDir, staged: dict, reference: dict) -> bytes | str | None:
    """The bytes a commit would write to an existing artifact's
    metadata.json; None when nothing changes; _UNREADABLE when the shared
    file is corrupt, a link or too large (the server keys can't be read, and
    the pod's base and state never stand in for them). Raises
    StagingRefused when the merged file would be too large."""
    try:
        current = read_json_object(folder, METADATA, sc.STATE_FILE_MAX_BYTES)
    except StagingRefused:
        current = None
    if current is None:
        return _UNREADABLE
    merged = merge_metadata(current, staged, reference)
    if merged == current:
        return None
    return _encoded_metadata(merged)


def _write_metadata(folder: PinnedDir, staged: dict, reference: dict, *, slug: str) -> tuple[bool, bool]:
    """Write the merged metadata.json under the artifact's lock: (written,
    saved). A file that can't be read, or one another conversation grew past
    the limit since the check before the files moved, is left alone and
    logged once; the files of the turn are already in place."""
    try:
        content = _merged_metadata(folder, staged, reference)
    except StagingRefused as exc:
        content, why = _UNREADABLE, exc.detail
    else:
        why = "the shared file can't be read"
    if content == _UNREADABLE:
        logger.warning(
            "artifact metadata.json left alone: %s", why,
            extra={"event": "artifact_metadata_unreadable", **log_context(artifact_slug=slug)},
        )
        return False, False
    if content is None:
        return False, True
    mode = 0o644
    try:
        found = dir_lstat(folder, METADATA)
        if stat.S_ISREG(found.st_mode):
            mode = stat.S_IMODE(found.st_mode) or 0o644
    except OSError:
        pass
    dir_atomic_write(folder, METADATA, content=content, mode=mode)
    return True, True


def _drop_stale(tmp_root: PinnedDir) -> None:
    """Remove temporary folders older than TMP_MAX_AGE_S. A younger one may
    belong to a commit of the same artifact from another conversation or
    another replica."""
    now = time.time()
    with dir_scandir(tmp_root) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        try:
            found = dir_lstat(tmp_root, name)
            if now - found.st_mtime <= TMP_MAX_AGE_S:
                continue
            if stat.S_ISDIR(found.st_mode):
                dir_rmtree(tmp_root, name)
            else:
                dir_unlink(tmp_root, name)
        except OSError:
            continue


def _copy_in(staged: PinnedDir, parts: tuple[str, ...], tmp: PinnedDir, name: str):
    """Copy one staged file into ``tmp/<name>`` from a descriptor opened
    without following a link, with the file's permission bits. Returns
    (sha256, stat at the copy), "special" (also for a file that can't be
    read), or None when it is gone."""
    try:
        parent = open_chain(staged, parts[:-1])
    except OSError as exc:
        if exc.errno in UNREADABLE_PATH_ERRNOS:
            return "special"
        raise
    if parent is None:
        return None
    try:
        try:
            fd = dir_open(parent, parts[-1], os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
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
            mode = stat.S_IMODE(found.st_mode) & 0o777
            out = dir_open(tmp, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
            digest = hashlib.sha256()
            with os.fdopen(out, "wb") as stream:
                os.fchmod(stream.fileno(), mode)
                for chunk in read_bounded(fd, found.st_size):
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            return digest.hexdigest(), StagedFile(found.st_size, found.st_mtime_ns, mode)
        finally:
            os.close(fd)
    finally:
        parent.close()


def _prepare(slug: str, staged: PinnedDir, folder: PinnedDir, plan: _Plan, tmp: PinnedDir):
    """Copy the chosen files into ``tmp``. A file whose content the shared
    root already holds is dropped here. Nothing in the shared root changes.
    Returns (copied, done so far)."""
    _check_targets(folder, plan)
    copied: list[_Copied] = []
    done = _Done()
    for index, (relpath, parts) in enumerate(plan.write):
        tmp_name = f"{index:05d}"
        result = _copy_in(staged, parts, tmp, tmp_name)
        if result is None:
            continue
        if result == "special":
            done.skipped.append(relpath)
            continue
        digest, info = result
        current = hash_file(folder, parts)
        if current is not None and current[0] == digest:
            dir_unlink(tmp, tmp_name)
            done.same[relpath] = digest
            continue
        copied.append(_Copied(relpath, parts, tmp_name, digest, info))
    return copied, done


def _prune_empty(folder: PinnedDir, dirs: tuple[str, ...]) -> None:
    for depth in range(len(dirs), 0, -1):
        parent = open_chain(folder, dirs[: depth - 1])
        if parent is None:
            return
        try:
            os.rmdir(dirs[depth - 1], dir_fd=parent.fd)
        except OSError:
            return
        finally:
            parent.close()


def _remove_target(folder: PinnedDir, parts: tuple[str, ...]) -> bool:
    """Remove one file of the shared root; True when it is gone. A folder in
    its place is left alone."""
    parent = _target_parent(folder, parts, create=False)
    if parent is None:
        return True
    try:
        try:
            found = dir_lstat(parent, parts[-1])
        except FileNotFoundError:
            return True
        if stat.S_ISDIR(found.st_mode):
            return False
        dir_unlink(parent, parts[-1])
    finally:
        parent.close()
    _prune_empty(folder, parts[:-1])
    return True


def _put(folder: PinnedDir, tmp: PinnedDir, item: _Copied, done: _Done) -> None:
    """Rename one prepared file into place; a folder standing there, or a
    link or file on the way to it, leaves the path in ``skipped``."""
    try:
        parent = _target_parent(folder, item.parts, create=True)
    except TargetRefused:
        done.skipped.append(item.relpath)
        return
    try:
        try:
            if stat.S_ISDIR(dir_lstat(parent, item.parts[-1]).st_mode):
                done.skipped.append(item.relpath)
                return
        except FileNotFoundError:
            pass
        dir_rename(tmp, item.tmp_name, parent, item.parts[-1])
    finally:
        parent.close()
    done.written[item.relpath] = item.digest


def _metadata_missing(folder: PinnedDir) -> bool:
    try:
        dir_lstat(folder, METADATA)
    except FileNotFoundError:
        return True
    return False


def _write_first_metadata(
    root: PinnedDir, folder: PinnedDir, slug: str, staged_metadata: dict, content: bytes,
) -> None:
    """Write metadata.json into a shared folder that has none, under the id
    lock, as a new artifact's commit does."""
    with _id_lock(root, staged_metadata["id"][:8]):
        if _id_taken(root, slug, staged_metadata["id"]):
            raise StagingRefused("another artifact already has this id")
        dir_atomic_write(folder, METADATA, content=content, mode=0o644)


def _replace(
    *, staging: PinnedDir, staged: PinnedDir, root: PinnedDir, folder: PinnedDir, folder_path: Path, slug: str,
    plan: _Plan, copied: list[_Copied], tmp: PinnedDir, staged_metadata: dict, reference: CommitState,
    first_metadata: bytes | None, done: _Done,
) -> None:
    with artifact_lock(folder_path) as refresh:
        last = time.monotonic()

        def keep_lock() -> None:
            nonlocal last
            if time.monotonic() - last >= LOCK_REFRESH_S:
                refresh()
                last = time.monotonic()

        for relpath, parts in plan.delete:
            keep_lock()
            if not _still_staged(staging, slug) or not _may_delete(_staged_stat(staged, parts)):
                continue
            try:
                if _remove_target(folder, parts):
                    done.removed.append(relpath)
            except TargetRefused:
                continue
        for item in copied:
            keep_lock()
            if not _unchanged_since(staged, item.parts, item.staged):
                # Changed after it was copied: the next commit takes the new version.
                continue
            _put(folder, tmp, item, done)
        if first_metadata is not None and _metadata_missing(folder):
            _write_first_metadata(root, folder, slug, staged_metadata, first_metadata)
            done.metadata_written = done.metadata_saved = True
        elif plan.take_metadata:
            done.metadata_written, done.metadata_saved = _write_metadata(
                folder, staged_metadata, reference.metadata, slug=slug,
            )


def _commit_existing(
    *, staging: PinnedDir, staged: PinnedDir, root: PinnedDir, folder_path: Path, slug: str,
    plan: _Plan, reference: CommitState, staged_metadata: dict,
) -> _Done:
    try:
        folder = open_pinned_child(root, slug)
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise TargetRefused(slug) from exc
        raise
    try:
        first_metadata = None
        if _metadata_missing(folder):
            # No artifact yet: a new artifact's commit stopped after its rename,
            # or an empty folder stands at the slug. It gets a new artifact's id
            # checks, before any file moves, and its metadata.json.
            _check_new_id(slug, staged_metadata)
            if _id_taken(root, slug, staged_metadata["id"]):
                raise StagingRefused("another artifact already has this id")
            first_metadata = _encoded_metadata(merge_metadata(None, staged_metadata, {}, new=True))
            plan.take_metadata = True
        elif plan.take_metadata:
            # A merged file past the size limit is refused before any file moves;
            # under the lock it is checked again and then only logged.
            _merged_metadata(folder, staged_metadata, reference.metadata)
        with opened_journal(folder_path, TMP_DIRNAME, create=True) as tmp_root:
            _drop_stale(tmp_root)
            tmp_name = uuid.uuid4().hex
            os.mkdir(tmp_name, 0o700, dir_fd=tmp_root.fd)
            tmp = open_pinned_child(tmp_root, tmp_name)
            try:
                copied, done = _prepare(slug, staged, folder, plan, tmp)
                _replace(
                    staging=staging, staged=staged, root=root, folder=folder, folder_path=folder_path, slug=slug,
                    plan=plan, copied=copied, tmp=tmp, staged_metadata=staged_metadata, reference=reference,
                    first_metadata=first_metadata, done=done,
                )
            finally:
                tmp.close()
                try:
                    dir_rmtree(tmp_root, tmp_name)
                except OSError:
                    pass
        return done
    finally:
        folder.close()


def _content(files: dict[str, str]) -> dict[str, str]:
    return {relpath: digest for relpath, digest in files.items() if relpath != METADATA}


def _finish(
    *, staging: PinnedDir, slug: str, base: StagedBase, reference: CommitState, plan: _Plan,
    staged_metadata: dict, done: _Done,
) -> Applied:
    files = dict(reference.files)
    files.update(done.same)
    files.update(done.written)
    for relpath in done.removed:
        files.pop(relpath, None)
    # A metadata.json the commit left alone (unreadable, grown past the limit)
    # keeps the reference's keys in the state, so the next commit tries again.
    metadata = staged_metadata if plan.take_metadata and done.metadata_saved else reference.metadata
    try:
        write_state(staging, slug, CommitState(files=files, metadata=metadata, base_sha256=base.digest))
    except (OSError, ValueError):
        # The files are in place; without the state the next comparison uses the base.
        logger.warning(
            "artifact commit state not written", exc_info=True,
            extra={"event": "artifact_commit_state_unwritten", **log_context(artifact_slug=slug)},
        )
    saved = bool(done.written or done.removed or done.metadata_written)
    return Applied(
        "saved" if saved else "unchanged",
        tuple(sorted(set(plan.skipped) | set(done.skipped))),
        content_changed=base.kind == sc.BASE_KIND_CREATE or _content(files) != _content(base.files),
    )


def _open_staged_folder(staging: PinnedDir, slug: str) -> PinnedDir:
    try:
        return open_pinned_child(staging, slug)
    except FileNotFoundError as exc:
        raise StagingRefused("the staged copy is missing") from exc
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise StagingRefused("the staged copy is a link") from exc
        raise


def _shared_folder_exists(root: PinnedDir, slug: str) -> bool:
    try:
        found = dir_lstat(root, slug)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(found.st_mode):
        raise TargetRefused(slug)
    return True


def _drop_stale_new(root: PinnedDir) -> None:
    """Remove hidden folders of new artifacts older than TMP_MAX_AGE_S, left
    by a server that stopped while it built one."""
    now = time.time()
    with dir_scandir(root) as entries:
        names = [entry.name for entry in entries if entry.name.startswith(NEW_PREFIX)]
    for name in names:
        try:
            found = dir_lstat(root, name)
            if now - found.st_mtime <= TMP_MAX_AGE_S:
                continue
            if stat.S_ISDIR(found.st_mode):
                dir_rmtree(root, name)
            else:
                dir_unlink(root, name)
        except OSError:
            continue


_CANONICAL_ID = re.compile(r"^[0-9a-f]{32}$")


def _check_new_id(slug: str, staged_metadata: dict) -> None:
    """A new artifact's id must be canonical and match the id suffix anton
    put on its slug, `<name>-<id[:8]>`, or `<name>-<id[:8]>-<n>` after a
    name collision: the pod must not give it another artifact's id."""
    artifact_id = staged_metadata.get("id")
    canonical = isinstance(artifact_id, str) and _CANONICAL_ID.fullmatch(artifact_id)
    if not (canonical and _named_for(slug, artifact_id[:8])):
        raise StagingRefused("the new artifact's id does not match its folder name")


def _named_for(name: str, prefix: str) -> bool:
    """Whether ``name`` carries the id suffix ``prefix`` the way anton names
    a folder: `<name>-<prefix>` or `<name>-<prefix>-<n>`."""
    parts = name.split("-")
    # An id prefix of digits only looks like a counter: compare it as it stands first.
    plain = len(parts) > 1 and parts[-1] == prefix
    counted = len(parts) > 2 and parts[-1].isdigit() and parts[-2] == prefix
    return plain or counted


@contextmanager
def _id_lock(root: PinnedDir, prefix: str) -> Iterator[None]:
    """Hold `.commit-id-<prefix>.lock` in the shared root. Raises
    TimeoutError (the commit answers failed) when another commit holds it
    past ID_LOCK_WAIT_S; takes over a lock older than ID_LOCK_STALE_S."""
    name = f"{ID_LOCK_PREFIX}{prefix}.lock"
    deadline = time.monotonic() + ID_LOCK_WAIT_S
    while True:
        try:
            fd = dir_open(root, name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | O_NOFOLLOW, 0o600)
        except FileExistsError:
            try:
                if time.time() - dir_lstat(root, name).st_mtime > ID_LOCK_STALE_S:
                    dir_unlink(root, name)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(name) from None
            time.sleep(0.05)
            continue
        os.close(fd)
        break
    try:
        yield
    finally:
        try:
            dir_unlink(root, name)
        except OSError:
            pass


def _id_taken(root: PinnedDir, slug: str, artifact_id: str) -> bool:
    """Whether another folder of the shared root holds ``artifact_id``. Only
    folders named for that id are read: a commit names every new folder so,
    and a folder named otherwise (made before staging) is not checked. A
    candidate that is a link, whose metadata.json can't be read, or whose id
    is not a full one counts as holding it; a folder without metadata.json
    holds no artifact."""
    prefix = artifact_id[:8]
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
            held = read_json_object(folder, METADATA, sc.STATE_FILE_MAX_BYTES)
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


def _commit_new(*, staged: PinnedDir, root: PinnedDir, slug: str, plan: _Plan, staged_metadata: dict) -> _Done:
    """Build a new artifact under a hidden name and move it into place in one
    rename. Listings take a folder for an artifact only once it holds
    metadata.json, which goes in last. The rename replaces an empty folder
    that stands at the slug, as expected: it holds nothing to lose."""
    _check_new_id(slug, staged_metadata)
    # Checked before anything is built: a refusal after the rename would leave
    # a folder under the slug without its metadata.json.
    metadata = _encoded_metadata(merge_metadata(None, staged_metadata, {}, new=True))
    _drop_stale_new(root)
    hidden = f"{NEW_PREFIX}{uuid.uuid4().hex}"
    os.mkdir(hidden, 0o755, dir_fd=root.fd)
    done = _Done()
    moved = False
    try:
        building = open_pinned_child(root, hidden)
        try:
            for relpath, parts in plan.write:
                parent = open_chain(building, parts[:-1], create=True)
                try:
                    result = _copy_in(staged, parts, parent, parts[-1])
                finally:
                    parent.close()
                # A build that writes only into subfolders still looks alive to _drop_stale_new.
                os.utime(hidden, dir_fd=root.fd, follow_symlinks=False)
                if result is None:
                    continue
                if result == "special":
                    done.skipped.append(relpath)
                    continue
                done.written[relpath] = result[0]
        finally:
            building.close()
        # Built before the lock, so the lock covers only the check, the rename
        # and metadata.json: a folder without metadata.json is not read as
        # holding the id by a create that checks meanwhile.
        with _id_lock(root, staged_metadata["id"][:8]):
            if _id_taken(root, slug, staged_metadata["id"]):
                raise StagingRefused("another artifact already has this id")
            dir_rename(root, hidden, root, slug)
            moved = True
            folder = open_pinned_child(root, slug)
            try:
                dir_atomic_write(folder, METADATA, content=metadata, mode=0o644)
            finally:
                folder.close()
    finally:
        if not moved:
            try:
                dir_rmtree(root, hidden)
            except OSError:
                pass
    done.metadata_written = done.metadata_saved = True
    return done


def apply_staged(
    *, staging: PinnedDir, project_path: Path, slug: str, base: StagedBase,
    lists: PathLists | None, expect_existing: bool,
) -> Applied:
    """Commit the staged copy of ``slug``. ``lists`` is anton's changed and
    deleted paths (a commit in the middle of a turn); None compares the whole
    staged folder with the commit state, or with the base before the first
    commit. ``expect_existing`` is the caller's decision that the artifact is
    in the shared root: a folder that is gone by now is ArtifactGone."""
    staged = _open_staged_folder(staging, slug)
    try:
        staged_metadata = read_json_object(staged, METADATA, sc.STATE_FILE_MAX_BYTES)
        if staged_metadata is None:
            raise StagingRefused("metadata.json is missing")
        reference = read_state(staging, slug, base_sha256=base.digest) or CommitState(
            files=dict(base.files), metadata=dict(base.metadata), base_sha256=base.digest,
        )
        with opened_artifacts_root(project_path) as root:
            exists = _shared_folder_exists(root, slug)
            if expect_existing and not exists:
                raise ArtifactGone(slug)
            plan = _plan(slug, staged, reference, lists)
            if exists:
                done = _commit_existing(
                    staging=staging, staged=staged, root=root,
                    folder_path=Path(project_path) / ".anton" / "artifacts" / slug,
                    slug=slug, plan=plan, reference=reference, staged_metadata=staged_metadata,
                )
            else:
                plan.take_metadata = True
                done = _commit_new(staged=staged, root=root, slug=slug, plan=plan, staged_metadata=staged_metadata)
    finally:
        staged.close()
    return _finish(
        staging=staging, slug=slug, base=base, reference=reference, plan=plan,
        staged_metadata=staged_metadata, done=done,
    )
