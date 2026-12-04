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
import logging
import os
import stat
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from anton.core.artifacts import staging_contract as sc

from cowork.common.logger import log_context
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_lstat,
    dir_open,
    dir_rename,
    dir_rmtree,
    dir_unlink,
    open_pinned_child,
    read_bounded,
)
from cowork.services.artifact_journal import opened_journal
from cowork.services.artifact_lock import artifact_lock
from cowork.services.artifact_staging_read import (
    LINK_ERRNOS,
    METADATA,
    CommitState,
    StagedBase,
    StagedFile,
    StagingRefused,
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
    "special" for a link, a special file, or a path below a link; None when
    missing. A shared file whose path is missing or a folder in staging may
    be deleted; one whose path is "special" may not."""
    try:
        parent = open_chain(staged, parts[:-1])
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            return "special"
        raise
    if parent is None:
        return None
    try:
        try:
            found = dir_lstat(parent, parts[-1])
        except FileNotFoundError:
            return None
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
        present = set(listing.files) | set(listing.skipped)
        for relpath in reference.files:
            if relpath != METADATA and relpath not in present:
                plan.delete.append((relpath, tuple(relpath.split("/"))))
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


def _copy_in(staged: PinnedDir, parts: tuple[str, ...], tmp: PinnedDir, name: str):
    """Copy one staged file into ``tmp/<name>`` from a descriptor opened
    without following a link, with the file's permission bits. Returns
    (sha256, stat at the copy), "special", or None when it is gone."""
    try:
        parent = open_chain(staged, parts[:-1])
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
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
            if exc.errno in LINK_ERRNOS:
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


def _replace(
    *, staging: PinnedDir, staged: PinnedDir, folder: PinnedDir, folder_path: Path, slug: str,
    plan: _Plan, copied: list[_Copied], tmp: PinnedDir, staged_metadata: dict, reference: CommitState,
    done: _Done,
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
            if not _may_delete(_staged_stat(staged, parts)):
                continue
            if _remove_target(folder, parts):
                done.removed.append(relpath)
        for item in copied:
            keep_lock()
            _put(folder, tmp, item, done)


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
        with opened_journal(folder_path, TMP_DIRNAME, create=True) as tmp_root:
            tmp_name = uuid.uuid4().hex
            os.mkdir(tmp_name, 0o700, dir_fd=tmp_root.fd)
            tmp = open_pinned_child(tmp_root, tmp_name)
            try:
                copied, done = _prepare(slug, staged, folder, plan, tmp)
                _replace(
                    staging=staging, staged=staged, folder=folder, folder_path=folder_path, slug=slug,
                    plan=plan, copied=copied, tmp=tmp, staged_metadata=staged_metadata, reference=reference,
                    done=done,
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
            if not _shared_folder_exists(root, slug):
                raise ArtifactGone(slug)
            plan = _plan(slug, staged, reference, lists)
            done = _commit_existing(
                staging=staging, staged=staged, root=root,
                folder_path=Path(project_path) / ".anton" / "artifacts" / slug,
                slug=slug, plan=plan, reference=reference, staged_metadata=staged_metadata,
            )
    finally:
        staged.close()
    return _finish(
        staging=staging, slug=slug, base=base, reference=reference, plan=plan,
        staged_metadata=staged_metadata, done=done,
    )
