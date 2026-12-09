"""The file steps of adopting a conversation's staged new artifacts.

The pod's code writes the staging folder, so it is read as hostile input
(artifact_staging_read). Each function opens the staging folder again from
the trusted project folder and works only through the descriptors of that
chain. They run on the file store's threads; artifact_adopt calls them and
writes the owner row between the checks and the move.
"""
from __future__ import annotations

import json
import os
import re
import stat
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from anton.core.artifacts import staging_contract as sc
from anton.core.artifacts.models import canonical_artifact_id

from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_lstat,
    dir_open,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
)
from cowork.services.artifact_staging_read import (
    LINK_ERRNOS,
    METADATA,
    StagingRefused,
    StagingTooLarge,
    is_staged_slug,
    open_staging,
    opened_artifacts_root,
    read_json_object,
    read_small_file,
    walk_staged,
)

#: A staged or shared metadata.json is read up to this size, and a new
#: artifact's is written only below it.
METADATA_MAX_BYTES = 4 * 1024 * 1024
LOCK_BUSY = "busy"
_NAME_MAX_CHARS = 120
_CANONICAL_ID = re.compile(r"^[0-9a-f]{32}$")
InspectionReason = Literal["invalid_id", "too_large"]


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


@contextmanager
def _opened_staging(project_path: Path, conversation_id: UUID) -> Iterator[PinnedDir | None]:
    staging = open_staging(project_path, conversation_id)
    try:
        yield staging
    finally:
        if staging is not None:
            staging.close()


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
    when the conversation has no staging folder; LOCK_BUSY while another
    adoption holds a lock younger than sc.ADOPT_LOCK_STALE_S. Raises
    StagingRefused for a link on the way to the staging folder."""
    token = f"{os.getpid()}:{uuid.uuid4().hex}\n".encode("ascii")
    with _opened_staging(project_path, conversation_id) as staging:
        if staging is None:
            return None
        for _attempt in range(2):
            try:
                fd = dir_open(staging, sc.ADOPT_LOCK_NAME, os.O_CREAT | os.O_EXCL | os.O_WRONLY | O_NOFOLLOW, 0o600)
            except FileExistsError:
                try:
                    age = time.time() - dir_lstat(staging, sc.ADOPT_LOCK_NAME).st_mtime
                except FileNotFoundError:
                    continue
                if age <= sc.ADOPT_LOCK_STALE_S:
                    return LOCK_BUSY
                _remove_child(staging, sc.ADOPT_LOCK_NAME)
                continue
            try:
                os.write(fd, token)
            finally:
                os.close(fd)
            return AdoptLock(token)
        return LOCK_BUSY


def refresh_adopt_lock(project_path: Path, conversation_id: UUID) -> None:
    """Keep a long pass's lock from going stale."""
    with _opened_staging(project_path, conversation_id) as staging:
        if staging is not None:
            os.utime(sc.ADOPT_LOCK_NAME, dir_fd=staging.fd, follow_symlinks=False)


def release_adopt_lock(project_path: Path, conversation_id: UUID, lock: AdoptLock) -> None:
    """Remove the lock while it is still ``lock``'s: one that went stale and
    another adoption took over stays with it."""
    with _opened_staging(project_path, conversation_id) as staging:
        if staging is None:
            return
        try:
            held = read_small_file(staging, sc.ADOPT_LOCK_NAME, len(lock.token) + 1)
        except StagingRefused:
            return
        if held == lock.token:
            dir_unlink(staging, sc.ADOPT_LOCK_NAME)


def _slug_folders(staging: PinnedDir) -> list[str]:
    with dir_scandir(staging) as entries:
        names = sorted(entry.name for entry in entries)
    found: list[str] = []
    for name in names:
        if not is_staged_slug(name):
            continue
        try:
            if stat.S_ISDIR(dir_lstat(staging, name).st_mode):
                found.append(name)
        except FileNotFoundError:
            continue
    return found


def staged_slugs(project_path: Path, conversation_id: UUID) -> list[str]:
    """The real folders of the staging folder named like slugs, sorted."""
    with _opened_staging(project_path, conversation_id) as staging:
        return [] if staging is None else _slug_folders(staging)


def staging_present(project_path: Path, conversation_id: UUID) -> bool:
    """Whether the staging folder holds a staged slug. A link on the way
    counts: the adoption then logs it as failed."""
    try:
        with _opened_staging(project_path, conversation_id) as staging:
            return staging is not None and bool(_slug_folders(staging))
    except StagingRefused:
        return True


def remove_staged(project_path: Path, conversation_id: UUID, slug: str) -> bool:
    """Remove the staged ``slug``. True when it was a folder that held any
    entry: something was written there that the shared root will not get."""
    with _opened_staging(project_path, conversation_id) as staging:
        if staging is None:
            return False
        held = _holds_entries(staging, slug)
        _remove_child(staging, slug)
        return held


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
        content = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    except (UnicodeEncodeError, ValueError, RecursionError) as exc:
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


def _id_taken(root: PinnedDir, slug: str, artifact_id: str) -> bool:
    """Whether another folder of the shared root holds ``artifact_id``. Only
    folders named for that id are read. A candidate that is a link, whose
    metadata.json can't be read, or whose id is not a full one counts as
    holding it; a folder without metadata.json holds no artifact."""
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
    with _opened_staging(project_path, conversation_id) as staging:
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
    return Inspection("ready", name, total_bytes=sum(found.size for found in listing.files.values()))
