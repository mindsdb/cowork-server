"""Read a conversation's artifact staging folder, which the pod writes.

Everything here is hostile input. The pod's code writes the staging folder,
and pods have written the shared artifacts root too. Every folder is opened
one component at a time without following a link, every path the pod names
is checked one component at a time before it is used, and only regular files
and folders are read.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import stat
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from anton.core.artifacts import staging_contract as sc

from cowork.common.logger import log_context
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_open,
    dir_scandir,
    is_child_name,
    open_pinned_child,
    opened_subdir_nofollow,
    pinned_dir,
    read_bounded,
)

logger = logging.getLogger(__name__)

METADATA = "metadata.json"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_MARKER_MAX_BYTES = 64
_RELPATH_MAX_CHARS = 4096
LINK_ERRNOS = frozenset({errno.ELOOP, errno.ENOTDIR})
#: Errors that make one staged path unreadable: the path is skipped, the rest
#: of the artifact is saved. ENXIO is a socket opened for reading; a link
#: error here is a path whose type changed after it was listed.
UNREADABLE_PATH_ERRNOS = LINK_ERRNOS | {errno.EACCES, errno.EPERM, errno.ENXIO}


class StagingRefused(Exception):
    """The staged copy of an artifact can't be committed. ``detail`` says why
    in a short English phrase that reaches the model and the user."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class TargetRefused(Exception):
    """A link or a non-folder stands where the shared root holds an artifact
    folder or one of its subfolders."""


@dataclass(frozen=True)
class StagedBase:
    kind: str
    files: dict[str, str]
    metadata: dict[str, Any]
    #: sha256 of the base file's bytes: the commit state names the base it was built on.
    digest: str


@dataclass(frozen=True)
class CommitState:
    files: dict[str, str]
    metadata: dict[str, Any]
    #: The digest of the base this state was built on; a state for another
    #: base (the turn dropped its copy and checked the artifact out again) is
    #: not used.
    base_sha256: str = ""


@dataclass(frozen=True)
class StagedFile:
    size: int
    mtime_ns: int
    mode: int


@dataclass
class StagedListing:
    files: dict[str, StagedFile] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


# Leaves room for the ".json" of `.base/<slug>.json` in a 255-byte file name.
_SLUG_MAX_CHARS = 250


def is_staged_slug(name: object) -> bool:
    """A slug as the staging folder may name one: one path component that is
    not a dot name, which the staging folder keeps for itself."""
    return isinstance(name, str) and is_child_name(name) and not name.startswith(".") and len(name) <= _SLUG_MAX_CHARS


def split_relpath(relpath: object) -> tuple[str, ...] | None:
    """The components of an artifact-relative path from the pod, or None when
    any component is not one plain child name, or the path is one the commit
    never touches (sc.is_commit_protected). The check runs on every component:
    O_NOFOLLOW does not stop `..`."""
    if not isinstance(relpath, str) or not relpath or len(relpath) > _RELPATH_MAX_CHARS:
        return None
    parts = tuple(relpath.split("/"))
    if len(parts) > sc.COMMIT_MAX_DEPTH or not all(is_child_name(part) for part in parts):
        return None
    if sc.is_commit_protected(parts) or not sc.is_transportable_path(parts):
        return None
    return parts


def staging_names(conversation_id: UUID) -> tuple[str, ...]:
    """The staging folder's path below the project folder, by component."""
    return ("conversations", str(UUID(str(conversation_id))), *sc.STAGING_RELPATH.split("/"))


def open_staging(project_path: Path, conversation_id: UUID) -> PinnedDir | None:
    """The conversation's staging folder, or None when there is none. The
    project folder is trusted; every component below it is opened without
    following a link. Raises StagingRefused for a link or a non-folder on the
    way. The caller closes the result."""
    try:
        with pinned_dir(project_path) as project:
            return open_chain(project, staging_names(conversation_id))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise StagingRefused("the staging folder is a link") from exc
        raise


@contextmanager
def opened_artifacts_root(project_path: Path) -> Iterator[PinnedDir]:
    """The project's shared ``.anton/artifacts`` root, opened from the trusted
    project folder without following a link on the way."""
    with opened_subdir_nofollow(project_path, ".anton", "artifacts", create=True) as root:
        yield root


def open_chain(root: PinnedDir, parts: Sequence[str], *, create: bool = False) -> PinnedDir | None:
    """``root/<parts...>`` opened one component at a time without following a
    link, made with ``create``; None when a component is missing and
    ``create`` is off. Raises OSError (ELOOP or ENOTDIR) for a link or a
    non-folder on the way. The caller closes the result, also for empty
    ``parts``."""
    current = PinnedDir(os.dup(root.fd), root.path)
    try:
        for name in parts:
            if create:
                try:
                    os.mkdir(name, 0o755, dir_fd=current.fd)
                except FileExistsError:
                    pass
            try:
                child = open_pinned_child(current, name)
            except FileNotFoundError:
                current.close()
                return None
            current.close()
            current = child
    except BaseException:
        current.close()
        raise
    return current


def read_small_file(d: PinnedDir, name: str, max_bytes: int) -> bytes | None:
    """The bytes of the regular file ``name`` in ``d``, or None when it does
    not exist. Raises StagingRefused for a link, a special file, or one over
    ``max_bytes``. O_NONBLOCK: a FIFO in its place opens at once."""
    try:
        fd = dir_open(d, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise StagingRefused(f"{name} is a link") from exc
        raise
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode):
            raise StagingRefused(f"{name} is not a regular file")
        if found.st_size > max_bytes:
            raise StagingRefused(f"{name} is larger than {max_bytes} bytes")
        return b"".join(read_bounded(fd, found.st_size))
    finally:
        os.close(fd)


def read_json_object(d: PinnedDir, name: str, max_bytes: int) -> dict[str, Any] | None:
    """The JSON object in ``name``; None when the file does not exist. Raises
    StagingRefused for anything that is not a readable JSON object."""
    raw = read_small_file(d, name, max_bytes)
    if raw is None:
        return None
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise StagingRefused(f"{name} is not JSON") from exc
    if not isinstance(document, dict):
        raise StagingRefused(f"{name} is not a JSON object")
    return document


def _open_dir(staging: PinnedDir, name: str) -> PinnedDir | None:
    try:
        return open_pinned_child(staging, name)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise StagingRefused(f"{name} is a link") from exc
        raise


def read_manifest(staging: PinnedDir) -> dict[str, str | None]:
    """slug -> marker text ("" or "saved"). A name that is not a slug, and
    anything that is not a regular file, is left out. A marker that could not
    be read (an I/O error) maps to None: its slug fails and stays staged."""
    try:
        folder = _open_dir(staging, sc.MANIFEST_DIRNAME)
    except StagingRefused:
        logger.warning(
            "artifact staging manifest is a link; nothing is committed from it",
            extra={"event": "artifact_staging_bad_path"},
        )
        return {}
    if folder is None:
        return {}
    try:
        with dir_scandir(folder) as entries:
            names = sorted(entry.name for entry in entries)
        markers: dict[str, str | None] = {}
        for name in names:
            if not is_staged_slug(name):
                continue
            try:
                raw = read_small_file(folder, name, _MARKER_MAX_BYTES)
            except StagingRefused:
                continue
            except OSError:
                logger.warning(
                    "artifact staging marker could not be read; its slug stays staged",
                    exc_info=True, extra={"event": "artifact_staging_bad_path", **log_context(artifact_slug=name)},
                )
                markers[name] = None
                continue
            if raw is not None:
                markers[name] = raw.decode("utf-8", "replace").strip()
        return markers
    finally:
        folder.close()


def _parse_files(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    files: dict[str, str] = {}
    for relpath, digest in value.items():
        if split_relpath(relpath) is None or not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
            return None
        files[relpath] = digest
    return files


def _read_slug_file(staging: PinnedDir, folder_name: str, slug: str) -> dict[str, Any] | None:
    folder = _open_dir(staging, folder_name)
    if folder is None:
        return None
    try:
        return read_json_object(folder, f"{slug}.json", sc.STATE_FILE_MAX_BYTES)
    finally:
        folder.close()


def read_base(staging: PinnedDir, slug: str) -> StagedBase:
    """The snapshot anton took at create or checkout. Raises StagingRefused
    when it is missing, unreadable or names a path the commit refuses: without
    it the server would not know which files the turn left alone."""
    folder = _open_dir(staging, sc.BASE_DIRNAME)
    if folder is None:
        raise StagingRefused("the base file is missing")
    try:
        raw = read_small_file(folder, f"{slug}.json", sc.STATE_FILE_MAX_BYTES)
    finally:
        folder.close()
    if raw is None:
        raise StagingRefused("the base file is missing")
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise StagingRefused("the base file is not JSON") from exc
    if not isinstance(document, dict):
        raise StagingRefused("the base file is not a JSON object")
    if document.get("version") != sc.STATE_FORMAT_VERSION:
        raise StagingRefused("the base file has an unknown version")
    kind = document.get("kind")
    if kind not in (sc.BASE_KIND_CREATE, sc.BASE_KIND_CHECKOUT):
        raise StagingRefused("the base file has an unknown kind")
    files = _parse_files(document.get("files"))
    if files is None:
        logger.warning(
            "artifact staging base names a path the commit refuses",
            extra={"event": "artifact_staging_bad_path", **log_context(artifact_slug=slug)},
        )
        raise StagingRefused("the base file names a path outside the artifact")
    metadata = document.get("metadata")
    if not isinstance(metadata, dict):
        raise StagingRefused("the base file has no metadata")
    return StagedBase(kind=kind, files=files, metadata=metadata, digest=hashlib.sha256(raw).hexdigest())


def read_state(staging: PinnedDir, slug: str, *, base_sha256: str) -> CommitState | None:
    """The state the last commit of this turn left on the base with digest
    ``base_sha256``, or None when there is none, it was built on another base,
    or it can't be trusted; the caller then compares with the base."""
    try:
        document = _read_slug_file(staging, sc.COMMITTED_DIRNAME, slug)
    except (StagingRefused, OSError):
        document = None
        logger.warning(
            "artifact commit state unreadable; comparing with the base",
            extra={"event": "artifact_staging_bad_path", **log_context(artifact_slug=slug)},
        )
    if document is None or document.get("version") != sc.STATE_FORMAT_VERSION:
        return None
    if document.get("base_sha256") != base_sha256:
        # Built on a copy the turn dropped and checked out again.
        return None
    files = _parse_files(document.get("files"))
    metadata = document.get("metadata")
    if files is None or not isinstance(metadata, dict):
        logger.warning(
            "artifact commit state names a path the commit refuses; comparing with the base",
            extra={"event": "artifact_staging_bad_path", **log_context(artifact_slug=slug)},
        )
        return None
    return CommitState(files=files, metadata=metadata, base_sha256=base_sha256)


def write_state(staging: PinnedDir, slug: str, state: CommitState) -> None:
    """Write the commit state through a temporary file and a rename."""
    try:
        os.mkdir(sc.COMMITTED_DIRNAME, 0o755, dir_fd=staging.fd)
    except FileExistsError:
        pass
    folder = open_pinned_child(staging, sc.COMMITTED_DIRNAME)
    try:
        content = json.dumps(
            {"version": sc.STATE_FORMAT_VERSION, "base_sha256": state.base_sha256,
             "files": state.files, "metadata": state.metadata},
            ensure_ascii=True,
        ).encode("ascii")
        dir_atomic_write(folder, f"{slug}.json", content=content, mode=0o644)
    finally:
        folder.close()


def walk_staged(folder: PinnedDir) -> StagedListing:
    """Every regular file of a staged folder by relative path, with the paths
    that are links, special files, unreadable or deeper than
    sc.COMMIT_MAX_DEPTH in ``skipped``. Protected names are left out. Raises
    StagingRefused past the file count or byte limit."""
    listing = StagedListing()
    total = 0

    def visit(directory: PinnedDir, prefix: tuple[str, ...]) -> None:
        nonlocal total
        with dir_scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            parts = (*prefix, name)
            # Protected names first, as anton checks them: bytecode deeper than
            # the depth limit is never content and never reported.
            if sc.is_commit_protected(parts):
                continue
            relpath = "/".join(parts)
            if len(parts) > sc.COMMIT_MAX_DEPTH:
                # Reported, as anton reports it; what lies below is not read.
                listing.skipped.append(relpath)
                continue
            # The same rule anton applies: a name or a path the transport can't
            # carry (a backslash, bytes that are not UTF-8, a path past the
            # length limit) is reported, never stored in the commit state.
            if not is_child_name(name) or not sc.is_transportable_path(parts):
                listing.skipped.append(relpath)
                continue
            try:
                found = dir_lstat(directory, name)
                child = open_pinned_child(directory, name) if stat.S_ISDIR(found.st_mode) else None
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno not in UNREADABLE_PATH_ERRNOS:
                    raise
                listing.skipped.append(relpath)
                continue
            if child is not None:
                try:
                    visit(child, parts)
                finally:
                    child.close()
            elif stat.S_ISREG(found.st_mode):
                listing.files[relpath] = StagedFile(found.st_size, found.st_mtime_ns, stat.S_IMODE(found.st_mode))
                total += found.st_size
                if len(listing.files) > sc.COMMIT_MAX_FILES:
                    raise StagingRefused(f"more than {sc.COMMIT_MAX_FILES} files")
                if total > sc.COMMIT_MAX_BYTES:
                    raise StagingRefused(f"more than {sc.COMMIT_MAX_BYTES} bytes")
            else:
                listing.skipped.append(relpath)

    visit(folder, ())
    return listing


def hash_file(root: PinnedDir, parts: Sequence[str]) -> tuple[str, StagedFile] | None:
    """sha256 and stat of the regular file ``root/<parts...>``, read through
    one descriptor opened without following a link; None when it is missing,
    a link, a special file, below a link, or unreadable."""
    try:
        parent = open_chain(root, parts[:-1])
    except OSError as exc:
        if exc.errno in UNREADABLE_PATH_ERRNOS:
            return None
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
                return None
            raise
        try:
            found = os.fstat(fd)
            if not stat.S_ISREG(found.st_mode):
                return None
            digest = hashlib.sha256()
            for chunk in read_bounded(fd, found.st_size):
                digest.update(chunk)
            return digest.hexdigest(), StagedFile(found.st_size, found.st_mtime_ns, stat.S_IMODE(found.st_mode))
        finally:
            os.close(fd)
    finally:
        parent.close()
