"""An HTML artifact's bundle, as the server reads and writes it (ENG-5509).

An HTML artifact is its folder: the page plus every file next to it that
passes anton's rules (``anton.core.artifacts.bundle``: an allowlist of
suffixes, no dot-files, no housekeeping or anton's internal files, no links,
caps on size and count). anton holds the one implementation; this module is
the server's door to it, and the place that decides which artifacts have a
bundle at all:

- an ``html-app`` (or an artifact that names no type) whose primary is an
  ``.html``/``.htm`` page, never a full-stack app or a document;
- and only while the installed anton has the bundle module. An older anton
  has none, so every artifact reads as single-file (fail closed): the page
  alone is listed, downloaded, versioned and sent.

The folder: a route opens it from the project's trusted root with no link
followed at any component (``trusted_folder``), and every read or write
below checks it is still that folder: a confined write or read compares the
descriptor it opened, and an anton call compares the folder anton will open
before and after it runs, failing closed. anton opens every component below
the folder without following a link.

What lives here: the listing the ``/files`` route answers, the download the
``/download`` route streams, a revision's record of its sibling files
(``SiblingRecord``, saved as one content-addressed blob in the artifact's own
journal), and the confined writes and removals a restore makes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import os
import re
import stat
import tempfile
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import IO, Any, Literal, TypeVar

from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
    pinned_dir,
    read_bounded,
)
from cowork.services.artifact_metadata import ArtifactMetadata

logger = logging.getLogger(__name__)

#: The limits anton's bundle module holds, mirrored for an anton without it
#: (and for the hosting service's matching numbers).
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_FILES = 500
#: A single-file download of a non-page primary (a PDF, a Word file) is
#: capped as the revision journal caps documents.
MAX_SINGLE_DOWNLOAD_BYTES = 25 * 1024 * 1024
#: The longest bundle path a sibling record may name.
MAX_PATH_CHARS = 1024
#: The largest sibling record the server reads back: 500 entries of a
#: MAX_PATH_CHARS path (up to 4 bytes a character), a hash and a size.
MAX_SIBLING_RECORD_BYTES = MAX_FILES * (MAX_PATH_CHARS * 4 + 128) + 64
_PAGE_SUFFIXES = frozenset({".html", ".htm"})
_HTML_TYPES = frozenset({"", "html-app"})
#: A download spools to disk past this many bytes.
_SPOOL_IN_MEMORY = 4 * 1024 * 1024

DownloadFormat = Literal["auto", "zip", "page"]


class BundleUnavailable(Exception):
    """The artifact has no file to list or download (404)."""


class BundleTooLargeError(Exception):
    """The folder is over a bundle cap; the message says which (413)."""


def bundle_api() -> ModuleType | None:
    """anton's bundle module, or None on an anton from before ENG-5509."""
    try:
        from anton.core.artifacts import bundle
    except Exception:
        return None
    return bundle


def is_bundle_artifact(metadata: ArtifactMetadata | None, primary: str | None) -> bool:
    """Whether the artifact is one whose bundle is its page plus siblings."""
    if not primary or PurePosixPath(primary).suffix.lower() not in _PAGE_SUFFIXES:
        return False
    kind = ((metadata.type if metadata is not None else None) or "").strip()
    if kind not in _HTML_TYPES:
        return False
    return bundle_api() is not None


def is_bundle_path(rel: str) -> bool:
    """anton's path rules for a bundle file (no disk). False without anton's
    bundle module: nothing is a sibling then."""
    api = bundle_api()
    return bool(api is not None and api.is_bundle_path(rel))


def media_type_for(rel: str) -> str:
    api = bundle_api()
    if api is not None:
        found = api.media_type_for(rel)
        if found != "application/octet-stream":
            return found
    return mimetypes.guess_type(PurePosixPath(rel).name)[0] or "application/octet-stream"


class FolderMoved(BundleUnavailable):
    """The artifact folder is no longer the one the lookup pinned (a folder
    above it swapped for a link, say): nothing is read or written."""


# The folder a route pinned from its trusted root: its path as the route
# names it, and the device and inode the pinned descriptor has.
_TRUSTED: ContextVar[tuple[str, int, int] | None] = ContextVar("artifact_bundle_trusted", default=None)
T = TypeVar("T")


@contextmanager
def trusted_folder(source: Any, folder: Path) -> Iterator[None]:
    """Pin *folder* from *source*'s trusted root, every component opened
    without following a link (artifact_identity.opened_artifact_folder), and
    hold its identity while the block runs: every read and write below checks
    against it. A lookup with no trusted root (a stand-in source) holds none,
    and the reads fall back to refusing a folder that is itself a link."""
    if getattr(source, "trusted_anchor", None) is None:
        yield
        return
    from cowork.services.artifact_files import artifact_folder_name
    from cowork.services.artifact_identity import opened_artifact_folder

    with ExitStack() as stack:
        # Only a failure to open the folder is FolderMoved; whatever the
        # block raises passes through as it is.
        try:
            name = artifact_folder_name(source=source, folder=folder)
            pinned = stack.enter_context(opened_artifact_folder(source, name))
            found = os.fstat(pinned.fd) if pinned.fd is not None else None
        except (OSError, ValueError) as exc:
            raise FolderMoved("This artifact's folder can't be opened.") from exc
        if found is None:  # Windows: a local desktop, no shared tenants
            yield
            return
        token = _TRUSTED.set((os.path.abspath(folder), found.st_dev, found.st_ino))
        try:
            yield
        finally:
            _TRUSTED.reset(token)


@contextmanager
def holding(folder: Path, pinned: PinnedDir) -> Iterator[None]:
    """Hold *pinned*, a descriptor the caller opened at *folder* from a
    trusted root without following a link, as the folder every read and
    write below checks against."""
    if pinned.fd is None:
        yield
        return
    found = os.fstat(pinned.fd)
    token = _TRUSTED.set((os.path.abspath(folder), found.st_dev, found.st_ino))
    try:
        yield
    finally:
        _TRUSTED.reset(token)


def run_trusted(source: Any, folder: Path, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """``fn(*args, **kwargs)`` inside ``trusted_folder(source, folder)``: for
    a route's file store call."""
    with trusted_folder(source, folder):
        return fn(*args, **kwargs)


def _trusted_for(folder: Path) -> tuple[int, int] | None:
    held = _TRUSTED.get()
    if held is None or held[0] != os.path.abspath(folder):
        return None
    return held[1], held[2]


def _check_root(root: PinnedDir, folder: Path) -> None:
    """Fail closed unless the descriptor just opened at *folder* is the
    folder the route pinned."""
    expected = _trusted_for(folder)
    if expected is None or root.fd is None:
        return
    found = os.fstat(root.fd)
    if (found.st_dev, found.st_ino) != expected:
        raise FolderMoved("This artifact's folder changed while it was being read.")


def checked_folder(folder: Path) -> None:
    """Before (and after) anton reads *folder* by its path: the folder anton
    opens (its parents resolved, itself never followed) must be the one the
    route pinned; without a pinned one, it must at least be no link."""
    expected = _trusted_for(folder)
    if expected is None:
        with pinned_dir(folder, nofollow_base=True):
            pass
        return
    absolute = os.path.abspath(folder)
    real = os.path.join(os.path.realpath(os.path.dirname(absolute)), os.path.basename(absolute))
    try:
        found = os.lstat(real)
    except OSError as exc:
        raise FolderMoved("This artifact's folder can't be opened.") from exc
    if not stat.S_ISDIR(found.st_mode) or (found.st_dev, found.st_ino) != expected:
        raise FolderMoved("This artifact's folder changed while it was being read.")


@contextmanager
def _anton_reads(folder: Path) -> Iterator[None]:
    """Check the folder before an anton call by path and again after it, so
    a swap during the call fails the request instead of answering with
    another folder's files."""
    checked_folder(folder)
    yield
    checked_folder(folder)


# ── which files a page's folder serves ───────────────────────────────────


_OFFICE_SUFFIXES = frozenset({".docx", ".xlsx", ".pptx"})


def _plain_parts(rel: str) -> list[str] | None:
    parts = rel.split("/")
    if not rel or any(part in {"", ".", ".."} or part.startswith(".") or "\\" in part or "\0" in part for part in parts):
        return None
    return parts


def is_servable_primary(rel: str) -> bool:
    """Whether a primary named *rel* may be read whole for /files and
    /download: no dot or empty component, nothing of anton's own at the top,
    no secret-looking name, and a page, document or medium a page links
    (anton's reference suffixes, or a Word, Excel or PowerPoint file)."""
    parts = _plain_parts(rel)
    if parts is None or len(rel) > MAX_PATH_CHARS:
        return False
    from anton.core.artifacts.internal_files import NON_CONTENT_NAMES

    if parts[0].casefold() in {name.casefold() for name in NON_CONTENT_NAMES}:
        return False
    api = bundle_api()
    if api is None:
        return True
    if api.is_reference_path(rel) if hasattr(api, "is_reference_path") else api.is_bundle_path(rel):
        return True
    path = PurePosixPath(rel)
    return path.suffix.lower() in _OFFICE_SUFFIXES and (
        api.is_bundle_path(str(path.with_suffix(".txt")))
    )


def primary_of(folder: Path, metadata: ArtifactMetadata | None) -> str:
    """The artifact's primary file, relative to its folder, as the card opens it."""
    from cowork.services.artifacts import _pick_primary, _user_files

    hint = metadata.primary if metadata is not None else None
    found = _pick_primary(folder, _user_files(folder), primary_hint=hint)
    if found is None:
        raise BundleUnavailable("This artifact has no file to download.")
    try:
        rel = found.resolve(strict=False).relative_to(folder.resolve(strict=False)).as_posix()
    except (OSError, ValueError) as exc:
        raise BundleUnavailable("This artifact has no file to download.") from exc
    # metadata.primary is agent-written: one that names a dot-file, anton's
    # own files or a secret is never read whole.
    if not is_servable_primary(rel):
        raise BundleUnavailable("This artifact has no file to download.")
    kind = ((metadata.type if metadata is not None else None) or "").strip()
    if kind == "html-app" and PurePosixPath(rel).suffix.lower() not in _PAGE_SUFFIXES:
        raise BundleUnavailable("This artifact has no file to download.")
    return rel


@dataclass(frozen=True)
class ListedFile:
    path: str
    size: int
    sha256: str
    media_type: str

    def to_json(self) -> dict:
        return {"path": self.path, "size": self.size, "sha256": self.sha256, "media_type": self.media_type}


def bundle_listing(folder: Path, primary: str) -> list[ListedFile]:
    """anton's listing of the bundle whose page is *primary*: primary first.

    Raises BundleTooLargeError over a cap and BundleUnavailable when anton
    refuses the page or the folder.
    """
    api = bundle_api()
    if api is None:
        raise BundleUnavailable("Multi-file artifacts need a newer anton.")
    with _anton_reads(folder):
        key = (os.path.realpath(folder), primary)
        fingerprint = _fingerprint(folder)
        if fingerprint is not None:
            cached = _LISTINGS.get(key, fingerprint)
            if cached is not None:
                return cached
        try:
            files = api.bundle_files(folder, primary=primary)
        except api.BundleTooLarge as exc:
            raise BundleTooLargeError(_too_large_message()) from exc
        except api.BundleError as exc:
            raise BundleUnavailable("This artifact's files can't be read.") from exc
        listed = [ListedFile(path=f.path, size=f.size, sha256=f.sha256, media_type=f.media_type) for f in files]
        if fingerprint is not None and fingerprint == _fingerprint(folder):
            _LISTINGS.put(key, fingerprint, listed)
        return listed


# ── the listing, kept while no file in the folder changes ─────────────────
#
# Listing a bundle hashes every file (up to 50 MB), and a page's versions ask
# for it on every read and save. The folder's stat fingerprint (every regular
# file's path, size, mtime and inode, dot-folders aside) is cheap; while it
# holds, the last listing does. Only the hashes are kept: every byte a route
# sends is read again through anton's no-follow reads.

_FINGERPRINT_MAX_ENTRIES = MAX_FILES * 4


def _fingerprint(folder: Path) -> tuple | None:
    """The folder's stat fingerprint, or None when it can't be taken (too
    many entries, too deep, a read failed, no descriptors on this platform):
    then nothing is cached. Walked by descriptor, no link followed."""
    entries: list[tuple] = []
    pending: list[tuple[str, PinnedDir]] = []
    try:
        with pinned_dir(folder, nofollow_base=True) as root:
            if root.fd is None:
                return None
            _check_root(root, folder)
            top = os.fstat(root.fd)
            pending.append(("", PinnedDir(os.dup(root.fd), root.path)))
            while pending:
                prefix, current = pending.pop()
                try:
                    with dir_scandir(current) as found:
                        names = [entry.name for entry in found if not entry.name.startswith(".")]
                    for name in names:
                        st = dir_lstat(current, name)
                        rel = f"{prefix}{name}"
                        if stat.S_ISDIR(st.st_mode):
                            if rel.count("/") >= 16:
                                return None
                            pending.append((f"{rel}/", open_pinned_child(current, name)))
                        elif stat.S_ISREG(st.st_mode):
                            entries.append((rel, st.st_size, st.st_mtime_ns, st.st_ino, st.st_nlink))
                            if len(entries) > _FINGERPRINT_MAX_ENTRIES:
                                return None
                finally:
                    current.close()
    except (OSError, BundleUnavailable):
        return None
    finally:
        for _prefix, held in pending:
            try:
                held.close()
            except OSError:
                pass
    return (top.st_dev, top.st_ino, tuple(sorted(entries)))


class _ListingCache:
    def __init__(self, size: int = 128) -> None:
        self._size = size
        self._items: OrderedDict[tuple, tuple[tuple, list[ListedFile]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple, fingerprint: tuple) -> list[ListedFile] | None:
        with self._lock:
            found = self._items.get(key)
            if found is None or found[0] != fingerprint:
                return None
            self._items.move_to_end(key)
            return list(found[1])

    def put(self, key: tuple, fingerprint: tuple, listed: list[ListedFile]) -> None:
        with self._lock:
            self._items[key] = (fingerprint, list(listed))
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_LISTINGS = _ListingCache()


def _too_large_message() -> str:
    return (
        f"This artifact is too large to bundle: at most {MAX_FILES} files, "
        f"{MAX_FILE_BYTES // (1024 * 1024)} MB each and "
        f"{MAX_TOTAL_BYTES // (1024 * 1024)} MB in all."
    )


def read_single_file(folder: Path, rel: str, *, limit: int) -> bytes:
    """The bytes of the regular, single-named file *rel* below *folder*,
    read without following a link at any component. Raises BundleUnavailable
    when it isn't one, BundleTooLargeError past *limit*."""
    *dirs, name = rel.split("/")
    if any(part in {"", ".", ".."} or "\\" in part or "\0" in part for part in (*dirs, name)):
        raise BundleUnavailable("This artifact has no file to download.")
    with ExitStack() as stack:
        try:
            current = stack.enter_context(pinned_dir(folder, nofollow_base=True))
            _check_root(current, folder)
            for part in dirs:
                current = open_pinned_child(current, part)
                stack.callback(current.close)
            fd = dir_open(current, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        except OSError as exc:
            raise BundleUnavailable("This artifact has no file to download.") from exc
        stack.callback(os.close, fd)
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1:
            raise BundleUnavailable("This artifact has no file to download.")
        if found.st_size > limit:
            raise BundleTooLargeError("This file is too large to download.")
        return b"".join(read_bounded(fd, found.st_size))


def list_files(folder: Path, metadata: ArtifactMetadata | None) -> dict:
    """What the ``/files`` route answers:
    ``{"multi_file", "files": [{"path", "size", "sha256", "media_type"}], "total_bytes"}``.

    A page artifact lists its bundle; any other artifact (or every artifact
    on an anton without the bundle module) lists its primary file alone.
    """
    primary = primary_of(folder, metadata)
    if is_bundle_artifact(metadata, primary):
        files = bundle_listing(folder, primary)
    else:
        data = read_single_file(folder, primary, limit=MAX_SINGLE_DOWNLOAD_BYTES)
        files = [
            ListedFile(
                path=primary,
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                media_type=media_type_for(primary),
            )
        ]
    return {
        "multi_file": len(files) > 1,
        "files": [f.to_json() for f in files],
        "total_bytes": sum(f.size for f in files),
    }


_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def download_stem(folder: Path, metadata: ArtifactMetadata | None) -> str:
    """The file name a download is saved under, without its suffix: the
    artifact's slug, reduced to letters, digits, dots, dashes and underscores."""
    raw = (metadata.slug if metadata is not None and isinstance(metadata.slug, str) else None) or folder.name
    stem = _SLUG_UNSAFE.sub("-", raw).strip(".-_")[:80]
    return stem or "artifact"


@dataclass
class Download:
    """A download ready to stream: ``body`` is positioned at its start and
    belongs to the caller, who closes it."""

    filename: str
    media_type: str
    body: IO[bytes]
    size: int


def build_download(folder: Path, metadata: ArtifactMetadata | None, fmt: DownloadFormat) -> Download:
    """The artifact as a file to save: its bundle as a zip, or its page alone.

    ``auto`` is the zip when the bundle holds more than the page, else the
    page. ``zip`` of a single-file artifact is a zip of that one file. The
    zip is anton's (deterministic, names from the listing only), written to
    a spooled temporary file and capped by the bundle's own caps.
    """
    primary = primary_of(folder, metadata)
    stem = download_stem(folder, metadata)
    bundled = is_bundle_artifact(metadata, primary)
    if fmt == "auto":
        if bundled:
            fmt = "zip" if len(bundle_listing(folder, primary)) > 1 else "page"
        else:
            fmt = "page"
    if fmt == "page":
        if bundled:
            api = bundle_api()
            try:
                with _anton_reads(folder):
                    data = api.read_bundle_file(folder, primary)
            except api.BundleTooLarge as exc:
                raise BundleTooLargeError("This page is too large to download.") from exc
            except (api.BundleError, OSError) as exc:
                raise BundleUnavailable("This artifact has no file to download.") from exc
        else:
            data = read_single_file(folder, primary, limit=MAX_SINGLE_DOWNLOAD_BYTES)
        suffix = PurePosixPath(primary).suffix.lower() or ".html"
        body = tempfile.SpooledTemporaryFile(max_size=_SPOOL_IN_MEMORY)
        body.write(data)
        body.seek(0)
        return Download(filename=f"{stem}{suffix}", media_type=media_type_for(primary), body=body, size=len(data))
    body = tempfile.SpooledTemporaryFile(max_size=_SPOOL_IN_MEMORY)
    try:
        if bundled:
            api = bundle_api()
            try:
                with _anton_reads(folder):
                    api.write_bundle_zip(folder, body, primary=primary)
            except api.BundleTooLarge as exc:
                raise BundleTooLargeError(_too_large_message()) from exc
            except (api.BundleError, OSError) as exc:
                raise BundleUnavailable("This artifact's files can't be read.") from exc
        else:
            import zipfile

            data = read_single_file(folder, primary, limit=MAX_SINGLE_DOWNLOAD_BYTES)
            with zipfile.ZipFile(body, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                info = zipfile.ZipInfo(PurePosixPath(primary).name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                zf.writestr(info, data)
        size = body.tell()
        body.seek(0)
    except BaseException:
        body.close()
        raise
    return Download(filename=f"{stem}.zip", media_type="application/zip", body=body, size=size)


def iter_body(body: IO[bytes], chunk_size: int = 1 << 16):
    """Stream *body* in chunks, closing it at the end (or when abandoned)."""
    try:
        while chunk := body.read(chunk_size):
            yield chunk
    finally:
        body.close()


# ── a revision's sibling files ───────────────────────────────────────────


@dataclass(frozen=True)
class Sibling:
    """One file of a revision's bundle besides its page: its blob is
    ``blobs/<sha256>`` in the same artifact's journal."""

    path: str
    sha256: str
    size: int


_HEX64 = re.compile(r"[0-9a-f]{64}")


def encode_siblings(siblings: list[Sibling]) -> bytes:
    """The sibling record's bytes: canonical JSON, sorted by path, so one set
    of files always has one record (and one content hash)."""
    ordered = sorted(siblings, key=lambda s: s.path)
    document = {
        "version": 1,
        "files": [{"path": s.path, "sha256": s.sha256, "size": s.size} for s in ordered],
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


#: The record of a revision whose page had no siblings.
EMPTY_SIBLINGS = encode_siblings([])
EMPTY_SIBLINGS_HASH = hashlib.sha256(EMPTY_SIBLINGS).hexdigest()


def decode_siblings(raw: bytes, *, primary: str) -> list[Sibling] | None:
    """The siblings a record names, or None when it is not one the server
    wrote: the journal is a folder the agent's code can write, so every path
    must pass the bundle rules and never name the page, every hash must name a
    blob, and the caps hold."""
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(document, dict) or document.get("version") != 1:
        return None
    entries = document.get("files")
    if not isinstance(entries, list) or len(entries) > MAX_FILES:
        return None
    out: list[Sibling] = []
    seen: set[str] = set()
    total = 0
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        path, sha, size = entry.get("path"), entry.get("sha256"), entry.get("size")
        if (
            not isinstance(path, str)
            or len(path) > MAX_PATH_CHARS
            or path == primary
            or path in seen
            or not is_bundle_path(path)
        ):
            return None
        if not isinstance(sha, str) or _HEX64.fullmatch(sha) is None:
            return None
        if type(size) is not int or size < 0 or size > MAX_FILE_BYTES:
            return None
        total += size
        if total > MAX_TOTAL_BYTES:
            return None
        seen.add(path)
        out.append(Sibling(path=path, sha256=sha, size=size))
    return out


# ── confined writes and removals below an artifact folder ─────────────────


def _descend(root: PinnedDir, dirs: list[str], *, create: bool, opened: list[PinnedDir]) -> PinnedDir | None:
    current = root
    for name in dirs:
        if create:
            try:
                dir_mkdir(current, name, 0o755)
            except FileExistsError:
                pass
        try:
            current = open_pinned_child(current, name)
        except FileNotFoundError:
            if create:
                raise
            return None
        opened.append(current)
    return current


def write_confined(folder: Path, rel: str, content: bytes) -> None:
    """Write *content* at the bundle path *rel* below *folder*.

    Every folder on the way is made when missing and opened without following
    a link (a link there raises OSError), and the file is replaced in one
    atomic step by the name: a link or a second name standing at it is
    replaced, never written through.
    """
    if not is_bundle_path(rel):
        raise ValueError("Not a bundle path")
    *dirs, name = rel.split("/")
    opened: list[PinnedDir] = []
    with pinned_dir(folder, nofollow_base=True) as root:
        _check_root(root, folder)
        try:
            parent = _descend(root, dirs, create=True, opened=opened)
            assert parent is not None
            dir_atomic_write(parent, name, content=content, mode=0o644)
        finally:
            for handle in reversed(opened):
                handle.close()


def remove_confined(folder: Path, rel: str) -> bool:
    """Remove the regular file at the bundle path *rel* below *folder*,
    through no link. True when one was removed. Anything that isn't a
    regular file (a folder, a link) is left alone."""
    if not is_bundle_path(rel):
        raise ValueError("Not a bundle path")
    *dirs, name = rel.split("/")
    opened: list[PinnedDir] = []
    with pinned_dir(folder, nofollow_base=True) as root:
        _check_root(root, folder)
        try:
            parent = _descend(root, dirs, create=False, opened=opened)
            if parent is None:
                return False
            try:
                found = dir_lstat(parent, name)
            except FileNotFoundError:
                return False
            if not stat.S_ISREG(found.st_mode):
                return False
            dir_unlink(parent, name)
            return True
        finally:
            for handle in reversed(opened):
                handle.close()


def serves_as_bundle(metadata: ArtifactMetadata | None) -> bool:
    """Whether the draft routes serve this artifact's folder as a bundle
    (anton's path rules and allowlist): an ``html-app``, or an artifact that
    names no type but an HTML primary, while anton has the bundle module.
    Every other artifact (documents, datasets, full-stack apps) is served as
    before."""
    if metadata is None or bundle_api() is None:
        return False
    kind = (metadata.type or "").strip()
    if kind == "html-app":
        return True
    primary = metadata.primary if isinstance(metadata.primary, str) else ""
    return kind == "" and PurePosixPath(primary).suffix.lower() in _PAGE_SUFFIXES


#: Files a page's preview may load from its folder that aren't part of its
#: bundle: a PDF the page links, which the draft routes show in the bundled
#: PDF viewer (pdf_viewer). Never zipped, versioned or published with the page.
_DRAFT_ONLY_SUFFIXES = frozenset({".pdf"})


def is_draft_path(rel: str) -> bool:
    """Whether the multi-file draft rules let *rel* be served from a page's
    folder: a bundle path, or a medium pages already link (anton's reference
    suffixes: PDF, audio, video, more fonts, geodata) under the same rules."""
    api = bundle_api()
    if api is None:
        return False
    if hasattr(api, "is_reference_path"):
        return bool(api.is_reference_path(rel))
    if api.is_bundle_path(rel):
        return True
    path = PurePosixPath(rel)
    return path.suffix.lower() in _DRAFT_ONLY_SUFFIXES and api.is_bundle_path(str(path.with_suffix(".txt")))


def multi_file_on() -> bool:
    """COWORK_MULTI_FILE_ARTIFACTS."""
    from cowork.common.settings.app_settings import get_app_settings

    return getattr(get_app_settings(), "multi_file_artifacts", False) is True


def _is_secret_sibling(rel: str) -> bool:
    api = bundle_api()
    check = getattr(api, "is_secret_name", None) if api is not None else None
    return bool(check is not None and check(rel))


def draft_path_refused(metadata: ArtifactMetadata | None, rel: str) -> bool:
    """Whether the draft routes refuse *rel*, the path exactly as the
    framework decoded it (once), for a page's folder (``serves_as_bundle``).

    - The artifact's own primary always loads, whatever its name.
    - Always refused: a dot or empty component, a backslash, anton's own
      files at the top, and a secret-looking sibling (keys, credentials,
      databases, names with no suffix).
    - With COWORK_MULTI_FILE_ARTIFACTS on, also anything off anton's bundle
      and reference rules (is_draft_path). Off, every other file loads as
      before (video, audio, fonts, spreadsheets beside the page).
    """
    primary = metadata.primary if metadata is not None and isinstance(metadata.primary, str) else ""
    if rel == (primary.strip().replace("\\", "/") or "index.html"):
        return False
    parts = _plain_parts(rel)
    if parts is None:
        return True
    api = bundle_api()
    excluded = getattr(api, "EXCLUDED_TOP_LEVEL", frozenset()) if api is not None else frozenset()
    if parts[0].casefold() in excluded or _is_secret_sibling(rel):
        return True
    if multi_file_on():
        return not is_draft_path(rel)
    return False


def served_path_refused(rel: str, page: str, *, anton_names: bool = True) -> bool:
    """Whether the preview listener refuses *rel* in a folder whose page is
    *page*: a dot or empty component, a backslash, a colon, a control or format
    character, a secret-looking name and,
    with *anton_names*, anton's own files at the top. The page always loads.

    Unlike ``draft_path_refused`` there is no multi-file rule: a mounted
    folder also holds files outside a bundle. The listener answers with
    ``Access-Control-Allow-Origin: *``, so what it serves the page can read.
    """
    if rel == page:
        return False
    parts = _plain_parts(rel)
    if parts is None:
        return True
    if any(":" in part or any(ord(c) < 0x20 or unicodedata.category(c) == "Cf" for c in part) for part in parts):
        return True
    if _is_secret_sibling(rel):
        return True
    if not anton_names:
        return False
    api = bundle_api()
    excluded = getattr(api, "EXCLUDED_TOP_LEVEL", frozenset()) if api is not None else frozenset()
    return parts[0].casefold() in excluded


def multi_file_kwargs(fn) -> dict[str, bool]:
    """``{"multi_file": True}`` for an anton entry point that takes it
    (``anton.publisher.publish``, ``_zip_html``, ``run_quick_edit``) while
    COWORK_MULTI_FILE_ARTIFACTS is on (ENG-5509): the publisher then sends
    the page's whole bundle, and the quick editor may write its folder's text
    files. Empty while the switch is off, and for an anton whose entry point
    takes no such argument (it behaves as before)."""
    import inspect

    from cowork.common.settings.app_settings import get_app_settings

    if getattr(get_app_settings(), "multi_file_artifacts", False) is not True:
        return {}
    try:
        takes = "multi_file" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {"multi_file": True} if takes else {}
