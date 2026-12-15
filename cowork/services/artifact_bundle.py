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

The folder is checked to be no link before anton reads it, and anton then
opens every component below the folder without following one.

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
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import IO, Literal

from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_mkdir,
    dir_open,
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
#: The largest sibling record the server reads back: 500 entries of a
#: 1,000-character path each stay well under it.
MAX_SIBLING_RECORD_BYTES = 1024 * 1024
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


def _checked_folder(folder: Path) -> None:
    """Refuse a folder that is itself a link before anton resolves its path.
    anton opens every component below it without following one."""
    with pinned_dir(folder, nofollow_base=True):
        pass


def primary_of(folder: Path, metadata: ArtifactMetadata | None) -> str:
    """The artifact's primary file, relative to its folder, as the card opens it."""
    from cowork.services.artifacts import _pick_primary, _user_files

    hint = metadata.primary if metadata is not None else None
    found = _pick_primary(folder, _user_files(folder), primary_hint=hint)
    if found is None:
        raise BundleUnavailable("This artifact has no file to download.")
    try:
        return found.resolve(strict=False).relative_to(folder.resolve(strict=False)).as_posix()
    except (OSError, ValueError) as exc:
        raise BundleUnavailable("This artifact has no file to download.") from exc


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
    _checked_folder(folder)
    try:
        files = api.bundle_files(folder, primary=primary)
    except api.BundleTooLarge as exc:
        raise BundleTooLargeError(_too_large_message()) from exc
    except api.BundleError as exc:
        raise BundleUnavailable("This artifact's files can't be read.") from exc
    return [ListedFile(path=f.path, size=f.size, sha256=f.sha256, media_type=f.media_type) for f in files]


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
            _checked_folder(folder)
            try:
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
            _checked_folder(folder)
            try:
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
        if not isinstance(path, str) or path == primary or path in seen or not is_bundle_path(path):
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
    """Whether the draft routes may serve *rel* from a page's folder: a
    bundle path, or a PDF under the same path rules."""
    if is_bundle_path(rel):
        return True
    path = PurePosixPath(rel)
    if path.suffix.lower() not in _DRAFT_ONLY_SUFFIXES:
        return False
    # The same rules on the name with an allowed suffix in its place.
    return is_bundle_path(str(path.with_suffix(".txt")))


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
