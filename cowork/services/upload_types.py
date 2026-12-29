"""Which files a user may upload.

A file is accepted when its extension is one of the binary types below and its
leading bytes are that type's, or when its content is UTF-8 text (an optional
BOM, no NUL bytes), whatever its extension. SVG, archives and executables are
refused even when their content would pass, SVG because it can carry script.

The check runs while an upload is copied to storage (checked_upload), so the
file is read once, one chunk at a time, and a refused file leaves nothing
behind: the writers remove a partial copy when its source raises.
"""
from __future__ import annotations

import codecs
import lzma
import zipfile
import zlib
from pathlib import PurePath
from typing import BinaryIO

SUPPORTED_KINDS = (
    "PDF, Word, Excel, PowerPoint, OpenDocument text, RTF, PNG, JPEG, GIF, WebP, "
    "and plain text files such as code, Markdown, CSV, JSON, YAML or XML"
)

# The part each Office format's package is built around: a zip with only
# [Content_Types].xml is not a document of any of them.
_OFFICE_MAIN_PART = {
    "docx": "word/document.xml",
    "xlsx": "xl/workbook.xml",
    "pptx": "ppt/presentation.xml",
}
_ODT_MIMETYPE = b"application/vnd.oasis.opendocument.text"

_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "pdf": (b"%PDF-",),
    "png": (b"\x89PNG\r\n\x1a\n",),
    "jpg": (b"\xff\xd8\xff",),
    "jpeg": (b"\xff\xd8\xff",),
    "gif": (b"GIF87a", b"GIF89a"),
    "rtf": (b"{\\rtf",),
    "docx": (b"PK\x03\x04",),
    "xlsx": (b"PK\x03\x04",),
    "pptx": (b"PK\x03\x04",),
    "odt": (b"PK\x03\x04",),
}

#: The upload purpose of a reference for a generated video clip (ENG-6075).
#: Only an upload with it may also be video or audio: anywhere else such a
#: file stays refused, as before.
VIDEO_REFERENCE_PURPOSE = "video_reference"

#: Video and audio, taken only for VIDEO_REFERENCE_PURPOSE, and only when the
#: leading bytes are that container's.
_MEDIA_EXTENSIONS = frozenset({"mp4", "m4v", "mov", "webm", "mp3", "wav", "m4a", "aac", "ogg"})


def _media_signature(ext: str, head: bytes) -> bool:
    if ext in ("mp4", "m4v", "mov", "m4a"):
        return head[4:8] == b"ftyp"
    if ext == "webm":
        return head.startswith(b"\x1a\x45\xdf\xa3")
    if ext == "mp3":
        return head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")
    if ext == "wav":
        return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == "aac":
        return head[:2] in (b"\xff\xf1", b"\xff\xf9")
    if ext == "ogg":
        return head.startswith(b"OggS")
    return False


_ALWAYS_REFUSED = frozenset({
    "svg", "svgz",
    "zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar", "iso", "dmg", "pkg", "deb", "rpm", "apk", "jar",
    "exe", "dll", "so", "dylib", "msi", "com", "scr",
})


class UnsupportedFileType(Exception):
    """An upload whose type is not allowed. ``detail`` is a sentence for the user."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _extension(filename: str) -> str:
    return PurePath(filename).suffix.lower().lstrip(".")


def _refused(filename: str, reason: str) -> UnsupportedFileType:
    return UnsupportedFileType(f"{filename} can't be uploaded: {reason}. Supported files are {SUPPORTED_KINDS}.")


def _refused_content(filename: str, ext: str) -> UnsupportedFileType:
    if ext in _SIGNATURES or ext == "webp":
        return _refused(filename, f"it isn't a valid .{ext} file")
    if ext:
        return _refused(filename, f".{ext} files are accepted only as plain text")
    return _refused(filename, "files without a supported extension must be plain text")


def refuse_by_name(filename: str) -> None:
    """Raise UnsupportedFileType when ``filename``'s extension is never accepted."""
    ext = _extension(filename)
    if ext in _ALWAYS_REFUSED:
        raise _refused(filename, f".{ext} files aren't supported")


def check_text(filename: str, data: bytes) -> None:
    """Check a whole file already held as bytes (a text write of the editor)."""
    refuse_by_name(filename)
    if b"\x00" in data:
        raise _refused_content(filename, _extension(filename))
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        raise _refused_content(filename, _extension(filename)) from None


def _zip_has(source: BinaryIO, ext: str) -> bool:
    """Whether the zip ``source`` holds the entries an ``ext`` document must.
    Reads only the zip's directory (and odt's few-byte mimetype entry), then
    puts ``source`` back where it was."""
    start = source.tell()
    try:
        with zipfile.ZipFile(source) as archive:
            if ext == "odt":
                try:
                    with archive.open("mimetype") as entry:
                        return entry.read(len(_ODT_MIMETYPE) + 1) == _ODT_MIMETYPE
                # RuntimeError: the entry is encrypted. NotImplementedError: its
                # compression method is one zipfile can't read. zlib/lzma
                # errors: its compressed bytes are corrupt.
                except (KeyError, RuntimeError, NotImplementedError, zlib.error, lzma.LZMAError):
                    return False
            names = set(archive.namelist())
            return "[Content_Types].xml" in names and _OFFICE_MAIN_PART[ext] in names
    except (zipfile.BadZipFile, OSError, ValueError, EOFError):
        return False
    finally:
        source.seek(start)


def _matches_signature(source: BinaryIO, ext: str, head: bytes) -> bool:
    if ext == "webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if not head.startswith(_SIGNATURES.get(ext, ())):
        return False
    if ext in _OFFICE_MAIN_PART or ext == "odt":
        return _zip_has(source, ext)
    return True


class _CheckedSource:
    """Reads ``source`` through, raising UnsupportedFileType as soon as what it
    has read shows the file is not allowed. A binary type is settled by its
    first chunk; anything else is checked as UTF-8 text chunk by chunk, so
    memory stays at one chunk whatever the file's size."""

    def __init__(self, source: BinaryIO, filename: str, *, media: bool = False) -> None:
        self._source = source
        self._filename = filename
        self._ext = _extension(filename)
        self._media = media and self._ext in _MEDIA_EXTENSIONS
        self._decoder: codecs.IncrementalDecoder | None = None
        self._settled = False

    def _check_text(self, chunk: bytes, *, final: bool) -> None:
        if b"\x00" in chunk:
            raise _refused_content(self._filename, self._ext)
        try:
            self._decoder.decode(chunk, final=final)
        except UnicodeDecodeError:
            raise _refused_content(self._filename, self._ext) from None

    def read(self, size: int = -1) -> bytes:
        chunk = self._source.read(size)
        if not self._settled:
            self._settled = True
            if chunk and _matches_signature(self._source, self._ext, chunk):
                return chunk
            if self._media:
                # A video or audio reference is its container or nothing: never text.
                if chunk and _media_signature(self._ext, chunk):
                    return chunk
                raise _refused_content(self._filename, self._ext)
            self._decoder = codecs.getincrementaldecoder("utf-8")("strict")
        if self._decoder is not None:
            # An empty read is the end: it also refuses a truncated last character.
            self._check_text(chunk, final=not chunk)
        return chunk


def checked_upload(source: BinaryIO, filename: str, *, purpose: str = "") -> BinaryIO:
    """``source``, to be read from where it stands to its end, refusing the
    file (UnsupportedFileType) by its name at once, or by its bytes while they
    are read. ``source`` must be seekable. With VIDEO_REFERENCE_PURPOSE, video
    and audio whose bytes are their container's are taken too."""
    refuse_by_name(filename)
    return _CheckedSource(source, filename, media=purpose == VIDEO_REFERENCE_PURPOSE)  # type: ignore[return-value]
