"""Serve the image files a Library page's Markdown names, read-only.

A page names an image by a path relative to its project's Library folder,
the same coordinates as the page row's own ``path``: the project's own
Library folder when it has one, else ``<library dir>/<project id>/``
(``cowork.factory.library.LibraryRoots.project_folder``). The read selects
only the page row and the project's folder row, never the page's file, so it
starts no outside-change check and writes nothing. The file is read through
the pinned no-follow walk the artifact drafts use, and it is served only as
the image type its own bytes say it is.
"""

import errno
import os
import re
from typing import Literal

from pydantic import BaseModel

from cowork.factory.library import (
    LibraryError,
    _page_folder,
    library_roots,
    owned_page,
)
from cowork.factory.write_path import read_transaction
from cowork.schemas.artifact_export import OmittedReason
from cowork.services.artifact_files import (
    ArtifactFileRefused,
    read_artifact_file_entry,
    split_relative_path,
)
from cowork.services.comment_images import IMAGE_RESPONSE_HEADERS, sniff_image_type

#: The largest image file a page may name. This limit lives here and not in
#: ``contract.py``, whose Library limits the desktop mirrors: the desktop never
#: reads this one and acts only on the 413 answer.
LIBRARY_MAX_FILE_BYTES = 10 * 1024 * 1024

#: The headers a page image answers with. A page's image can change in place
#: under the same path, so no copy is kept.
PAGE_IMAGE_HEADERS = {**IMAGE_RESPONSE_HEADERS, "Cache-Control": "private, no-store"}

#: The errors from opening the project's Library folder that say it isn't
#: there: no folder, a file in its place, or a link.
_NO_PROJECT_FOLDER = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})

#: The errors from inside the folder that say it holds nothing to serve at the
#: path: nothing there, a link, a socket or device, a name too long to exist,
#: or a file the sidecar may not read. Any other error, such as EIO or EMFILE,
#: is a fault and raises.
_NOTHING_TO_SERVE = _NO_PROJECT_FOLDER | {
    errno.ENXIO,
    errno.EOPNOTSUPP,
    errno.ENAMETOOLONG,
    errno.EACCES,
    errno.EPERM,
}

#: The characters a Windows volume refuses in a name, beside the colon and the
#: separators the walk's own text rules refuse. Windows answers a lookup of
#: such a name with EINVAL, which would read as a fault.
_WINDOWS_INVALID_CHARACTERS = frozenset('<>"|?*') | frozenset(map(chr, range(32)))

#: The sizes of the info header Windows and OS/2 write after a BMP's 14-byte
#: file header.
_BMP_INFO_HEADER_SIZES = frozenset({12, 16, 40, 52, 56, 64, 108, 124})

#: XML's own whitespace, which is narrower than ``\s``.
_XML_SPACE = re.compile(r"[ \t\r\n]*")
_XML_DECLARATION = re.compile(r"<\?xml[ \t\r\n].*?\?>", re.DOTALL)
#: A document type declaration, with an optional internal subset in brackets.
_XML_DOCTYPE = re.compile(
    r"<!DOCTYPE[ \t\r\n][^\[>]*(?:\[.*?\][ \t\r\n]*)?>", re.DOTALL
)
_SVG_ROOT = re.compile(r"<svg[ \t\r\n>/]")


class PageImage(BaseModel):
    """An image file's bytes and the type they were found to be."""

    data: bytes
    media_type: Literal[
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/avif",
        "image/bmp",
        "image/vnd.microsoft.icon",
        "image/svg+xml",
    ]


def _past_space_and_comments(*, text: str, position: int) -> int:
    """The position past the whitespace and complete comments at *position*."""
    position = _XML_SPACE.match(text, position).end()
    while text.startswith("<!--", position):
        end = text.find("-->", position + 4)
        if end < 0:
            return position
        position = _XML_SPACE.match(text, end + 3).end()
    return position


def _is_svg_document(*, data: bytes) -> bool:
    """Whether *data* is strict UTF-8 whose first element is ``<svg``.

    Only a byte order mark, whitespace, one XML declaration, comments and one
    document type declaration may stand before that element.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    position = _XML_SPACE.match(text, 1 if text.startswith("\ufeff") else 0).end()
    if declaration := _XML_DECLARATION.match(text, position):
        position = declaration.end()
    position = _past_space_and_comments(text=text, position=position)
    if doctype := _XML_DOCTYPE.match(text, position):
        position = _past_space_and_comments(text=text, position=doctype.end())
    return _SVG_ROOT.match(text, position) is not None


def _library_raster_type(*, data: bytes) -> str | None:
    """The type of an AVIF, BMP or ICO file, which comment images don't take, or None."""
    if data[4:12] in (b"ftypavif", b"ftypavis"):
        return "image/avif"
    info_header_size = int.from_bytes(data[14:18], "little")
    if data.startswith(b"BM") and info_header_size in _BMP_INFO_HEADER_SIZES:
        return "image/bmp"
    if data.startswith(b"\x00\x00\x01\x00"):
        return "image/vnd.microsoft.icon"
    return None


def _image_type(*, name: str, data: bytes) -> str | None:
    """The type *data* is by its own bytes, or None when it isn't an image served here.

    An SVG is served only from a file named ``.svg``, so a page's Markdown or
    a text file never reads as one.
    """
    raster = sniff_image_type(data) or _library_raster_type(data=data)
    if raster is not None:
        return raster
    if name.lower().endswith(".svg") and _is_svg_document(data=data):
        return "image/svg+xml"
    return None


def _named_parts(*, parts: tuple[str, ...]) -> tuple[str, ...]:
    """The path's parts, each held below a root and named by its basename.

    ``split_relative_path`` already returns plain names, so neither step
    changes one. CodeQL counts only a normalized prefix check as a path
    guard, and Snyk only a returned ``basename``. The root is a fixed name
    and never opens."""
    root = os.path.normpath(os.sep + "library")
    named = []
    for part in parts:
        entry = os.path.normpath(os.path.join(root, part))
        if not entry.startswith(root + os.sep) or os.path.basename(entry) != part:
            raise LibraryError("not_found")
        named.append(os.path.basename(entry))
    return tuple(named)


def read_page_image(
    *, db_uri: str, owner_user_id: str, page_id: str, path: str
) -> PageImage:
    """The image file at *path* in the project Library folder of the owner's listed page.

    Raises ``LibraryError("not_found")`` for an unknown, trashed or another
    owner's page, for a path that isn't plain names, names a hidden part,
    names a ``.md`` file or holds a character a Windows volume refuses in a
    name (``<>"|?*`` or a control character), for anything the pinned walk
    refuses (a link, a second hard link, a FIFO, a socket or a device, a
    folder or a name Windows would rewrite), for a file that isn't there, that
    the sidecar may not read or whose name is too long to exist, and for bytes
    that aren't an image. Each name matches the file the volume itself opens
    for it: on APFS a name that differs only in Unicode normalization is
    served, and on a case-insensitive volume one that differs only in case. A
    file over ``LIBRARY_MAX_FILE_BYTES`` raises
    ``LibraryError("too_large", max_bytes=...)`` before its type is checked.
    Any other ``OSError``, such as ``EIO`` or ``EMFILE`` while the project
    folder opens or the walk reads, raises as itself.
    """
    try:
        parts = split_relative_path(text=path)
    except ArtifactFileRefused:
        raise LibraryError("not_found") from None
    # Hidden files, the atomic write's temporary copies among them.
    if any(part.startswith(".") for part in parts):
        raise LibraryError("not_found")
    # A page's own file, whose text can start with an image's signature.
    if parts[-1].lower().endswith(".md"):
        raise LibraryError("not_found")
    # Refused on every platform, as the walk refuses a name Windows would
    # rewrite, so a page names the same images on every desktop.
    if any(_WINDOWS_INVALID_CHARACTERS.intersection(part) for part in parts):
        raise LibraryError("not_found")
    parts = _named_parts(parts=parts)
    with read_transaction(db_uri=db_uri) as session:
        page = owned_page(
            session=session, owner_user_id=owner_user_id, page_id=page_id
        )
        project_folder = library_roots(session=session, db_uri=db_uri).project_folder(
            project_id=page.project_id
        )
    try:
        with _page_folder(folder=project_folder, create=False) as folder:
            data = read_artifact_file_entry(
                folder=folder,
                parts=parts,
                max_bytes=LIBRARY_MAX_FILE_BYTES,
                native_case=True,
            ).data
    except ArtifactFileRefused as refusal:
        if refusal.reason == OmittedReason.TOO_LARGE:
            raise LibraryError("too_large", max_bytes=LIBRARY_MAX_FILE_BYTES) from None
        # The walk turns every failed file call into a refusal, so its cause
        # tells a fault from a file that isn't there.
        cause = refusal.__cause__
        if (
            isinstance(cause, OSError)
            and cause.errno is not None
            and cause.errno not in _NOTHING_TO_SERVE
        ):
            raise cause from None
        raise LibraryError("not_found") from None
    except OSError as error:
        if error.errno in _NO_PROJECT_FOLDER:
            raise LibraryError("not_found") from None
        raise
    media_type = _image_type(name=parts[-1], data=data)
    if media_type is None:
        raise LibraryError("not_found")
    return PageImage(data=data, media_type=media_type)
