"""Serve the image files a Library page's Markdown names and the ones the Library lists as pages of their own, and
store the images the user pastes into a page.

A page names an image by a path relative to its project's Library folder,
the same coordinates as the page row's own ``path``: the project's own
Library folder when it has one, else ``<library dir>/<project id>/``
(``cowork.factory.library.LibraryRoots.project_folder``). The read selects
only the page row and the project's folder row, never the page's file, so it
starts no outside-change check and writes nothing. The file is read through
the pinned no-follow walk the artifact drafts use, and it is served only as
the image type its own bytes say it is.

An image a listing found in a project's own Library folder is a page itself
(``IMAGE_KIND``). Its page names one file, its own, so its read serves the
page's own path and nothing beside it (``_read_listed_image``).

A pasted image is stored in the project's Library folder under ``images/``,
by the same folder lookup the read uses (``LibraryRoots.project_folder``), so
a page links it by a path relative to its own folder, at any depth. The sidecar names the file: a uuid4 hex plus the
extension of the type its bytes show, as a comment image is named.
"""

import contextlib
import errno
import os
import re
import uuid
from datetime import date
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel

from cowork.common.paths import O_NOFOLLOW, PinnedDir, dir_fsync, dir_open, dir_unlink
from cowork.factory.contract import LIBRARY_MAX_FILE_BYTES
from cowork.factory.library import (
    CANNOT_WRITE_IMAGES_FOLDER,
    _NEW_FOLDER_FILE_MODE,
    PASTED_IMAGES_DIRNAME,
    LibraryError,
    LibraryFolder,
    LibraryRoots,
    PageLocationError,
    _page_folder,
    _refuse_without_room,
    library_roots,
    owned_page,
    page_location,
    pasted_image_link,
    real_images_path,
)
from cowork.factory.library_contracts import IMAGE_KIND, initial_path
from cowork.factory.models import LibraryPageRow
from cowork.factory.watched_files import read_named_file
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, local_project_in_transaction
from cowork.factory.write_path import read_transaction
from cowork.schemas.artifact_export import OmittedReason
from cowork.services.artifact_files import (
    ArtifactFileRefused,
    read_artifact_file_entry,
    split_relative_path,
)
from cowork.services.comment_images import _EXTENSIONS as IMAGE_EXTENSIONS
from cowork.services.comment_images import IMAGE_RESPONSE_HEADERS, sniff_image_type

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


def _read_listed_image(*, roots: LibraryRoots, page: LibraryPageRow, path: str) -> PageImage:
    """The image a listed image's own page is for.

    Only the page's own ``path``, as stored, names it, and the file is read
    where that stored path places it (``page_location``), following no link,
    so a name that holds a character Windows refuses opens where the volume
    holds it. The type comes from the bytes alone: PNG, JPEG, GIF or WebP
    (``sniff_image_type``), and any other bytes raise
    ``LibraryError("unsupported_image")``.
    """
    if path != page.path:
        raise LibraryError("not_found")
    try:
        location = page_location(roots=roots, page=page)
        data = read_named_file(
            base=location.folder.base, parts=(*location.folder.names, location.name), limit=LIBRARY_MAX_FILE_BYTES,
            host_root=location.folder.host_root,
        )
    except PageLocationError:
        raise LibraryError("not_found") from None
    except OSError as error:
        if error.errno in _NOTHING_TO_SERVE:
            raise LibraryError("not_found") from None
        raise
    if data == "too_large":
        raise LibraryError("too_large", max_bytes=LIBRARY_MAX_FILE_BYTES)
    if not isinstance(data, bytes):
        raise LibraryError("not_found")
    media_type = sniff_image_type(data)
    if media_type is None:
        raise LibraryError("unsupported_image")
    return PageImage(data=data, media_type=media_type)


def read_page_image(
    *, db_uri: str, owner_user_id: str, page_id: str, path: str
) -> PageImage:
    """The image file at *path* in the project Library folder of the owner's listed page.

    An image's own page serves only its own file (``_read_listed_image``).
    For every other page the rules below hold.

    Raises ``LibraryError("not_found")`` for an unknown, archived or another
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
    with read_transaction(db_uri=db_uri) as session:
        page = owned_page(
            session=session, owner_user_id=owner_user_id, page_id=page_id
        )
        roots = library_roots(session=session, db_uri=db_uri)
    if page.kind == IMAGE_KIND:
        return _read_listed_image(roots=roots, page=page, path=path)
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
    project_folder = roots.project_folder(project_id=page.project_id)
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


class PastedImage(BaseModel):
    """A pasted image as stored: its path in the project's Library folder,
    the link the page writes, relative to the page's own folder, its size and
    the type its bytes show."""

    path: str
    link: str
    size: int
    media_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"]


class ProjectImage(PastedImage):
    """An image pasted where no page exists yet, as stored: ``link`` is the
    one a work item's User story writes, and ``absolute_path`` is the image's
    file on this machine, for a surface that hands the image to an agent by
    its path."""

    absolute_path: str


#: A work item's User story, as ``initial_path`` places every page of its
#: kind: ``note/<day>-<slug>-<page id>.md``. Only its folder shapes the
#: link a project image answers with.
_NOTE_PAGE_PATH = initial_path(kind="user_story", title="page", day=date.min, page_id="page")


def _write_new_image(*, folder: PinnedDir, name: str, data: bytes, mode: int) -> None:
    """Write *data* to a new file at *name* in *folder*, refusing one that exists.

    The name is a fresh uuid4 that no page links until the paste answers, so
    the file may show at its name while it is written, and the write needs no
    hard link or exclusive rename, which exFAT and FAT32 lack. ``O_EXCL |
    O_NOFOLLOW`` refuses any existing entry, a link included, and a failed
    write removes the file. The new file takes the permission bits *mode*.
    """
    fd = dir_open(folder, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            dir_unlink(folder, name)
        raise
    # A folder the volume can't sync loses only the new name's durability.
    with contextlib.suppress(OSError):
        dir_fsync(folder)


def _pasted_image_type(*, data: bytes) -> str:
    """The type a pasted image's bytes show. Raises ``LibraryError("too_large",
    max_bytes=...)`` past ``LIBRARY_MAX_FILE_BYTES`` and
    ``LibraryError("unsupported_image")`` for bytes that are no PNG, JPEG, GIF
    or WebP."""
    if len(data) > LIBRARY_MAX_FILE_BYTES:
        raise LibraryError("too_large", max_bytes=LIBRARY_MAX_FILE_BYTES)
    media_type = sniff_image_type(data)
    if media_type is None:
        raise LibraryError("unsupported_image")
    return media_type


class _StoredImage(NamedTuple):
    """A pasted image as written: its name in ``images/`` and its file's absolute path."""

    name: str
    file: Path


def _write_pasted_image(*, project_folder: LibraryFolder, data: bytes, media_type: str) -> _StoredImage:
    """Write *data* as a new file under ``images/`` in ``project_folder``, at a
    name the sidecar draws (``<uuid4 hex>.<extension of media_type>``).
    Refuses as ``store_pasted_image`` says, and writes nothing then."""
    name = f"{uuid.uuid4().hex}.{IMAGE_EXTENSIONS[media_type]}"
    images = project_folder.below(PASTED_IMAGES_DIRNAME)
    # The room check reads the deepest folder that already exists on the way
    # to ``images/``, before the walk creates any, so a disk without room
    # leaves no empty folder behind. It descends as the walk does: it follows
    # links above the Library folder and stops at a link or a Windows
    # junction from the Library folder down, which the walk then refuses as
    # ``images_folder_link``, so it never reads the disk a link leads to.
    nearest = images.base
    for part in images.names:
        step = nearest / part
        if os.path.islink(step) or os.path.isjunction(step) or not os.path.isdir(step):
            break
        nearest = step
    while nearest != nearest.parent and not os.path.isdir(nearest):
        nearest = nearest.parent
    try:
        _refuse_without_room(folder=nearest, needed=len(data))
        with _page_folder(folder=images, create=True) as folder:
            _write_new_image(
                folder=folder, name=name, data=data, mode=_NEW_FOLDER_FILE_MODE if images.picked else 0o600,
            )
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise LibraryError("disk_full") from error
        # The walk opens each folder without following a link, and a link
        # there fails with ELOOP.
        if error.errno == errno.ELOOP:
            raise LibraryError("images_folder_link") from None
        # A file, FIFO or socket stands where the walk needs a folder.
        if error.errno == errno.ENOTDIR:
            raise LibraryError("images_folder_not_a_folder") from None
        # Only a folder Cowork never makes can be missing: the project's own Library folder.
        if error.errno == errno.ENOENT and images.picked:
            raise LibraryError("images_folder_missing") from None
        # The sidecar may not create a folder or a file on the way.
        if error.errno in CANNOT_WRITE_IMAGES_FOLDER:
            raise LibraryError("images_folder_read_only") from None
        raise
    # The store's Library folder is expanded and absolute (``store_library_folder``), and a project's own is
    # absolute (``LibraryRoots.project_folder``), so the file's path is too.
    return _StoredImage(name=name, file=images.path() / name)


def store_pasted_image(*, db_uri: str, owner_user_id: str, page_id: str, data: bytes) -> PastedImage:
    """Store *data* under ``images/`` in the project Library folder of the owner's listed page: the
    project's own Library folder when it has one, else its folder in the store's
    (``LibraryRoots.project_folder``), as the page file route reads it.

    The file's name comes from the sidecar alone, never from the request, so
    every write lands in ``images/`` and no name overwrites another. Raises
    ``LibraryError("too_large", max_bytes=...)`` past
    ``LIBRARY_MAX_FILE_BYTES``, ``LibraryError("unsupported_image")`` for
    bytes that are no PNG, JPEG, GIF or WebP, ``LibraryError("not_found")``
    for an unknown, archived or another owner's page, and
    ``LibraryError("disk_full")`` when the disk has no room. On the way to
    ``images/``, a link in place of the Library folder, the project's folder
    or ``images/`` raises ``LibraryError("images_folder_link")``, and a file,
    FIFO or socket in place of one raises
    ``LibraryError("images_folder_not_a_folder")``. A folder the sidecar may
    not write, or a read-only volume, raises
    ``LibraryError("images_folder_read_only")``. A project's own Library
    folder that isn't there, as on a drive that is away, raises
    ``LibraryError("images_folder_missing")``, since Cowork never makes that
    folder; ``images/`` inside it is made when it is missing. Each refusal
    writes nothing. In the store's Library folder the image is private, as
    the store's page files are; in a project's own Library folder it takes
    the bits a new file there gets, as the page files Cowork writes there do
    (``_NEW_FOLDER_FILE_MODE``), so whoever reads a page there reads its
    images too.
    The image is not a page version: the page's next save keeps the link the
    window inserts.
    """
    media_type = _pasted_image_type(data=data)
    with read_transaction(db_uri=db_uri) as session:
        page = owned_page(session=session, owner_user_id=owner_user_id, page_id=page_id)
        project_folder = library_roots(session=session, db_uri=db_uri).project_folder(project_id=page.project_id)
        page_path = page.path
    stored = _write_pasted_image(project_folder=project_folder, data=data, media_type=media_type)
    return PastedImage(
        path=f"{PASTED_IMAGES_DIRNAME}/{stored.name}", link=pasted_image_link(page_path=page_path, name=stored.name),
        size=len(data), media_type=media_type,
    )


def store_project_image(*, db_uri: str, project_id: str, data: bytes) -> ProjectImage:
    """Store *data* under ``images/`` in the project's Library folder, for a
    surface with no page yet, such as the Start box before its work item
    exists or an agent's terminal. The size, the type, the name and every
    refusal are ``store_pasted_image``'s, and the image's type and size are
    checked before the project is read, as there. Raises
    ``LibraryError("not_found")`` for an id that names no project in the
    desktop's active store (``local_project_in_transaction``), which the
    desktop opens for the signed-in account alone; it writes nothing then.

    The answer's link is the one a work item's User story gives the image, and
    ``absolute_path`` is the image's file on this machine, by its real path
    (``library.real_images_path``), as the agents' read grant names its folder.
    """
    media_type = _pasted_image_type(data=data)
    with read_transaction(db_uri=db_uri) as session:
        try:
            project = local_project_in_transaction(session=session, project_id=project_id)
        except WorkItemProjectNotFound:
            raise LibraryError("not_found") from None
        project_folder = library_roots(session=session, db_uri=db_uri).project_folder(project_id=str(project.id))
    stored = _write_pasted_image(project_folder=project_folder, data=data, media_type=media_type)
    return ProjectImage(
        path=f"{PASTED_IMAGES_DIRNAME}/{stored.name}",
        link=pasted_image_link(page_path=_NOTE_PAGE_PATH, name=stored.name),
        size=len(data), media_type=media_type,
        absolute_path=str(real_images_path(images=project_folder.below(PASTED_IMAGES_DIRNAME)) / stored.name),
    )
