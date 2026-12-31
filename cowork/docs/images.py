"""Images on this computer, copied beside the doc so the doc can show them.

A doc's image comes from the web, a data: image or a file beside the doc
(model.image_src_ok): exports and shared pages read whatever an image points
at, so a path elsewhere on the machine is never kept. An image the agent may
use (one attached to the conversation, or one in the project) is copied into
the doc's ``images/`` folder and the write points there instead. The person's
pasted or dropped images arrive as bytes and land the same way.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any

from cowork.services import app_written

from .markdown import _IMAGE
from .model import DocError, image_src_ok, is_web_image
from .store import child_exists, write_child

MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGES_DIR = "images"
# How much of an image's SHA-256 its name holds.
_NAME_CHARS = 16

_IMAGE_LINE = re.compile(_IMAGE.pattern, re.M)
_LOCAL_PATH_MESSAGE = ("an image's src must be a web address (https://…), a data: image, or a file beside the doc; "
                       "{src} can't be used. Attached images and images in the project can be: give their full path.")


def image_kind(data: bytes) -> str | None:
    """The file extension for image bytes this editor shows, from their first bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def image_name(data: bytes) -> str:
    """Where image bytes live beside a doc (named by their hash), refused unless a real image within the limit."""
    if len(data) > MAX_IMAGE_BYTES:
        raise DocError("too_big", f"an image is at most {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    kind = image_kind(data)
    if kind is None:
        raise DocError("bad_block", "only PNG, JPEG, GIF and WebP images can go in a doc.")
    return f"{IMAGES_DIR}/{hashlib.sha256(data).hexdigest()[:_NAME_CHARS]}.{kind}"


def names_its_content(name: str, sha256: str) -> bool:
    """Whether ``name`` is the one ``image_name`` gives an image with that SHA-256."""
    return name.startswith(f"{IMAGES_DIR}/{sha256[:_NAME_CHARS]}.")


def write_images(folder: Path, files: dict[str, bytes]) -> None:
    """Write images (``{src: bytes}`` from ``image_name``) beside the doc in ``folder``."""
    for src, data in files.items():
        # Through the folders opened without following a link: the agent's code can
        # write the doc's folder, and a link planted at images/ would take these writes
        # anywhere the server can write.
        name = src.removeprefix(f"{IMAGES_DIR}/")
        if not child_exists(folder, name, below=(IMAGES_DIR,)):
            write_child(folder, name, data, below=(IMAGES_DIR,))
    app_written.record(folder, {
        f"{app_written.FILE_PART}{src}": app_written.digest(data) for src, data in files.items()
    })


def store_image(folder: Path, data: bytes) -> str:
    """Write image bytes beside the doc and return the src that shows them."""
    src = image_name(data)
    write_images(folder, {src: data})
    return src


def _unbracketed(src: str) -> str:
    """A Markdown destination without the <…> that lets it hold spaces."""
    s = (src or "").strip()
    return s[1:-1].strip() if s.startswith("<") and s.endswith(">") else s


def _local_path(src: str) -> Path | None:
    s = _unbracketed(src)
    if s.startswith("file://"):
        s = s[len("file://"):]
        if PureWindowsPath(s[1:]).is_absolute():  # file:///C:/…
            s = s[1:]
    if s.startswith("~"):
        s = str(Path(s).expanduser())
    # A Windows path (C:\…, \\server\share\…) as well: the desktop app runs there too.
    return Path(s) if s.startswith("/") or PureWindowsPath(s).is_absolute() else None


def _read_allowed(path: Path, allowed: Callable[[Path], bool]) -> bytes | None:
    resolved = path.resolve()
    if allowed(resolved) and resolved.is_file() and resolved.stat().st_size <= MAX_IMAGE_BYTES:
        return resolved.read_bytes()
    return None


def localize_images(
    value: Any, allowed: Callable[[Path], bool], *, reader: Callable[[str], bytes] | None = None,
    beside: Path | None = None,
) -> tuple[Any, dict[str, bytes]]:
    """``value`` (ops, or a create's markdown or tabs) with each usable local image pointed beside the doc.

    Returns the rewritten value and the images to write there (``write_images``).
    A local image ``allowed`` accepts, that is a real image within the size
    limit, is taken; any other local path is refused here with a message the
    agent can act on: as a Markdown line it would otherwise stay in the doc as
    its literal text. ``reader`` replaces ``allowed`` for a path the server must
    not resolve itself (a remote pod's): it returns the file's bytes or raises
    OSError, and the refusal names the path as the agent wrote it.

    With ``beside``, the doc's folder, an image already beside the doc is taken as it
    is now too, so what is drawn over it later doesn't show in the doc.
    """
    files: dict[str, bytes] = {}

    def take(data: bytes) -> str:
        name = image_name(data)
        files[name] = data
        return name

    def fix_beside(src: str) -> str:
        name = _unbracketed(src)
        if beside is None or is_web_image(name):
            return src
        try:
            data = _read_allowed(beside / name, allowed)
        except (OSError, ValueError):  # no file, or no file's name
            return src
        return take(data) if data is not None and image_kind(data) else src

    def fix_src(src: str) -> str:
        path = _local_path(src)
        if path is None:
            return src
        try:
            data = reader(str(path)) if reader is not None else _read_allowed(path, allowed)
            if data is not None and image_kind(data):
                return take(data)
        except OSError:
            pass
        raise DocError("bad_block", _LOCAL_PATH_MESSAGE.format(src=src))

    def fix_markdown(md: str) -> str:
        def line(m: re.Match[str]) -> str:
            src = m.group(2)
            fix = fix_beside if image_src_ok(_unbracketed(src)) else fix_src
            # By position: the alt text can hold the same words.
            return md[m.start():m.start(2)] + fix(src) + md[m.end(2):m.end()]
        return _IMAGE_LINE.sub(line, md)

    def walk(v: Any) -> Any:
        if isinstance(v, list):
            return [walk(x) for x in v]
        if not isinstance(v, dict):
            return v
        out = {}
        for k, x in v.items():
            if k == "markdown" and isinstance(x, str):
                out[k] = fix_markdown(x)
            elif k == "src" and isinstance(x, str):
                out[k] = fix_beside(x) if image_src_ok(x) else fix_src(x)
            else:
                out[k] = walk(x)
        return out

    return (fix_markdown(value) if isinstance(value, str) else walk(value)), files


def within(*roots: Path) -> Callable[[Path], bool]:
    """A test that a resolved path is inside one of ``roots`` (or is one of them, for single files)."""
    resolved = [r.resolve() for r in roots]

    def check(path: Path) -> bool:
        return any(path == r or r in path.parents for r in resolved)
    return check


__all__ = ["IMAGES_DIR", "MAX_IMAGE_BYTES", "image_kind", "image_name", "localize_images", "store_image",
           "within", "write_images"]
