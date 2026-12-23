"""The path a link in a Library page names.

A link names a path relative to its own page's folder, and each page keeps a path relative to its project's Library
folder, so a link resolves against the page that holds it. The desktop's reader follows links by the same rule, in
cowork's src/renderer/cowork/factory/library/relativePage.ts. The two test files carry the same cases.
"""

import re
import unicodedata
from urllib.parse import unquote

#: A scheme, as ``https:``, or a path from a root, as ``/x``, ``//host/x`` and ``\x``.
_NOT_RELATIVE = re.compile(r"[a-z][a-z0-9+.-]*:|[/\\]", re.IGNORECASE)
#: A percent sign that starts no escape, which the desktop's decoder refuses.
_BROKEN_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")


def is_storable(*, text: str) -> bool:
    """Whether the store can hold and compare ``text``. A lone surrogate, which a JSON escape can carry, has no UTF-8
    form, so no path holds one."""
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


def names_markdown_file(*, path: str) -> bool:
    """Whether ``path`` ends as a Markdown file's name does, in any case, the only file a page is kept in."""
    return path[-3:].lower() == ".md"


def _decoded(*, segment: str) -> str | None:
    """One part of a link's path, decoded once. None when it doesn't decode, or decodes into a separator or a control
    character, which a path reader could split or read differently."""
    if _BROKEN_ESCAPE.search(segment):
        return None
    try:
        decoded = unquote(segment, errors="strict")
    except UnicodeDecodeError:
        return None
    if not is_storable(text=decoded) or any(character in "/\\" or unicodedata.category(character) == "Cc" for character in decoded):
        return None
    return decoded


def linked_path(*, source: str, href: str) -> str | None:
    """The path in the Library folder that the link ``href`` names in the page stored at ``source``. A ``source`` of
    "" resolves from the top of the folder. None when the link isn't a relative one, names no Markdown file, doesn't
    decode, or climbs past the Library folder."""
    path = relative_file_path(source=source, href=href)
    return path if path and names_markdown_file(path=path) else None


def relative_file_path(*, source: str, href: str) -> str | None:
    """Resolve a file in the Library relative to its page, as the desktop reader does."""
    if not href or _NOT_RELATIVE.match(href):
        return None
    parts = source.split("/")[:-1]
    name = ""
    for segment in href.split("/"):
        decoded = _decoded(segment=segment)
        if decoded is None:
            return None
        name = decoded
        if decoded == "..":
            if not parts:
                return None
            parts.pop()
        elif decoded not in ("", "."):
            parts.append(decoded)
    return "/".join(parts) if name not in ("", ".", "..") else None
