"""How Codex 0.154 reads the filesystem globs of a macOS sandbox profile, for tests that check which paths a profile's
table denies."""

import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def codex_regex(pattern: str) -> str:
    """The regex Codex 0.154 writes for a filesystem glob (``seatbelt_regex_for_glob`` in its ``seatbelt.rs``): ``**``
    crosses folders, ``*`` and ``?`` stay inside one name, a negated class matches ``/`` too, and braces alternate."""
    regex, index, depth = "", 0, 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**", index):
            regex, index = regex + ".*", index + 2
            continue
        if char in "*?":
            regex += "[^/]*" if char == "*" else "[^/]"
        elif char == "[":
            end = pattern.index("]", index + 2)
            chars = pattern[index + 1:end]
            regex += f"[^{chars[1:]}]" if chars.startswith("!") else f"[{chars}]"
            index = end
        elif char == "{":
            regex, depth = regex + "(", depth + 1
        elif char == "}" and depth:
            regex, depth = regex + ")", depth - 1
        elif char == "," and depth:
            regex += "|"
        else:
            regex += re.escape(char)
        index += 1
    return f"^{regex}$"


def glob_names(pattern: str, path: str) -> bool:
    """Whether Codex's filesystem glob ``pattern`` names ``path``. macOS matches a path's bytes, not its characters."""
    return re.search(codex_regex(pattern).encode(), path.encode()) is not None


def codex_denies(filesystem: dict[str, str], path: Path) -> bool:
    """Whether a ``none`` entry of the profile's table names ``path`` or a folder it is in."""
    names = [str(path), *map(str, path.parents)]
    return any(access == "none" and any(glob_names(key, name) for name in names) for key, access in filesystem.items())


def changed(name: str, index: int) -> str:
    """``name`` with the one character at ``index`` changed."""
    index %= len(name)
    return name[:index] + ("0" if name[index] != "0" else "1") + name[index + 1:]
