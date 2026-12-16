"""Where Cowork keeps its own state, and which of it a Code Mode task may not read.

A task's sandbox reads the whole disk, like Codex's own. Cowork's data homes
and Electron profiles hold the master key, the database, refresh tokens and
OAuth client secrets, so they are taken out of that read access. A task's
workspace often sits inside a data home, and so do its skills and Codex's
shell snapshots. Only those task paths are excepted inside a private home.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from pathlib import Path

from cowork.common.paths import cowork_data_by_prefix, cowork_data_locations, cowork_home, shared_cowork_home


def private_roots(*, platform: str | None = None) -> list[Path]:
    """Every folder that holds Cowork's private state, present or not.

    Cowork's data at the names every build gives it comes from
    ``cowork_data_locations``, for ``platform``, this machine's when None. A
    sandbox profile built for a named platform (``prepare_launch``'s
    ``platform``) names that platform, so it denies the folders that
    platform keeps Cowork's data in whatever machine builds it. The sandbox
    denies a path that does not exist yet, so a home or profile another
    build creates while a task runs is denied from the start. Homes a
    developer made by hand are found by prefix (``cowork_data_by_prefix``).
    A second account's sidecar runs on its own root inside the desktop's
    shared home, which holds the other accounts' data, so the shared home
    desktop main names (``shared_cowork_home``) is private too, wherever a
    developer put it.
    """
    platform = platform or sys.platform
    shared = shared_cowork_home()
    roots = [cowork_home(), *([] if shared is None else [shared])]
    roots += [*cowork_data_locations(platform=platform), *cowork_data_by_prefix(platform=platform)]
    return list(dict.fromkeys(_real(root) for root in roots))


def private_filesystem(roots: Iterable[Path], granted: Iterable[Path], protected: Iterable[Path]) -> dict[str, str]:
    """Keep private trees read-only at traversal points and deny every ungranted child.

    Codex 0.147 denies metadata as well as contents. Tools need metadata for
    ancestors of their workspace, so denying an ancestor itself breaks Git and uv.
    Compile exceptions from trusted task paths, independently of what exists on disk.
    """
    grants = set(granted)
    if any(path != _real(path) for path in grants):
        raise ValueError("A private task directory no longer points to its recorded location")
    private = {_real(path) for path in protected}
    roots = sorted({_real(path) for path in roots})
    for path in (*roots, *private, *grants):
        # Codex parses these characters as patterns even in absolute path keys.
        if any(char in str(path) for char in '*?[]"\\'):
            raise ValueError("Codex cannot safely represent this private storage path")
    rules = {}
    for root in roots:
        if any(root.is_relative_to(store) for store in private):
            continue
        children: dict[Path, set[str]] = {}
        for grant in grants:
            if root not in grant.parents:
                continue
            for child in (grant, *grant.parents):
                if child == root:
                    break
                children.setdefault(child.parent, set()).add(child.name)
        if not children:
            rules[str(root)] = "none"
            continue
        rules[str(root)] = "read"
        for folder, names in children.items():
            rules.update(deny_other_children(folder, names))
    rules.update({str(path): "none" for path in private})
    return rules


def deny_other_children(folder: Path, names: set[str]) -> dict[str, str]:
    return {str(folder / pattern): "none" for pattern in _other_child_patterns(names)}


def _class_chars(chars: set[str]) -> str:
    # A leading hyphen is literal in the Seatbelt regex character class.
    return ("-" if "-" in chars else "") + "".join(sorted(chars - {"-"}))


def _other_child_patterns(names: set[str]) -> Iterable[str]:
    """Compile 'all children except these names' to Codex's macOS deny globs.

    A sibling name is either a proper prefix of an allowed name or differs
    at some character. The trailing double star also covers its descendants.
    At a complete allowed name the separator must remain traversable.
    """
    if any(not all(char.isprintable() and char not in '*?[]!"^\\' for char in name) for name in names):
        raise ValueError("Codex cannot safely represent this private workspace path")
    prefixes: dict[str, set[str]] = {}
    for name in sorted(names):
        for index, char in enumerate(name):
            prefixes.setdefault(name[:index], set()).add(char)
        prefixes.setdefault(name, set())
    lengths = {len(name) for name in names}
    for length in range(1, max(lengths)):
        shorter = [
            prefix for prefix in prefixes
            if len(prefix) == length and prefix not in names and prefix not in {".", ".."}
        ]
        if length in lengths or len(shorter) < 2:
            yield from shorter
        else:
            # No grant has this length, so one pattern can cover all its prefixes.
            pattern = ""
            for column in zip(*shorter):
                chars = set(column)
                if len(chars) == 1:
                    pattern += column[0]
                else:
                    pattern += f"[{_class_chars(chars)}]"
            yield pattern
    for prefix, next_chars in prefixes.items():
        if not next_chars:
            yield prefix + "?**"
        else:
            excluded = _class_chars(next_chars) + ("/" if prefix in names else "")
            yield f"{prefix}[!{excluded}]**"


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path.expanduser()))
