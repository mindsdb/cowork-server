"""Where Cowork keeps its own state, and which of it a Code Mode task may not read.

A task's sandbox reads the whole disk, like Codex's own. Cowork's data homes
and Electron profiles hold the master key, the database, refresh tokens and
OAuth client secrets, so they are taken out of that read access. A task's
workspace often sits inside a data home, and so do its skills and Codex's
shell snapshots. Only those task paths are excepted inside a private home.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable
from itertools import batched
from pathlib import Path

from cowork.common.paths import cowork_data_by_prefix, cowork_data_locations, cowork_home, shared_cowork_home


# Preserve the original deny patterns for projects at or below the former repository limit.
_LEGACY_PROJECT_SIZE = 24
# Leave room for the absolute path and anchors in each macOS sandbox regex.
_CACHE_ALTERNATIVES_BUDGET = 512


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

    Codex denies metadata as well as contents. Tools need metadata for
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
            rules.update(_deny_tree(root))
            continue
        rules[str(root)] = "read"
        for folder, names in children.items():
            rules.update(deny_other_children(folder, names))
    for path in private:
        rules.update(_deny_tree(path))
    return rules


def _deny_tree(path: Path) -> dict[str, str]:
    """Deny a path and everything under it, even to a command approved for more access.

    An approved request can name a file under a denied folder, and Codex lets
    the more specific path win. Codex 0.154 enforces glob denies for both reads and writes.
    """
    return {str(path): "none", str(path / "**"): "none"}


def deny_other_children(folder: Path, names: set[str]) -> dict[str, str]:
    cache_keys = len(names) > 2 and all(re.fullmatch(r"[0-9a-f]{24}", name) for name in names)
    large_cache = cache_keys and len(names) > _LEGACY_PROJECT_SIZE
    patterns = _other_child_patterns(names, large_cache=large_cache)
    if cache_keys:
        patterns = _cache_patterns(patterns, large_cache=large_cache)
    return {str(folder / pattern): "none" for pattern in patterns}


def _bounded_cache_batches(stems: Iterable[str]) -> Iterable[list[str]]:
    batch = []
    size = 0
    for stem in stems:
        # Codex expands a single-character wildcard into a non-separator character class.
        width = len(stem) + 3 * stem.count("?")
        if batch and size + width > _CACHE_ALTERNATIVES_BUDGET:
            yield batch
            batch = []
            size = 0
        batch.append(stem)
        size += width + 1  # Include the comma before the next alternative.
    if batch:
        yield batch


def _cache_patterns(patterns: Iterable[str], *, large_cache: bool = False) -> Iterable[str]:
    """Keep large repository caches within macOS's command argument limit.

    Codex 0.154 emits ancestor rules for every glob. Batch the many hash
    prefix mismatches, leaving the recursive suffix outside the alternatives.
    Keep exact names and length checks separate.
    """
    mismatches = []
    for pattern in patterns:
        if pattern.endswith("]**"):
            mismatches.append(pattern[:-2])
        else:
            yield pattern
    stems = sorted(mismatches)
    groups = _bounded_cache_batches(stems) if large_cache else batched(stems, 12)
    for group in groups:
        prefix = "{" + ",".join(group) + "}" if len(group) > 1 else group[0]
        yield prefix + "**"


def _class_chars(chars: set[str]) -> str:
    # A leading hyphen is literal in the Seatbelt regex character class.
    return ("-" if "-" in chars else "") + "".join(sorted(chars - {"-"}))


def _column_pattern(columns: list[set[str]]) -> str:
    return "".join(
        next(iter(chars)) if len(chars) == 1 else f"[{_class_chars(chars)}]"
        for chars in columns
    )


def _other_child_patterns(names: set[str], *, large_cache: bool = False) -> Iterable[str]:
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
        if large_cache:
            # Every cache key has the same width, so every shorter child is private.
            yield "?" * length
            continue
        shorter = [
            prefix for prefix in prefixes
            if len(prefix) == length and prefix not in names and prefix not in {".", ".."}
        ]
        if length in lengths or len(shorter) < 2:
            yield from shorter
        else:
            # No grant has this length, so one pattern can cover all its prefixes.
            yield _column_pattern([set(column) for column in zip(*shorter)])

    # A separate mismatch rule at every prefix of every cache key can make
    # the Seatbelt profile too large to launch a command. Share a rule among
    # equal-length prefixes with the same allowed continuations.
    by_length: dict[int, dict[str, list[str]]] = {}
    for prefix, next_chars in prefixes.items():
        excluded = _class_chars(next_chars) + ("/" if prefix in names else "")
        tail = f"[!{excluded}]**" if next_chars else "?**"
        if len(names) <= _LEGACY_PROJECT_SIZE:
            # Keep the recorded rules for the previously supported project sizes.
            yield prefix + tail
        else:
            by_length.setdefault(len(prefix), {}).setdefault(tail, []).append(prefix)
    for length, groups in by_length.items():
        for tail, group in groups.items():
            if large_cache and tail == "?**":
                # Every overlength child is also private. The extra '?' requires a non-separator.
                yield "?" * (length + 1) + "**"
                continue
            if len(group) == 1:
                yield group[0] + tail
                continue
            columns = [set(column) for column in zip(*group)]
            competing = [
                prefix for other_tail, other_group in groups.items() if other_tail != tail for prefix in other_group
            ]
            # An unknown prefix is already denied at its first mismatch. Once all selected prefixes with
            # different continuations are ruled out, '?' can stand for each remaining character.
            used = 0
            while used < length and (competing or not large_cache):
                competing = [prefix for prefix in competing if prefix[used] in columns[used]]
                used += 1
            stem = _column_pattern(columns[:used]) + "?" * (length - used)
            if competing:
                yield from (prefix + tail for prefix in group)
            else:
                yield stem + tail


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path.expanduser()))
