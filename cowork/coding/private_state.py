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
from pathlib import Path

from cowork.common.paths import cowork_data_by_prefix, cowork_data_locations, cowork_home, shared_cowork_home


# The limits below are macOS's own. None is documented, and each was measured with sandbox-exec on macOS 27.3.
# Past any of them the sandbox doesn't start, so the agent can't run one command. The cases in
# tests/test_coding_private_state.py run the largest profiles through the bundled Codex.

# The longest regex a rule may hold is 1,022 characters. Keep room for its anchors.
_PATTERN_CHARS = 1000
# macOS compiles every regex of a profile into one object of at most 65,535 bytes, whatever rules hold them. Past this
# estimate, which 37 Build worktrees reach, folders of random IDs get the shorter check. The rest is room for Codex's
# own regexes: with exact rules, a profile of 42 Build worktrees started and one of 45 didn't.
_COMPILED_BYTES = 61_000
# What one character of a granted name adds to that object, for the names that differ at it and for the name that
# ends before it.
_MISMATCH_BYTES = 11
_SHORTER_BYTES = 6
# A run of one-character wildcards for each shorter length fails with "too many levels of backtracking" at 40 lengths.
_WILDCARD_WIDTH = 36
# Factory's worktree keys, repository caches and resource IDs. Each is a digest or a random ID, so two that Cowork
# makes share this many first characters only by a collision.
_RANDOM_ID = re.compile(r"(bw_)?[0-9a-f]{24,}")
_RANDOM_ID_HEAD = 20
# Stems share their first characters in groups of these sizes. sandbox-exec crashes past about ten nested groups.
_STEM_GROUPS = (4, 16)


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
    folders: dict[Path, set[str]] = {}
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
        folders.update(children)
    shorten = sum(map(_compiled_bytes, folders.values())) > _COMPILED_BYTES
    for folder, names in folders.items():
        rules.update(deny_other_children(folder, names, shorten_ids=shorten))
    for path in private:
        rules.update(_deny_tree(path))
    return rules


def _deny_tree(path: Path) -> dict[str, str]:
    """Deny a path and everything under it, even to a command approved for more access.

    An approved request can name a file under a denied folder, and Codex lets
    the more specific path win. Codex 0.154 enforces glob denies for both reads and writes.
    """
    return {str(path): "none", str(path / "**"): "none"}


def deny_other_children(folder: Path, names: set[str], *, shorten_ids: bool = False) -> dict[str, str]:
    """Deny every child of ``folder`` except ``names``, with everything under it, in Codex's macOS deny globs.

    A sibling's name either differs from a granted name at some character, goes on past its end, or ends before it.
    With ``shorten_ids``, a folder of random IDs checks only the first characters and the last two of each. A sibling
    that differs from a granted ID, or ends, in its first characters or its last two is still denied. One that does so
    in between can be read. Cowork makes such a name only by a collision, and nothing here makes it writable.
    """
    if any(not all(char.isprintable() and char not in '*?[]!"^\\' for char in name) for name in names):
        raise ValueError("Codex cannot safely represent this private workspace path")
    room = _PATTERN_CHARS - _regex_width(f"{folder}/")
    shorten = shorten_ids and _one_width(names) and all(_RANDOM_ID.fullmatch(name) for name in names)
    longest = max(map(len, names))
    prefixes = _prefixes(names)

    def checked(prefix: str) -> bool:
        return not shorten or len(prefix) < _RANDOM_ID_HEAD or len(prefix) >= longest - 2

    # Keep the recursive suffix outside the braces. Inside a group, macOS matches names a class excludes.
    mismatches = [
        (prefix, f"[!{_class_chars(following)}{'/' if prefix in names else ''}]" if following else "?")
        for prefix, following in prefixes.items() if checked(prefix)
    ]
    patterns = [pattern + "**" for pattern in _pack(mismatches, room - 2)]
    if _shorter_by_length(names):
        # No granted name is shorter, so every shorter child is private.
        patterns += ["?" * length for length in range(1, longest)]
    else:
        shorter = [
            prefix for prefix in prefixes
            if prefix and prefix not in names and prefix not in {".", ".."} and checked(prefix)
        ]
        # macOS matches bytes, so a class can't stand for a character outside ASCII. Name those paths whole.
        patterns += [_literal(prefix) for prefix in shorter if not prefix[-1].isascii()]
        stems = [(prefix[:-1], _literal(prefix[-1])) for prefix in shorter if prefix[-1].isascii()]
        patterns += [_as_glob(pattern) for pattern in _pack(stems, room - 2)]
    return {str(folder / pattern): "none" for pattern in patterns}


def _prefixes(names: set[str]) -> dict[str, set[str]]:
    """Each prefix of the names, whole names included, with the characters that may follow it."""
    prefixes: dict[str, set[str]] = {}
    for name in sorted(names):
        for index, char in enumerate(name):
            prefixes.setdefault(name[:index], set()).add(char)
        prefixes.setdefault(name, set())
    return prefixes


def _one_width(names: set[str]) -> bool:
    return len({len(name) for name in names}) == 1


def _shorter_by_length(names: set[str]) -> bool:
    """Whether one wildcard rule per shorter length can stand for every shorter name."""
    return (
        len(names) > 1 and _one_width(names) and max(map(len, names)) <= _WILDCARD_WIDTH
        and all(name.isascii() for name in names)
    )


def _compiled_bytes(names: set[str]) -> int:
    """About how much of macOS's regex object the exact rules for one folder take."""
    return len(_prefixes(names)) * (_MISMATCH_BYTES + (0 if _shorter_by_length(names) else _SHORTER_BYTES))


def _pack(stems: Iterable[tuple[str, str]], room: int) -> Iterable[str]:
    """Join (prefix, ending) stems into as few brace patterns as ``room`` allows.

    Codex adds a rule per ancestor folder to every pattern, so many short patterns pass macOS's command argument limit.
    """
    terms = list(stems)
    for size in _STEM_GROUPS:
        groups: dict[str, list[str]] = {}
        for prefix, ending in terms:
            cut = len(prefix) // size * size
            groups.setdefault(prefix[:cut], []).append(_literal(prefix[cut:]) + ending)
        terms = [
            (prefix, joined) for prefix, endings in groups.items()
            for joined in _alternatives(endings, room - _regex_width(_literal(prefix)))
        ]
    return _alternatives([_literal(prefix) + ending for prefix, ending in terms], room)


def _alternatives(items: Iterable[str], room: int) -> Iterable[str]:
    batch: list[str] = []
    size = 2  # The braces.
    for item in items:
        width = _regex_width(item) + 1  # The comma.
        if batch and size + width > room:
            yield _braced(batch)
            batch, size = [], 2
        batch.append(item)
        size += width
    if batch:
        yield _braced(batch)


def _braced(items: list[str]) -> str:
    return items[0] if len(items) == 1 else "{" + ",".join(items) + "}"


def _regex_width(glob: str) -> int:
    """How many bytes the glob takes once Codex writes it as a regex: ``?`` becomes ``[^/]``, and marks get escaped."""
    return len(glob.encode()) + 3 * glob.count("?") + len(re.findall(r"[-.+()|$#&~]", glob))


def _literal(text: str) -> str:
    # Codex reads these as alternation, so each goes in a class of its own.
    return "".join(f"[{char}]" if char in "{}," else char for char in text)


def _as_glob(pattern: str) -> str:
    """Codex takes a path as a glob only when it holds one of ``*?[]``. It would read bare braces as a file's name and
    deny nothing, so put one character in a class."""
    if any(char in pattern for char in "*?["):
        return pattern
    index = next(index for index, char in enumerate(pattern) if char.isascii() and char not in "{},")
    return f"{pattern[:index]}[{pattern[index]}]{pattern[index + 1:]}"


def _class_chars(chars: set[str]) -> str:
    # A leading hyphen is literal in the Seatbelt regex character class.
    return ("-" if "-" in chars else "") + "".join(sorted(chars - {"-"}))


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path.expanduser()))
