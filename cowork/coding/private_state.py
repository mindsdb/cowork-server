"""Where Cowork keeps its own state, and which of it a Code Mode task may not read.

A task's sandbox reads the whole disk, like Codex's own. Cowork's data homes
and Electron profiles hold the master key, the database, refresh tokens and
OAuth client secrets, so they are taken out of that read access. A task's
workspace often sits inside a data home, and so do its skills and Codex's
shell snapshots, so a home that holds a granted folder is denied entry by
entry around it.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from cowork.common.paths import cowork_home

# Every build kind's data home (cowork's channels.ts), and the folder the
# installer stages server credentials in for one account.
_DATA_HOMES = (".cowork", ".cowork-dev", ".cowork-preview", ".cowork-stable", ".cowork-provision")
# Electron's user data for every build kind. prod's is frozen to `anton`.
_ELECTRON_PROFILES = (
    "anton", "cowork", "MindsHub Cowork", "MindsHub Cowork (Dev)",
    "MindsHub Cowork (Preview)", "MindsHub Cowork (Staging)",
)
# Where a pkg installed with nobody signed in stages server credentials for every account.
_SYSTEM_PROVISION = Path("/Library/Application Support/MindsHub Cowork/.provision")
# Files a home gains while a task runs. Entries are listed when the task's
# runtime starts, so a file created later is denied only if it is named here.
_LATE_FILES = (
    ".env", ".master_key", "refresh-token.dat", "active-account.json",
    "cowork.db", "cowork.db-wal", "cowork.db-shm", "cowork.db-journal",
)


def private_roots() -> list[Path]:
    """Every folder that holds Cowork's private state, present or not.

    The sandbox denies a path that does not exist yet, so a home or profile
    another build creates while a task runs is denied from the start. Homes a
    developer made by hand are found by prefix.
    """
    user = Path.home()
    support = user / "Library" / "Application Support"
    # ~/.anton/.env holds the CLI's provider keys.
    roots = [cowork_home(), user / ".anton", _SYSTEM_PROVISION]
    roots += [user / name for name in _DATA_HOMES]
    roots += [support / name for name in _ELECTRON_PROFILES]
    roots += sorted(user.glob(".cowork*"))
    roots += sorted(support.glob("MindsHub Cowork*")) if support.is_dir() else []
    return list(dict.fromkeys(_real(root) for root in roots))


def denied_paths(roots: Iterable[Path], granted: Iterable[Path]) -> list[Path]:
    """The paths to deny so that nothing under ``roots`` is read except ``granted``.

    A root that holds no granted folder is denied whole. Denying a folder
    also hides the metadata of everything below it, and tools fail to resolve
    a path under a hidden parent, so a root that holds a granted folder stays
    listable and each entry beside the way to the grant is denied instead.
    """
    grants = [_real(path) for path in granted]
    denied: list[Path] = []
    for root in dict.fromkeys(_real(root) for root in roots):
        # A granted folder that holds the root, such as a task in the user's home
        # folder, does not open it: the more specific denial still holds inside.
        if any(_within(grant, root) for grant in grants):
            _deny_around(root, grants, denied, late=_LATE_FILES)
        else:
            denied.append(root)
    return denied


def _deny_around(folder: Path, grants: list[Path], denied: list[Path], late: tuple[str, ...] = ()) -> None:
    if any(_within(folder, grant) for grant in grants):
        return
    try:
        entries = sorted(entry.name for entry in os.scandir(folder))
    except OSError:
        # Unlistable or gone: nothing inside can be granted around, so deny it all.
        denied.append(folder)
        return
    for name in dict.fromkeys([*entries, *late]):
        entry = folder / name
        if any(_within(grant, entry) and grant != entry for grant in grants):
            _deny_around(entry, grants, denied)
        elif not any(_within(entry, grant) for grant in grants):
            denied.append(entry)


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _real(path: Path) -> Path:
    # The sandbox matches resolved paths, and /var and /tmp are links on macOS.
    return Path(os.path.realpath(path.expanduser()))
