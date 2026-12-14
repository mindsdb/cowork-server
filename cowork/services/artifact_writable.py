"""Which existing artifacts a cloud turn's pod may write.

scratchpad-controller mounts the shared artifacts root read-only and each
slug of this list writable over it. kubelet follows a link in a subPath, so
only real folders are listed: a link named for a slug the user owns would
otherwise mount another member's artifact writable.
"""
from __future__ import annotations

import stat
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from cowork.common.paths import dir_lstat, dir_scandir, opened_subdir_nofollow
from cowork.db.scoped import TenantScope
from cowork.db.units import run_db, run_efs
from cowork.services.artifact_identity import is_listable_folder_name
from cowork.services.artifact_ownership import artifact_root_for_base, resolve_artifact_owners
from cowork.services.artifact_roots import _ARTIFACTS_SUBPATH


def artifact_folder_times(project_path: Path) -> list[tuple[str, int]]:
    """(slug, mtime in ns) of each real folder directly in the project's
    shared root, newest first. Links, files, dot names, names a row can't
    store (a lone surrogate would fail the owner query for every slug) and
    entries that can't be stat'ed are left out. Raises OSError when the root itself can't
    be opened, a link in its place included."""
    try:
        with opened_subdir_nofollow(project_path, *_ARTIFACTS_SUBPATH) as root:
            with dir_scandir(root) as entries:
                names = [entry.name for entry in entries]
            folders: list[tuple[str, int]] = []
            for name in names:
                if not is_listable_folder_name(name):
                    continue
                try:
                    found = dir_lstat(root, name)
                except OSError:
                    continue
                if stat.S_ISDIR(found.st_mode):
                    folders.append((name, found.st_mtime_ns))
    except FileNotFoundError:
        return []
    folders.sort(key=lambda folder: (-folder[1], folder[0]))
    return folders


def read_writable_artifacts(
    session, *, project_id, artifacts_base: Path, slugs: Sequence[str], user_id: str | None,
) -> list[str]:
    """The ``slugs``, in their order, whose recorded owner is ``user_id``. An
    artifact without a recorded owner is nobody's to write. Empty outside
    org mode and without a user. Read-only."""
    scope = getattr(session, "scope", None)
    if scope is None or not scope.org_mode or not user_id or not project_id or not slugs:
        return []
    source = artifact_root_for_base(session, project_id, artifacts_base)
    if source is None:
        return []
    owners = resolve_artifact_owners(session, source, slugs)
    mine = str(user_id)
    return [
        slug for slug in slugs
        if owners[slug].state == "recorded" and str(owners[slug].owner_user_id) == mine
    ]


async def writable_artifacts_for_turn(
    *, scope: TenantScope, project_path: Path | None, project_id: str | None, artifacts_base: Path,
) -> list[str]:
    """A cloud turn's ``writable_artifacts``: the turn user's own artifacts,
    newest first. Raises when a read fails; the caller then sends none."""
    if not scope.org_mode or not scope.user_id or project_path is None or not project_id:
        return []
    folders = await run_efs(partial(artifact_folder_times, Path(project_path)), scope=scope, deadline=False)
    if not folders:
        return []
    return await run_db(
        partial(
            read_writable_artifacts, project_id=project_id, artifacts_base=artifacts_base,
            slugs=[slug for slug, _mtime in folders], user_id=scope.user_id,
        ),
        scope=scope,
    )
