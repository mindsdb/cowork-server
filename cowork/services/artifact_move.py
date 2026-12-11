"""Move an artifact from Cowork Desktop to the person's Cowork Cloud (ENG-4938).

Once an artifact is published or shared it lives in the cloud: there is one
copy, the cloud's, and Desktop works on it there. The move has two halves.

**On the desktop** (``pin_for_move``, ``send_to_cloud``, ``finish_move``):
the folder is pinned and checked once, as a delete pins it
(cowork.services.artifacts._pin_for_delete, here with ``take_down=False``).
Its files are read from that pinned folder (``read_for_move``) and sent to the
cloud's import route as the signed-in person (cowork.services.cloud_proxy.
call_cloud). Only after the cloud has written the artifact and recorded its
owner is the same pinned folder removed. Its pages are never taken down: the
cloud now owns them and keeps their links. A failure before that leaves the
folder exactly as it was.

**In the cloud** (``import_moved_artifact``): the files are checked again (the
same names and caps, and content safety where it is on), the publish record is
kept only for pages this person's own publisher list confirms
(``proven_published``), and the folder is written into the person's project
with the artifact's own id. The person is recorded as its owner, the list is
told the folder is there, and the sharing each page already had is recorded as
the owner's choice, so a later publish in the cloud can't open it wider.

What moves: ``metadata.json``, ``README.md``, the generation inputs and every
content file. What stays: the publish record (rebuilt in the cloud from the
pages proven above), the local backend's log, record and state database, the
revision history (the cloud starts its own from the moved version), Python
bytecode, every link, and every dot-file at any depth (``.env`` among them).
Links and dot-files are listed for the person as left behind.
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple
from uuid import UUID

from anton.core.artifacts.internal_files import (
    HOUSEKEEPING_DIRS,
    HOUSEKEEPING_FILES,
    METADATA_FILENAME,
    PUBLISHED_FILENAME,
    README_FILENAME,
    is_bytecode_name,
)
from anton.core.artifacts.models import canonical_artifact_id

from cowork.common.paths import PinnedDir
from cowork.services.artifact_bundle import (
    BundleFile,
    CopyCaps,
    CopyRefused,
    check_name,
    read_regular,
    read_tree,
)

logger = logging.getLogger(__name__)

MOVE_CAPS = CopyCaps(files=1000, file_bytes=25 * 1024 * 1024, total_bytes=100 * 1024 * 1024)
PUBLISHED_MAX_BYTES = 1 << 20
FROM_DESKTOP_PROJECT = "From Desktop"
_WHAT = "the artifact"

# Top-level names that stay behind without being listed for the person: the
# publish record (sent on its own), the local backend's files and the revision
# history. metadata.json and README.md are housekeeping too, but they move.
_STAYS = (HOUSEKEEPING_FILES | HOUSEKEEPING_DIRS) - {METADATA_FILENAME, README_FILENAME}


class MoveBundle(NamedTuple):
    """What a move sends: the files, the publish record as it was on the
    desktop, and what stays behind that the person should hear about."""

    files: tuple[BundleFile, ...]
    published: bytes | None
    left_behind: tuple[str, ...]


def _stays(path: PurePosixPath, *, is_link: bool) -> bool | None:
    """Whether ``path`` stays behind: None when it moves, False when it stays
    unlisted, True when it stays and is listed for the person."""
    name = path.name
    if len(path.parts) == 1 and name in _STAYS:
        return False
    if is_bytecode_name(name):
        return False
    if is_link or name.startswith("."):
        return True
    return None


def read_for_move(folder: PinnedDir) -> MoveBundle:
    """The files a move sends, read below the pinned ``folder``. Raises
    CopyRefused for a hard-linked file, a file or a folder over the caps, a
    name the copy refuses, or a folder with no metadata.json."""
    left_behind: list[str] = []

    def skip(entry, path: PurePosixPath) -> bool:
        stays = _stays(path, is_link=entry.is_symlink())
        if stays:
            left_behind.append(str(path))
        return stays is not None

    files: list[BundleFile] = []
    read_tree(folder, PurePosixPath(), depth=0, caps=MOVE_CAPS, out=files, what=_WHAT, skip=skip)
    if not any(file.path == PurePosixPath(METADATA_FILENAME) for file in files):
        raise CopyRefused(f"{METADATA_FILENAME} is missing")
    published = read_regular(
        folder, PUBLISHED_FILENAME, path=PurePosixPath(PUBLISHED_FILENAME), limit=PUBLISHED_MAX_BYTES
    )
    return MoveBundle(files=tuple(files), published=published, left_behind=tuple(left_behind))


def check_moved_paths(paths: Iterable[str]) -> list[PurePosixPath]:
    """The cloud's check of the paths a move sends: the desktop's own rule,
    again, since the cloud never trusts the sender. Raises CopyRefused."""
    checked: list[PurePosixPath] = []
    for raw in paths:
        path = PurePosixPath(raw)
        if path.is_absolute() or not path.parts or str(path) != raw:
            raise CopyRefused(f"{raw} has a name the copy refuses")
        for part in path.parts:
            check_name(part, path=path)
        # Every folder on the way too, as the desktop's walk meets each one.
        for depth in range(1, len(path.parts) + 1):
            if _stays(PurePosixPath(*path.parts[:depth]), is_link=False) is not None:
                raise CopyRefused(f"{raw} doesn't move to the cloud")
        checked.append(path)
    if len(checked) > MOVE_CAPS.files:
        raise CopyRefused(f"{_WHAT} has more than {MOVE_CAPS.files} files")
    if len(set(checked)) != len(checked):
        raise CopyRefused("a file is sent twice")
    if PurePosixPath(METADATA_FILENAME) not in checked:
        raise CopyRefused(f"{METADATA_FILENAME} is missing")
    return checked


def moved_artifact_id(files: Iterable[BundleFile]) -> str:
    """The artifact's own id from its metadata.json. Raises CopyRefused."""
    metadata = next(file for file in files if file.path == PurePosixPath(METADATA_FILENAME))
    try:
        return canonical_artifact_id(str(json.loads(metadata.content)["id"]))
    except (ValueError, KeyError, TypeError):
        raise CopyRefused(f"{METADATA_FILENAME} holds no artifact id") from None


def datasource_names(files: Iterable[BundleFile]) -> list[str]:
    """The connectors the artifact's metadata names, for the person to see
    which ones the cloud must have too."""
    for file in files:
        if file.path == PurePosixPath(METADATA_FILENAME):
            try:
                declared = json.loads(file.content).get("datasources") or []
            except (ValueError, AttributeError):
                return []
            return [str(ref.get("name")) for ref in declared if isinstance(ref, dict) and ref.get("name")]
    return []


def published_entries(published: bytes | None) -> dict[str, dict[str, Any]]:
    """The publish record's page entries, or an empty map for a record that
    doesn't parse. Desktop-only fields are dropped."""
    if not published:
        return {}
    try:
        record = json.loads(published)
    except ValueError:
        return {}
    if not isinstance(record, dict):
        return {}
    entries = {}
    for key, entry in record.items():
        if isinstance(key, str) and isinstance(entry, dict):
            entries[key] = {k: v for k, v in entry.items() if k != "publisher_origin"}
    return entries


def live_link(published: bytes | None) -> str | None:
    """The link of the first page still live, for the person to see it stays."""
    for entry in published_entries(published).values():
        if entry.get("published") is not False and isinstance(entry.get("url"), str) and entry["url"]:
            return entry["url"]
    return None


def proven_published(
    entries: dict[str, dict[str, Any]], listed: Iterable[Any]
) -> dict[str, dict[str, Any]]:
    """The entries whose page this person's own publisher list confirms: the
    same page id at the same link, as ``publish._verify_desktop_publication``
    confirms a share. Any other entry is dropped, so the cloud never sends a
    page id that isn't the person's."""
    pages = {
        (page.get("report_id"), page.get("view_url"))
        for page in listed
        if isinstance(page, dict)
    }
    kept = {}
    for key, entry in entries.items():
        report_id = entry.get("report_id")
        if not isinstance(report_id, str) or not report_id:
            continue
        if (report_id, entry.get("url")) in pages:
            kept[key] = entry
        else:
            logger.warning(
                "A moved artifact's page isn't in the person's publisher list, so it isn't kept",
                extra={"event": "artifact_move_page_unproven"},
            )
    return kept


def guess_content_type(path: PurePosixPath) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


# ── the desktop's half ───────────────────────────────────────────────────────


@dataclass
class PinnedMove:
    """An artifact folder pinned for a move, and what was read from it."""

    pinned: Any  # cowork.services.artifacts._PinnedDelete
    bundle: MoveBundle


async def pin_for_move(*, source, folder_name: str, artifact_id: str, scope) -> PinnedMove:
    """Pin ``folder_name`` below ``source``, check it holds ``artifact_id``,
    and read what a move sends from the same pinned folder. The caller must
    end with ``finish_move``, which closes the descriptors."""
    from cowork.db.units import run_efs
    from cowork.services.artifacts import _pin_for_delete

    def pin() -> PinnedMove:
        pinned = _pin_for_delete(
            source=source,
            folder_name=folder_name,
            expected_artifact_id=artifact_id,
            api_key="",
            publish_url="",
            scope=scope,
            take_down=False,
        )
        try:
            return PinnedMove(pinned=pinned, bundle=read_for_move(pinned.folder))
        except BaseException:
            pinned.descriptors.close()
            raise

    return await run_efs(pin, scope=scope)


async def finish_move(move: PinnedMove, *, remove: bool, scope) -> None:
    """Remove the pinned folder when ``remove``, after checking it is still
    the one pinned; close the descriptors either way."""
    from cowork.db.units import run_efs
    from cowork.services.artifacts import _finish_delete

    await run_efs(partial(_finish_delete, pinned=move.pinned, remove=remove), scope=scope, deadline=False)


async def from_desktop_project_id() -> str:
    """The person's cloud project for moved artifacts: the one named
    FROM_DESKTOP_PROJECT, made through the cloud's own project route when
    there is none."""
    from cowork.services.cloud_proxy import CloudRefused, call_cloud

    listed = await call_cloud("GET", "projects/")
    if listed.status_code != 200:
        raise CloudRefused(502, "cloud_unreachable", "Your cloud projects couldn't be read.")
    for project in listed.json():
        label = (project.get("display_name") or project.get("name") or "").strip().casefold()
        if label == FROM_DESKTOP_PROJECT.casefold():
            return str(project["id"])
    made = await call_cloud("POST", "projects/", json={"name": FROM_DESKTOP_PROJECT})
    if made.status_code not in (200, 201):
        raise CloudRefused(502, "cloud_unreachable", "A cloud project for this artifact couldn't be made.")
    return str(made.json()["id"])


async def send_to_cloud(bundle: MoveBundle, *, cloud_project_id: str, slug: str) -> dict[str, Any]:
    """Send ``bundle`` to the cloud's import route; the cloud's answer, or
    CloudRefused with the cloud's own code and message."""
    from cowork.services.cloud_proxy import CloudRefused, call_cloud

    files = [("files", (file.path.name, file.content, guess_content_type(file.path))) for file in bundle.files]
    if bundle.published is not None:
        files.append(("published", (PUBLISHED_FILENAME, bundle.published, "application/json")))
    answer = await call_cloud(
        "POST",
        "artifacts/import",
        data={
            "project_id": cloud_project_id,
            "slug": slug,
            "paths": json.dumps([str(file.path) for file in bundle.files]),
        },
        files=files,
        timeout=300.0,
    )
    if answer.status_code in (200, 201):
        return answer.json()
    try:
        detail = answer.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, dict) and detail.get("code"):
        raise CloudRefused(answer.status_code, str(detail["code"]), str(detail.get("message") or ""))
    raise CloudRefused(
        answer.status_code if 400 <= answer.status_code < 500 else 502,
        "cloud_refused_move",
        detail if isinstance(detail, str) else "The cloud didn't take the artifact.",
    )


# ── the cloud's half ─────────────────────────────────────────────────────────


class ImportConflict(Exception):
    """The project already holds this artifact, or another writer claimed it first."""


def write_moved_artifact(project_dir: Path, *, slug: str, files: Iterable[BundleFile], published: bytes | None) -> str:
    """Write the moved artifact into ``project_dir``'s shared root with no-follow
    opens, under ``slug`` or, when that name is taken, ``slug`` with a short
    suffix; the folder's name. A failed write removes the new folder."""
    import secrets as _secrets

    from cowork.code_sandbox import refuse_a_linked_project
    from cowork.common.paths import dir_mkdir, dir_rmtree, makedirs_below_nofollow, open_pinned_child, opened_subdir_nofollow
    from cowork.services.artifact_bundle import write_file
    from cowork.services.artifact_roots import _ARTIFACTS_SUBPATH, project_artifacts_base

    refuse_a_linked_project(project_dir)
    makedirs_below_nofollow(project_dir, target=project_artifacts_base(str(project_dir)))
    with opened_subdir_nofollow(project_dir, *_ARTIFACTS_SUBPATH) as root:
        name = slug
        for _attempt in range(5):
            try:
                dir_mkdir(root, name)
                break
            except FileExistsError:
                name = f"{slug}-{_secrets.token_hex(2)}"
        else:
            raise ImportConflict("No free folder name for the moved artifact")
        try:
            folder = open_pinned_child(root, name)
            try:
                for file in files:
                    write_file(folder, file)
                if published is not None:
                    write_file(folder, BundleFile(PurePosixPath(PUBLISHED_FILENAME), published))
            finally:
                folder.close()
        except BaseException:
            dir_rmtree(root, name)
            raise
    return name


def remove_moved_artifact(project_dir: Path, slug: str) -> None:
    from cowork.common.paths import dir_rmtree, opened_subdir_nofollow
    from cowork.services.artifact_roots import _ARTIFACTS_SUBPATH

    with opened_subdir_nofollow(project_dir, *_ARTIFACTS_SUBPATH) as root:
        dir_rmtree(root, slug)


def project_holds_artifact(session, *, project_id: UUID, artifact_id: str) -> bool:
    """Whether any root of the person's project already holds ``artifact_id``."""
    from cowork.services.artifact_identity import artifact_folders_holding
    from cowork.services.artifact_roots import artifacts_sources_for_project

    sources = artifacts_sources_for_project(session, project_id, include_other_members=True)
    return bool(artifact_folders_holding(sources, artifact_id=artifact_id))


async def list_own_pages(scope) -> list[Any]:
    """This person's pages in the cloud's publisher, read with a publish key
    minted for them alone and revoked afterwards."""
    from anton.publisher import list_published

    from cowork.services.artifact_autopublish import _active_workspace_id, _publish_url
    from cowork.services.artifact_publish_key import PublishKey
    from cowork.common.minds_tls import publisher_request_ssl_verify

    key = PublishKey(str(scope.user_id), str(scope.org_id), min_ttl_s=120.0, workspace_id=_active_workspace_id(scope))
    try:
        api_key = await key.get()
        if not api_key:
            raise RuntimeError("No publish key")
        pages = await asyncio.to_thread(
            list_published, api_key=api_key, publish_url=_publish_url(scope), ssl_verify=publisher_request_ssl_verify()
        )
        return pages if isinstance(pages, list) else []
    finally:
        await key.revoke()


def record_moved_sharing(*, folder: Path, entries: dict[str, dict[str, Any]], project_id: str, scope) -> None:
    """Record the sharing each kept page already has as its owner's choice
    (cowork.services.artifact_owner_choice), so a later publish in the cloud
    that isn't the owner's own save can't open it wider than it was on the
    desktop. Best-effort: a failure is logged, and the artifact keeps no
    record, as one the owner never saved in the cloud keeps none."""
    from cowork.services.artifact_owner_choice import OwnerChoice, record_owner_choice
    from cowork.models.artifact_owner_choice import AccessMode
    from cowork.services.publish import _authorization_key, _rule_key

    try:
        canonical_key = _authorization_key(folder, folder.parent, project_id, scope)
        for entry in entries.values():
            record_owner_choice(
                key=_rule_key(canonical_key, entry),
                choice=OwnerChoice(
                    access_mode=AccessMode(entry.get("mode") or AccessMode.PUBLIC),
                    published=entry.get("published") is not False,
                ),
                scope=scope,
            )
    except Exception:
        logger.warning(
            "Could not record a moved artifact's sharing as its owner's choice",
            exc_info=True,
            extra={"event": "artifact_move_choice_unrecorded"},
        )
