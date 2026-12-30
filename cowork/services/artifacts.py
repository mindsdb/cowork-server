"""Artifacts service — filesystem operations for agent-produced outputs.

Each artifact is a folder under `<project>/.anton/artifacts/<slug>/`
containing a `metadata.json` and user files. This module handles
listing, resolving paths, and managing preview mounts.

Ported from cowork/server/routes/artifacts.py with projects_store
replaced by the DB-backed project service.
"""
from __future__ import annotations

import asyncio
import errno
import heapq
import json
import logging
import mimetypes
import os
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from urllib.parse import quote

from cowork.desktop_sandbox import build_seatbelt_sandbox
from cowork.code_sandbox import backends_off_message, build_cell_sandbox, code_sandbox_on
from cowork.docs.store import DOC_HTML, is_doc_folder, is_doc_primary
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_child_stat,
    dir_open,
    dir_rmtree,
    dir_scandir,
    dir_stat,
    dir_unlink,
    is_child_name,
    open_pinned_child,
    opened_subdir_nofollow,
    pinned_dir,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.services.connectors.sealed_vault import SealedRecordError
from cowork.db.personal_resources import PersonalResource
from cowork.models.artifact_owner_choice import AccessMode
from cowork.schemas.artifact_access import ArtifactAccessView, ArtifactStatusView
from cowork.schemas.artifact_card import ArtifactCard
from cowork.services.artifact_metadata import ArtifactMetadata, is_widget, lenient_text, shows_inline
from anton.core.artifacts.internal_files import (
    NON_CONTENT_NAMES,
    PUBLISHED_FILENAME,
    REVISIONS_DIRNAME,
    is_bytecode_name,
)
from anton.core.artifacts.store import iter_content_files
from cowork.services.artifact_revisions import INLINE_PAGE_FILES

if TYPE_CHECKING:
    from cowork.db.scoped import ScopedSession, TenantScope
    from cowork.services.artifact_roots import ProjectRow
    from cowork.services.adopted_preview import PreviewSnapshot

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProjectArtifacts:
    """One project's artifacts root plus the identity the client sees.

    Callers resolve this (see services.artifact_roots) and hand it in; the
    service never discovers roots on its own, because discovery cannot tell
    which tenant is asking.
    """

    base: Path
    project_id: str | None
    project_name: str
    # When present, ``base`` is reopened from this server-owned directory one
    # component at a time.  The relative components are agent-writable in org
    # mode, so each open uses O_NOFOLLOW; carrying the anchor separately avoids
    # resolving a symlink before the identity service has a chance to refuse it.
    # Optional defaults preserve callers which construct an explicit local root.
    trusted_anchor: Path | None = None
    root_parts: tuple[str, ...] = ()
    # True only for a desktop project pointed at a folder the user chose. The
    # filesystem scan cannot find those, and their folder basename is not their
    # project name, so a serve URL has to be built from this source rather than
    # rediscovered. Never set for a scanned or an explicitly constructed root.
    external: bool = False


def _org_mode() -> bool:
    """True on the multi-tenant deployment.

    In org mode, artifact files live on shared EFS and are written by any
    org's agent. Executing them, or handing them to the desktop's file
    manager, would run untrusted code inside cowork-server. `noexec` on the
    mount does not stop this: it blocks `./script`, not `python script.py`.

    The same predicate also gates what a card may carry: there is no in-app
    server to serve a live artifact from, and the desktop-only publish
    credentials (`accessPassword`/`accessEmails`) must not reach a client that
    shares its artifacts root with other members of the org.
    """
    return get_app_settings().tenancy_mode == "org"


_NO_EXEC_DETAIL = (
    "Live artifact backends are not available on this deployment. "
    "Open the published version instead."
)


_SHARED_PROJECT_BACKEND_DETAIL = (
    "Live previews of apps with a backend are off on this deployment: projects "
    "are shared while each person's connections are their own, and one shared "
    "preview can't keep two people's connections apart."
)


class BackendPreviewRefused(RuntimeError):
    """Raised by `mount_preview` instead of previewing an artifact's live
    backend where one backend would serve several people's connections
    (`_backends_cross_people`), and under the code sandbox, which runs no
    backend (`code_sandbox_on`). The /artifacts/preview-mount route answers
    it with 409 and its message."""


class ExecutionRefused(RuntimeError):
    """Raised instead of running something, because `_org_mode()` is true.

    A distinct type, not a bare RuntimeError, so callers can tell a deployment
    policy apart from a genuine failure. The /artifacts/reveal endpoint maps
    this to 403; any other RuntimeError out of `reveal_in_file_manager` (a
    broken `open`, a platform call that blew up) still has to read as a 500,
    or a real fault would be reported to the client as "not available on this
    deployment" and never looked at again. Subclasses RuntimeError so existing
    `except RuntimeError` callers keep catching the refusal.
    """


# In-memory registry: random token → parent dir of an artifact.
# Used for both static (HTML asset) and proxy (fullstack backend) mounts;
# `kind` field on the preview-mount response payload discriminates.
_PREVIEW_MOUNTS: dict[str, Path] = {}
_ADOPTED_SNAPSHOTS: dict[str, PreviewSnapshot] = {}


def adopted_backend_port(token: str, folder: Path) -> int | None:
    snapshot = _ADOPTED_SNAPSHOTS[token]
    project = snapshot.selection.source.trusted_anchor
    entry = _LAUNCHED_BACKENDS.get(str(project), {}).get(folder.name, {})
    process = LaunchedBackend.from_entry(entry)
    original = entry.get("preview_snapshot")
    if (original is not None and process.live and original.matches(snapshot)):
        return process.port
    return None


def _register_preview(folder: Path, snapshot: PreviewSnapshot | None) -> str:
    """Mount ``folder`` and return its token, the same one while it stays
    mounted. Looking it up and registering it is one step without an await, so
    two mounts at once get one token."""
    token = next((known for known, mounted in _PREVIEW_MOUNTS.items() if mounted == folder), None)
    if token is None:
        token = secrets.token_hex(16)
    if snapshot is not None:
        if len(_ADOPTED_SNAPSHOTS) >= 16:
            oldest = next(iter(_ADOPTED_SNAPSHOTS))
            _PREVIEW_MOUNTS.pop(oldest, None)
            del _ADOPTED_SNAPSHOTS[oldest]
        _ADOPTED_SNAPSHOTS[token] = snapshot
    _PREVIEW_MOUNTS[token] = folder
    return token


# Launched-by-cowork-server backend tracking, keyed by project root, then by
# artifact slug inside it: anton's launcher keys the dict it is handed by slug
# and reaps the previous entry under the same slug, so one dict per project
# root keeps two partitions' same-slug artifacts from replacing each other.
# Entry shape matches anton's launcher: {"proc", "port", "pid", "log_path"},
# read here as a LaunchedBackend. Used to avoid double-launching, to check
# the proxy's port and to reap on shutdown.
_LAUNCHED_BACKENDS: dict[str, dict[str, dict]] = {}

# Per-(project root, slug) mutex so two parallel `preview-mount` requests
# (React StrictMode double-effects, a double-click) can't both decide the port
# is dead and spawn two backends side by side.
_BACKEND_LAUNCH_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}


@dataclass(frozen=True)
class LaunchedBackend:
    """One `_LAUNCHED_BACKENDS` entry, as this module reads it. anton's
    launcher writes the entry, a dict, so the registry keeps dicts."""

    proc: asyncio.subprocess.Process | None
    port: int | None

    @classmethod
    def from_entry(cls, entry: dict) -> LaunchedBackend:
        return cls(proc=entry.get("proc"), port=entry.get("port"))

    @property
    def live(self) -> bool:
        return self.proc is not None and self.proc.returncode is None


class BackendStatus(NamedTuple):
    """What `_ensure_backend_running` reports for an artifact's backend."""

    # Whether the backend answers.
    running: bool
    # "already_running" or "launched" when it runs; otherwise why it doesn't.
    detail: str
    # The port it answers on, which a fresh launch can change; 0 when it
    # doesn't run.
    port: int


# ─── Type / kind mapping ──────────────────────────────────────────

ARTIFACT_TYPES = {
    "html-app", "document", "dataset", "image", "mixed",
    "fullstack-stateless-app", "fullstack-stateful-app",
}

KIND_BY_TYPE = {
    "html-app": "Dashboard",
    "document": "Document",
    "dataset": "Data",
    "image": "Image",
    "mixed": "Bundle",
    "fullstack-stateless-app": "App",
    "fullstack-stateful-app": "App",
}

KIND_BY_EXT = {
    ".html": "Dashboard", ".md": "Document", ".txt": "Document",
    ".pdf": "Document", ".csv": "Data", ".json": "Data",
    ".png": "Image", ".jpg": "Image", ".jpeg": "Image", ".svg": "Image",
}

BG_CYCLE = [
    "linear-gradient(135deg, var(--stone-100), var(--surface-03))",
    "linear-gradient(135deg, var(--ocean-50), #fff)",
    "linear-gradient(135deg, var(--sage-50), #fff)",
    "linear-gradient(135deg, #fff, var(--stone-150))",
]

TEXT_EXTENSIONS = {
    ".html", ".md", ".txt", ".csv", ".json", ".py", ".js",
    ".ts", ".tsx", ".css", ".log",
}

PREVIEW_TEXT_MAX = 200_000


# ─── Helpers ──────────────────────────────────────────────────────

def _human_mtime(ts: float) -> str:
    """ts <= 0 means "no user content files yet" (see _content_mtime's
    ENG-372 empty-folder case) — there is no real age to report, so this
    returns "" rather than a garbage "updated 19000+ days ago" computed
    from the Unix epoch. Callers fall back to displaying "—" for "".
    """
    if ts <= 0:
        return ""
    secs = time.time() - ts
    if secs < 60:
        return "updated just now"
    if secs < 3600:
        return f"updated {int(secs // 60)}m ago"
    if secs < 86400:
        return f"updated {int(secs // 3600)}h ago"
    return f"updated {int(secs // 86400)}d ago"


def _projects_root(*, scope: TenantScope | None) -> Path:
    """The projects root the filesystem scan reads for ``scope``.

    The canonical ProjectService helper, so a person whose projects are
    personal scans their partition's projects and nobody else's, and
    LOCAL_SCOPE scans the unkeyed root as the desktop always has. It keys the
    path by the projects resource and refuses ``scope=None`` on a partitioned
    deployment.
    """
    from cowork.services.projects import projects_root

    return projects_root(scope=scope)


def _registered_project_dirs(*, scope: TenantScope | None) -> list[Path]:
    """All project directories under ``scope``'s projects root, **resolved**.

    The resolution is part of the contract, not an implementation detail.
    ``_artifact_root_for_project`` matches these against a resolved candidate
    with bare set membership, so an unresolved path here simply fails to match
    and the caller 404s.

    **A test that patches this function must return resolved paths too.** On
    macOS ``tempfile`` hands back ``/var/folders/...``, a symlink to
    ``/private/var/folders/...``; a stub returning the raw temp path passes on
    Linux and fails on a Mac, which is how that state went unnoticed.
    """
    raw_root = _projects_root(scope=scope)
    if scope is not None and scope.partitioned_for(PersonalResource.PROJECTS):
        # Reject a link planted at the projects level (<shared>/<org_id>/projects)
        # or the partition level (<shared>/<org_id>): resolving the root blindly
        # would follow it into another person's projects and hand the caller
        # their artifacts. Each level must be a real directory, not a symlink.
        for level in (raw_root, raw_root.parent):
            try:
                if not stat.S_ISDIR(os.lstat(level).st_mode):
                    return []
            except OSError:
                return []
    root = raw_root.resolve(strict=False)
    if not root.is_dir():
        return []
    out: list[Path] = []
    try:
        for child in root.iterdir():
            if not child.is_dir():
                continue
            try:
                candidate = child.resolve(strict=False)
                candidate.relative_to(root)
                out.append(candidate)
            except (ValueError, OSError):
                continue
    except OSError:
        pass
    return out


def _scan_artifact_dirs(*, scope: TenantScope | None) -> list[Path]:
    """Every `.anton/artifacts/` dir that exists under ``scope``'s projects.

    A project whose `.anton` or `.anton/artifacts` is a link is skipped, as
    artifacts_sources_for_scan skips it: every path route checks containment
    against these dirs, so a link to another person's folder would make it
    the caller's.
    """
    dirs: dict[str, Path] = {}
    for project_dir in _registered_project_dirs(scope=scope):
        candidate = _real_artifacts_dir(project_dir)
        if candidate is not None:
            dirs[str(candidate.resolve())] = candidate
    return list(dirs.values())


def _artifact_dirs_for(*, scope: TenantScope | None, adopted: Collection[ProjectRow] = ()) -> list[Path]:
    """The scan's `.anton/artifacts` dirs plus those of `adopted`, the
    caller's projects in a folder the user chose, which the scan cannot see.
    With no rows this is the scan."""
    # Imported here because `artifact_roots` imports this module at module level.
    from cowork.services.artifact_roots import adopted_artifacts_sources

    dirs = {str(d.resolve()): d for d in _scan_artifact_dirs(scope=scope)}
    for source in adopted_artifacts_sources(adopted):
        base = Path(source.base)
        dirs.setdefault(str(base.resolve()), base)
    return list(dirs.values())


def _load_metadata(folder: Path) -> ArtifactMetadata | None:
    path = folder / "metadata.json"
    try:
        return ArtifactMetadata.parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Skipping artifact with unreadable metadata: %s", path, exc_info=True)
        return None


def origin_conversation_id(meta: ArtifactMetadata | None) -> str:
    """The conversation that first created this artifact, from its metadata
    `provenance` (written by the shared ArtifactStore for every harness) — the
    creating conversation is the first entry. Empty when unknown: artifacts
    predate provenance, and a folder can be edited by later conversations
    without the first entry ever changing.

    Takes the already-parsed metadata so the card builder does not read
    `metadata.json` a second time; `task_objects` passes what it loaded.
    """
    first = meta.provenance[0] if meta is not None and meta.provenance else None
    return (first.conversation if first is not None else None) or ""


def _user_files_with_mtimes(folder: Path) -> list[tuple[Path, int]]:
    """All non-housekeeping files inside an artifact folder, paired with their
    mtime in nanoseconds, sorted by mtime desc.

    anton's `iter_content_files` decides what is content, so the card and
    anton's own view of the artifact cannot disagree. It drops a publish record
    at the top level only; one beside a nested page is left out here, or every
    publish would make its own page look touched.
    """
    out = [
        (path, st.st_mtime_ns)
        for path, st in iter_content_files(folder)
        if path.name != PUBLISHED_FILENAME
    ]
    out.sort(key=lambda item: item[1], reverse=True)
    return out


def _content_clock_ns(folder: Path, *, but: Collection[str] = ()) -> int:
    """Newest mtime (ns) across the files that make up the artifact's page,
    except the top-level files named in ``but``.

    An inline html-app's top-level `state.json` and `snapshot.json`
    (INLINE_PAGE_FILES) are left out: they are the viewer's picks (ENG-4684),
    saved on every change. Counting it would bump
    the card's cache-bust token on each save, so every open frame of the
    artifact reloads, saves its state again and reloads again.
    """
    own = {folder / name for name in (*INLINE_PAGE_FILES, *but)}
    return max((ns for path, ns in _user_files_with_mtimes(folder) if path not in own), default=0)


def _user_files(folder: Path) -> list[Path]:
    """All non-housekeeping files inside an artifact folder, sorted by mtime desc."""
    return [p for p, _ in _user_files_with_mtimes(folder)]


def _pick_primary(
    folder: Path,
    files: list[Path],
    primary_hint: str | None = None,
    *,
    preserve_folder_path: bool = False,
) -> Path | None:
    """The "open this" file for an artifact card."""
    # The hint is agent-written. Two leading separators make it a UNC or
    # device path, which replaces the folder in the join below, and on Windows
    # even resolving one can send the user's credentials to another host. So
    # such a hint is passed over before any file call.
    if (
        isinstance(primary_hint, str)
        and primary_hint
        and not primary_hint.replace("\\", "/").startswith("//")
    ):
        try:
            candidate = folder / primary_hint
            target = candidate.resolve()
            target.relative_to(folder.resolve())
            if target.is_file():
                # A pinned Linux folder is represented through /proc/self/fd.
                # Keep that stable descriptor path rather than returning the
                # resolved, swappable storage name after the containment check.
                return candidate if preserve_folder_path else target
        # Python 3.12's resolve() raises RuntimeError for a symlink loop.
        except (ValueError, OSError, RuntimeError):
            pass
    if not files:
        return None
    index = next((f for f in files if f.name == "index.html"), None)
    if index is not None:
        return index
    html = next((f for f in files if f.suffix.lower() == ".html"), None)
    if html is not None:
        return html
    # An inline page's own files (artifact_revisions.INLINE_PAGE_FILES) are
    # its data, not what opens, unless they are all the folder holds.
    return next((f for f in files if f.name not in INLINE_PAGE_FILES), files[0])


def _load_published_map(folder: Path) -> dict:
    """Read a folder's `.published.json` into a dict, or {} if absent/unreadable."""
    path = folder / ".published.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _load_published_map_pinned(folder: PinnedDir) -> dict:
    """Read the direct publish record without following a planted link."""
    return _load_object_pinned(folder, ".published.json")


def _load_object_pinned(folder: PinnedDir, name: str) -> dict:
    """The JSON object in a pinned folder's file *name*, {} when it can't be read."""
    try:
        # A FIFO at the name fails the regular-file check instead of blocking.
        fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except OSError:
        return {}
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return {}
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            fd = -1
            data = json.load(stream)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}
    finally:
        if fd >= 0:
            os.close(fd)
    return data if isinstance(data, dict) else {}


def _write_published_map_pinned(folder: PinnedDir, payload: dict) -> None:
    """Best-effort atomic publish-record update relative to a pinned folder."""
    name = ".published.json"
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    try:
        fd = dir_open(
            folder,
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2) + "\n")
        if folder.fd is not None:
            os.replace(
                temporary,
                name,
                src_dir_fd=folder.fd,
                dst_dir_fd=folder.fd,
            )
        else:
            os.replace(folder.path / temporary, folder.path / name)
    except Exception:
        logger.warning("Could not write pinned publish record in %s", folder.path, exc_info=True)
    finally:
        try:
            dir_unlink(folder, temporary)
        except OSError:
            pass


def _content_mtime(folder: Path) -> int:
    """Max mtime (int seconds) across an artifact's user content files.

    Disk-derived, so it reflects in-place edits the metadata.json mtime
    misses. Names in anton's `NON_CONTENT_NAMES` are excluded — not user content.
    Used both as the renderer's cache-bust token and as the cheap "changed
    since publish" gate for the `modified` badge.
    """
    try:
        return _content_clock_ns(folder) // 1_000_000_000
    except OSError:
        return 0


# Public alias: task_objects and the autopublish reconciler need this exact
# basis for their "changed since publish" gate. Keeping one implementation means
# the gate, the `modified` badge, and the card's cache-bust token can never
# disagree.
content_mtime = _content_mtime


def content_mtime_ns(folder: Path) -> int:
    """Nanosecond content clock for efficient before/after turn snapshots.

    This uses the same user-file set as :func:`content_mtime` but preserves the
    filesystem's full timestamp precision, avoiding whole-file hashing merely
    to notice two edits that landed in the same second.

    A doc's rendered page is left out: it is written seconds after the edit it
    shows, perhaps inside a turn that never touched the doc.
    """
    try:
        page = (DOC_HTML,) if (folder / DOC_HTML).is_file() and is_doc_folder(folder) else ()
        return _content_clock_ns(folder, but=page)
    except OSError:
        return 0


def load_published_map(folder: Path) -> dict:
    """The `.published.json` record for an artifact folder, `{}` when absent or
    unreadable. Public because the autopublish reconciler needs the same view of
    publish state that the card builder uses."""
    return _load_published_map(folder)


def _rel_in_folder(folder: Path, path: Path | None) -> Path | None:
    """*path* relative to *folder* with links resolved on both sides, since
    macOS commonly exposes one directory through both ``/var`` and
    ``/private/var``. None when it is outside the folder."""
    if path is None:
        return None
    try:
        return path.resolve().relative_to(folder.resolve())
    # Python 3.12's resolve() raises RuntimeError for a symlink loop.
    except (OSError, ValueError, RuntimeError):
        return None


def published_page(folder: Path, primary_rel: Path | None, *, artifact_type: str | None) -> Path | None:
    """The page an artifact is published as, given its already picked primary
    (_rel_in_folder): its parent holds ``.published.json`` and its name is the
    key there.

    publish._resolve_publish_target's answer without that function's folder
    walk, for callers that build many cards. A full-stack app and a doc keep
    the record at the artifact's root; anything else keeps it beside the page,
    which can sit in a subfolder.
    """
    if primary_rel is None:
        return None
    if is_doc_primary(primary_rel.name):
        return folder / DOC_HTML
    if artifact_type in _fullstack_types():
        return folder / primary_rel.name
    return folder / primary_rel


@contextmanager
def _pinned_page_dir(page: Path, *, folder: Path, pinned_folder: PinnedDir) -> Iterator[PinnedDir]:
    """The pinned folder holding *page*, a path below *folder* (the path view
    of *pinned_folder*). Every level is opened without following a link."""
    parts = page.parent.relative_to(folder).parts
    if not parts:
        yield pinned_folder
        return
    with opened_subdir_nofollow(folder, *parts) as page_dir:
        yield page_dir


def _load_page_record(page: Path | None, *, folder: Path, pinned_folder: PinnedDir | None) -> dict:
    """The publish record beside *page* (see published_page), {} when absent."""
    if page is None:
        return {}
    if pinned_folder is None:
        return _load_published_map(page.parent)
    try:
        with _pinned_page_dir(page, folder=folder, pinned_folder=pinned_folder) as page_dir:
            return _load_published_map_pinned(page_dir)
    except OSError:
        return {}


# A folder that is gone, isn't one, is a link, or that the server may not read
# holds no record the server wrote.
_NO_RECORD_BELOW = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM})


class PublishRecordsUnreadable(RuntimeError):
    """An artifact's publish records could not all be found. Not an OSError:
    the deletes read one as a folder that is gone or unsafe to open."""


def _publish_record_dirs(folder: PinnedDir) -> Iterator[tuple[tuple[str, ...], PinnedDir]]:
    """Each folder of an artifact that holds a ``.published.json``, as its
    path parts below the artifact and the pinned folder, open until the next.

    A static page's record sits beside it, and the primary can move and leave
    an older page live, so the whole tree is read. No link is followed. A
    folder that is an artifact itself, such as a copy the agent works from, is
    skipped: its record names that artifact's page. An error that leaves a
    folder's content unknown is raised, as a record missed there would leave
    its page live once the folder is deleted.
    """
    def refuse(error: OSError) -> None:
        if error.errno not in _NO_RECORD_BELOW:
            raise error

    if folder.fd is not None:
        levels = (
            (Path(level).parts, subfolders, files, fd)
            for level, subfolders, files, fd in os.fwalk(".", dir_fd=folder.fd, onerror=refuse)
        )
    else:
        levels = (
            (Path(level).relative_to(folder.path).parts, subfolders, files, None)
            for level, subfolders, files in os.walk(folder.path, onerror=refuse)
        )
    for parts, subfolders, files, fd in levels:
        level = PinnedDir(fd, folder.path.joinpath(*parts))
        if parts and "metadata.json" in files and _is_artifact_folder(level):
            subfolders.clear()
            continue
        subfolders.sort()
        if ".published.json" in files:
            yield parts, level


def _ids_recorded_down(published_map: dict) -> set[str]:
    """The page ids a publish record marks as taken down. A copy of the record
    made while the page was live still says live."""
    return {
        str(entry.get("report_id") or entry.get("last_md5"))
        for entry in published_map.values()
        if isinstance(entry, dict) and entry.get("published") is False
    }


def _is_artifact_folder(folder: PinnedDir) -> bool:
    """Whether a folder's metadata.json is an artifact's, not a page's own
    data file of that name."""
    document = _load_object_pinned(folder, "metadata.json")
    return bool(document.get("slug")) and bool(document.get("id") or document.get("stableId"))


@contextmanager
def _opened_below(folder: PinnedDir, parts: tuple[str, ...]) -> Iterator[PinnedDir]:
    """The folder at *parts* below a pinned one, opened following no link."""
    with ExitStack() as opened:
        for name in parts:
            folder = open_pinned_child(folder, name)
            opened.callback(folder.close)
        yield folder


def load_record_below(folder: PinnedDir, parts: tuple[str, ...]) -> dict:
    """The publish record in the folder at *parts* below a pinned artifact
    folder, {} when absent. No link is followed."""
    if not all(is_child_name(name) for name in parts):
        return {}
    try:
        with _opened_below(folder, parts) as record_dir:
            return _load_published_map_pinned(record_dir)
    except OSError:
        return {}


def _published_url_for(
    folder: Path,
    primary: Path | None,
    *,
    published_map: dict | None = None,
) -> str:
    if primary is None:
        return ""
    pmap = published_map if published_map is not None else _load_published_map(folder)
    entry = pmap.get(primary.name)
    if isinstance(entry, dict):
        # `published: False` is a soft-deleted record (kept so re-publish can
        # reuse report_id) — it must not surface as a live URL. Legacy entries
        # have no `published` field; a url means they're live.
        if not entry.get("published", True):
            return ""
        # The record sits in the agent-writable folder: only text the card
        # can carry counts as a link.
        return lenient_text(entry.get("url")) or ""
    return ""


def _report_id_for(
    folder: Path,
    primary: Path | None,
    *,
    published_map: dict | None = None,
) -> str:
    """The publish service's id for the artifact's live page, "" when it has
    none. Read beside the URL and under the same rule, so a soft-deleted record
    that keeps its report_id for a later re-publish reports none. The id is
    already in the page's URL; the client sends it with its sharing analytics."""
    pmap = published_map if published_map is not None else _load_published_map(folder)
    if primary is None or not _published_url_for(folder, primary, published_map=pmap):
        return ""
    report_id = pmap[primary.name].get("report_id")
    return report_id if isinstance(report_id, str) else ""


def _modified_state(
    folder: Path,
    primary: Path | None,
    content_mtime: int,
    *,
    artifacts_base: Path | None = None,
    published_map: dict,
) -> tuple[bool, bool]:
    """Return ``(modified, should_heal_mtime)`` without writing anything.

    Hybrid mtime→md5 (see the 2026-06-23 design):
      1. Not published → not modified.
      2. Cheap gate: content_mtime <= published_mtime → not modified.
      3. Exact: recompute the bundle md5; compare to last_md5.
         - differ → modified;
         - equal (mtime bumped, content identical) → not modified, and
           self-heal published_mtime so the next listing hits the cheap gate.
    A md5 we can't recompute (None) is treated as "can't tell" → not modified,
    so the badge never appears on a false positive.
    """
    if primary is None:
        return False, False
    entry = published_map.get(primary.name)
    if not isinstance(entry, dict) or not entry.get("published", True):
        return False, False
    if not entry.get("report_id"):
        return False, False

    published_mtime = entry.get("published_mtime")
    if isinstance(published_mtime, (int, float)) and content_mtime <= published_mtime:
        return False, False  # cheap gate — nothing touched since publish

    # Local import: publish imports this module, so import lazily to avoid a
    # circular import (mirrors _unpublish_folder below).
    from cowork.services.publish import MarkdownRenderBusy, compute_publish_md5

    # `folder.parent` IS the artifacts root: artifacts always live at
    # `<base>/<slug>/`. Passing it explicitly is what makes the badge work in org
    # mode, where the module-level FS scan finds no roots at all.
    # A doc publishes its rendered page, so that page is what changed or not.
    target = primary if primary.name == DOC_HTML else folder
    try:
        current_md5 = compute_publish_md5(
            target, artifacts_base=artifacts_base or folder.parent
        )
    except MarkdownRenderBusy:
        return False, False  # another conversion runs: can't tell yet
    if current_md5 is None:
        return False, False  # can't tell — don't raise a false "modified"
    if current_md5 != entry.get("last_md5"):
        return True, False
    return False, True


def _is_modified_read_only(
    folder: Path,
    primary: Path | None,
    content_mtime: int,
    *,
    artifacts_base: Path | None,
    published_map: dict,
) -> bool:
    """Read-only modified badge calculation used exclusively by listing."""
    modified, _should_heal = _modified_state(
        folder,
        primary,
        content_mtime,
        artifacts_base=artifacts_base,
        published_map=published_map,
    )
    return modified


def _is_modified(
    folder: Path,
    primary: Path | None,
    content_mtime: int,
    *,
    artifacts_base: Path | None = None,
    published_map: dict,
    pinned_folder: PinnedDir | None = None,
) -> bool:
    """Modified badge calculation with the historical mtime self-heal.

    ``primary`` is the published page (published_page): the heal writes
    ``published_map`` back beside it."""
    modified, should_heal = _modified_state(
        folder,
        primary,
        content_mtime,
        artifacts_base=artifacts_base,
        published_map=published_map,
    )
    if modified or not should_heal or primary is None:
        return modified

    # Content identical despite the bumped mtime — heal the snapshot so we
    # don't re-zip on every future listing. Best-effort.
    entry = published_map[primary.name]
    entry["published_mtime"] = content_mtime
    published_map[primary.name] = entry
    try:
        if pinned_folder is not None:
            with _pinned_page_dir(primary, folder=folder, pinned_folder=pinned_folder) as page_dir:
                _write_published_map_pinned(page_dir, published_map)
        else:
            (primary.parent / ".published.json").write_text(
                json.dumps(published_map, indent=2) + "\n", encoding="utf-8"
            )
    except Exception:
        pass
    return False


def published_access_view(
    folder: Path,
    primary: Path | None,
    *,
    published_map: dict | None = None,
) -> ArtifactAccessView:
    """Owner-side access state for the primary file, from `.published.json`.

    The mode (public|password|restricted|website) plus the mode-specific state needed to pre-fill
    the publish dialog on re-publish: the password (password) and who a restricted artifact is
    shared with. The plaintext password and the email list are owner-only (`.published.json` never
    enters the published bundle), so callers must only return this to the artifact's owner (the
    local/authenticated session).

    In MindsHub mode the entry doesn't say who a restricted artifact is shared with: MindsHub's rule
    is the one record of it, which GET /access reads (cowork.services.publish.stored_artifact_rule).
    So the audience reads as unknown here (ArtifactAccessView.audience_unknown), even for an entry
    written before that: a card never shows a copy that could have gone stale or been planted, nor
    an empty audience it doesn't know. An entry whose mode is none of the four reads as public, the
    mode anton's publisher republishes it in.
    """
    if primary is None:
        return ArtifactAccessView()
    try:
        pmap = published_map if published_map is not None else _load_published_map(folder)
        entry = pmap.get(primary.name)
        # A soft-deleted record (published=False) is no longer live, so it must
        # not report a password/restricted mode — that would draw a lock icon on
        # an artifact whose publishedUrl is empty. Legacy entries have no flag.
        if not (isinstance(entry, dict) and entry.get("published", True)):
            return ArtifactAccessView()
        # `mode` is authoritative; fall back to the legacy requires_password
        # flag for artifacts published before the mode field existed.
        recorded = entry.get("mode") or ("password" if entry.get("requires_password") else "public")
        mode = AccessMode(recorded) if recorded in set(AccessMode) else AccessMode.PUBLIC
        artifact_key = entry.get("artifact_key", "") or ""
        report_id = _report_id_for(folder, primary, published_map=pmap)
        if mode is AccessMode.PASSWORD:
            return ArtifactAccessView(
                access_mode=mode,
                artifact_key=artifact_key,
                report_id=report_id,
                access_protected=True,
                access_password=entry.get("access_password", "") or "",
            )
        if mode is AccessMode.RESTRICTED and _org_mode():
            return ArtifactAccessView.audience_unknown(artifact_key=artifact_key, report_id=report_id)
        if mode is AccessMode.RESTRICTED:
            return ArtifactAccessView(
                access_mode=mode,
                artifact_key=artifact_key,
                report_id=report_id,
                access_emails=entry.get("emails", []) or [],
                org_allowed=bool(entry.get("org_allowed")),
                owner_only=bool(entry.get("owner_only")),
            )
        return ArtifactAccessView(access_mode=mode, artifact_key=artifact_key, report_id=report_id)
    except Exception:
        return ArtifactAccessView()


def _published_access_for(
    folder: Path,
    primary: Path | None,
    *,
    published_map: dict | None = None,
) -> dict:
    """published_access_view, under the app's names, for the artifact card's
    access fields: never ``roles``, which .published.json doesn't keep."""
    return published_access_view(folder, primary, published_map=published_map).model_dump(
        by_alias=True, mode="json", exclude={"roles"}
    )


def _external_project_dir(
    project_name: str, session: ScopedSession
) -> Path | None:
    """The folder of an adopted-folder project, addressed by row name.

    Scoped read, so it cannot reach another tenant's project. Returns None for
    every project the filesystem scan resolves, and for a row whose folder is
    gone: a row created before the projects root moved still looks adopted,
    and its folder now lives under the new root, where the scan finds it.
    """
    from cowork.services.projects import ProjectService

    service = ProjectService(session)
    project = service.get_project_by_name_or_none(project_name)
    if project is None or not service.directory_is_external(project):
        return None
    folder = Path(project.path)
    # lstat, not is_dir: a dangling link at the folder's path is not a stale
    # row, and neither is a folder lstat can't reach. Only a missing path
    # hands the name to a folder in the projects root.
    try:
        folder.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        pass
    return folder


def _real_artifacts_dir(project_dir: Path) -> Path | None:
    """``project_dir``'s `.anton/artifacts`, or None when it's missing or
    either folder is a link: the scan skips such a project too
    (_scan_artifact_dirs), since a link to another person's folder would serve
    their files as this project's."""
    from cowork.services.artifact_roots import _storage_components_are_safe

    if not _storage_components_are_safe(project_dir, may_be_absent=False):
        return None
    return project_dir / ".anton" / "artifacts"


def _served_artifacts_dir(
    project_dir: Path, *, project_name: str, session: ScopedSession
) -> Path | None:
    """_real_artifacts_dir for /serve, with one warning when a link in
    `.anton` or `.anton/artifacts` is why it refuses: the route answers 404
    then, as for a missing folder, and only this line tells the two apart."""
    from cowork.services.artifact_roots import _ARTIFACTS_SUBPATH
    from cowork.services.projects import ProjectService

    base = _real_artifacts_dir(project_dir)
    # os.path.islink, not Path.is_symlink: it answers False when lstat
    # fails, where is_symlink raises on EACCES.
    if base is None and (
        os.path.islink(project_dir / _ARTIFACTS_SUBPATH[0])
        or os.path.islink(project_dir.joinpath(*_ARTIFACTS_SUBPATH))
    ):
        # The JSON log keeps only its listed fields, so the project goes in
        # by id; a name in `extra` would never reach it.
        project = ProjectService(session).get_project_by_name_or_none(project_name)
        logger.warning(
            "Refused a linked artifacts folder",
            extra={
                "event": "artifact_folder_refused",
                "reason": "linked_folder",
                "project_id": str(project.id) if project is not None else None,
            },
        )
    return base


def _is_single_named_file(path: Path) -> bool:
    """A regular file, not a link, with no second name. A hard link in an
    artifacts folder to a file outside it, such as the project's
    `.anton/.env`, resolves inside the folder and passes every path check,
    and the code sandbox lets a cell make one. A route that hands out a
    file's content checks this; the drafts route refuses such a file the same
    way (artifact_files._open_regular_file)."""
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _is_the_projects_secrets(found: os.stat_result, *, anton_dir: Path) -> bool:
    """Whether ``found`` is the project's `.anton/.env` under a second name: a
    hard link a cell can make anywhere in its project, past the proxy's
    refusal of `.anton/`. Matched by device and inode, so the project's other
    hard-linked files, such as a package store's or a backup tool's, still
    open."""
    if found.st_nlink == 1:
        return False
    try:
        saved = (anton_dir / ".env").lstat()
    except OSError:
        return False
    return (found.st_dev, found.st_ino) == (saved.st_dev, saved.st_ino)


def _project_artifacts_base(
    project_name: str, session: ScopedSession
) -> Path | None:
    """Resolve a project name to its `.anton/artifacts` dir, only when it
    maps to a registered project of the session's scope and neither `.anton`
    nor `.anton/artifacts` is a link. Returns None for unknown projects,
    path-traversal attempts and linked folders.

    The scan below derives the directory as `<root>/<name>`, which is only true
    for a project the scan can see. A project pointed at a folder the user
    chose is resolved from its row instead. A row whose folder is gone, such
    as one created before the projects root moved, is resolved by the scan.
    """
    if (not project_name or "\x00" in project_name
            or "/" in project_name or "\\" in project_name
            or project_name in (".", "..")):
        return None
    external = _external_project_dir(project_name, session)
    if external is not None:
        # Final: the scan lists every folder in the projects root, so falling
        # through would serve a same-named folder there instead.
        return _served_artifacts_dir(external, project_name=project_name, session=session)
    # Compare canonical paths on both sides. On macOS, temporary and user
    # paths commonly cross aliases such as /var -> /private/var; comparing a
    # resolved candidate with raw registry entries incorrectly rejects a
    # genuinely registered project in that case.
    registered: set[Path] = set()
    for project_dir in _registered_project_dirs(scope=session.scope):
        try:
            registered.add(project_dir.resolve(strict=False))
        except (OSError, ValueError):
            continue
    root = _projects_root(scope=session.scope).resolve(strict=False)
    try:
        candidate = (root / project_name).resolve(strict=False)
    except (OSError, ValueError):
        return None
    if candidate not in registered:
        return None
    return _served_artifacts_dir(candidate, project_name=project_name, session=session)


def serve_url_for(
    path: str | Path,
    *,
    scope: TenantScope | None,
    artifacts_base: Path | None = None,
    project_name: str | None = None,
) -> str:
    """Origin-relative `/api/v1/artifacts/serve/...` URL for a file under a
    project's `.anton/artifacts` tree. Returns "" when the path isn't
    inside such a tree.

    Always "" in org mode: there the server does not serve artifact content at
    all. The only route to content is the published URL, which carries an access
    check — so there is no local URL to build.

    A caller that already knows the artifacts root and the project's name says
    so. The scan below can only find projects inside ``scope``'s projects root,
    so for an adopted folder it is both wrong about the URL segment (it would
    use the folder's basename) and unable to find the tree at all.
    """
    if _org_mode():
        return ""
    try:
        p = Path(path).resolve(strict=False)
    except (OSError, ValueError):
        return ""
    if artifacts_base is not None and project_name:
        try:
            rel = p.relative_to(artifacts_base.resolve())
        except (ValueError, OSError):
            return ""
        if not rel.parts:
            return ""
        rel_str = "/".join(quote(part) for part in rel.parts)
        return f"/api/v1/artifacts/serve/{quote(project_name)}/{rel_str}"
    for project_dir in _registered_project_dirs(scope=scope):
        # The route's own rule (_project_artifacts_base): a URL for a linked
        # folder would get only a 404.
        base = _real_artifacts_dir(project_dir)
        if base is None:
            continue
        try:
            rel = p.relative_to(base.resolve())
        except (ValueError, OSError):
            continue
        if not rel.parts:
            return ""
        rel_str = "/".join(quote(part) for part in rel.parts)
        return f"/api/v1/artifacts/serve/{quote(project_dir.name)}/{rel_str}"
    return ""


def _candidate_relative_artifacts(raw_path: str, artifact_dirs: list[Path]) -> list[Path]:
    text = (raw_path or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    parts = [p for p in text.split("/") if p]
    if not text or any(p in (".", "..") for p in parts):
        return []
    if text.startswith("artifacts/"):
        text = text[len("artifacts/"):]
    matches: dict[str, Path] = {}
    for art_root in artifact_dirs:
        try:
            target = (art_root / text).resolve()
            target.relative_to(art_root.resolve())
        except ValueError:
            continue
        if target.is_file() or (target.is_dir() and (target / "metadata.json").exists()):
            matches[str(target)] = target
    return list(matches.values())


def resolve_artifact_path(
    raw_path: str,
    *,
    scope: TenantScope | None,
    allow_dir: bool = False,
    adopted: Collection[ProjectRow] = (),
) -> Path | None:
    """Turn an artifact request path into an absolute path on disk.

    Returns None if invalid, or the resolved Path if found.
    Raises ValueError with a message for 400/404 cases.

    Only the artifacts roots of ``scope``'s projects count, so a path into
    another person's partition, or into the unkeyed root from a partition,
    is "not in a known artifacts directory".

    When `allow_dir` is set, an absolute path that resolves to an artifact
    *root directory* (one carrying `metadata.json`) is also accepted — used
    by publish/unpublish so a folder-based artifact can be addressed by its
    folder. The relative-path branch stays file-only (the client always
    sends absolute folder paths).

    `adopted` adds the caller's projects in a folder the user chose
    (`_artifact_dirs_for`).
    """
    if "\x00" in raw_path:
        raise ValueError("Invalid artifact path")
    try:
        target = Path(raw_path).expanduser()
    except Exception as exc:
        raise ValueError("Invalid artifact path") from exc
    if not str(target).strip():
        raise ValueError("Invalid artifact path")

    artifact_dirs = _artifact_dirs_for(scope=scope, adopted=adopted)
    if target.is_absolute():
        resolved = target.resolve()
        for art_root in artifact_dirs:
            try:
                resolved.relative_to(art_root.resolve())
            except ValueError:
                continue
            if resolved.is_file() or (resolved.is_dir() and (resolved / "metadata.json").exists()):
                return resolved
            if allow_dir and resolved.is_dir() and (resolved / "metadata.json").is_file():
                return resolved
        raise FileNotFoundError("Artifact is not in a known artifacts directory")

    matches = _candidate_relative_artifacts(raw_path, artifact_dirs)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("Artifact path matches multiple project artifact roots; pass an absolute path")
    raise FileNotFoundError("Artifact is not in a known artifacts directory")


def _artifact_root_for(path: Path, *, scope: TenantScope | None, container: Path | None = None) -> Path:
    """Climb from an artifact file to the folder that holds its
    `metadata.json` — the artifact root.

    The primary file isn't always at the root: backend+frontend apps
    keep their frontend in a `static/` subdir (so the backend can mount
    it with `StaticFiles`), which puts the primary one level below the
    root. `path.parent` then points at `static/`, where there's no
    `metadata.json`, and callers that look there miss the backend port
    entirely. We walk up until we find the dir carrying `metadata.json`,
    bounded by the registered artifact container dirs
    (`<base>/.anton/artifacts/`) so a metadata-less tree can't send us
    climbing into the rest of the disk. Falls back to `path.parent`.
    """
    containers = {container.resolve()} if container else {d.resolve() for d in _scan_artifact_dirs(scope=scope)}
    current = path.parent.resolve()
    while True:
        if (current / "metadata.json").is_file():
            return current
        # Stop at a container root (its direct children are the artifact
        # roots — it has no metadata.json of its own) or the fs root.
        if current in containers or current.parent == current:
            return path.parent.resolve()
        current = current.parent


def _fullstack_types() -> frozenset[str]:
    """The artifact types anton's publisher bundles as fullstack apps.

    Imported lazily so publish/preview degrade to static-HTML-only
    behaviour if the anton package is unavailable, rather than 500ing.
    """
    try:
        from anton.publisher import FULLSTACK_ARTIFACT_TYPES
        return frozenset(FULLSTACK_ARTIFACT_TYPES)
    except Exception:
        return frozenset()


def is_publish_record_name(name: object) -> bool:
    """A `.published.json` key names a file directly in the record's folder."""
    return (
        isinstance(name, str)
        and name not in {"", ".", ".."}
        and Path(name).name == name
        and "/" not in name
        and "\\" not in name
        and "\x00" not in name
    )


def _unpublish_folder(
    folder: Path, *, artifacts_base: Path, api_key: str, publish_url: str,
    scope: TenantScope | None = None,
) -> None:
    """Unpublish every published file in an artifact folder.

    Reads each `.published.json` in the folder (`_publish_record_dirs`) and
    unpublishes each recorded file from the remote. Raises if any unpublish
    fails so the caller can abort the delete and leave the artifact intact. On
    a protected publisher, `unpublish_artifact` checks each page's owner with
    ``scope``.
    """
    # Local import to avoid a circular dependency: publish imports artifacts.
    from cowork.services.publish import unpublish_artifact
    from cowork.services.published_page_ownership import protects_publisher

    with pinned_dir(folder) as pinned:
        records = [
            (folder.joinpath(*parts), _load_published_map_pinned(record_dir))
            for parts, record_dir in _publish_record_dirs(pinned)
        ]
    metadata = _load_metadata(folder)
    fullstack = metadata is not None and metadata.type in _fullstack_types()
    # A folder copied whole carries its record. The page's second take-down
    # would be refused as already gone, and block the delete.
    taken_down: set[str] = set()
    recorded_down = set().union(*(_ids_recorded_down(published_map) for _dir, published_map in records))
    for record_dir, published_map in records:
        for name, entry in published_map.items():
            if not isinstance(entry, dict):
                continue
            # Soft-deleted records keep their report_id so a re-publish can reuse
            # the URL, but they're already gone from the remote — re-unpublishing
            # would fire a redundant delete (and a transient 5xx/timeout would
            # raise and block the artifact delete).
            if entry.get("published") is False:
                continue
            identifier = entry.get("report_id") or entry.get("last_md5")
            if not identifier or str(identifier) in taken_down:
                continue
            if not is_publish_record_name(name):
                # A key like ../other/index.html would reach another folder's page.
                logger.warning(
                    "orphaned_publish identifier=%s url=%s reason=primary_invalid",
                    identifier,
                    entry.get("url", ""),
                )
                continue
            if not (record_dir / name).is_file():
                # The path-based unpublish needs the file present. Take the page
                # down by its recorded id instead: once the folder is gone nothing
                # is left pointing at the remote copy, and its viewers' analytics
                # go with it upstream.
                _unpublish_recorded_id(
                    record_dir, name, entry, reason="primary_missing", known_down=str(identifier) in recorded_down,
                    api_key=api_key, publish_url=publish_url, scope=scope,
                )
            elif str(identifier) in recorded_down:
                _unpublish_recorded_id(
                    record_dir, name, entry, reason="recorded_down_elsewhere", known_down=True,
                    api_key=api_key, publish_url=publish_url, scope=scope,
                )
            elif fullstack and record_dir != folder:
                # The path would resolve to the app's own record at the root.
                _unpublish_recorded_id(
                    record_dir, name, entry, reason="earlier_static_page",
                    api_key=api_key, publish_url=publish_url, scope=scope,
                )
            else:
                unpublish_artifact(
                    record_dir / name, artifacts_base=artifacts_base,
                    api_key=api_key, publish_url=publish_url, scope=scope,
                )
            # A protected publisher's page comes down only through the record
            # its owner row names, so a copy's record doesn't stand in for it.
            if not protects_publisher(publish_url):
                taken_down.add(str(identifier))


def _unpublish_recorded_id(
    folder: Path, name: str, entry: dict, *, reason: str, api_key: str, publish_url: str,
    scope: TenantScope | None, known_down: bool = False,
) -> None:
    """Take down a recorded page its path can't, by its recorded id, and record
    it. On a protected publisher only an id the owner record ties to this page
    is sent (`_unpublish_protected_pages` does the same)."""
    from cowork.services.published_page_ownership import publication_owner

    with publication_owner(
        folder / name, published_dir=folder, publish_url=publish_url, scope=scope,
    ) as ownership:
        identifier = entry.get("report_id") or entry.get("last_md5")
        if ownership is not None:
            identifier = ownership.checked_report_id(entry.get("report_id"), url=entry.get("url", ""))
        if not identifier:
            return
        logger.info(
            "published_page_take_down identifier=%s url=%s reason=%s",
            identifier,
            entry.get("url", ""),
            reason,
        )
        _unpublish_identifier(
            str(identifier), entry, api_key=api_key, publish_url=publish_url, known_down=known_down
        )
        # A retry after a later page fails must not ask for this one again.
        with pinned_dir(folder) as record_dir:
            published_map = _load_published_map_pinned(record_dir)
            if isinstance(published_map.get(name), dict):
                published_map[name]["published"] = False
                _write_published_map_pinned(record_dir, published_map)


def _unpublish_identifier(
    identifier: str, entry: dict, *, api_key: str, publish_url: str, known_down: bool = False
) -> None:
    """Revoke one known remote identifier without reopening a local path."""
    from cowork.services.publish import unpublish_identifier

    unpublish_identifier(
        identifier, entry, api_key=api_key, publish_url=publish_url, known_down=known_down
    )


class _PageToTakeDown(NamedTuple):
    """A live page of an artifact's publish record that its delete takes down.
    ``record`` is the record's folder, as its path parts below the artifact;
    ``known_down``, whether another record marks the page as taken down."""

    record: tuple[str, ...]
    name: str
    identifier: str
    entry: dict
    known_down: bool = False


def _pages_to_take_down(
    *, folder: PinnedDir, published_map: dict, record: tuple[str, ...] = ()
) -> list[_PageToTakeDown]:
    """The pages ``published_map``, the record in ``folder``, names as live. A
    page whose primary name is invalid is logged as an orphaned publish and
    left up. A page whose primary is gone is listed too: it comes down by its
    recorded id, which needs no file, so deleting the folder leaves no live
    page behind."""
    pages: list[_PageToTakeDown] = []
    for name, entry in published_map.items():
        if not isinstance(entry, dict) or entry.get("published") is False:
            continue
        identifier = entry.get("report_id") or entry.get("last_md5")
        if not identifier:
            continue
        if not is_publish_record_name(name):
            logger.warning(
                "orphaned_publish identifier=%s url=%s reason=primary_invalid",
                identifier,
                entry.get("url", ""),
            )
            continue
        try:
            primary_stat = dir_stat(folder, name, follow_symlinks=False)
        except OSError:
            primary_stat = None
        if primary_stat is None or not stat.S_ISREG(primary_stat.st_mode):
            logger.info(
                "published_page_take_down identifier=%s url=%s reason=primary_missing",
                identifier,
                entry.get("url", ""),
            )
        pages.append(_PageToTakeDown(record, name, str(identifier), entry))
    return pages


def _unpublish_protected_pages(
    *, folder: PinnedDir, api_key: str, publish_url: str, scope: TenantScope | None,
) -> None:
    """Take down the pages in a pinned folder's own publish record on a
    protected publisher (``protects_publisher``), updating it as each comes down.

    Each page goes through the same owner check as `unpublish_artifact`, which
    holds the publish record's lock across the take-down: another tester's
    page refuses the delete, and an id this artifact has no record for is
    dropped locally without a request.
    """
    from cowork.services.published_page_ownership import publication_owner

    published_map = _load_published_map_pinned(folder)
    for page in _pages_to_take_down(folder=folder, published_map=published_map):
        with publication_owner(
            folder.path / page.name, published_dir=folder.path,
            publish_url=publish_url, scope=scope,
        ) as ownership:
            identifier = ownership.checked_report_id(
                page.entry.get("report_id"), url=page.entry.get("url", ""),
            )
            if identifier is None:
                published_map.pop(page.name, None)
                _write_published_map_pinned(folder, published_map)
                continue
            _unpublish_identifier(
                identifier, page.entry, api_key=api_key, publish_url=publish_url
            )
        page.entry["published"] = False
        published_map[page.name] = page.entry
        # Match the historical partial-progress behavior: if a later remote
        # revoke fails, earlier successful records remain marked unpublished.
        _write_published_map_pinned(folder, published_map)


def _record_taken_down(*, folder: PinnedDir, pages: list[_PageToTakeDown]) -> None:
    """Mark each of ``pages`` unpublished in its publish record below a pinned
    artifact folder. Each record is read again here: a publish may have
    written it while the pages came down."""
    for record in dict.fromkeys(page.record for page in pages):
        names = [page.name for page in pages if page.record == record]
        try:
            with _opened_below(folder, record) as record_dir:
                published_map = _load_published_map_pinned(record_dir)
                live = [published_map[name] for name in names if isinstance(published_map.get(name), dict)]
                for entry in live:
                    entry["published"] = False
                if live:
                    _write_published_map_pinned(record_dir, published_map)
        except OSError:
            # Best effort, as the write is: the pages are down already.
            logger.warning("Could not open a publish record's folder in %s", folder.path, exc_info=True)


def delete_artifact(
    artifact: Path, *, artifacts_base: Path, api_key: str, publish_url: str,
    scope: TenantScope | None = None,
) -> None:
    """Permanently delete an artifact folder from disk.

    Published files are unpublished first; if any unpublish fails the artifact is
    left on disk and the error propagates. Containment is checked against the
    caller-supplied root — the only thing that ties the request to a tenant.
    """
    if artifact.is_dir() and (artifact / "metadata.json").exists():
        folder = artifact
    elif artifact.is_file():
        folder = artifact.parent
        if not (folder / "metadata.json").exists():
            raise ValueError("Not a valid artifact folder")
    else:
        raise FileNotFoundError("Artifact not found")

    try:
        folder.resolve().relative_to(Path(artifacts_base).resolve())
    except (ValueError, OSError):
        raise FileNotFoundError("Artifact is not in a known artifacts directory")

    # Unpublish before deleting; if this raises, the artifact stays.
    _unpublish_folder(
        folder, artifacts_base=artifacts_base, api_key=api_key, publish_url=publish_url,
        scope=scope,
    )
    _remove_folder(partial(shutil.rmtree, folder))


def _remove_folder(remove: Callable[[], None]) -> None:
    """Run ``remove``, a folder's rmtree, again when the first run failed: a doc's
    page rendered meanwhile can add a file to it or take its lock file away, once,
    as the next render finds no doc."""
    for wait_s in (0.05, 0.2):
        try:
            return remove()
        except OSError:
            time.sleep(wait_s)
    remove()


def artifact_id_for_folder(source: ProjectArtifacts, folder_name: str) -> str:
    """Read one direct child's canonical identity through its authorized root.

    This is used by the legacy slug delete path before it revokes review access.
    The returned id comes from a pinned, non-symlink folder; the request's slug
    is never converted into an absolute path.
    """
    from cowork.services.artifact_identity import (
        ensure_full_id,
        opened_artifact_folder,
    )

    with opened_artifact_folder(source, folder_name) as folder:
        artifact_id, _metadata = ensure_full_id(folder.path, _pinned=folder)
        return artifact_id


@dataclass
class _PinnedDelete:
    """An artifact folder a delete has pinned and checked, and the pages it
    takes down before it removes the folder.

    ``descriptors`` keeps the root's and the folder's descriptors open from
    the check to the removal, so the folder's inode can't be reused, and a
    folder replaced by another one or a link in between is refused rather
    than removed. ``folder_descriptor`` closes the folder's alone, before the
    removal. ``taken_down`` lists each page the delete has taken down.
    """

    root: PinnedDir
    folder: PinnedDir
    folder_name: str
    pages: list[_PageToTakeDown]
    descriptors: ExitStack
    folder_descriptor: ExitStack
    taken_down: list[_PageToTakeDown] = field(default_factory=list)


def _pin_for_delete(
    *,
    source: ProjectArtifacts,
    folder_name: str,
    expected_artifact_id: str | None,
    api_key: str,
    publish_url: str,
    scope: TenantScope | None,
) -> _PinnedDelete:
    """The delete's first file store step: pin the root and the folder, check
    the folder is the artifact asked for, and list the pages to take down.

    A protected publisher's pages come down here, in this step, since each
    one's owner check holds the publish record's lock across its take-down
    (`_unpublish_protected_pages`); the delete then lists none.
    """
    from cowork.services.artifact_identity import (
        _opened_child_directory,
        canonical_artifact_id,
        ensure_full_id,
        opened_artifact_root,
    )
    from cowork.services.published_page_ownership import protects_publisher

    expected = (
        canonical_artifact_id(expected_artifact_id)
        if expected_artifact_id is not None
        else None
    )
    descriptors = ExitStack()
    try:
        root = descriptors.enter_context(opened_artifact_root(source))
        folder_descriptor = descriptors.enter_context(ExitStack())
        folder = folder_descriptor.enter_context(_opened_child_directory(root, folder_name))
        try:
            metadata_stat = dir_stat(folder, "metadata.json", follow_symlinks=False)
        except OSError as exc:
            raise FileNotFoundError("Artifact not found") from exc
        if not stat.S_ISREG(metadata_stat.st_mode):
            raise FileNotFoundError("Artifact metadata is not a regular file")

        if expected is not None:
            found, _metadata = ensure_full_id(folder.path, _pinned=folder)
            if found != expected:
                raise FileNotFoundError("Artifact identity changed before deletion")

        protected = protects_publisher(publish_url)
        pages: list[_PageToTakeDown] = []
        recorded_down: set[str] = set()
        try:
            for record, record_dir in _publish_record_dirs(folder):
                if protected:
                    _unpublish_protected_pages(
                        folder=record_dir, api_key=api_key, publish_url=publish_url, scope=scope
                    )
                    continue
                published_map = _load_published_map_pinned(record_dir)
                recorded_down |= _ids_recorded_down(published_map)
                pages += _pages_to_take_down(folder=record_dir, published_map=published_map, record=record)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise PublishRecordsUnreadable("Could not read the artifact's publish records") from exc
        pages = [page._replace(known_down=page.identifier in recorded_down) for page in pages]
    except BaseException:
        descriptors.close()
        raise
    return _PinnedDelete(
        root=root,
        folder=folder,
        folder_name=folder_name,
        pages=pages,
        descriptors=descriptors,
        folder_descriptor=folder_descriptor,
    )


def _take_down_pages(*, pinned: _PinnedDelete, api_key: str, publish_url: str) -> None:
    """The delete's network step: take down each page ``pinned`` lists, with no
    file store call, so a slow publish service holds no file store slot. Each
    page is added to ``pinned.taken_down`` once it is down, so a failure
    part-way still records the pages already down. A page two records name,
    as after a folder is copied whole, is taken down once."""
    for page in pinned.pages:
        if all(page.identifier != done.identifier for done in pinned.taken_down):
            _unpublish_identifier(
                page.identifier, page.entry, api_key=api_key, publish_url=publish_url, known_down=page.known_down
            )
        pinned.taken_down.append(page)


def _finish_delete(*, pinned: _PinnedDelete, remove: bool) -> None:
    """The delete's last file store step: record the pages taken down in the
    publish record, then, with ``remove``, check that the folder is still the
    one pinned and remove it. Closes the descriptors either way."""
    with pinned.descriptors:
        if pinned.taken_down:
            _record_taken_down(folder=pinned.folder, pages=pinned.taken_down)
        if not remove:
            return
        folder = pinned.folder
        opened_stat = (
            os.fstat(folder.fd)
            if folder.fd is not None
            else folder.path.stat(follow_symlinks=False)
        )
        try:
            current_stat = dir_stat(pinned.root, pinned.folder_name, follow_symlinks=False)
        except OSError as exc:
            raise FileNotFoundError("Artifact changed before deletion") from exc
        if (
            not stat.S_ISDIR(current_stat.st_mode)
            or (current_stat.st_dev, current_stat.st_ino)
            != (opened_stat.st_dev, opened_stat.st_ino)
        ):
            raise FileNotFoundError("Artifact changed before deletion")
        pinned.folder_descriptor.close()
        # POSIX ``shutil.rmtree(..., dir_fd=...)`` performs its own fd/stat
        # symlink-attack checks while walking. The root descriptor also keeps
        # this operation in the authorized container if its lexical path moves.
        _remove_folder(partial(dir_rmtree, pinned.root, pinned.folder_name))


async def delete_artifact_from_source(
    *,
    source: ProjectArtifacts,
    folder_name: str,
    expected_artifact_id: str | None,
    api_key: str,
    publish_url: str,
    scope: TenantScope,
    deadline: bool = True,
    remove: bool = True,
) -> None:
    """Delete one direct artifact child through pinned directory descriptors.

    Without ``remove`` it only takes the folder's pages down, the same way,
    and leaves the folder: a project delete takes down every artifact's
    pages before it removes the project's files (`take_down_artifact_pages`).

    The older :func:`delete_artifact` remains the desktop/path-oriented public
    helper. HTTP deletion has stronger information: an authorized
    ``ProjectArtifacts`` source and a direct child selected by identity or by a
    validated legacy name. Keeping the root and folder descriptors open across
    validation and unpublishing prevents a writable root/folder symlink swap
    from redirecting the eventual removal to another tenant's storage.

    It runs in three steps, so a slow publish service holds no file store
    slot. A file store call pins and checks the folder and lists its live
    pages (``run_efs``; ``deadline`` as there). The pages come down on
    asyncio's default executor, as the publish uploads go up. A second file
    store call then records them in the publish record and removes the
    folder. That call waits for a slot as long as it takes: the pages are
    already down. A failed take-down leaves the folder in place and
    propagates, with the pages already down recorded.
    """
    from cowork.db.units import run_efs, run_to_completion

    # Filled once the pin step returns, so a caller canceled while that step
    # ran still closes what it pinned.
    pinned: list[_PinnedDelete] = []

    def pin() -> None:
        pinned.append(_pin_for_delete(
            source=source,
            folder_name=folder_name,
            expected_artifact_id=expected_artifact_id,
            api_key=api_key,
            publish_url=publish_url,
            scope=scope,
        ))

    taken_down = False
    try:
        await run_efs(pin, scope=scope, deadline=deadline)
        # Waits for the take-down even when canceled: its pages must be
        # recorded, and the descriptors stay open until it ends.
        await run_to_completion(asyncio.to_thread(
            _take_down_pages, pinned=pinned[0], api_key=api_key, publish_url=publish_url,
        ))
        taken_down = True
    finally:
        if pinned:
            await run_efs(
                partial(_finish_delete, pinned=pinned[0], remove=taken_down and remove),
                scope=scope,
                deadline=False,
            )


def has_live_pages(folder: Path) -> bool:
    """Whether a publish record in ``folder`` names a page that is still up.
    A first look: the take-down pins the folder itself. Raises OSError when a
    subfolder can't be listed, which leaves the answer unknown."""
    try:
        with pinned_dir(folder, nofollow_base=True) as pinned:
            return any(
                isinstance(entry, dict)
                and entry.get("published") is not False
                and bool(entry.get("report_id") or entry.get("last_md5"))
                for _record, record_dir in _publish_record_dirs(pinned)
                for entry in _load_published_map_pinned(record_dir).values()
            )
    except FileNotFoundError:
        return False


async def take_down_artifact_pages(
    *,
    source: ProjectArtifacts,
    folder_name: str,
    api_key: str,
    publish_url: str,
    scope: TenantScope,
) -> None:
    """Take down every live page of one artifact and keep its folder: the
    artifact delete's take-down (`delete_artifact_from_source`), recorded in
    its publish record the same way. Raises as that does when a page fails to
    come down, with the pages already down recorded."""
    await delete_artifact_from_source(
        source=source,
        folder_name=folder_name,
        expected_artifact_id=None,
        api_key=api_key,
        publish_url=publish_url,
        scope=scope,
        remove=False,
    )


def reveal_in_file_manager(path: Path) -> None:
    """Open the OS file manager on `path`. In org mode this always refuses;
    see `_org_mode`."""
    if _org_mode():
        raise ExecutionRefused(_NO_EXEC_DETAIL)
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)], check=False)
    elif sys.platform == "win32":
        subprocess.run(["explorer", f"/select,{path}"], check=False)
    else:
        subprocess.run(["xdg-open", str(path.parent)], check=False)


# ─── Public API ───────────────────────────────────────────────────


def draft_url_for(*, project_id: str | None, artifact_id: str, rel_path: str) -> str:
    """The authenticated draft URL of one file inside an artifact folder.

    The project segment is ``project_id``, or ``local`` for a root no project
    row names. ``rel_path`` is "/"-separated and relative to the artifact folder.
    """
    project_ref = project_id or "local"
    return (
        f"/api/v1/artifacts/drafts/{quote(str(project_ref))}/"
        f"{quote(artifact_id)}/{quote(rel_path, safe='/')}"
    )


@dataclass(frozen=True)
class _PreparedArtifactCard:
    """Pure card result plus the inputs needed for its modified badge."""

    card: ArtifactCard
    io_folder: Path
    io_root: Path | None
    # The page the artifact is published as, and the record beside it.
    page: Path | None
    published_map: dict
    mtime_seconds: int


def _prepare_artifact_card(
    folder: Path,
    idx: int = 0,
    *,
    artifact_id: str,
    meta: ArtifactMetadata,
    project_id: str | None,
    project_name: str,
    pinned_folder: PinnedDir | None,
    pinned_root: PinnedDir | None,
    scope: TenantScope | None,
    artifacts_base: Path | None = None,
    project_label: str = "",
) -> _PreparedArtifactCard | None:
    """Assemble the shared card shape without any filesystem mutation.

    ``scope`` only finds the serve URL's project by scanning, when the caller
    names no ``artifacts_base`` and ``project_name`` (see serve_url_for).
    """
    logical_folder = folder
    io_folder = _pinned_directory_path(pinned_folder) if pinned_folder else folder
    io_root = _pinned_directory_path(pinned_root) if pinned_root else None
    if io_folder is None or (pinned_root is not None and io_root is None):
        return None
    files_with_mtimes = _user_files_with_mtimes(io_folder)
    files = [p for p, _ in files_with_mtimes]
    primary = _pick_primary(
        io_folder,
        files,
        primary_hint=meta.primary,
        preserve_folder_path=pinned_folder is not None,
    )
    logical_primary = None
    if primary is not None:
        try:
            logical_primary = logical_folder / primary.relative_to(io_folder)
        except ValueError:
            primary = None
    primary_path = str(logical_primary) if logical_primary is not None else str(logical_folder)
    primary_ext = logical_primary.suffix.lower() if logical_primary is not None else ""
    artifact_type = meta.type or "mixed"
    kind = KIND_BY_TYPE.get(artifact_type) or KIND_BY_EXT.get(primary_ext, "File")
    # A doc (cowork.docs) is a document artifact whose primary is the doc file;
    # the renderer opens it in the doc editor rather than as a JSON file.
    is_doc = is_doc_primary(logical_primary.name if logical_primary is not None else meta.primary)
    if is_doc:
        kind = "Doc"
    is_live = False
    if primary is not None:
        # `primary_hint` can point at a file `_user_files` skipped (e.g. a
        # housekeeping name); fall back to not-live rather than re-stat'ing.
        primary_mtime_ns = next((ns for p, ns in files_with_mtimes if p == primary), None)
        if primary_mtime_ns is not None:
            is_live = (time.time() - primary_mtime_ns / 1_000_000_000) < 300

    # `mtime_seconds` (not `content_mtime`, which shadows the module alias) is
    # the cache-bust/`modified`-gate signal, taken from the single walk above
    # — already sorted mtime desc, so this is its first entry.
    mtime_seconds = (files_with_mtimes[0][1] // 1_000_000_000) if files_with_mtimes else 0

    from cowork.services.artifact_identity import artifact_key

    # A doc is shared as its rendered page (doc.html, which
    # follows the doc's edits), so its publish state, access and "modified" badge are the page's,
    # not the JSON's.
    doc_html = io_folder / DOC_HTML if is_doc else None
    primary_rel = _rel_in_folder(io_folder, primary)
    shared_page = doc_html if doc_html is not None else published_page(
        io_folder, primary_rel, artifact_type=artifact_type
    )
    published_map = _load_page_record(shared_page, folder=io_folder, pinned_folder=pinned_folder)
    access = published_access_view(io_folder, shared_page, published_map=published_map)
    # Left out here, at the one card builder, so inline chat cards are covered
    # too. In org mode the owner reads the password and the emails from GET
    # .../access, which can tell owner from co-member. `accessMode` stays:
    # ArtifactStatus draws its badge from it.
    # Roles are GET .../access's alone: .published.json keeps none.
    access_fields = access.model_dump(
        exclude={"roles", "access_password", "access_emails"} if _org_mode() else {"roles"}
    )
    # Drafts and every published version share this key. A legacy
    # `.published.json` key is intentionally overridden here so comments do not
    # fork when an artifact is re-published under a different report URL.
    access_fields["artifact_key"] = artifact_key(artifact_id)
    card = ArtifactCard(
        # The one identity: drafts, published versions, revisions, comments
        # and the workspace API all key off it.
        id=artifact_id,
        slug=meta.slug or folder.name,
        title=meta.name or folder.name,
        description=meta.description or "",
        type=artifact_type,
        kind=kind,
        ext=primary_ext,
        updated=_human_mtime(mtime_seconds),
        mtime=mtime_seconds,
        live=is_live,
        bg=BG_CYCLE[idx % len(BG_CYCLE)],
        file_count=len(files),
        # `folder`/`path` stay in the payload even in org mode: the renderer uses
        # `path` as an opaque state key (the in-flight `busyPaths` set, live-row
        # matching, title fallbacks), and it is no secret — a client of its own
        # organization already knows `<root>/<org_id>`. Isolation comes from
        # `projectId` plus the server-side scope, not from hiding the path.
        folder=str(logical_folder),
        path=primary_path,
        primary=meta.primary or None,
        # Only when metadata.json asks for it, so other cards keep their keys.
        **({"display": meta.display} if shows_inline(meta.display) else {}),
        **({"presentation": True} if meta.presentation and not artifact_type.startswith("fullstack-") else {}),
        project_id=project_id,
        # What the card shows. The serve URL below carries `project_name`
        # instead, because serve_artifact_file resolves that segment by name
        # (_project_artifacts_base).
        project_name=project_label or project_name,
        # The conversation that produced the artifact, so a comment addressed
        # with the agent from the artifacts list resumes that chat instead of
        # opening a fresh one. Empty for artifacts written before provenance —
        # the client then falls back to a new conversation. Whether the chat is
        # still reachable is the client's call: it already knows its own
        # conversations and can fetch the rest.
        origin_conversation_id=origin_conversation_id(meta),
        published_url=_published_url_for(io_folder, shared_page, published_map=published_map),
        # Set explicitly so `to_json()` (exclude_unset) keeps the key for a caller
        # that doesn't assign it.
        modified=False,
        **access_fields,
        serve_url=serve_url_for(
            primary_path,
            scope=scope,
            artifacts_base=artifacts_base,
            project_name=project_name,
        ),
    )
    if doc_html is not None:
        card.format = "doc"
        card.html_path = str(logical_folder / DOC_HTML)
        if doc_html.is_file():
            primary = doc_html
            primary_rel = _rel_in_folder(io_folder, doc_html)
    if primary is not None:
        # A primary that resolves outside its own folder has no draft URL, and
        # one odd artifact must not take the whole list down with a ValueError:
        # this builder runs per card, and `GET /artifacts/` would 500 instead of
        # dropping the single card. `_user_files` and `_pick_primary` both keep
        # the primary inside, so reaching the warning means one of them changed.
        if primary_rel is None:
            logger.warning("Artifact primary resolves outside its folder: %s", folder)
        else:
            rel = primary_rel.as_posix()
            card.draft_url = draft_url_for(
                project_id=project_id, artifact_id=artifact_id, rel_path=rel
            )
            if shows_inline(card.display):
                from cowork.services.artifact_revisions import head_revision_id

                # The version this card shows, so a chat card from an earlier
                # turn can open that one (ENG-4684). Inline cards only: it
                # reads the revision journal and hashes the page. Through the
                # logical folder, where capture_agent_revision writes it: on
                # Linux `io_folder` is a /proc/self/fd link, which the
                # journal's no-follow reads refuse (no revisionId at all).
                revision_id = head_revision_id(logical_folder, rel)
                if revision_id:
                    card.revision_id = revision_id
    return _PreparedArtifactCard(
        card=card,
        io_folder=io_folder,
        io_root=io_root,
        page=shared_page,
        published_map=published_map,
        mtime_seconds=mtime_seconds,
    )


def card_for_folder(
    folder: Path,
    idx: int = 0,
    *,
    scope: TenantScope | None,
    project_id: str | None = None,
    project_name: str = "",
    project_label: str = "",
    _pinned_folder: PinnedDir | None = None,
    _pinned_root: PinnedDir | None = None,
    artifacts_base: Path | None = None,
) -> ArtifactCard | None:
    """Build one card, retaining legacy metadata and publish-map self-heals.

    Inline chat cards and status refreshes historically migrate legacy ids and
    heal stale publish mtimes. HTTP artifact listing uses the separate pinned,
    read-only entry point below; both share only the mutation-free assembler.
    """
    from cowork.services.artifact_identity import ensure_full_id

    try:
        if _pinned_folder is not None:
            artifact_id, meta = ensure_full_id(folder, _pinned=_pinned_folder)
        else:
            meta = _load_metadata(folder)
            if meta is None:
                return None
            artifact_id, meta = ensure_full_id(folder, meta)
    except (OSError, ValueError) as exc:
        # No stack: this is a handled skip, and it runs on a polled list
        # endpoint. A full traceback per occurrence per poll is what buried
        # the real signal during the 2026-08-31 incident.
        logger.warning("Skipping artifact with invalid identity: %s (%s)", folder, exc)
        return None

    prepared = _prepare_artifact_card(
        folder,
        idx,
        artifact_id=artifact_id,
        meta=meta,
        project_id=project_id,
        project_name=project_name,
        pinned_folder=_pinned_folder,
        pinned_root=_pinned_root,
        scope=scope,
        artifacts_base=artifacts_base,
        project_label=project_label,
    )
    if prepared is None:
        return None
    prepared.card.modified = _is_modified(
        prepared.io_folder,
        prepared.page,
        prepared.mtime_seconds,
        artifacts_base=prepared.io_root,
        published_map=prepared.published_map,
        pinned_folder=_pinned_folder,
    )
    return prepared.card


def _listed_card_for_pinned_folder(
    folder: Path,
    idx: int,
    *,
    project_id: str | None,
    project_name: str,
    pinned_folder: PinnedDir,
    pinned_root: PinnedDir,
    artifacts_base: Path,
) -> ArtifactCard | None:
    """Build one list card through a call graph containing no artifact writes.

    The caller names the card's artifacts root, so its serve URL is built from
    that root and the project name, never by scanning for whose project it is.
    """
    from cowork.services.artifact_identity import read_full_id

    try:
        artifact_id, meta = read_full_id(pinned_folder)
    except (OSError, ValueError) as exc:
        # No stack: this is a handled skip, and it runs on a polled list
        # endpoint. A full traceback per occurrence per poll is what buried
        # the real signal during the 2026-08-31 incident.
        logger.warning("Skipping artifact with invalid identity: %s (%s)", folder, exc)
        return None

    prepared = _prepare_artifact_card(
        folder,
        idx,
        artifact_id=artifact_id,
        meta=meta,
        project_id=project_id,
        project_name=project_name,
        pinned_folder=pinned_folder,
        pinned_root=pinned_root,
        # No scan: artifacts_base and project_name name the card's project.
        scope=None,
        artifacts_base=artifacts_base,
    )
    if prepared is None:
        return None
    prepared.card.modified = _is_modified_read_only(
        prepared.io_folder,
        prepared.page,
        prepared.mtime_seconds,
        artifacts_base=prepared.io_root,
        published_map=prepared.published_map,
    )
    return prepared.card


def _pinned_directory_path(directory: PinnedDir | None) -> Path | None:
    """A stable path view of an open directory for path-oriented card helpers.

    Org mode runs on Linux, where procfs exposes an open directory descriptor as
    a traversable path.  macOS/Windows are local-only and retain their ordinary
    path behavior.  A Linux deployment without procfs fails closed instead of
    falling back to a swappable shared-EFS name.
    """
    if directory is None:
        return None
    if directory.fd is None or not sys.platform.startswith("linux"):
        return directory.path
    candidate = Path("/proc/self/fd") / str(directory.fd)
    try:
        return candidate if candidate.is_dir() else None
    except OSError:
        return None


def loose_file_status(
    folder: Path, file: Path, *, published_map: dict | None = None
) -> ArtifactStatusView:
    """The status of a file with no metadata.json, from its folder's publish
    record, read once."""
    if published_map is None:
        published_map = _load_published_map(folder)
    return ArtifactStatusView.of_access(
        published_access_view(folder, file, published_map=published_map),
        published_url=_published_url_for(folder, file, published_map=published_map),
    )


def artifact_status_for_resolved(artifact: Path, *, scope: TenantScope | None) -> ArtifactStatusView:
    """Fresh owner-side status for an already resolved artifact path.

    The HTTP boundary resolves an untrusted request through
    :func:`resolve_artifact_path` once, then calls this function. Keeping the
    resolved-path operation separate prevents status computation from walking a
    request string a second time after its containment decision.

    Reuses ``card_for_folder`` so the preview viewer's in-place refresh can
    never disagree with the listing. Returns the published/modified/access
    subset only — the cheap read the viewer polls on window focus to light up
    the "Update" button when the artifact changes underneath an open preview.
    """
    if not isinstance(artifact, Path) or not artifact.is_absolute():
        return ArtifactStatusView()
    # Fullstack artifacts keep their primary file in a `static/` subdir, so a
    # naive `artifact.parent` would land there instead of the artifact root
    # (where metadata.json + .published.json actually live) — climb via
    # `_artifact_root_for` like `mount_preview` does.
    folder = artifact if artifact.is_dir() else _artifact_root_for(artifact, scope=scope)
    card = card_for_folder(folder, scope=scope)
    if card is None:
        # Loose / legacy file (no metadata.json anywhere up to the artifacts
        # container root).
        return loose_file_status(folder, artifact)
    # ArtifactStatusView has no field for the owner-only plaintext password,
    # so it never leaves this endpoint.
    return ArtifactStatusView.of_card(card)


def artifact_status(raw_path: str, *, scope: TenantScope | None) -> ArtifactStatusView:
    """Compatibility wrapper accepting the historical raw path string."""
    try:
        artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
    except Exception:
        return ArtifactStatusView()
    if artifact is None:
        return ArtifactStatusView()
    return artifact_status_for_resolved(artifact, scope=scope)


#: The cards a list shows, newest first.
LIST_CARDS = 80


class ListCandidate(NamedTuple):
    """One folder a list may show: the time it sorts by, its root's place in
    the list's roots (which breaks a tie), its name, and its root."""

    sort_time: float
    source_index: int
    name: str
    source: ProjectArtifacts


class ListedCards(NamedTuple):
    """What cards_for_candidates built: the cards, newest first, and the
    candidates whose folder opened and built no card. A folder lands in
    `no_card` when the read of its id raises any OSError or ValueError
    (artifact_identity.read_full_id): it holds no metadata.json, one that
    is a link or not a regular file, one with no valid id, or one whose
    read fails, as on EIO or ESTALE. It lands there too when the card
    builder finds no procfs path for the open folder or its root
    (_pinned_directory_path), on a Linux host without procfs. A folder
    that fails to open, or whose card build raises, is skipped and is in
    neither field."""

    cards: list[ArtifactCard]
    no_card: tuple[ListCandidate, ...]


def list_artifacts(sources: list[ProjectArtifacts]) -> list[ArtifactCard]:
    """Every artifact under the given roots, newest first, capped at
    LIST_CARDS.

    Roots come from the caller (see services.artifact_roots) — this function
    never discovers them, because a filesystem scan cannot tell which tenant is
    asking. The cap is pre-existing but matters more in org mode, where
    `sources` spans every project of the organization instead of one tree.

    Two passes so the cap is applied before card work, not after: a collect
    pass (list_candidates) opens each artifact once and reads only its
    `metadata.json` mtime (no card built), then a build pass
    (cards_for_candidates) walks the sorted candidates and stops once
    LIST_CARDS cards have been produced. In org mode, once the sort times are
    recorded, the list runs the collect pass only over the roots of the
    projects whose rows it cannot trust, and passes the newest rows as the
    other candidates (cowork.services.artifact_sort_times).
    """
    return cards_for_candidates(list_candidates(sources, indexes=range(len(sources)))).cards


def list_candidates(sources: list[ProjectArtifacts], *, indexes: Iterable[int]) -> list[ListCandidate]:
    """The collect pass of list_artifacts over the roots of `sources` at
    `indexes`: one candidate for each folder of those roots, with its root's
    index in `sources`, so candidates from separate calls over the same
    `sources` sort together as one walk's (cards_for_candidates). A root that
    fails to open or list gives none."""
    from cowork.services.artifact_identity import opened_artifact_root

    candidates: list[ListCandidate] = []
    for source_idx in indexes:
        source = sources[source_idx]
        try:
            with opened_artifact_root(source) as root:
                with dir_scandir(root) as entries:
                    child_names = []
                    for entry in entries:
                        # An artifact folder never starts with a dot, while the
                        # root also holds housekeeping directories that do:
                        # `.locks` from cowork.services.artifact_locks, and the
                        # `.{name}.{uuid}.tmp` scratch directories atomic writes
                        # mint. Skipping them here costs nothing. Admitting them
                        # means opening each one and discovering the missing
                        # metadata.json by exception, once per root per request.
                        if entry.name.startswith("."):
                            continue
                        try:
                            if (
                                not entry.is_symlink()
                                and entry.is_dir(follow_symlinks=False)
                            ):
                                child_names.append(entry.name)
                        except OSError:
                            continue
                for child_name in sorted(child_names):
                    # One no-follow open of the folder and one stat of its
                    # metadata.json (dir_child_stat), the least a sort by that
                    # time can cost on the file store. A folder that would not
                    # open, or holds no metadata.json, sorts last at 0; the
                    # build pass opens it no-follow again and skips it.
                    try:
                        mtime = dir_child_stat(root, child_name, "metadata.json").st_mtime
                    except OSError:
                        mtime = 0.0
                    candidates.append(ListCandidate(mtime, source_idx, child_name, source))
        except (OSError, ValueError):
            continue
    return candidates


def cards_for_candidates(candidates: Iterable[ListCandidate]) -> ListedCards:
    """The cards of `candidates`, newest first, then by root and name, capped
    at LIST_CARDS: each folder opened without following a link, and one
    that fails to open or builds no card skipped. Each candidate whose
    folder opened and built no card comes back in ListedCards.no_card,
    which says when that happens."""
    from cowork.services.artifact_identity import (
        _opened_child_directory,
        opened_artifact_root,
    )

    ordered = sorted(candidates, key=lambda item: (-item.sort_time, item.source_index, item.name))
    cards: list[ArtifactCard] = []
    no_card: list[ListCandidate] = []
    # One root open per source, not per surviving candidate: opening a root
    # costs an openat+stat per path component, so re-opening it per card
    # would undo what capping the candidates before this pass just saved.
    with ExitStack() as build_roots:
        opened_roots: dict[int, PinnedDir | None] = {}

        def _root_for(source_idx: int, source: ProjectArtifacts) -> PinnedDir | None:
            if source_idx not in opened_roots:
                try:
                    opened_roots[source_idx] = build_roots.enter_context(
                        opened_artifact_root(source)
                    )
                except (OSError, ValueError):
                    opened_roots[source_idx] = None
            return opened_roots[source_idx]

        for candidate in ordered:
            if len(cards) >= LIST_CARDS:
                break
            _mtime, source_idx, child_name, source = candidate
            root = _root_for(source_idx, source)
            if root is None:
                continue
            try:
                with _opened_child_directory(root, child_name) as pinned_folder:
                    folder = root.path / child_name
                    card = _listed_card_for_pinned_folder(
                        folder,
                        len(cards),
                        project_id=source.project_id,
                        project_name=source.project_name,
                        pinned_folder=pinned_folder,
                        pinned_root=root,
                        artifacts_base=source.base,
                    )
            except (OSError, ValueError):
                continue
            if card is None:
                no_card.append(candidate)
                continue
            cards.append(card)

    return ListedCards(cards=cards, no_card=tuple(no_card))


def _line_breaks(text: str, start: int, end: int, has_cr: bool) -> int:
    # `\r\n` is one break; a bare `\n` or `\r` is one each.
    breaks = text.count("\n", start, end)
    if has_cr:
        breaks += text.count("\r", start, end) - text.count("\r\n", start, end)
    return breaks


def count_csv_rows(text: str) -> int:
    """Count CSV records, header included, by the rules of the renderer's countCsvRows.

    The preview footer sits under a table the renderer parses, so both sides must
    agree on every input, including a quote that opens a field only at its start
    and a last record counted by the final character alone. The scan jumps from
    quote to quote and counts line breaks with str.count, so the Python loop runs
    once per quote rather than once per character.
    """
    if text.startswith("\ufeff"):
        text = text[1:]
    end = len(text)
    # read_text already turns `\r\n` and `\r` into `\n`, so this usually saves
    # two counts per segment.
    has_cr = "\r" in text
    rows = 0
    pos = 0
    while pos < end:
        quote = text.find('"', pos)
        if quote < 0:
            rows += _line_breaks(text, pos, end, has_cr)
            break
        rows += _line_breaks(text, pos, quote, has_cr)
        if quote and text[quote - 1] not in ",\n\r":
            # A quote inside a field is literal.
            pos = quote + 1
            continue
        # Skip the quoted field; `""` inside it is an escaped quote.
        close = quote + 1
        while True:
            close = text.find('"', close)
            if close < 0:
                close = end
                break
            if text.startswith('"', close + 1):
                close += 2
                continue
            break
        pos = close + 1
    if text and text[-1] not in "\n\r":
        rows += 1
    return rows


def preview_artifact(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix not in TEXT_EXTENSIONS:
        raise ValueError("Preview is available for text, Markdown, code, JSON, CSV, and HTML files")
    text = path.read_text(encoding="utf-8", errors="replace")
    preview = {
        "path": str(path),
        "title": path.name,
        "kind": KIND_BY_EXT.get(suffix, "File"),
        "mime": mimetypes.guess_type(str(path))[0] or "text/plain",
        "content": text[:PREVIEW_TEXT_MAX],
        "truncated": len(text) > PREVIEW_TEXT_MAX,
    }
    if suffix == ".csv" and preview["truncated"]:
        # The client only sees the cut content, so the total has to come from here.
        preview["total_rows"] = max(0, count_csv_rows(text) - 1)
    return preview


async def mount_preview(
    path: Path, *, scope: TenantScope | None, snapshot: PreviewSnapshot | None = None
) -> dict:
    """Register an artifact for iframe preview.

    ``path`` is already resolved inside ``scope``'s artifacts roots; ``scope``
    bounds the climb to its artifact root and keys a live backend's
    connections and launch.

    Two payload shapes share a `kind` discriminator:
      - `kind: "static"` (HTML asset bundles) — token + relUrl that
        the client loads against `/artifacts/preview-asset/`.
      - `kind: "proxy"` (fullstack apps with a `port` in metadata.json)
        — token + artifactDir + backend status; the route layer builds
        the absolute proxyUrl pointing at our forwarder.
    """
    parent = path.parent.resolve()
    # The artifact root (where metadata.json lives) is not always the
    # primary file's parent — fullstack apps keep their frontend in a
    # `static/` subdir. Resolve it explicitly for all backend lookups so
    # we read the `port` from the root, not from `static/`.
    root = _artifact_root_for(path, scope=scope, container=snapshot.root if snapshot else None)

    # Backend+frontend artifacts: detect them by a `port` field in the
    # root's metadata.json. The iframe will load through our proxy
    # endpoint instead of preview-asset.
    backend_port: int | None = None
    metadata_path = root / "metadata.json"
    if metadata_path.is_file():
        try:
            backend_port = ArtifactMetadata.parse(metadata_path.read_text(encoding="utf-8")).port
        except Exception:
            backend_port = None

    if backend_port is not None:
        # Proxy mode. In org mode this must refuse before registering
        # anything: the token minted below maps into _PREVIEW_MOUNTS, and
        # cowork.services.preview_proxy re-reads `port` from this artifact's
        # own (agent-writable) metadata.json on every proxied request, then
        # issues an httpx call to 127.0.0.1:<port> carrying the caller's
        # method, path, query, headers and body. _ensure_backend_running
        # already refuses to launch a backend here (see `_org_mode`), but
        # that alone does not stop the registration: any org's agent could
        # still point `port` at an unrelated loopback listener inside this
        # pod and use the mount as an SSRF pivot, backend running or not.
        if _org_mode():
            raise ValueError(_NO_EXEC_DETAIL)
        # Under the code sandbox no backend can run, so no proxy token is
        # minted either: the proxy would forward to whatever loopback port
        # the agent writes into metadata.json.
        if code_sandbox_on():
            raise BackendPreviewRefused(backends_off_message())
        if _backends_cross_people():
            raise BackendPreviewRefused(_SHARED_PROJECT_BACKEND_DETAIL)
        # Register the artifact root (where metadata.json and the live port
        # live) so the proxy endpoint reads a current port by token, then
        # auto-launch the backend if dead. Returns without `proxyUrl`; the
        # route layer fills it in using the incoming Request URL so the
        # absolute URL matches whatever host/scheme the client used to
        # reach us.
        if snapshot is None:
            backend = await _ensure_backend_running(root, backend_port, scope=scope)
        else:
            backend = await _ensure_backend_running(
                root, backend_port, scope=scope, project_root=snapshot.selection.source.trusted_anchor,
                snapshot=snapshot,
            )
        if snapshot is not None and not snapshot.selection.current():
            raise FileNotFoundError("Preview directory changed")
        root_token = _register_preview(root, snapshot)
        display_root = root
        if snapshot is not None:
            display_root = (snapshot.selection.source.base / snapshot.selection.slug
                            / root.relative_to(snapshot.root))
        return {
            "kind": "proxy",
            "token": root_token,
            "artifactDir": str(display_root),
            "port": backend.port if backend.running else backend_port,
            "backendRunning": backend.running,
            "launchError": "" if backend.running else backend.detail,
            # Fullstack apps publish from the artifact root, `.published.json`
            # keyed by the primary file name — surface the published state so
            # the viewer shows the "Published" pill for backend artifacts too.
            "publishedUrl": _published_url_for(root, path),
            **_published_access_for(root, path),
        }

    # Static (HTML) branch — same behaviour as before, with an explicit
    # `kind` discriminator so the client doesn't have to infer.
    if path.suffix.lower() != ".html":
        raise ValueError("Preview mount is only available for HTML artifacts")
    if snapshot is not None and not snapshot.selection.current():
        raise FileNotFoundError("Preview directory changed")
    token = _register_preview(parent, snapshot)

    return {
        "kind": "static",
        "token": token,
        "entry": path.name,
        "relUrl": f"/artifacts/preview-asset/{token}/{path.name}",
        "serveUrl": (f"/api/v1/artifacts/preview-asset/{token}/{quote(path.name)}"
                     if snapshot else serve_url_for(path, scope=scope)),
        # Route through _published_url_for so a soft-deleted (published=False)
        # record reports an empty URL — matching the artifact grid and the
        # fullstack branch, instead of surfacing a dead 4nton.ai link.
        "publishedUrl": _published_url_for(parent, path),
        **_published_access_for(parent, path),
    }


def preview_mount_for(
    token: str, *, scope: TenantScope | None, adopted: Collection[ProjectRow] = ()
) -> Path | None:
    """The directory ``token`` mounts, only when it lies inside one of
    ``scope``'s artifacts roots; None otherwise, the same answer as an unknown
    token.

    The registry is process-wide, and the asset route has no other owner to
    check, so a token minted for another person's artifact must not serve its
    files to whoever presents it.
    """
    mounted = _PREVIEW_MOUNTS.get(token)
    if mounted is None:
        return None
    snapshot = _ADOPTED_SNAPSHOTS.get(token)
    if snapshot is not None and not snapshot.selection.current():
        return None
    # Desktop has one user and org mode has no mounts, so the per-asset scan
    # guards nobody there; skipping it keeps a 30-asset preview from rescanning
    # and resolving every project folder on each sub-asset request and stalling
    # the event loop. The scan runs only where identity headers are trusted.
    if not get_app_settings().trust_identity_headers:
        return mounted
    try:
        # A chosen folder's mount is a private copy; the folder it was copied
        # from is what must lie in the caller's roots.
        owned = Path(snapshot.selection.source.base) if snapshot is not None else mounted
        resolved = owned.resolve(strict=False)
    except OSError:
        return None
    for container in _artifact_dirs_for(scope=scope, adopted=adopted):
        try:
            resolved.relative_to(container.resolve())
        except (ValueError, OSError):
            continue
        return mounted
    return None


# Static artifact extensions a user can publish to a MindsHub web page.
# `.html` is served as-is; `.md` is rendered to a styled HTML page first
# (see `publish._render_markdown_to_html`). Fullstack artifacts bypass this —
# they publish their directory regardless of the primary file's suffix.
# Files that aren't web pages (PDF, Word, ...) publish too, as a page of their
# own (`file_page.PUBLISHABLE_FILE_SUFFIXES`, ENG-4687), but aren't listed by
# `html_artifacts`: in a page's folder they are its supporting files.
PUBLISHABLE_STATIC_SUFFIXES = (".html", ".md")
_PUBLISHABLE_LIST_LIMIT = 40


def is_non_content_path(path: Path, container: Path) -> bool:
    """True when `path` is not artifact content: its first component inside the
    artifact folder is in anton's `NON_CONTENT_NAMES` (`static/prd.md` is
    content), it lies in a revision journal at any depth, or it is Python
    bytecode at any depth inside the artifact folder.

    `container` is an artifacts dir whose direct children are artifact folders.
    A path outside it is not judged here and returns False.
    """
    try:
        parts = path.resolve().relative_to(container.resolve()).parts
    except (OSError, ValueError, RuntimeError):
        return False
    return (
        REVISIONS_DIRNAME in parts
        or (len(parts) > 1 and parts[1] in NON_CONTENT_NAMES)
        or any(is_bytecode_name(part) for part in parts[1:])
    )


class _PublishableCandidate(NamedTuple):
    mtime_ns: int
    path: Path
    size: int
    published_dir: Path
    title: str


def _humanize(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").title()


def _publishable_in_folder(
    folder: Path, container: Path, fullstack_types: frozenset[str]
) -> list[_PublishableCandidate]:
    """Publishable candidates of one artifact folder: one per static page, or a
    single entry for a fullstack app."""
    # `iter_content_files` already drops top-level non-content names; only a
    # nested revision journal is left to skip.
    pages = [
        (path, st)
        for path, st in iter_content_files(folder)
        if path.suffix.lower() in PUBLISHABLE_STATIC_SUFFIXES
        and REVISIONS_DIRNAME not in path.relative_to(folder).parts
    ]
    meta = _load_metadata(folder) if (folder / "metadata.json").is_file() else None
    meta = meta or ArtifactMetadata.empty()
    if is_widget(meta.display):
        # A widget is never published (publish.WidgetPublishRefused).
        return []
    if meta.type not in fullstack_types:
        return [
            _PublishableCandidate(st.st_mtime_ns, path, st.st_size, path.parent, _humanize(path.stem))
            for path, st in pages
        ]

    # Fullstack apps are found by their metadata, not by having a page, so an
    # app whose primary is not HTML/Markdown is still listed.
    newest = max(pages, key=lambda page: page[1].st_mtime_ns, default=None)
    primary = meta.primary
    entry_path = folder / primary if primary else None
    if entry_path is None or not entry_path.is_file() or is_non_content_path(entry_path, container):
        entry_path = newest[0] if newest else None
    if entry_path is None:
        return []
    try:
        st = entry_path.stat()
    except OSError:
        return []
    mtime_ns = newest[1].st_mtime_ns if newest else st.st_mtime_ns
    title = meta.name or _humanize(folder.name)
    return [_PublishableCandidate(mtime_ns, entry_path, st.st_size, folder, title)]


def html_artifacts(*, scope: TenantScope | None, adopted: Collection[ProjectRow] = ()) -> list[dict]:
    """List the most recently changed publishable files (HTML + Markdown)
    across the artifacts tree of every project of ``scope``.

    `.md` files publish as rendered HTML pages (see `publish.py`), so they
    belong in this list alongside `.html`. Fullstack apps keep their pages
    inside `static/`; they're surfaced as a single entry per artifact root
    (titled by the root's metadata), not one row per page. Non-content files
    (README, generation inputs, revision copies) and symlinks are not listed.
    """
    fullstack_types = _fullstack_types()
    candidates: list[_PublishableCandidate] = []
    for container in _artifact_dirs_for(scope=scope, adopted=adopted):
        try:
            with os.scandir(container) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    candidates.extend(_publishable_in_folder(path, container, fullstack_types))
                elif entry.is_file(follow_symlinks=False) and path.suffix.lower() in PUBLISHABLE_STATIC_SUFFIXES:
                    # Legacy loose file directly in the container.
                    st = entry.stat(follow_symlinks=False)
                    candidates.append(
                        _PublishableCandidate(st.st_mtime_ns, path, st.st_size, container, _humanize(path.stem))
                    )
            except OSError:
                continue
    newest = heapq.nlargest(_PUBLISHABLE_LIST_LIMIT, candidates, key=lambda c: c.mtime_ns)
    return [
        {
            "title": c.title,
            "path": str(c.path),
            "bytes": c.size,
            "publishedUrl": _published_url_for(c.published_dir, c.path),
            "reportId": _report_id_for(c.published_dir, c.path),
        }
        for c in newest
    ]


# ─── Backend-artifact auto-launch ─────────────────────────────────
#
# When the user opens preview for a `fullstack-stateful-app` artifact,
# its `metadata.json` records the TCP port the backend bound to. That
# backend may or may not still be alive — the session that launched it
# could be gone, the server might have been restarted, the process
# might have crashed. Rather than refuse to preview, we probe the port
# and try to bring the backend back up if it's down: delegate to anton's
# `launch_artifact_backend` so the spawn semantics (slug-keyed venv,
# requirements.txt install, `--port` flag, HTTP+TCP readiness probe)
# match Anton's own `launch_backend` tool exactly. The new port is
# persisted back to metadata.json so the proxy and future opens see it.

def _launch_lock(*, project_root: Path, slug: str) -> asyncio.Lock:
    key = (str(project_root), slug)
    lock = _BACKEND_LAUNCH_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _BACKEND_LAUNCH_LOCKS[key] = lock
    return lock


def _probe_port(port: int, *, timeout: float = 0.3) -> bool:
    """True iff something is accepting TCP connections on 127.0.0.1:<port>."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _launched_live_on(*, project_root: Path, slug: str, port: int) -> bool:
    """Whether a backend this server launched for ``project_root`` and
    ``slug`` is still running, on ``port``."""
    entry = _LAUNCHED_BACKENDS.get(str(project_root), {}).get(slug)
    if entry is None:
        return False
    backend = LaunchedBackend.from_entry(entry)
    return backend.port == port and backend.live


def _backend_answers(
    *, project_root: Path, slug: str, port: int, scope: TenantScope | None
) -> bool:
    """Whether the artifact's own backend already listens on ``port``.

    On the desktop a listener on the port is enough: the agent's own
    `launch_backend` tool starts backends this server never tracks. Where
    projects are partitioned it is not, because ports are reused: by the time
    a person previews, the port in their metadata.json can belong to another
    person's backend, which runs with that person's connection secrets. There
    only a live backend this server launched for that project root and slug,
    on that port, counts; any other listener gets a backend of the caller's
    own started beside it.
    """
    if not _probe_port(port):
        return False
    if scope is None or not scope.partitioned_for(PersonalResource.PROJECTS):
        return True
    return _launched_live_on(project_root=project_root, slug=slug, port=port)


def backend_port_is_the_callers(
    artifact_dir: Path, *, port: int, scope: TenantScope | None
) -> bool:
    """Whether the preview proxy may forward ``scope``'s request for the
    artifact at ``artifact_dir`` to ``port``, the one its metadata.json names.

    Where projects are partitioned, only to a live backend this server
    launched for that artifact's project root and slug, on that port, as
    `_backend_answers` counts at mount: once the caller's backend exits,
    another person's next launch can take its port while the caller's token
    still resolves. Anywhere else, any port, as `_backend_answers` counts any
    listener there.
    """
    if scope is None or not scope.partitioned_for(PersonalResource.PROJECTS):
        return True
    project_root = _resolve_project_root(artifact_dir, scope=scope)
    return project_root is not None and _launched_live_on(
        project_root=project_root, slug=artifact_dir.name, port=port
    )


def _backends_cross_people() -> bool:
    """Whether one live backend would serve several people's connections: on
    a deployment that trusts identity headers, with projects shared and
    connections personal. Everyone reads the one artifact folder, so they
    share its preview token and the port its metadata.json names, which the
    proxy follows on every request, while the backend runs with the secrets
    of whoever launched it. A backend per person doesn't help: each launch
    rewrites that one port."""
    settings = get_app_settings()
    return (
        settings.trust_identity_headers
        and PersonalResource.CONNECTIONS in settings.personal_resources
        and PersonalResource.PROJECTS not in settings.personal_resources
    )


def _resolve_project_root(artifact_dir: Path, *, scope: TenantScope | None) -> Path | None:
    """The registered project root of ``scope`` that owns this artifact dir.

    `artifact_dir` is the parent of the primary file (e.g.
    `<project>/.anton/artifacts/<slug>/`). We walk back to the registered
    project root by checking ancestors against `_registered_project_dirs`.
    Returns None when the dir isn't under any of the scope's projects — in
    which case auto-launch is a non-starter anyway.
    """
    try:
        artifact_resolved = artifact_dir.resolve()
    except OSError:
        return None
    registered = _registered_project_dirs(scope=scope)
    for parent in (artifact_resolved, *artifact_resolved.parents):
        if parent in registered:
            # The registered entry, equal to the ancestor: the caller hands it
            # to the code sandbox, so it is a path this module listed rather
            # than one built from the request's artifact path.
            return next(root for root in registered if root == parent)
    return None


async def _ensure_backend_running(
    artifact_dir: Path, port: int, *, scope: TenantScope | None, project_root: Path | None = None,
    snapshot: PreviewSnapshot | None = None,
) -> BackendStatus:
    """Bring up the artifact's backend if it isn't already listening.

    Running, `detail` is "already_running" or "launched", and the port may
    differ from ``port`` when the helper had to allocate a fresh free one.
    Down and not startable, `detail` carries the reason.

    In org mode this always refuses; see `_org_mode`. The no-exec check is
    deployment-wide, so a personal partition launches like the desktop does.
    Under the code sandbox it refuses too, before the scratchpad pool is
    touched: the pool's venv check and install would run the venv's Python.
    """
    if _org_mode():
        return BackendStatus(running=False, detail=_NO_EXEC_DETAIL, port=0)
    if code_sandbox_on():
        return BackendStatus(running=False, detail=backends_off_message(), port=0)

    slug = artifact_dir.name
    # The project root first, so nothing about the port is reported for an
    # artifact outside the caller's own projects.
    if project_root is None:
        project_root = _resolve_project_root(artifact_dir, scope=scope)
    if project_root is None:
        return BackendStatus(running=False, detail="Artifact is not in a registered project.", port=0)
    if snapshot is not None:
        async with _launch_lock(project_root=project_root, slug=slug):
            entry = _LAUNCHED_BACKENDS.get(str(project_root), {}).get(slug, {})
            previous = entry.get("preview_snapshot")
            process = LaunchedBackend.from_entry(entry)
            if (previous is not None and process.live and process.port
                    and previous.matches(snapshot)):
                _record_backend_port(artifact_dir, process.port)
                return BackendStatus(True, "already_running", process.port)
            return await _launch_backend_locked(
                artifact_dir, project_root=project_root, scope=scope, snapshot=snapshot
            )
    if _backend_answers(project_root=project_root, slug=slug, port=port, scope=scope):
        return BackendStatus(running=True, detail="already_running", port=port)

    # Serialize launches per project root and slug: two partitions can each
    # hold an artifact with the same slug. Whichever request wins the lock
    # does the actual work; the rest just re-probe after it releases.
    async with _launch_lock(project_root=project_root, slug=slug):
        if _backend_answers(project_root=project_root, slug=slug, port=port, scope=scope):
            return BackendStatus(running=True, detail="already_running", port=port)
        return await _launch_backend_locked(artifact_dir, project_root=project_root, scope=scope)


def _record_backend_port(artifact_dir: Path, port: int) -> None:
    """Write the relaunched backend's port into metadata.json, changing only
    that key. Backends launch only with the sandbox off, so the file is
    written as on the desktop: in place, through a metadata.json the project
    links. The encoding is metadata.json's own (ArtifactMetadata.encoded), so
    on Windows the file gets LF line ends."""
    meta_path = artifact_dir / "metadata.json"
    latest = ArtifactMetadata.parse(meta_path.read_text(encoding="utf-8"))
    meta_path.write_bytes(latest.with_value("port", port).encoded())


async def _launch_backend_locked(
    artifact_dir: Path, *, project_root: Path, scope: TenantScope | None,
    snapshot: PreviewSnapshot | None = None,
) -> BackendStatus:
    """Spawn the artifact's backend via anton's shared launcher.

    The slug-keyed scratchpad venv (provisioned by Anton when the agent
    built the artifact, inside `project_root`'s workspace) is the python
    interpreter; `requirements.txt` in the artifact folder is installed
    before spawn; the launcher picks a free port and passes `--port <port>`
    to the script. New port is persisted into `metadata.json` so the proxy
    reads a current value on its next request. The datasource secrets come
    from `scope`'s own connections.
    """
    from anton.core.artifacts.backend_launcher import launch_artifact_backend

    from cowork.services.scratchpad_runtime import WorkspaceScopedPool

    slug = artifact_dir.name
    # anton refuses a backend whose pool carries a policy, so a launch that
    # got past the refusal in _ensure_backend_running still runs nothing.
    cell_sandbox = build_cell_sandbox(scope=scope, project_dir=project_root)
    pool = WorkspaceScopedPool(
        str(project_root),
        cell_sandbox=cell_sandbox,
        seatbelt_sandbox=None if cell_sandbox is not None else build_seatbelt_sandbox(project_dir=project_root),
    )

    # Inject the secrets of datasources the artifact declared in metadata.json
    # into the backend subprocess only — NOT the cowork server's global
    # os.environ. The backend is a separate subprocess, so we build an
    # explicit env mapping and let the launcher merge it for the spawn.
    extra_env: dict[str, str] = {}
    try:
        meta = _load_metadata(artifact_dir) or ArtifactMetadata.empty()
        datasources = meta.datasources
        if datasources:
            from cowork.services.connectors.persist import turn_vault_for_scope

            vault = turn_vault_for_scope(scope)
            # The agent writes metadata.json, so a comparison side could name a
            # connection its turn is kept from: its backend gets none of those.
            from cowork.services.projects import path_in_comparison_sandbox

            comparison_side = path_in_comparison_sandbox(project_root)
            for ds in datasources:
                engine, name = ds.engine, ds.name
                if not engine or not name:
                    continue
                if comparison_side:
                    from cowork.services.comparisons import _blocked

                    if _blocked(engine):
                        logger.info(
                            "Comparison side's backend %s declared blocked connector %s; not passed",
                            slug, engine,
                        )
                        continue
                env = vault.env_for(engine, name)
                if env is None:
                    logger.warning(
                        "Datasource %s/%s declared by artifact %s not found in vault — skipping",
                        engine, name, slug,
                    )
                    continue
                extra_env.update(env)
    except SealedRecordError as error:
        # A sealed connection that won't open keeps the backend down, naming
        # it, rather than starting it without that connection.
        logger.error(
            "A saved connection can't be opened, so the app backend doesn't start",
            extra={"event": "sealed_connection_unopenable", "connection": error.connection, "reason": error.cause},
        )
        return BackendStatus(running=False, detail=str(error), port=0)
    except Exception:
        logger.warning(
            "Could not build datasource env for backend launch of %s", slug, exc_info=True
        )

    # anton's default health_timeout is 10s — too short for artifacts
    # that do slow IO (HTTP fetches with retry/backoff, large model
    # loads, etc.) before binding their port. The launcher would
    # otherwise terminate a perfectly healthy backend just because it
    # didn't finish startup yet. 45s leaves room for retries without
    # making the user wait forever on a truly stuck script — anton
    # terminates the proc on timeout.
    # ds_env replaces the inherited DS_* instead of merging over them, so the
    # backend sees only what it declared. Absent on an older anton pin.
    import inspect

    launcher_params = inspect.signature(launch_artifact_backend).parameters
    launch_kwargs: dict = {"ds_env": extra_env} if "ds_env" in launcher_params else {"extra_env": extra_env}
    if snapshot is not None:
        if "preview_directory" not in launcher_params:
            return BackendStatus(running=False, port=0, detail="Update Anton to start this existing-folder preview.")
        launch_kwargs["preview_directory"] = snapshot.temporary
    # The preview only needs the backend up. Without reuse, a preview that
    # waited on anton's folder lock behind the agent's launch would stop the
    # backend the agent has just started and returned. Where projects are
    # partitioned the proxy trusts only backends this server launched, so
    # those keep starting their own. Absent on an older anton pin.
    if snapshot is None and "reuse_running" in launcher_params and (
        scope is None or not scope.partitioned_for(PersonalResource.PROJECTS)
    ):
        launch_kwargs["reuse_running"] = True

    result = await launch_artifact_backend(
        slug=slug,
        artifact_folder=artifact_dir,
        scratchpad_pool=pool,
        tracked_backends=_LAUNCHED_BACKENDS.setdefault(str(project_root), {}),
        **launch_kwargs,
        health_timeout=45.0,
    )
    if isinstance(result, str):
        # Helper returned an error string. Strip the redundant "Error: "
        # prefix so the message reads naturally in the preview pane.
        detail = result[len("Error: "):] if result.startswith("Error: ") else result
        return BackendStatus(running=False, detail=detail, port=0)

    new_port = int(result["port"])
    if snapshot is not None:
        # The process can outlive its first mount token and uses this directory as its cwd.
        _LAUNCHED_BACKENDS[str(project_root)][slug]["preview_snapshot"] = snapshot
    # Persist the new port directly to metadata.json. The proxy reads
    # metadata.json on every request — without this write it would keep
    # dialing the stale port even though the backend is healthy on a
    # different one.
    try:
        _record_backend_port(artifact_dir, new_port)
    except Exception as exc:
        # Metadata write failure shouldn't abort an otherwise-working
        # relaunch — the backend is up and we return the new port. But
        # the proxy will keep dialing the stale port until the next
        # successful write.
        logger.warning("Could not persist backend port to metadata: %s", exc)

    if result.get("reused"):
        return BackendStatus(running=True, detail="already_running", port=new_port)
    logger.info(
        "Auto-launched artifact backend via anton helper: slug=%s port=%d pid=%s",
        slug, new_port, result.get("pid"),
    )
    return BackendStatus(running=True, detail="launched", port=new_port)


def stop_project_backends(project_root: str | Path) -> None:
    """Stop the backends launched for one project, for a project going away."""
    root = Path(project_root)
    for key in {str(root), str(root.resolve())}:
        for entry in list(_LAUNCHED_BACKENDS.pop(key, {}).values()):
            backend = LaunchedBackend.from_entry(entry)
            if backend.live:
                try:
                    backend.proc.terminate()
                except (OSError, ProcessLookupError):
                    pass


def shutdown_launched_backends() -> None:
    """Terminate every backend cowork-server itself launched.

    Synchronous: we schedule `proc.terminate()` (which is non-blocking on
    `asyncio.subprocess.Process`) without awaiting `proc.wait()`. The
    server is exiting anyway, and PR_SET_PDEATHSIG on Linux already makes
    the kernel SIGTERM the backends when we go. macOS relies on the
    explicit `terminate()` call.
    """
    for project_root, backends in list(_LAUNCHED_BACKENDS.items()):
        for entry in list(backends.values()):
            backend = LaunchedBackend.from_entry(entry)
            if backend.live:
                try:
                    backend.proc.terminate()
                except (OSError, ProcessLookupError):
                    pass
        _LAUNCHED_BACKENDS.pop(project_root, None)
