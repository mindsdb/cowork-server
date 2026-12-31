"""Project file-browsing endpoints.

Ported from cowork/server/routes/projects.py in the old server.
This is not necessarily final state — it was migrated to eliminate
compat stubs and may be refactored later.
"""

import asyncio
import errno
import io
import logging
import mimetypes
import ntpath
import os
import secrets
import stat
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Annotated, Any, BinaryIO, NamedTuple
from uuid import UUID

from anton.core.artifacts import staging_contract as sc
from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from cowork.api.body_limits import UploadFormRoute
from cowork.api.v1.content_disposition import attachment_disposition
from cowork.api.v1.endpoints.connectors.sharepoint import (
    _KEY_NO_LONGER_WORKS,
    _granted_site,
    _stored_connection,
)
from cowork.preview_host.listener import current_preview_listener, preview_url
from cowork.api.v1.permissions import AuthenticatedInOrgMode, DesktopOnly, WindowProof, require
from cowork.api.v1.pinned_response import PinnedStreamingResponse

from cowork.common.logger import log_context
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_replace,
    dir_rmdir,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    open_pinned_child,
    opened_subdir_nofollow,
    pinned_dir,
    read_bounded,
    safe_join,
    validated_child_name,
    write_all,
)
from cowork.common.private_project import (
    PrivateFolderRefused,
    check_before_reading,
    private_project_folder,
    set_file_mode,
    set_private_file_mode,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import (
    ScopedSession,
    ScopedSessionDep,
    TenantScope,
    get_tenant_scope,
)
from cowork.db.units import FilesystemBusy, run_efs, run_efs_cleanup, run_efs_unit
from cowork.models.project import Project
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.principal import Principal, get_principal
from cowork.schemas.project_files import (
    CANONICAL_PROJECT_MEMORY_PATHS,
    ProjectFileDeleteResponse,
    ProjectFileListResponse,
    ProjectFileReadResponse,
    ProjectFileWriteResponse,
    ProjectInstructionsResponse,
    ProjectUploadResponse,
    ProjectUploadResult,
)
from cowork.schemas.shared_resources import MutableResourceCapabilities
from cowork.services import artifact_bundle, folder_listing
from cowork.schemas.sharepoint import (
    SharePointImportedFile,
    SharePointImportResponse,
    SharePointSkippedItem,
)
from cowork.services.artifact_ownership import (
    project_root_source,
    provenance_origin,
    resolve_artifact_owners,
)
from cowork.services.artifact_permissions import _OWNER_UNKNOWN, require_artifact_owner
from cowork.services.artifact_roots import (
    _ARTIFACTS_SUBPATH,
    CONVERSATIONS_DIRNAME,
    PROJECT_FILES_DIRNAME,
    REMOVED_DIRNAME,
    SERVER_PROJECT_FOLDERS,
    ArtifactLocation,
    ProjectRow,
    artifact_location,
    recorded_location,
    is_artifact_housekeeping,
    recorded_source,
    workspace_conversation_id,
)
from cowork.services.artifact_visibility import ArtifactFacts, Settled, ask_off_loop, settle
from cowork.services.artifacts import ProjectArtifacts, _is_the_projects_secrets
from cowork.services.connectors.sharepoint import (
    DownloadBudget,
    SharePointClient,
    SharePointError,
    SharePointErrorKind,
)
from cowork.services.files import UPLOAD_COPY_CHUNK_BYTES, _open_workspace_folder
from cowork.services.project_file_copy import (
    CopyComparison,
    CopyLockBusy,
    copy_matches_current_file,
    copy_record_lock,
    copy_record_path,
    open_copy_workspace,
)
from cowork.services.project_file_view import ABSENT_ERRNOS, NOT_A_PROJECT_FILE_NAME, ordinary_path
from cowork.services.upload_types import UnsupportedFileType, check_text, checked_upload
from cowork.services.projects import ProjectService
from cowork.services.product_permissions import require_product_permission
from cowork.services.shared_resources import (
    PROJECT,
    PROJECT_INSTRUCTIONS,
    SharedResourceAccess,
    project_resource_key,
)


logger = logging.getLogger(__name__)

# AuthenticatedInOrgMode, declared explicitly: ScopedSessionDep already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py. (preview_asset checks a mount token
# instead of taking ScopedSessionDep, but the token is scoped per-mount, not
# a bypass, so it needs nothing of its own here.)
router = APIRouter(route_class=UploadFormRoute, dependencies=[Depends(require(AuthenticatedInOrgMode))])

ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]

ANTON_INSTRUCTIONS_FILENAME = "anton.md"
TEXT_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB

#: How long a preview token stays usable. Long enough that a preview left open
#: keeps loading its sub-assets, short enough that a token which escapes the
#: browser it was minted in dies the same session.
PREVIEW_TOKEN_TTL_SECONDS = 30 * 60

#: Most live preview mounts one process holds. A mount is a few hundred bytes
#: and only one browser tab spends each one, so a real deployment sits in the
#: tens; the cap is here because nothing but the TTL evicts, and the container
#: limit is 256Mi.
PREVIEW_MOUNT_LIMIT = 2048


def _workspaces_private(scope: TenantScope) -> bool:
    """Whether `conversations/<id>/` is a per-conversation PRIVATE workspace
    under `scope`: org mode, or a trusted-identity deployment that shares a
    project while keeping conversations per person. Elsewhere (desktop, the
    operator view, a partition's own projects) every workspace is the one
    reader's, so nothing is kept apart."""
    return scope.org_mode or (
        scope.personal
        and scope.partitioned_for(PersonalResource.CONVERSATIONS)
        and not scope.partitioned_for(PersonalResource.PROJECTS)
    )


def _workspace_segment(rel_posix: str) -> str | None:
    """The `<id>` of a `conversations/<id>` path, or None for a shared project file.
    Case-folded: a case-insensitive disk opens the same folder for any spelling."""
    parts = rel_posix.split("/", 2)
    if len(parts) < 2 or parts[0].casefold() != CONVERSATIONS_DIRNAME:
        return None
    return parts[1]


@dataclass(frozen=True)
class _PreviewMount:
    """A directory one preview token may read, and who may read it.

    The token is a bearer string in a URL, so an iframe can load it and a
    screenshot, a proxy log or a browser history can leak it. The record is
    therefore what carries the authority, not the string: whoever presents the
    token still has to be the member it was minted for, in the organization it
    was minted in, before it expires.

    Being the minter is not enough on its own, because a mount grants a whole
    directory and the directory it grants may sit ABOVE the private workspaces.
    An .html at the project root mounts the project root, and every member's
    `conversations/<id>/` hangs off it. So the record also carries the project
    root and which workspace, if any, the mounted file lived in, and
    `serves` refuses a path that reaches into a different one.
    """

    parent: Path
    project_base: Path
    workspace: str | None
    org_id: str | None
    user_id: str | None
    # Whether conversation workspaces are private under the scope that minted
    # this token (org mode, or a shared project with per-person conversations).
    # The token stores it so the session-free asset route keeps the decision
    # without re-reading the scope.
    workspaces_private: bool
    expires_at: float
    # In org mode one project's artifacts tree holds every member's artifacts,
    # some hidden from others, so a mount reaches only the artifact folder its file
    # was minted in and those the minter could see at the mint. A folder made
    # after the mint stays out of reach until the page is mounted again.
    artifact_folder: ArtifactLocation | None = None
    artifacts_private: bool = False
    visible_artifacts: frozenset[ArtifactLocation] = frozenset()

    def readable_by(self, scope: TenantScope) -> bool:
        """Where projects are partitioned (org mode, or a person's partition)
        the reader must be the minter. Where projects are shared but
        conversations are private, a workspace mount must also be the minter's,
        so a teammate's token doesn't open another person's workspace. A shared
        project's root mount stays shareable (desktop has one user, the operator
        view reads everyone's)."""
        if scope.partitioned_for(PersonalResource.PROJECTS) or (
            self.workspaces_private and self.workspace is not None
        ):
            return self.org_id == scope.org_id and self.user_id == scope.user_id
        return True

    def serves(self, target: Path) -> bool:
        """Whether this mount may hand out `target`.

        Containment in `parent` is checked by the caller. This is the second
        question: a mount parented at or above `conversations/` must not be a
        way into a workspace the minter does not own. Only the workspace the
        mounted file itself lived in is reachable, and a mount taken on a shared
        file reaches no workspace at all.
        """
        if self.artifacts_private:
            try:
                parts = target.relative_to(self.project_base).parts
            except ValueError:
                return False
            if is_artifact_housekeeping(parts):
                return False
            location = artifact_location(parts)
            if (
                location is not None
                and location != self.artifact_folder
                and location not in self.visible_artifacts
            ):
                return False
        if not self.workspaces_private:
            # Nowhere keeps workspaces apart (desktop, the operator view, a
            # partition's own projects, or a deployment that shares
            # conversations too), so every path the mount contains is served.
            return True
        try:
            rel = target.relative_to(self.project_base).as_posix()
        except ValueError:
            return False
        segment = _workspace_segment(rel)
        return segment is None or segment == self.workspace


_PROJECT_PREVIEW_MOUNTS: dict[str, _PreviewMount] = {}


def _mount_workspace(target: Path, base: Path) -> str | None:
    """The `conversations/<id>` segment `target` sits in, or None when it is a
    shared project file. `_require_workspace_access` has already established
    that the caller owns it."""
    try:
        rel = target.relative_to(base.resolve()).as_posix()
    except (ValueError, OSError):
        return None
    return _workspace_segment(rel)


def _register_preview_mount(
    target: Path,
    base: Path,
    scope: TenantScope,
    *,
    visible_artifacts: frozenset[ArtifactLocation] = frozenset(),
) -> str:
    """Mint a token for `target`'s directory and bind it to the caller.

    Expired records are dropped here rather than on read: minting is rare and
    reading is per sub-asset, and nothing else ever removes an entry.

    Dropping the expired ones is not enough on its own. The old token was
    `sha256(parent)`, so N mounts of one directory reused one key and the
    registry was bounded by the number of distinct directories; a random token
    per mint means every call inserts, and nothing evicts a record that is still
    inside its 30-minute TTL. So the registry is also capped, oldest expiry
    first. Overrunning the cap costs an early 404 on the least fresh preview,
    which reloads, rather than an unbounded dict in a 256Mi container.
    """
    now = time.time()
    for stale in [t for t, m in _PROJECT_PREVIEW_MOUNTS.items() if m.expires_at <= now]:
        _PROJECT_PREVIEW_MOUNTS.pop(stale, None)
    while len(_PROJECT_PREVIEW_MOUNTS) >= PREVIEW_MOUNT_LIMIT:
        oldest = min(
            _PROJECT_PREVIEW_MOUNTS, key=lambda t: _PROJECT_PREVIEW_MOUNTS[t].expires_at
        )
        _PROJECT_PREVIEW_MOUNTS.pop(oldest, None)
    token = secrets.token_urlsafe(32)
    # Always the minter's real partition and sub, so a token minted where
    # projects are shared but conversations are private still names the one
    # person who may open a workspace mount through it.
    # `target` is already fully resolved by `_safe_relpath`, so its parent is too.
    # Resolving again would be a no-op, and it reads as a containment check that
    # has in fact already happened one frame up.
    _PROJECT_PREVIEW_MOUNTS[token] = _PreviewMount(
        parent=target.parent,
        project_base=base.resolve(),
        workspace=_mount_workspace(target, base),
        org_id=scope.org_id,
        user_id=scope.user_id,
        workspaces_private=_workspaces_private(scope),
        expires_at=now + PREVIEW_TOKEN_TTL_SECONDS,
        artifact_folder=_artifact_location_of(target, base),
        artifacts_private=scope.org_mode,
        visible_artifacts=visible_artifacts,
    )
    return token


class _FileWriteRequest(BaseModel):
    content: str


class _PreviewMountRequest(BaseModel):
    name: str
    path: str


@dataclass(frozen=True)
class _InstructionsWriteContext:
    project: Project
    access: SharedResourceAccess
    existed: bool
    previous: bytes | None
    claim: SharedResourceAttribution | None
    claim_token: str | None
    mutation_context: Any | None
    coordination_context: ExitStack


@dataclass(frozen=True)
class _InstructionsDeleteContext:
    project: Project
    access: SharedResourceAccess
    previous: bytes | None
    mutation_context: Any
    coordination_context: ExitStack


@dataclass(frozen=True)
class _ValidatedProjectPath:
    """A request path reduced to non-traversing relative components."""

    parts: tuple[str, ...]

    @property
    def value(self) -> str:
        return "/".join(self.parts)


def _validated_project_path(path: str) -> _ValidatedProjectPath:
    """Validate write/delete paths before either handler reaches the disk.

    These routes support nested project files, so a basename-only policy would
    break normal use. Splitting once and rejecting empty, dot and dot-dot
    components gives the handlers the nested shape they need without retaining
    an unchecked path expression. The later resolved-containment and dirfd /
    ``O_NOFOLLOW`` checks remain in place for symlinks and races.
    """
    if not path or len(path) > 4096 or "\x00" in path:
        raise HTTPException(status_code=400, detail="invalid path")
    cleaned = path.replace("\\", "/")
    if cleaned.startswith("/") or ntpath.splitdrive(cleaned)[0]:
        raise HTTPException(status_code=400, detail="invalid path")
    parts: list[str] = []
    for raw_part in cleaned.split("/"):
        # Keep a standard, sink-recognized sanitizer on every value retained by
        # the dependency.  The equality check preserves the route's existing
        # rejection semantics instead of silently accepting only a suffix.
        part = os.path.basename(raw_part)
        if not part or part != raw_part or part in {".", ".."}:
            raise HTTPException(status_code=400, detail="invalid path")
        parts.append(part)
    return _ValidatedProjectPath(tuple(parts))


async def _project_mutation_path(path: str) -> _ValidatedProjectPath:
    """The validation as a coroutine, so a request needs no default thread
    for it."""
    return _validated_project_path(path)


ProjectMutationPathDep = Annotated[
    _ValidatedProjectPath, Depends(_project_mutation_path)
]


def _project_name_selector(name: str) -> str:
    """Validate an HTTP project name for equality-only catalog selection."""
    selected_name = os.path.basename(name)
    if (
        not selected_name
        or selected_name != name
        or selected_name in {".", ".."}
        or "\\" in selected_name
        or "\x00" in selected_name
    ):
        raise HTTPException(status_code=404, detail="Project not found")
    return selected_name


@contextmanager
def _opened_project_directory_inventory(
    scoped: ScopedSession,
) -> Iterator[tuple[tuple[str, PinnedDir | None], ...]]:
    """Open every scoped project root before a request name selects one.

    This context intentionally has no request-derived argument. Each root is
    built from its scoped database row and pinned before the inventory reaches
    the caller. The surrounding ``ExitStack`` keeps every descriptor alive
    while the caller compares names and closes all of them on every exit path.
    """
    service = ProjectService(scoped)
    projects = service.list_projects()
    with ExitStack() as resources:
        opened: list[tuple[str, PinnedDir | None]] = []
        for project in projects:
            name = str(project.name)
            directory: PinnedDir | None = None
            try:
                # Preserve the historical self-heal for a missing project
                # directory before attempting to pin the row's stored path.
                service.ensure_dir_exists(project)
                path = Path(project.path)
                child_name = os.path.basename(path.name)
                if (
                    not child_name
                    or child_name != path.name
                    or child_name in {".", ".."}
                ):
                    raise ValueError("invalid project directory name")

                # Pin the projects-store directory itself without following a
                # link, then open the project as its descriptor-relative child.
                # Opening ``path`` directly with O_NOFOLLOW protects the final
                # component but still lets a swapped ``path.parent`` redirect
                # the lookup before that final open.
                parent = resources.enter_context(
                    pinned_dir(path.parent, nofollow_base=True)
                )
                directory = open_pinned_child(parent, child_name)
                resources.callback(directory.close)
            except (OSError, TypeError, ValueError):
                pass
            opened.append((name, directory))
        yield tuple(opened)


@contextmanager
def _opened_selected_project_directory(
    project_name: str,
    scoped: ScopedSession,
) -> Iterator[PinnedDir]:
    """Select one already-pinned scoped project directory by exact name."""
    with _opened_project_directory_inventory(scoped) as inventory:
        selected_name = os.path.basename(project_name)
        if (
            not selected_name
            or selected_name != project_name
            or selected_name in {".", ".."}
            or "\\" in selected_name
            or "\x00" in selected_name
        ):
            raise HTTPException(status_code=404, detail="Project not found")
        for server_name, directory in inventory:
            if not secrets.compare_digest(server_name, selected_name):
                continue
            if directory is None:
                raise HTTPException(
                    status_code=404,
                    detail="Project directory not found on disk",
                )
            yield directory
            return
    raise HTTPException(status_code=404, detail="Project not found")


def _project_dir(name: str, scoped: ScopedSession) -> Path:
    """Resolve a sanitized project name to its scoped on-disk directory."""
    selected_name = _project_name_selector(name)
    service = ProjectService(scoped)
    try:
        project = service.get_project_by_name(selected_name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    # Any project can lose its directory (fresh pod, wiped volume), not just the
    # default one. The row is authoritative, so provision rather than 404 the
    # owner out of their own project.
    service.ensure_dir_exists(project)
    base = Path(project.path)
    if not base.is_dir():
        raise HTTPException(
            status_code=404, detail="Project directory not found on disk"
        )
    return base


def _anton_md_path(base: Path) -> Path:
    return base / ".anton" / ANTON_INSTRUCTIONS_FILENAME


def _resolved_project_parts(
    base: Path,
    path: _ValidatedProjectPath,
) -> tuple[str, ...]:
    target = _safe_relpath(path, base)
    try:
        return target.relative_to(base.resolve()).parts
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid path") from exc


def _is_instructions_path(
    path: _ValidatedProjectPath,
    base: Path | None = None,
) -> bool:
    parts = _resolved_project_parts(base, path) if base is not None else path.parts
    return parts == (".anton", ANTON_INSTRUCTIONS_FILENAME)


def _reject_generic_project_memory_mutation(
    path: _ValidatedProjectPath,
    scoped: ScopedSession,
    *,
    base: Path | None = None,
) -> None:
    """Keep org memory ownership/audit behind its canonical API.

    Desktop remains a single-user filesystem surface. In org mode these exact
    shared slots have first-nonempty-writer semantics that the generic bytes
    response cannot represent, so direct PUT/DELETE must fail before disk I/O.
    """
    if not scoped.scope.org_mode:
        return
    parts = _resolved_project_parts(base, path) if base is not None else path.parts
    instructions = (".anton", ANTON_INSTRUCTIONS_FILENAME)
    protected = (*CANONICAL_PROJECT_MEMORY_PATHS, instructions)
    if parts == instructions:
        return
    if parts in CANONICAL_PROJECT_MEMORY_PATHS:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Project memory must be changed through the canonical "
                "PUT/DELETE /api/v1/memory/ endpoint"
            ),
        )
    if any(
        parts == canonical[: len(parts)] or canonical == parts[: len(canonical)]
        for canonical in protected
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This path is reserved for a protected .anton resource",
        )


def _project_for_name(name: str, scoped: ScopedSession) -> Project:
    try:
        return ProjectService(scoped).get_project_by_name(_project_name_selector(name))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _instructions_fields_from_access(
    project: Project,
    access: SharedResourceAccess,
    *,
    modified: float | None,
) -> dict[str, Any]:
    """Render instruction metadata with the caller's current lock owner."""
    key = project_resource_key(project.id)
    pending = access.claim_is_pending(PROJECT_INSTRUCTIONS, key)
    fallback_modified_at = (
        datetime.fromtimestamp(modified, tz=timezone.utc)
        if modified is not None
        else None
    )
    can_change = not pending and access.can_edit_project_instructions(project)
    return {
        "attribution": access.attribution(
            PROJECT_INSTRUCTIONS,
            key,
            fallback_modified_at=fallback_modified_at,
        ),
        "capabilities": MutableResourceCapabilities(
            can_edit=can_change,
            can_delete=can_change,
        ),
    }


def _instructions_file_exists(scoped: ScopedSession, project_id: UUID) -> bool:
    """Whether `.anton/anton.md` exists, resolved from the project's live row.

    `recover_stale_claim` calls this while holding the instructions coordination
    lock, which is the same lock a rename holds across its directory move, so
    reading the row here sees either the pre-rename or the post-rename path and
    never a half-applied one.
    """
    current = scoped.get(Project, project_id)
    if current is None:
        return False
    if scoped.scope.org_mode:
        scoped.refresh(current)
    return _anton_md_path(Path(current.path)).is_file()


def _instructions_fields(
    project: Project,
    scoped: ScopedSession,
    principal: Principal | None,
    *,
    modified: float | None,
) -> dict[str, Any]:
    """Instruction metadata for a read.

    This runs once per listed file and once per instructions read, so it takes
    no lock of its own: `recover_stale_claim` decides lock-free that there is
    nothing to recover, and only takes the coordination lock (and with it a
    dedicated unpooled connection) when a claim really may have expired.
    """
    access = SharedResourceAccess(scoped, principal)
    key = project_resource_key(project.id)
    if access.org_mode and access.has_trusted_actor:
        access.recover_stale_claim(
            PROJECT_INSTRUCTIONS,
            key,
            resource_exists=lambda: _instructions_file_exists(scoped, project.id),
        )
    return _instructions_fields_from_access(
        project,
        access,
        modified=modified,
    )


INSTRUCTIONS_EDITOR_REFUSAL = (
    "Only the project's owner or an editor can edit project instructions"
)


def _require_project_editor(project_name: str, scoped: ScopedSession) -> None:
    """403 unless the caller may change the project's files: its owner or
    an editor in MindsHub mode (ENG-5283; a viewer reads only), anyone in
    scope elsewhere. 404 for a project they can't see. Every route that
    writes, uploads or deletes a project file asks this first."""
    from cowork.services.project_access import (
        VIEWER_WRITE_REFUSAL,
        edits_project,
        visibility_applies,
    )

    if not visibility_applies(scoped.scope):
        return
    if not edits_project(scoped, _project_for_name(project_name, scoped)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=VIEWER_WRITE_REFUSAL)


def _require_instructions_change(
    project_name: str,
    scoped: ScopedSession,
    principal: Principal | None,
) -> tuple[Project, SharedResourceAccess, ExitStack]:
    selected_name = _project_name_selector(project_name)
    project = _project_for_name(selected_name, scoped)
    access = SharedResourceAccess(scoped, principal)
    coordination = ExitStack()
    try:
        coordination.enter_context(
            access.coordination_lock(PROJECT, project_resource_key(project.id))
        )
        # Rename/delete may have completed while this request waited. Refresh
        # only after taking the parent lock and reject a stale route name rather
        # than recreating its former directory.
        project = ProjectService(scoped).get_project(project.id)
        if scoped.scope.org_mode:
            scoped.refresh(project)
        if project.name != selected_name:
            raise HTTPException(status_code=404, detail="Project not found")
        if not access.can_edit_project_instructions(project):
            from cowork.services.project_access import (
                ORG_GENERAL_INSTRUCTIONS_REFUSAL,
                instructions_take_an_admin,
                visibility_applies,
            )

            admin_only = visibility_applies(scoped.scope) and instructions_take_an_admin(project)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ORG_GENERAL_INSTRUCTIONS_REFUSAL if admin_only else INSTRUCTIONS_EDITOR_REFUSAL,
            )
        coordination.enter_context(
            access.coordination_lock(
                PROJECT_INSTRUCTIONS,
                project_resource_key(project.id),
            )
        )
    except Exception:
        coordination.close()
        raise
    return project, access, coordination


def _safe_relpath(rel: str | _ValidatedProjectPath, base: Path) -> Path:
    if isinstance(rel, _ValidatedProjectPath):
        try:
            return safe_join(base, *rel.parts)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="invalid path") from exc
    if not rel:
        raise HTTPException(status_code=400, detail="path required")
    cleaned = rel.replace("\\", "/").lstrip("/")
    candidate = (base / cleaned).resolve()
    base_resolved = base.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid path") from exc
    return candidate


_COPY_DIRNAMES = frozenset({PROJECT_FILES_DIRNAME, REMOVED_DIRNAME})


def _in_conversation_workspace(rel_posix: str) -> bool:
    """Whether a project path sits in a `conversations/<id>/` workspace: a
    conversation's uploads, its scratch output and the staged folders it kept.
    Those are the conversation's files, not the project's, so the project files
    listing leaves them out. A `conversations/` folder whose child is not a
    conversation id is the user's own and stays listed."""
    seg = _workspace_segment(rel_posix)
    # Something below the id: a file named like an id directly in
    # `conversations/` is not a workspace.
    if seg is None or len(rel_posix.split("/", 2)) < 3:
        return False
    try:
        UUID(seg)
    except ValueError:
        return False
    return True


def _conversation_workspace_ok(
    rel_posix: str, scoped: ScopedSession, cache: dict | None = None
) -> bool:
    """`conversations/<id>/…` is a per-conversation PRIVATE workspace even
    though the project directory is shared, so only that conversation's owner
    may list/read/write/delete inside it: in org mode, and in a project a
    trusted-identity deployment shares while it keeps conversations per person.
    Anything else is a shared project file. Elsewhere nothing is gated: the
    desktop has one user, the operator view reads everyone's, and a personal
    partition's own projects hold only that person's conversations."""
    scope = scoped.scope
    if not _workspaces_private(scope):
        return True
    seg = _workspace_segment(rel_posix)
    if seg is None:
        return True  # shared project file
    if cache is not None and seg in cache:
        return cache[seg]
    try:
        conv_id = UUID(seg)
    except ValueError:
        ok = True  # not a real conversation dir → treat as shared
    else:
        from cowork.services.conversations import ConversationService

        ok = ConversationService(scoped)._owned(conv_id) is not None
    if cache is not None:
        cache[seg] = ok
    return ok


def _require_workspace_access(target: Path, base: Path, scoped: ScopedSession) -> None:
    """404 (no existence oracle) if `target` is inside another member's
    conversation workspace.

    `target` came from `_safe_relpath`, which already confirmed it sits under
    `base`, but re-derive the relative path defensively: a symlink that makes
    the resolved path escape `base` must 404, never raise (CodeQL: user data in
    a path expression)."""
    try:
        rel = target.relative_to(base.resolve()).as_posix()
    except (ValueError, OSError):
        raise HTTPException(status_code=404, detail="File not found")
    if _is_project_files_copy(rel, scoped.scope) or not _conversation_workspace_ok(rel, scoped):
        raise HTTPException(status_code=404, detail="File not found")


def _is_project_files_copy(rel_posix: str, scope: TenantScope) -> bool:
    """Whether a path below the project is in a conversation's copy of the
    project's files, or in what that copy removed
    (`conversations/<id>/project-files/…`,
    `conversations/<id>/.project-files-removed/…`, stage_project_files), in
    org mode, where cloud turns make them. The listing skips both folders
    during traversal, and the user routes answer 404 for them as for a
    missing file: they are the pod's, the user has the project file itself,
    and a copy a delete has not reached yet is never served. Compared
    case-folded, as a case-insensitive file system would open them."""
    if not scope.org_mode:
        return False
    return _in_conversation_workspace(rel_posix) and rel_posix.split("/", 3)[2].casefold() in _COPY_DIRNAMES


def _require_artifact_not_hidden_for_mutation(
    project_name: str, path: _ValidatedProjectPath, scoped: ScopedSession
) -> None:
    """403 "Artifact owner is unknown", as for a missing artifact folder, when
    a PUT or DELETE targets an artifact hidden from the caller, so the
    generic routes don't confirm that it exists. Runs before
    _require_artifact_owner_for_mutation, which then decides everything else.
    Conversation roots are their creator's alone already
    (_require_workspace_path)."""
    if not scoped.scope.org_mode:
        return
    location = artifact_location(path.parts)
    if location is None or location.root[0] == CONVERSATIONS_DIRNAME:
        return
    project = _project_for_name(project_name, scoped)
    if _hidden_folders(project, {location}, scoped):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_OWNER_UNKNOWN)


class _SharingUnknown(Exception):
    """A unit needs MindsHub's answer about ``names`` before it can go on."""

    def __init__(self, names: set[str]) -> None:
        super().__init__("artifact sharing not read yet")
        self.names = names


# MindsHub's answers for the running request: artifact name -> shared with the caller.
_SHARING_ANSWERS: ContextVar[dict[str, bool] | None] = ContextVar("cowork_sharing_answers", default=None)


async def _run_sharing_unit(fn: Callable[[ScopedSession], Any], *, scope: TenantScope) -> Any:
    """``run_efs_unit`` for a unit that checks artifact sharing. MindsHub is
    asked between runs, so no connection or slot waits on it; ``fn`` runs again
    with the answer, so it must check before it writes."""
    answers: dict[str, bool] = {}
    token = _SHARING_ANSWERS.set(answers)
    try:
        while True:
            try:
                return await run_efs_unit(fn, scope=scope)
            except _SharingUnknown as exc:
                names = exc.names
            seen = await ask_off_loop(Settled(ask={name: name for name in names}), scope=scope)
            answers.update({name: name in seen.shared for name in names})
    finally:
        _SHARING_ANSWERS.reset(token)


def _hidden_folders(
    project: Project, locations: set[ArtifactLocation], scoped: ScopedSession
) -> set[ArtifactLocation]:
    """Which of ``locations`` hold an artifact whose own sharing doesn't
    include the caller, as the artifact list hides it
    (cowork.services.artifact_visibility). A folder whose id could not be read
    counts as hidden, and one that holds no id is hidden only when someone
    else is its recorded owner. Org mode only."""
    if not scoped.scope.org_mode or not locations:
        return set()
    from cowork.services.artifact_identity import artifact_ids_below

    base = Path(project.path)
    names_by_root: dict[tuple[str, ...], set[str]] = {}
    for root_parts, name in locations:
        names_by_root.setdefault(root_parts, set()).add(name)
    hidden: set[ArtifactLocation] = set()
    facts: dict[ArtifactLocation, ArtifactFacts] = {}
    for root_parts, names in names_by_root.items():
        root = ProjectArtifacts(
            base=base.joinpath(*root_parts),
            project_id=str(project.id),
            project_name=project.name,
            trusted_anchor=base,
            root_parts=root_parts,
        )
        listed = artifact_ids_below(base=root.base, slugs=names)
        hidden.update(ArtifactLocation(root_parts, name) for name in listed.unreadable)
        unidentified = {
            name for name in names - listed.ids.keys() - listed.unreadable if (root.base / name).is_dir()
        }
        owners = resolve_artifact_owners(scoped, root, listed.ids.keys() | unidentified)
        # Metadata that no longer parses shares nothing of a recorded owner's.
        hidden.update(
            ArtifactLocation(root_parts, name) for name in unidentified
            if not owners[name].unknown and str(owners[name].owner_user_id) != str(scoped.scope.user_id)
        )
        for name, artifact_id in listed.ids.items():
            owner = owners[name]
            facts[ArtifactLocation(root_parts, name)] = ArtifactFacts(
                artifact_id=artifact_id,
                owner=owner,
                origin=provenance_origin(root.base / name) if owner.unknown else None,
                location=recorded_location(root, root.base / name),
            )
    settled = settle(scoped, facts)
    answers = _SHARING_ANSWERS.get() or {}
    if unknown := set(settled.ask.values()) - answers.keys():
        raise _SharingUnknown(unknown)
    return hidden | settled.hidden | {key for key, name in settled.ask.items() if not answers[name]}


def _hidden_in_root(
    project: Project,
    location: ArtifactLocation,
    scoped: ScopedSession,
    hidden_by_root: dict[tuple[str, ...], set[str]],
) -> bool:
    """Whether ``location`` is hidden (_hidden_folders), looked up
    once per artifacts root for every entry in it and kept in
    ``hidden_by_root``, so a listing asks once per root, not once per file."""
    root_parts, name = location
    hidden = hidden_by_root.get(root_parts)
    if hidden is None:
        try:
            names = {entry.name for entry in os.scandir(Path(project.path).joinpath(*root_parts))}
        except OSError:
            # Check this row alone and cache nothing: a partial set would let
            # the root's other hidden folders through.
            return bool(_hidden_folders(project, {location}, scoped))
        names.add(name)
        hidden = {
            hidden_name
            for _root, hidden_name in _hidden_folders(
                project, {ArtifactLocation(root_parts, n) for n in names}, scoped
            )
        }
        hidden_by_root[root_parts] = hidden
    return name in hidden


def _artifact_location_of(target: Path, base: Path) -> ArtifactLocation | None:
    try:
        parts = target.relative_to(base.resolve()).parts
    except (ValueError, OSError):
        return None
    return artifact_location(parts)


def _require_readable_artifact_file(
    target: Path, base: Path, scoped: ScopedSession, *, project_name: str
) -> None:
    """In org mode, 404, as for a missing file, when ``target`` is an
    artifact's housekeeping file, for its owner too, or belongs to an artifact
    another member hides from the caller."""
    if not scoped.scope.org_mode:
        return
    location = _artifact_location_of(target, base)
    if location is None:
        return
    if is_artifact_housekeeping(target.relative_to(base.resolve()).parts) or _hidden_folders(
        _project_for_name(project_name, scoped), {location}, scoped
    ):
        raise HTTPException(status_code=404, detail="File not found")


def _artifacts_visible_to_mount(
    target: Path, base: Path, scoped: ScopedSession, *, project_name: str
) -> frozenset[ArtifactLocation]:
    """The artifact folders a preview mount of ``target`` contains whole, in
    the project's artifacts root or the mounted file's own workspace root,
    less those hidden from the caller. Org mode only. A mount inside
    one artifact folder contains no root, so it costs no scan."""
    if not scoped.scope.org_mode:
        return frozenset()
    project_base = base.resolve()
    roots = [_ARTIFACTS_SUBPATH]
    workspace = _mount_workspace(target, base)
    if workspace is not None:
        roots.append((CONVERSATIONS_DIRNAME, workspace, *_ARTIFACTS_SUBPATH))
    visible: set[ArtifactLocation] = set()
    for root in roots:
        if not project_base.joinpath(*root).is_relative_to(target.parent):
            continue
        try:
            names = {entry.name for entry in os.scandir(project_base.joinpath(*root))}
        except OSError:
            # Left out, so the mount refuses that root's folders.
            continue
        locations = {ArtifactLocation(root, name) for name in names}
        visible |= locations - _hidden_folders(
            _project_for_name(project_name, scoped), locations, scoped
        )
    return frozenset(visible)


async def _authorize_artifact_file_mutation(
    path: ProjectMutationPathDep, scope: ScopeDep,
) -> None:
    """Protect artifact bytes reached through the generic file adapter.

    Mutations reject symlinks at every path component. Case-folding also covers
    the supported case-insensitive desktop filesystems. Artifact storage and
    its parent directories stay behind the same grant.
    """
    parts = tuple(part.casefold() for part in path.parts)
    if parts[0] == CONVERSATIONS_DIRNAME:
        if len(parts) == 1:
            await require_product_permission(scope, "artifact.manage")
            return
        if len(parts) == 2:
            try:
                UUID(parts[1])
            except ValueError:
                return
            await require_product_permission(scope, "artifact.manage")
            return
        parts = parts[2:]
    artifact_root = (".anton", "artifacts")
    # A turn adopts what its conversation's staging folder holds as new artifacts.
    staging_root = tuple(sc.STAGING_RELPATH.split("/"))
    if parts[:2] == artifact_root or parts == artifact_root[:1] or parts[:2] == staging_root:
        await require_product_permission(scope, "artifact.manage")


def _require_workspace_path(path: _ValidatedProjectPath, scoped: ScopedSession) -> None:
    """Authorize a validated lexical path before an fd-relative mutation.

    Mutation helpers refuse symlinks in every component, so the lexical
    conversation id is the only workspace the operation can reach.
    """
    if _is_project_files_copy(path.value, scoped.scope) or not _conversation_workspace_ok(path.value, scoped):
        raise HTTPException(status_code=404, detail="File not found")


def _require_canonical_workspace(path: _ValidatedProjectPath, scoped: ScopedSession) -> None:
    """404, the answer a co-member's workspace gets, before a PUT writes into
    a conversation workspace named by another spelling of its id.

    In org mode the artifacts list and the held rows' backfill read a
    workspace only under its canonical name, str(conversation_id)
    (artifact_roots.workspace_conversation_id), so an artifact folder written
    below another spelling would never be listed. An uppercase spelling is
    another folder on a case-sensitive store and the same folder on a
    case-insensitive one. A spelling without hyphens or with braces is another
    folder on both. Only the PUT calls this, since it is the one route that
    writes below a workspace: the owner still lists, reads, previews and
    deletes what such a folder already holds (_conversation_workspace_ok).
    Elsewhere no artifacts list reads a workspace, so nothing is refused.
    """
    if not scoped.scope.org_mode:
        return
    parts = path.parts
    if len(parts) < 2 or parts[0] != CONVERSATIONS_DIRNAME:
        return
    try:
        UUID(parts[1])
    except ValueError:
        return  # not a conversation workspace: a shared project folder
    if workspace_conversation_id(parts[1]) is None:
        raise HTTPException(status_code=404, detail="File not found")


_ARTIFACTS_ROOT_REFUSED = "Only an artifact's owner can change files in the artifacts folder"


def _require_artifact_owner_for_mutation(
    path: _ValidatedProjectPath, scoped: ScopedSession, project_name: str
) -> None:
    """In org mode, a path at or below `.anton/artifacts/<slug>` changes
    only for that artifact's owner, as in the artifact routes. Every other
    spelling or entry of the root is refused: nobody owns it, and a file
    planted there could stand in for the root. A conversation's legacy root
    is its creator's alone already (_require_workspace_path)."""
    parts = path.parts
    if not scoped.scope.org_mode or parts[0] == CONVERSATIONS_DIRNAME:
        return
    folded = tuple(part.casefold() for part in parts)
    in_root = folded[:2] == _ARTIFACTS_SUBPATH or folded == _ARTIFACTS_SUBPATH[:1]
    if not in_root:
        return
    if parts[:2] != _ARTIFACTS_SUBPATH or len(parts) < 3 or parts[2].startswith("."):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_ARTIFACTS_ROOT_REFUSED)
    # The owner is looked up by the folder's name on disk, never by the request's
    # text, so an unknown name from a request writes nothing to the owner log.
    try:
        with _opened_selected_project_directory(project_name, scoped) as directory:
            with _opened_existing_project_entry(directory, parts[:3]) as (_, slug):
                pass
    except OSError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_OWNER_UNKNOWN) from None
    project = _project_for_name(project_name, scoped)
    require_artifact_owner(scoped, project_root_source(project), slug)


@contextmanager
def _pinned_fd(target: Path, base: Path, flags: int) -> Iterator[int]:
    """Yield a descriptor for `target`, opening every component below `base`
    with O_NOFOLLOW so no planted link can redirect the open.

    `_require_workspace_access` decides ownership from a resolved path string,
    and re-opening that string by name hands the whole chain back to the kernel
    to walk again. A pod mounts its own subtree read-write and can swap a
    directory component for a link in between, so the decision has to be carried
    to the open rather than re-derived from a name afterwards. Same defence
    `ProjectService` applies to the projects root and `_secure_attachments_dir`
    to the attachments tree; see `opened_subdir_nofollow`.

    A planted link raises `OSError` (ELOOP), which callers map to the same 404 a
    genuine miss returns rather than letting it surface as a 500.

    The open never waits: `O_NONBLOCK` returns at once on a FIFO a pod made at
    the path, which no writer on this node would ever open, so the caller's
    file type check refuses it rather than the open holding its thread for
    good. A regular file ignores the flag.
    """
    rel = target.relative_to(base.resolve())
    *dirs, name = rel.parts
    with opened_subdir_nofollow(base, *dirs) as pinned:
        fd = dir_open(pinned, name, flags | O_NOFOLLOW | O_NONBLOCK)
        try:
            yield fd
        finally:
            os.close(fd)


def _pinned_regular_file(target: Path, base: Path, flags: int = os.O_RDONLY):
    """`_pinned_fd`, plus the "is it actually a file" check every route needs,
    with every failure collapsed onto 404."""
    try:
        cm = _pinned_fd(target, base, flags)
        fd = cm.__enter__()
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="File not found")
    try:
        st = os.fstat(fd)
    except OSError:
        cm.__exit__(None, None, None)
        raise HTTPException(status_code=404, detail="File not found")
    if not stat.S_ISREG(st.st_mode) or _is_the_projects_secrets(st, anton_dir=base / ".anton"):
        cm.__exit__(None, None, None)
        raise HTTPException(status_code=404, detail="File not found")
    return cm, fd, st


def _existing_entry_name(directory: PinnedDir, requested: str) -> str:
    """Return the directory's own name for an exact request component.

    A validated request component is safe to compare, but keeping it as the
    argument to ``openat``/``unlinkat`` still leaves static analysis (and a
    future relaxed validator) with an HTTP-to-filesystem data flow.  Resolve
    the selector against the already-pinned directory instead.  The returned
    value originates in ``scandir``, so every filesystem operation below uses
    a name supplied by that directory, never the HTTP string.
    """
    with dir_scandir(directory) as entries:
        for entry in entries:
            if entry.name == requested:
                return entry.name
    raise FileNotFoundError


@contextmanager
def _opened_existing_project_entry(
    root: PinnedDir, requested_parts: tuple[str, ...]
) -> Iterator[tuple[PinnedDir, str]]:
    """Pin the parent of an existing project entry and yield its disk name.

    Each descent name is obtained from the pinned directory itself and each
    directory is opened with ``O_NOFOLLOW``.  This preserves nested project
    paths without ever joining a request value into a path or handing one to a
    filesystem syscall.
    """
    if not requested_parts:
        raise FileNotFoundError
    with ExitStack() as descendants:
        current = root
        for requested in requested_parts[:-1]:
            name = _existing_entry_name(current, requested)
            parent_stat = dir_lstat(current, name)
            if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(
                parent_stat.st_mode
            ):
                raise FileNotFoundError
            current = open_pinned_child(current, name)
            descendants.callback(current.close)
        yield current, _existing_entry_name(current, requested_parts[-1])


@contextmanager
def _opened_pinned_descendant(
    root: PinnedDir,
    names: tuple[str, ...],
    *,
    create: bool,
    created: list[tuple[str, ...]] | None = None,
) -> Iterator[PinnedDir]:
    """Descend from an already-pinned project root without rebuilding its Path.

    Every component is reduced to a basename again beside the descriptor-based
    operation. POSIX resolves it with ``dir_fd`` and ``O_NOFOLLOW``; the local
    Windows fallback receives the same single-component guarantee. With
    ``create``, each folder this call made is appended to ``created`` as its
    path below ``root``, so a caller can remove what it added.
    """
    with ExitStack() as descendants:
        current = root
        for depth, raw_name in enumerate(names, start=1):
            name = validated_child_name(raw_name)
            if name is None:
                raise ValueError("invalid path component")
            if create:
                try:
                    dir_mkdir(current, name)
                except FileExistsError:
                    pass
                else:
                    if created is not None:
                        created.append(names[:depth])
            current = open_pinned_child(current, name)
            descendants.callback(current.close)
        yield current


def _another_spelling_of(name: str, folder: str) -> bool:
    """Whether ``name`` isn't ``folder`` but a desktop volume opens it as ``folder``.

    macOS and Windows volumes ignore case, and Windows drops a trailing dot or
    space, so ``.ANTON`` or ``.anton.`` there is the project's .anton. A write
    under such a name would miss the private folder's route. The caller
    refuses the name rather than routing it to .anton: on a case-sensitive
    Linux volume ``.ANTON`` is another folder, and routing would write
    somewhere other than the folder asked for.
    """
    if name == folder:
        return False
    if os.name == "nt":
        name = name.rstrip(". ")
    return name.casefold() == folder


def _same_entry(parent: PinnedDir, name: str, other: str) -> bool | None:
    """Compare two names in a directory. None means the requested name or a reliable file ID is missing."""
    try:
        found = dir_lstat(parent, name)
    except FileNotFoundError:
        return None
    try:
        named = dir_lstat(parent, other)
    except FileNotFoundError:
        return False
    if not found.st_ino or not named.st_ino:
        return None
    return os.path.samestat(found, named)


def _could_open_as(parent: PinnedDir, name: str, folder: str) -> bool:
    """Whether ``name`` in ``parent`` opens ``folder``, by _same_entry where it can tell (False where ``name`` is there and ``folder`` isn't), and else, where ``name`` isn't there or an entry has no file ID, by the spelling rule (_another_spelling_of)."""
    same = _same_entry(parent, name, folder)
    return _another_spelling_of(name, folder) if same is None else same


def _refuse_another_name(parent: PinnedDir, name: str, folder: str, *, shown_as: str) -> None:
    """Answer 400 for a desktop write under ``name`` when it opens ``folder`` in ``parent`` under another name.

    The spelling rule covers a ``folder`` that doesn't exist yet, and the
    identity check covers any other alias of one that does.
    """
    if name == folder:
        return
    if _could_open_as(parent, name, folder):
        raise HTTPException(status_code=400, detail=f"Write under {shown_as} as it is spelled")


def _check_anton_before_reading(base: Path, target: Path) -> None:
    """On the desktop, check the project's .anton before a read of ``target`` below it (check_before_reading).

    ``target`` is resolved, so a link into .anton reads as .anton, and so does
    a Windows short name such as ANTON~1. Another spelling a desktop volume
    opens as .anton counts too (_another_spelling_of).
    """
    try:
        first = target.relative_to(base.resolve()).parts[:1]
    except ValueError:
        return
    if not first or not get_app_settings().protect_desktop_project_dirs:
        return
    if first[0] == ".anton":
        check_before_reading(base)
        return
    with pinned_dir(base) as parent:
        if _could_open_as(parent, first[0], ".anton"):
            check_before_reading(base)


@contextmanager
def _opened_private_descendant(root: PinnedDir, names: tuple[str, ...]) -> Iterator[PinnedDir]:
    """Descend from the project's .anton, made private first, to ``names`` below it.

    On the desktop every write under .anton comes here. A path under
    .anton/memory makes the memory folder private too, and checks its entries
    (private_project_folder). Folders this call makes below take the default
    mode, inside the 0700 .anton.
    """
    if names and _another_spelling_of(names[0], "memory"):
        # Check before creating .anton so an ambiguous write leaves no directory.
        try:
            with closing(open_pinned_child(root, ".anton")) as existing:
                _refuse_another_name(existing, names[0], "memory", shown_as=".anton/memory")
        except OSError as exc:
            if exc.errno not in {errno.ENOENT, errno.ELOOP, errno.ENOTDIR}:
                raise
            raise HTTPException(status_code=400, detail="Write under .anton/memory as it is spelled") from exc
    memory = bool(names) and names[0] == "memory"
    with private_project_folder(root, memory=memory) as folder:
        if names and not memory:
            _refuse_another_name(folder, names[0], "memory", shown_as=".anton/memory")
        with _opened_pinned_descendant(folder, names[1:] if memory else names, create=True) as parent:
            yield parent


def _create_project_temp(parent: PinnedDir, prefix: str, mode: int) -> tuple[str, int]:
    """Create a new, empty temporary entry in ``parent`` and open it for writing.

    Returns the entry's name and a descriptor the caller closes. ``O_EXCL``
    and ``O_NOFOLLOW`` make it a fresh file, never an existing one or a link.
    """
    temporary = f"{prefix}{secrets.token_hex(12)}.tmp"
    fd = dir_open(parent, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, mode)
    return temporary, fd


def _keep_the_replaced_files_mode(fd: int, mode: int, *, folder: Path, relative: str) -> None:
    """Give the new file ``fd`` the mode of the file it replaces, ``relative`` in the project, outside .anton.

    The chmod follows set_file_mode's rule: a filesystem that keeps no modes
    writes the file with the mode it was made with, and any other error
    refuses the save with a message that names the file and the cause.
    """
    try:
        set_file_mode(fd, mode, folder=folder)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Cowork couldn't save {relative} in the project: changing its permissions failed "
                f"({exc.strerror or exc}). Check that the disk that holds the project is writable, and try again."
            ),
        ) from exc


def _write_bytes_at_project_root(
    *, root: PinnedDir, path: _ValidatedProjectPath, source: BinaryIO
) -> os.stat_result:
    """Write a validated relative path below an already-pinned project root.

    Copies ``source``, from where it stands to its end, to a temporary entry
    beside the target in chunks of UPLOAD_COPY_CHUNK_BYTES, so memory stays
    flat whatever the file's size, then renames it into place. Any failure,
    one halfway through the copy included, leaves the target as it was and
    removes the temporary entry. Returns the written file's stat.
    """
    dirs = tuple(os.path.basename(part) for part in path.parts[:-1])
    name = os.path.basename(path.parts[-1])
    if dirs != path.parts[:-1] or name != path.parts[-1]:
        raise ValueError("invalid path component")

    protect = get_app_settings().protect_desktop_project_dirs
    if protect and dirs:
        _refuse_another_name(root, dirs[0], ".anton", shown_as=".anton")
    private = protect and bool(dirs) and dirs[0] == ".anton"
    folder = _opened_private_descendant(root, dirs[1:]) if private else _opened_pinned_descendant(root, dirs, create=True)
    with folder as parent:
        try:
            existing = dir_lstat(parent, name)
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if stat.S_ISLNK(existing.st_mode):
                raise HTTPException(status_code=404, detail="File not found")
            if stat.S_ISDIR(existing.st_mode):
                raise HTTPException(status_code=400, detail="Path is a directory")
        # Replacing the entry detaches any pre-existing hardlink. Truncating
        # its inode could edit protected artifact bytes through an ordinary name.
        mode = stat.S_IMODE(existing.st_mode) if existing is not None else 0o644
        if private:
            # Only the owner's bits, and at least read and write: a new file
            # is 0600, and an existing one keeps its owner's execute bit, as
            # the walk's cut of a second name does (_cut_second_name).
            mode = (mode & 0o700) | 0o600 if existing is not None else 0o600
        temporary, fd = _create_project_temp(parent, ".cowork-file-", mode)
        try:
            try:
                if existing is not None and hasattr(os, "fchmod"):
                    # A mount that records no owner refuses this chmod with
                    # EPERM, and the file is written all the same.
                    if private:
                        set_private_file_mode(fd, mode, folder=parent.path, relative="/".join(path.parts))
                    else:
                        _keep_the_replaced_files_mode(fd, mode, folder=parent.path, relative="/".join(path.parts))
                while chunk := source.read(UPLOAD_COPY_CHUNK_BYTES):
                    write_all(fd, chunk)
                result = os.fstat(fd)
            finally:
                os.close(fd)
            dir_replace(parent, temporary, name)
            return result
        finally:
            try:
                dir_unlink(parent, temporary)
            except FileNotFoundError:
                pass



_IMPORT_PREFIX = ".cowork-import-"
_IMPORT_MAX_DEPTH = 32
_IMPORT_STALE_SECONDS = 60 * 60
_IMPORT_TEMP_NAME_LENGTH = len(_IMPORT_PREFIX) + 24 + len(".tmp")
_WINDOWS_MAX_PATH = 259
_WINDOWS_MAX_FOLDER = 247
_MOVE_TRIES = 3
_MOVE_RETRY_SECONDS = 0.35


class _ImportWriteError(Exception):
    """An import could not change the project; ``path`` is relative to the project root."""

    def __init__(self, message: str, path: str) -> None:
        """Keep a user-safe message and the project-relative path it is about."""
        super().__init__(message)
        self.path = path


class _ImportConflict(_ImportWriteError):
    """A target can't be written as asked; found before any byte is written."""


class _ImportFileInUse(_ImportWriteError):
    """Windows refused to replace a file another program holds open."""


class _ImportDiskError(_ImportWriteError):
    """The project folder refused a write, a move or a folder."""


class _ImportRestoreFailed(_ImportWriteError):
    """A failed import could not put a file back; ``kept`` is where its old copy still is."""

    def __init__(self, message: str, path: str, kept: str | None) -> None:
        """Name the file that could not be restored and the old copy kept beside it."""
        super().__init__(message, path)
        self.kept = kept


@dataclass
class _ImportTarget:
    parts: tuple[str, ...]
    old_mode: int | None = None
    temporary: str | None = None
    backup: str | None = None
    state: str = "untouched"

    @classmethod
    def from_parts(cls, parts: tuple[str, ...]) -> "_ImportTarget":
        """Validate even the suffix that a missing parent hides from the disk check."""
        if not parts:
            raise _ImportConflict("A file name is required.", "")
        names: list[str] = []
        for part in parts:
            name = validated_child_name(part)
            if name is None:
                shown = "/".join((*names, part))
                raise _ImportConflict(f"{shown} isn't a valid name.", "/".join(parts))
            names.append(name)
        return cls(tuple(names))

    @property
    def path(self) -> str:
        """The target as a project-relative path."""
        return "/".join(self.parts)

    @property
    def folder(self) -> str:
        """The target's folder as a project-relative path, ``""`` for the root."""
        return "/".join(self.parts[:-1])


def _folded(name: str) -> str:
    """A name as a case-insensitive, Unicode-normalising filesystem compares it."""
    return unicodedata.normalize("NFC", name).casefold()


def _utf16_length(path: str) -> int:
    """A path's length as Windows counts it."""
    return len(path.encode("utf-16-le")) // 2


class _ProjectImport:
    """Write a set of files into a project so that all of them land or none do.

    ``check`` refuses every conflict before a byte is written. ``stage`` writes
    one file's bytes to a temporary entry beside its target. ``commit`` moves
    each old copy to a backup and each temporary onto its target, and only
    after all of them moved removes the backups. Leaving the ``with`` block
    with an exception undoes everything: files walked back in reverse, every
    temporary removed, folders this import created removed if empty. A backup
    is kept whenever its file could not be put back.

    An old copy is only ever an entry with exactly the target's name: a name
    the filesystem matches by folding case or Unicode form is a conflict, so
    no file is touched that the import was not asked to replace.
    """

    def __init__(
        self,
        root: PinnedDir,
        targets: list[tuple[str, ...]],
        *,
        windows: bool = os.name == "nt",
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Hold the pinned project root and each target's path below it."""
        self._root = root
        self._targets = [_ImportTarget.from_parts(parts) for parts in targets]
        self._windows = windows
        self._clock = clock
        self._sleep = sleep
        self._created: list[tuple[str, ...]] = []
        self._swept: set[tuple[str, ...]] = set()

    def __enter__(self) -> "_ProjectImport":
        """Start an import; leaving with an exception rolls it back."""
        return self

    def __exit__(self, exc_type: object, exc: BaseException | None, _tb: object) -> bool:
        """On an exception, undo everything; a file that could not be put back replaces the error."""
        if exc is None:
            return False
        failure = self._roll_back()
        if failure is not None:
            raise failure
        return False

    def check(self) -> None:
        """Refuse any target that can't be written as asked, before anything is written."""
        files: set[tuple[str, ...]] = set()
        folders: dict[tuple[str, ...], tuple[str, ...]] = {}
        for target in self._targets:
            if len(target.parts) > _IMPORT_MAX_DEPTH:
                raise _ImportConflict(f"{target.path} is more than {_IMPORT_MAX_DEPTH} folders deep.", target.path)
            key = tuple(_folded(part) for part in target.parts)
            if key in files:
                raise _ImportConflict(f"Two picked files would both be saved as {target.path}.", target.path)
            files.add(key)
            for depth in range(1, len(key)):
                spelled = folders.setdefault(key[:depth], target.parts[:depth])
                if spelled != target.parts[:depth]:
                    raise _ImportConflict(
                        f"{'/'.join(target.parts[:depth])} and {'/'.join(spelled)} would be one folder "
                        "on some computers. Rename one of them.",
                        target.path,
                    )
        for target in self._targets:
            if tuple(_folded(part) for part in target.parts) in folders:
                raise _ImportConflict(f"{target.path} would be both a file and a folder.", target.path)
        if self._windows:
            self._check_windows_lengths()
        for target in self._targets:
            try:
                self._check_on_disk(target)
            except OSError as exc:
                raise _ImportDiskError(f"Couldn't read {target.path} in the project folder.", target.path) from exc

    def stage(self, index: int, feed: Callable[[Callable[[bytes], None]], object]) -> None:
        """Write one target's bytes to a new temporary entry beside it.

        ``feed`` is called with a sink and pushes the file's bytes into it.
        An ``OSError`` or ``ValueError``, from the disk or from ``feed``,
        becomes a disk error; any other error from ``feed`` propagates.
        """
        target = self._targets[index]
        try:
            with _opened_pinned_descendant(
                self._root, target.parts[:-1], create=True, created=self._created
            ) as parent:
                self._sweep(parent, target.parts[:-1])
                mode = target.old_mode if target.old_mode is not None else 0o644
                temporary, fd = _create_project_temp(parent, _IMPORT_PREFIX, mode)
                target.temporary = temporary
                try:
                    if target.old_mode is not None and hasattr(os, "fchmod"):
                        os.fchmod(fd, mode)
                    feed(lambda chunk: write_all(fd, chunk))
                finally:
                    os.close(fd)
        except (OSError, ValueError) as exc:
            raise _ImportDiskError(f"Couldn't write {target.path} to the project folder.", target.path) from exc

    def commit(self) -> None:
        """Move every staged file into place, then drop the backups of the files it replaced."""
        for target in self._targets:
            try:
                with _opened_pinned_descendant(self._root, target.parts[:-1], create=False) as parent:
                    name = target.parts[-1]
                    if target.old_mode is not None:
                        backup = f"{_IMPORT_PREFIX}{secrets.token_hex(12)}.bak"
                        # A held old copy means the user has it open, so it is not retried.
                        dir_replace(parent, name, backup)
                        target.backup = backup
                        target.state = "backed_up"
                    self._retrying(lambda: dir_replace(parent, target.temporary, name))
                    target.temporary = None
                    target.state = "replaced"
            except (OSError, ValueError) as exc:
                if self._windows and isinstance(exc, PermissionError):
                    raise _ImportFileInUse(
                        f"{target.path} is open in another program. Close it and import again.", target.path
                    ) from exc
                raise _ImportDiskError(f"Couldn't move {target.path} into place.", target.path) from exc
        for target in self._targets:
            if target.backup is not None:
                self._discard(target, target.backup)
                target.backup = None

    def _check_windows_lengths(self) -> None:
        """Refuse a target whose path, temporary entry or new folder would pass Windows' limits."""
        base = str(self._root.path)
        for target in self._targets:
            folder = os.path.join(base, *target.parts[:-1])
            if (
                _utf16_length(os.path.join(base, *target.parts)) > _WINDOWS_MAX_PATH
                or _utf16_length(folder) + 1 + _IMPORT_TEMP_NAME_LENGTH > _WINDOWS_MAX_PATH
                or any(
                    _utf16_length(os.path.join(base, *target.parts[:depth])) > _WINDOWS_MAX_FOLDER
                    for depth in range(1, len(target.parts))
                )
            ):
                raise _ImportConflict(f"{target.path} would be too long a path for Windows.", target.path)

    def _check_on_disk(self, target: _ImportTarget) -> None:
        """Refuse links, folders and case or Unicode variants in the way; note an old copy's mode."""
        with ExitStack() as opened:
            current = self._root
            for depth, name in enumerate(target.parts, start=1):
                shown = "/".join(target.parts[:depth])
                try:
                    found = dir_lstat(current, name)
                except FileNotFoundError:
                    return
                if stat.S_ISLNK(found.st_mode):
                    raise _ImportConflict(f"{shown} is a link, so the import won't write through it.", target.path)
                try:
                    disk_name = _existing_entry_name(current, name)
                except FileNotFoundError:
                    raise _ImportConflict(
                        f"{shown} matches an existing name that differs only in case or accents. Rename one of them.",
                        target.path,
                    ) from None
                if depth < len(target.parts):
                    if not stat.S_ISDIR(found.st_mode):
                        raise _ImportConflict(f"{shown} is a file, but the import needs a folder there.", target.path)
                    current = open_pinned_child(current, disk_name)
                    opened.callback(current.close)
                elif stat.S_ISDIR(found.st_mode):
                    raise _ImportConflict(f"{shown} is a folder, so the file can't be saved there.", target.path)
                elif not stat.S_ISREG(found.st_mode):
                    raise _ImportConflict(f"{shown} isn't a regular file.", target.path)
                else:
                    target.old_mode = stat.S_IMODE(found.st_mode)

    def _sweep(self, parent: PinnedDir, folder: tuple[str, ...]) -> None:
        """Remove import temporaries a killed import left in this folder over an hour ago."""
        if folder in self._swept:
            return
        self._swept.add(folder)
        cutoff = self._clock() - _IMPORT_STALE_SECONDS
        with dir_scandir(parent) as entries:
            names = [e.name for e in entries if e.name.startswith(_IMPORT_PREFIX) and e.name.endswith(".tmp")]
        for name in names:
            try:
                found = dir_lstat(parent, name)
                if stat.S_ISREG(found.st_mode) and found.st_mtime < cutoff:
                    dir_unlink(parent, name)
            except OSError as exc:
                logger.warning("Could not remove a stale import temporary in %r: %s", "/".join(folder), exc)

    def _retrying(self, action: Callable[[], None]) -> None:
        """Run a move or removal, retrying briefly on Windows where a scanner may hold the file."""
        tries = _MOVE_TRIES if self._windows else 1
        for attempt in range(tries):
            try:
                action()
                return
            except PermissionError:
                if attempt == tries - 1:
                    raise
                self._sleep(_MOVE_RETRY_SECONDS)

    def _discard(self, target: _ImportTarget, name: str) -> None:
        """Remove a temporary or backup beside ``target``; a failure is logged, not raised."""
        try:
            with _opened_pinned_descendant(self._root, target.parts[:-1], create=False) as parent:
                self._retrying(lambda: dir_unlink(parent, name))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning("Import could not remove %r beside %r: %s", name, target.path, exc)

    def _roll_back(self) -> _ImportRestoreFailed | None:
        """Undo every target in reverse, then remove the folders this import made; return the first restore failure."""
        failure: _ImportRestoreFailed | None = None
        for target in reversed(self._targets):
            failed = self._undo(target)
            if failure is None:
                failure = failed
        for parts in sorted(self._created, key=len, reverse=True):
            try:
                with _opened_pinned_descendant(self._root, parts[:-1], create=False) as parent:
                    dir_rmdir(parent, parts[-1])
            except FileNotFoundError:
                pass
            except OSError as exc:
                if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                    logger.warning("Import could not remove the folder %r it created: %s", "/".join(parts), exc)
        return failure

    def _undo(self, target: _ImportTarget) -> _ImportRestoreFailed | None:
        """Put one target back as it was and remove its temporary; report a file that stays changed."""
        name = target.parts[-1]
        try:
            if target.state != "untouched":
                with _opened_pinned_descendant(self._root, target.parts[:-1], create=False) as parent:
                    if target.backup is not None:
                        backup = target.backup
                        self._retrying(lambda: dir_replace(parent, backup, name))
                        target.backup = None
                    else:
                        self._retrying(lambda: dir_unlink(parent, name))
                    target.state = "untouched"
        except (OSError, ValueError) as exc:
            if target.backup is not None:
                kept = "/".join((*target.parts[:-1], target.backup))
                failure = _ImportRestoreFailed(
                    f"The import failed and {target.path} couldn't be put back. "
                    f"Its old copy was kept as {kept}.",
                    target.path,
                    kept,
                )
            else:
                failure = _ImportRestoreFailed(
                    f"The import failed and couldn't remove {target.path}, which it had added.",
                    target.path,
                    None,
                )
            failure.__cause__ = exc
            return failure
        finally:
            if target.temporary is not None:
                self._discard(target, target.temporary)
                target.temporary = None
        return None


def _write_project_bytes(
    project_name: str,
    path: _ValidatedProjectPath,
    data: bytes,
    scoped: ScopedSession,
) -> os.stat_result:
    with _opened_selected_project_directory(project_name, scoped) as directory:
        return _write_bytes_at_project_root(root=directory, path=path, source=io.BytesIO(data))


# The request and each background batch get a bounded slice of the same scan.
COPY_PURGE_SECONDS = 2.0
_COPY_PURGE_ENTRIES = 256
_COPY_PURGE_ATTEMPTS = 3


@dataclass
class _CopyPurge:
    """One deletion's cursor. The project handle is a duplicate of the one
    used for the unlink. A rename cannot divert later batches to another
    project. No database session, copy lock or file-store slot spans batches."""

    held: ExitStack = field(default_factory=ExitStack)
    project: PinnedDir | None = None
    conversations: PinnedDir | None = None
    entries: Iterator[os.DirEntry[str]] | None = None
    pending: str | None = None
    comparison: CopyComparison = field(default_factory=CopyComparison)
    attempts: int = 0
    scan_failures: int = 0

    def pin(self, directory: PinnedDir) -> None:
        self.project = _detached_root(directory)
        self.held.callback(self.project.close)

    def next_name(self) -> str | None:
        if self.entries is None:
            assert self.project is not None
            self.conversations = open_pinned_child(self.project, CONVERSATIONS_DIRNAME)
            self.held.callback(self.conversations.close)
            self.entries = self.held.enter_context(dir_scandir(self.conversations))
        entry = next(self.entries, None)
        return None if entry is None else entry.name


def _delete_project_entry(
    project_name: str,
    path: _ValidatedProjectPath,
    scoped: ScopedSession,
    *,
    purge: _CopyPurge | None = None,
) -> None:
    with _opened_selected_project_directory(project_name, scoped) as directory:
        with _opened_existing_project_entry(directory, path.parts) as (
            parent,
            disk_name,
        ):
            target_stat = dir_lstat(parent, disk_name)
            if stat.S_ISLNK(target_stat.st_mode):
                raise HTTPException(status_code=404, detail="File not found")
            if stat.S_ISDIR(target_stat.st_mode):
                raise HTTPException(status_code=400, detail="Path is a directory")
            if purge is not None:
                purge.pin(directory)
            dir_unlink(parent, disk_name)


def _remove_one_copy(
    purge: _CopyPurge, path: _ValidatedProjectPath, *, scope: TenantScope, deadline: float,
) -> bool:
    """True when this workspace is done. A long comparison may need another batch."""
    assert purge.project is not None and purge.conversations is not None and purge.pending is not None
    record = copy_record_path(scope, purge.pending)
    with ExitStack() as opened:
        opened.enter_context(copy_record_lock(record, deadline=deadline))
        conversation = open_copy_workspace(record, purge.project, purge.conversations, purge.pending)
        if conversation is None:
            return True
        opened.callback(conversation.close)
        # Open only the path's own components. The pod can fill these folders
        # or take away their owner's access between turns.
        parent = conversation
        for part in (PROJECT_FILES_DIRNAME, *path.parts[:-1]):
            parent = _open_workspace_folder(parent, part)
            opened.callback(parent.close)
        name = os.path.basename(path.parts[-1])
        current = copy_matches_current_file(
            record, path.parts, project=purge.project, target=parent,
            comparison=purge.comparison, deadline=deadline,
        )
        if current is None:
            return False
        if not current and not stat.S_ISDIR(dir_lstat(parent, name).st_mode):
            dir_unlink(parent, name)
    return True


def _remove_project_file_copies(
    purge: _CopyPurge, path: _ValidatedProjectPath, *, scope: TenantScope,
) -> bool:
    """Return True for more work. Advance at least one entry per batch, even
    if a slow listing spends the budget. Retain a busy or interrupted entry
    for the next batch. Persistent errors are logged once, then skipped."""
    deadline = time.monotonic() + COPY_PURGE_SECONDS
    for reached in range(_COPY_PURGE_ENTRIES):
        if reached and time.monotonic() >= deadline:
            return True
        if purge.pending is None:
            try:
                name = purge.next_name()
            except OSError as error:
                if error.errno in ABSENT_ERRNOS:
                    return False
                purge.scan_failures += 1
                if purge.scan_failures < _COPY_PURGE_ATTEMPTS:
                    # An interrupted directory stream may already be closed.
                    # Start again from the same pinned project.
                    purge.entries = None
                    return True
                logger.warning("Could not list conversations to remove a deleted file's copies", exc_info=True)
                return False
            if name is None:
                return False
            try:
                if name != str(UUID(name)):
                    continue
            except ValueError:
                continue
            purge.pending = name
            purge.comparison = CopyComparison()
            purge.attempts = 0
        try:
            if not _remove_one_copy(purge, path, scope=scope, deadline=deadline):
                return True
        except CopyLockBusy:
            return True
        except (OSError, ValueError) as error:
            if not isinstance(error, OSError) or error.errno not in ABSENT_ERRNOS:
                purge.attempts += 1
                if purge.attempts < _COPY_PURGE_ATTEMPTS:
                    return True
                logger.warning(
                    "Could not remove a deleted project file's copy from a conversation",
                    exc_info=True,
                    extra={
                        "event": "project_file_copy_not_removed",
                        **log_context(conversation_id=purge.pending),
                    },
                )
        purge.pending = None
        purge.attempts = 0
    return True


async def _finish_removing_project_file_copies(
    purge: _CopyPurge, path: _ValidatedProjectPath, *, scope: TenantScope,
) -> None:
    """Finish the same cursor after the response, releasing its slot between batches."""
    try:
        while True:
            if purge.attempts or (purge.scan_failures and purge.entries is None):
                await asyncio.sleep(0.05)
            if not await run_efs(
                partial(_remove_project_file_copies, purge, path, scope=scope), scope=scope, deadline=False,
            ):
                return
    except Exception:
        logger.exception("could not finish removing a deleted project file's copies")
    finally:
        await run_efs_cleanup(purge.held.close, scope=scope)


def _read_project_bytes(
    base: Path,
    path: _ValidatedProjectPath,
) -> bytes | None:
    target = safe_join(base, *path.parts)
    try:
        cm, fd, st = _pinned_regular_file(target, base)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        raise
    try:
        if st.st_size > TEXT_MAX_BYTES:
            raise HTTPException(status_code=413, detail="File too large to edit")
        return b"".join(read_bounded(fd, st.st_size))
    finally:
        cm.__exit__(None, None, None)


def _restore_project_bytes(
    project_name: str,
    path: _ValidatedProjectPath,
    previous: bytes | None,
    scoped: ScopedSession,
) -> None:
    if previous is not None:
        _write_project_bytes(project_name, path, previous, scoped)
        return
    try:
        _delete_project_entry(project_name, path, scoped)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise


def _compensate_instruction_write(
    context: _InstructionsWriteContext,
    project_name: str,
    path: _ValidatedProjectPath,
    scoped: ScopedSession,
) -> None:
    # Roll back first. A failed audit commit leaves the session in a pending
    # rollback, and the restore below reaches ProjectService.list_projects() on
    # that same session, so every query would raise and the swallowed exception
    # would leave the instructions overwritten. skills.py rolls back the same
    # way before its restore.
    try:
        context.access.session.rollback()
    except Exception:
        logger.exception("Could not roll back the session before restoring bytes")
    try:
        _restore_project_bytes(project_name, path, context.previous, scoped)
    except Exception:
        logger.exception(
            "Could not restore project instructions after a failed mutation"
        )
    if context.claim is not None and context.claim_token is not None:
        try:
            context.access.release_claim(
                context.claim,
                claim_token=context.claim_token,
            )
        except Exception:
            logger.exception("Could not release a failed project-instruction claim")
    _close_instruction_context(context)


def _close_instruction_context(
    context: _InstructionsWriteContext | _InstructionsDeleteContext,
) -> None:
    if context.mutation_context is not None:
        context.mutation_context.__exit__(None, None, None)
    context.coordination_context.close()


def _pinned_stream(
    target: Path, base: Path, *, media_type: str, headers: dict, scope: TenantScope
) -> StreamingResponse:
    """Serve `target` from a pinned descriptor.

    A `FileResponse` takes a path and opens it after the handler returns, which
    is the one thing the pinning exists to avoid, so the bytes come off the
    descriptor instead. No Content-Length is declared: the file can change
    while it is read (an agent still writing it), and a length taken from
    `fstat` would then disagree with the bytes sent, which browsers report as
    `ERR_CONTENT_LENGTH_MISMATCH` (ENG-2950). Chunked transfer sends exactly
    what the descriptor yields. The `fstat` size still bounds the body, so a
    file that keeps growing cannot keep the response open.
    """
    cm, fd, st = _pinned_regular_file(target, base)
    resources = ExitStack()
    resources.push(cm)
    try:
        return PinnedStreamingResponse(
            read_bounded(fd, st.st_size),
            resources=resources,
            scope=scope,
            media_type=media_type,
            headers=headers,
        )
    except BaseException:
        # No response exists to close the descriptor.
        resources.close()
        raise


@router.get(
    "/{project_name}/instructions",
    response_model=ProjectInstructionsResponse,
    response_model_exclude_unset=True,
)
async def get_project_instructions(
    project_name: str,
    scope: ScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    return await run_efs_unit(
        partial(_get_project_instructions, project_name=project_name, principal=principal), scope=scope
    )


def _get_project_instructions(
    scoped: ScopedSession,
    *,
    project_name: str,
    principal: Principal | None,
):
    project = _project_for_name(project_name, scoped)
    base = _project_dir(project_name, scoped)
    p = _anton_md_path(base)
    rel = p.relative_to(base).as_posix()
    if p.is_file():
        try:
            st = p.stat()
        except OSError:
            file = {
                "path": rel,
                "name": ANTON_INSTRUCTIONS_FILENAME,
                "size": 0,
                "modified": None,
                "is_dir": False,
                "synthetic": True,
            }
        else:
            file = {
                "path": rel,
                "name": ANTON_INSTRUCTIONS_FILENAME,
                "size": st.st_size,
                "modified": st.st_mtime,
                "is_dir": False,
            }
    else:
        file = {
            "path": rel,
            "name": ANTON_INSTRUCTIONS_FILENAME,
            "size": 0,
            "modified": None,
            "is_dir": False,
            "synthetic": True,
        }
    file.update(
        _instructions_fields(
            project,
            scoped,
            principal,
            modified=file["modified"],
        )
    )
    return {"file": file}


@router.get(
    "/{project_name}/files",
    response_model=ProjectFileListResponse,
    response_model_exclude_unset=True,
)
async def list_project_files(
    project_name: str,
    scope: ScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    return await _run_sharing_unit(partial(_list_project_files, project_name=project_name, principal=principal), scope=scope)


def _list_project_files(
    scoped: ScopedSession,
    *,
    project_name: str,
    principal: Principal | None,
):
    project = _project_for_name(project_name, scoped)
    base = _project_dir(project_name, scoped)
    files: list[dict[str, Any]] = []
    _conv_cache: dict = {}
    budget = folder_listing.WalkBudget()
    truncated = False
    hidden_by_root: dict[tuple[str, ...], set[str]] = {}
    # Conversation workspaces are pruned from the walk, not filtered after it:
    # a cloud conversation's workspace is its pod's whole working directory,
    # which can spend the entry budget and mark the listing truncated.
    def skip_dir(directory: Path) -> bool:
        try:
            rel = directory.relative_to(base).as_posix()
        except ValueError:
            return False
        return _in_conversation_workspace(rel + "/")

    for p in folder_listing.iter_folder_files(base, budget, skip_dir=skip_dir):
        meta = folder_listing.file_meta(p, base)
        if not (meta and _conversation_workspace_ok(meta["path"], scoped, _conv_cache)):
            continue
        # A file that resolves into a workspace through a link is left out too.
        if _in_conversation_workspace(meta["path"]):
            continue
        parts = tuple(meta["path"].split("/"))
        if scoped.scope.org_mode and is_artifact_housekeeping(parts):
            continue
        location = artifact_location(parts)
        if location is not None and _hidden_in_root(
            project, location, scoped, hidden_by_root
        ):
            continue
        # Counted after the filters, not before: budgeting candidates let a
        # subtree the caller cannot see (another member's conversation
        # workspace, a hidden artifact) spend the whole listing on
        # rows that are then dropped.
        if len(files) >= folder_listing.MAX_LISTED_FILES:
            truncated = True
            break
        files.append(meta)
    truncated = truncated or budget.exhausted
    # The walk yields shallowest first, so the response is re-sorted by path.
    # Sibling prefixes order slightly differently from the old `sorted()` over
    # Path objects, which compared parts rather than the joined string.
    files.sort(key=lambda f: f["path"])

    anton_rel = _anton_md_path(base).relative_to(base).as_posix()
    # Resolved from disk, not from the capped walk: a truncated listing would
    # otherwise report a real anton.md as synthetic with size 0.
    if truncated and not any(f["path"] == anton_rel for f in files):
        instructions_meta = folder_listing.file_meta(_anton_md_path(base), base)
        if instructions_meta:
            files.append(instructions_meta)
    if not any(f["path"] == anton_rel for f in files):
        files.insert(
            0,
            {
                "path": anton_rel,
                "name": ANTON_INSTRUCTIONS_FILENAME,
                "size": 0,
                "modified": None,
                "is_dir": False,
                "synthetic": True,
            },
        )
    else:
        files.sort(key=lambda f: (f["path"] != anton_rel, f["path"]))

    instructions = next(file for file in files if file["path"] == anton_rel)
    instructions.update(
        _instructions_fields(
            project,
            scoped,
            principal,
            modified=instructions["modified"],
        )
    )

    response: dict[str, Any] = {"files": files}
    if truncated:
        response["truncated"] = True
    return response


@router.get(
    "/{project_name}/files/{path:path}",
    response_model=ProjectFileReadResponse,
    response_model_exclude_unset=True,
)
async def read_project_file(
    project_name: str,
    path: str,
    scope: ScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    result = await _run_sharing_unit(
        partial(_read_project_file, project_name=project_name, path=path, principal=principal), scope=scope
    )
    from cowork.services.content_safety import check_content
    await check_content(result['content'], purpose='output', scope=scope)
    return result


def _read_project_file(
    scoped: ScopedSession,
    *,
    project_name: str,
    path: str,
    principal: Principal | None,
):
    base = _project_dir(project_name, scoped)
    target = _safe_relpath(path, base)
    _require_workspace_access(target, base, scoped)
    _require_readable_artifact_file(target, base, scoped, project_name=project_name)
    _check_anton_before_reading(base, target)
    try:
        resolved_parts = target.relative_to(base.resolve()).parts
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid path") from exc
    instructions_project = (
        _project_for_name(project_name, scoped)
        if resolved_parts == (".anton", ANTON_INSTRUCTIONS_FILENAME)
        else None
    )
    if not target.exists():
        if resolved_parts == (".anton", ANTON_INSTRUCTIONS_FILENAME):
            response = {"path": path, "content": "", "size": 0, "modified": None}
            if instructions_project is not None:
                response.update(
                    _instructions_fields(
                        instructions_project,
                        scoped,
                        principal,
                        modified=None,
                    )
                )
            return response
        raise HTTPException(status_code=404, detail="File not found")
    if target.is_dir():
        raise HTTPException(status_code=400, detail="Path is a directory")
    # Everything past the gate reads through a pinned chain, so the file whose
    # ownership was just checked is the file that gets opened.
    cm, fd, st = _pinned_regular_file(target, base)
    try:
        if st.st_size > TEXT_MAX_BYTES:
            raise HTTPException(status_code=413, detail="File too large to read inline")
        try:
            content = os.read(fd, TEXT_MAX_BYTES + 1).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=415, detail="File is not valid UTF-8 text"
            ) from exc
    finally:
        cm.__exit__(None, None, None)
    response = {
        "path": path,
        "content": content,
        "size": st.st_size,
        "modified": st.st_mtime,
    }
    if instructions_project is not None:
        response.update(
            _instructions_fields(
                instructions_project,
                scoped,
                principal,
                modified=st.st_mtime,
            )
        )
    return response


class _ArtifactFolder(NamedTuple):
    """An artifact folder a project files path lies in: the conversation
    whose legacy root holds it, None for the project's shared root, and the
    folder's name."""

    conversation_id: UUID | None
    slug: str


class _ArtifactFolderPath(NamedTuple):
    """A project files path below an artifact folder (_artifact_folder_path)."""

    folder: _ArtifactFolder
    #: The path's parts below the folder.
    below: tuple[str, ...]


def _artifact_folder_path(path: _ValidatedProjectPath) -> _ArtifactFolderPath | None:
    """The artifact folder `path` lies in, when it lies in one: below a
    project's shared root (`.anton/artifacts/<slug>/...`), or below a
    conversation's legacy root (`conversations/<id>/.anton/artifacts/<slug>/
    ...`), whose workspace name only counts in its canonical spelling
    (artifact_roots.workspace_conversation_id). A file directly in a root is
    no folder, and a folder whose name starts with a dot is none the list
    opens (held_artifact_roots.listable_folders). Compared by parts,
    case-sensitive, as the organization's file store is; the PUT and the
    DELETE refuse a link in every component, so these parts are where they
    wrote or deleted."""
    parts = path.parts
    conversation_id = None
    if parts[0] == CONVERSATIONS_DIRNAME and len(parts) > 2:
        conversation_id = workspace_conversation_id(parts[1])
        if conversation_id is None:
            return None
        parts = parts[2:]
    if len(parts) < 4 or parts[:2] != _ARTIFACTS_SUBPATH or parts[2].startswith("."):
        return None
    return _ArtifactFolderPath(
        folder=_ArtifactFolder(conversation_id=conversation_id, slug=parts[2]), below=parts[3:]
    )


def _artifact_folder_written(path: _ValidatedProjectPath) -> _ArtifactFolder | None:
    """The artifact folder a PUT of `path` wrote into, when it wrote into one
    (_artifact_folder_path)."""
    found = _artifact_folder_path(path)
    return found.folder if found is not None else None


def _artifact_folder_unlisted(path: _ValidatedProjectPath) -> _ArtifactFolder | None:
    """The artifact folder whose card a DELETE of `path` removed: the
    folder's own `metadata.json`, without which the artifacts list shows no
    card for it. A DELETE never removes a folder (_delete_project_entry
    refuses one), and any other file leaves the folder's card as it was."""
    found = _artifact_folder_path(path)
    return found.folder if found is not None and found.below == ("metadata.json",) else None


def _record_artifact_folder_write(scoped: ScopedSession, *, project_name: str, path: _ValidatedProjectPath) -> None:
    """After a PUT wrote into an artifact folder (_artifact_folder_written),
    record two rows in the PUT's own unit, so the artifacts list shows the
    folder: that the folder's root holds one (held_artifact_roots.hold_root),
    so the list opens that root, and the folder's sort time
    (artifact_sort_times.record_sort_times), so the list counts the folder
    among the newest. The root is the project's shared root, or the caller's
    own conversation's legacy root, which after the backfills only this PUT
    and a comparison side's carry (ComparisonService._hold_carried_workspace)
    record. Only org tenancy keeps these rows.

    The time is the modification time of the folder's `metadata.json`
    (_record_folder_time). A folder whose `metadata.json` is not written yet
    gets no time; the PUT that writes it records one, and a later PUT into
    the folder only moves the row to a newer time (record_sort_times).

    Best-effort: the file is written already, so a failure is logged at
    ERROR and the PUT still succeeds. Each row has its own try, so a failed
    hold still records the time. For a shared root a failed hold asks for
    the project's location check
    (_ask_for_location_check), whose listing holds the root and records the
    time of every folder it reads. A legacy root has no self-heal: its rows
    wait for the next PUT into the folder."""
    from cowork.services.artifact_locations import keeps_locations
    from cowork.services.held_artifact_roots import hold_root

    folder = _artifact_folder_written(path)
    if folder is None or not keeps_locations(scoped.scope):
        return
    project = None
    try:
        project = _artifact_folder_project(scoped, project_name)
        hold_root(scoped, project_id=project.id, conversation_id=folder.conversation_id)
    except Exception:
        scoped.rollback()
        logger.error(
            "Could not record that a project files write put an artifact folder in its root",
            exc_info=True,
            extra={"event": "held_artifact_root_not_recorded", **_folder_write_context(project, folder)},
        )
        _ask_for_location_check(scoped, project=project, folder=folder)
    if project is None:
        return
    _record_folder_time(scoped, project=project, folder=folder)


def _artifact_folder_project(scoped: ScopedSession, project_name: str) -> ProjectRow:
    """`project_name`'s row as plain values, which stay readable after a
    failed commit expires every loaded row. An org project's folder is never
    one the user chose (ProjectService.directory_is_external)."""
    found = _project_for_name(project_name, scoped)
    return ProjectRow(id=found.id, name=found.name, path=found.path, external=False)


def _record_folder_time(scoped: ScopedSession, *, project: ProjectRow, folder: _ArtifactFolder) -> None:
    """Record `folder`'s sort time in `project` (artifact_sort_times.
    record_sort_times): the modification time of its `metadata.json`, read
    here (id_holder_times), since the project files units run on the file
    store's threads (run_efs_unit). A folder with no `metadata.json`, or one
    that holds no id, gets no time, and a row only moves to a newer time.

    Best-effort: a failed write is rolled back and logged at ERROR. A
    `metadata.json` the read could not reach, such as on EIO, is logged at
    WARNING and leaves the folder's row as it was. For a shared root either
    one asks for the project's location check (_ask_for_location_check),
    whose listing records the time of every folder it reads."""
    from cowork.services.artifact_sort_times import id_holder_times, record_sort_times

    try:
        read = id_holder_times(base=recorded_source(project, folder.conversation_id).base, slugs=[folder.slug])
        record_sort_times(scoped, project_id=project.id, times=read.times, conversation_id=folder.conversation_id)
    except Exception:
        scoped.rollback()
        logger.error(
            "Could not record the sort time of an artifact folder a project files request changed",
            exc_info=True,
            extra={"event": "artifact_sort_time_not_recorded", **_folder_write_context(project, folder)},
        )
        _ask_for_location_check(scoped, project=project, folder=folder)
        return
    if read.unreadable:
        # The event and level a turn end's or the self-heal's read logs for
        # folders whose time it could not read.
        logger.warning(
            "Could not read the metadata.json of an artifact folder a project files request changed, so its sort "
            "time was not updated",
            extra={
                "event": "artifact_sort_times_unreadable",
                **_folder_write_context(project, folder),
                "count": len(read.unreadable),
            },
        )
        _ask_for_location_check(scoped, project=project, folder=folder)


def _folder_write_context(
    project: ProjectRow | None, folder: _ArtifactFolder
) -> dict[str, str | tuple[str, ...]]:
    """The log fields of a folder a PUT or a DELETE changed: its project,
    when the request found its row, its conversation for a legacy root, and
    its name."""
    return log_context(
        project_id=project.id if project is not None else None,
        conversation_id=folder.conversation_id,
        artifact_slug=folder.slug,
    )


def _ask_for_location_check(
    scoped: ScopedSession, *, project: ProjectRow | None, folder: _ArtifactFolder
) -> None:
    """After a PUT or a DELETE could not record a row of `folder` in
    `project`'s shared root (_record_artifact_folder_write,
    _record_folder_time), ask for the project's location check
    (artifact_autopublish.request_project_location_check). Its listing of
    the shared root holds the root and records the time of every folder it
    reads (artifact_autopublish._record_listing). Nothing is asked for a
    legacy root, which has no self-heal, or when the request found no
    project row."""
    from cowork.services.artifact_autopublish import request_project_location_check

    if project is None or folder.conversation_id is not None:
        return
    request_project_location_check(
        artifacts_base=recorded_source(project, None).base, scope=scoped.scope, project_id=str(project.id)
    )


def _forget_artifact_folder_delete(scoped: ScopedSession, *, project_name: str, path: _ValidatedProjectPath) -> None:
    """After a DELETE removed an artifact folder's `metadata.json`
    (_artifact_folder_unlisted), drop that folder's sort-time row
    (artifact_sort_times.forget_sort_time), in the project's shared root or
    in the caller's own conversation's legacy root, in the DELETE's own
    unit. Without its `metadata.json` the folder shows no card, so its row
    would only cost the list a failed open among its newest rows, and no
    self-heal lists a legacy root to drop it there. Only org tenancy keeps
    these rows.

    A PUT of the same `metadata.json` may write it again and record its row
    between the unlink and the drop. So after the drop the DELETE reads the
    folder's time again and records it (_record_folder_time): the row comes
    back when the file is back, and none is written when it is still gone.

    Best-effort: the file is deleted already, so a failed drop is rolled
    back and logged at WARNING, and the DELETE still succeeds."""
    from cowork.services.artifact_locations import Location, keeps_locations
    from cowork.services.artifact_sort_times import forget_sort_time

    folder = _artifact_folder_unlisted(path)
    if folder is None or not keeps_locations(scoped.scope):
        return
    project = None
    try:
        project = _artifact_folder_project(scoped, project_name)
        forget_sort_time(
            scoped, location=Location(project_id=project.id, conversation_id=folder.conversation_id, slug=folder.slug)
        )
    except Exception:
        scoped.rollback()
        logger.warning(
            "Could not drop the sort time of an artifact folder whose metadata.json a project files delete removed",
            exc_info=True,
            extra={"event": "artifact_sort_time_not_dropped", **_folder_write_context(project, folder)},
        )
        return
    _record_folder_time(scoped, project=project, folder=folder)


def _check_written_type(path: _ValidatedProjectPath, content: str) -> None:
    """415 for a text write the upload allowlist refuses (an .svg name, a NUL).
    Artifact folders are exempt: they hold agent-made pages and assets, SVG
    included, which this route may rewrite."""
    parts = path.parts
    if parts[0] == CONVERSATIONS_DIRNAME:
        parts = parts[2:]
    if parts[:2] == _ARTIFACTS_SUBPATH:
        return
    try:
        check_text(path.parts[-1], content.encode("utf-8", "surrogatepass"))
    except UnsupportedFileType as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=exc.detail) from exc


@router.put(
    "/{project_name}/files/{path:path}",
    response_model=ProjectFileWriteResponse,
    dependencies=[Depends(require(WindowProof)), Depends(_authorize_artifact_file_mutation)],
    response_model_exclude_unset=True,
)
async def write_project_file(
    project_name: str,
    path: ProjectMutationPathDep,
    req: _FileWriteRequest,
    scope: ScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    from cowork.services.content_safety import check_content
    _check_written_type(path, req.content or "")
    await check_content(req.content, purpose='input', scope=scope)
    return await _run_sharing_unit(
        partial(_write_project_file, project_name=project_name, path=path, req=req, principal=principal), scope=scope
    )


def _write_project_file(
    scoped: ScopedSession,
    *,
    project_name: str,
    path: ProjectMutationPathDep,
    req: _FileWriteRequest,
    principal: Principal | None,
):
    _require_project_editor(project_name, scoped)
    _require_workspace_path(path, scoped)
    _require_canonical_workspace(path, scoped)
    classification_base = (
        _project_dir(project_name, scoped) if scoped.scope.org_mode else None
    )
    _reject_generic_project_memory_mutation(
        path,
        scoped,
        base=classification_base,
    )
    _require_artifact_not_hidden_for_mutation(project_name, path, scoped)
    _require_artifact_owner_for_mutation(path, scoped, project_name)
    is_instructions_path = _is_instructions_path(path, classification_base)
    body = req.content or ""
    encoded = body.encode("utf-8")
    if len(encoded) > TEXT_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Content exceeds 2 MiB cap")

    instructions_context: _InstructionsWriteContext | None = None
    if is_instructions_path:
        project, access, coordination_context = _require_instructions_change(
            project_name,
            scoped,
            principal,
        )
        claim = None
        claim_token = None
        mutation_context = None
        mutation_entered = False
        try:
            base = Path(project.path)
            if not _is_instructions_path(path, base):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Protected project path changed while the request waited",
                )
            previous = _read_project_bytes(base, path)
            existed = previous is not None
            key = project_resource_key(project.id)
            access.recover_stale_claim(
                PROJECT_INSTRUCTIONS,
                key,
                resource_exists=lambda: _read_project_bytes(base, path) is not None,
            )
            if access.claim_is_pending(PROJECT_INSTRUCTIONS, key):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Another write is establishing these project instructions",
                )
            if scoped.scope.org_mode and not existed:
                claim, claim_token = access.reserve_claim(
                    PROJECT_INSTRUCTIONS,
                    key,
                )
                if claim is None:
                    raise RuntimeError(
                        "Project-instruction ownership could not be reserved"
                    )
                if claim_token is None and claim.pending_claim_token:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Another write is establishing these project instructions",
                    )
            if scoped.scope.org_mode and claim_token is None:
                mutation_context = access.mutation_lock(
                    PROJECT_INSTRUCTIONS,
                    key,
                    resource_exists=lambda: _read_project_bytes(base, path)
                    is not None,
                )
                mutation_context.__enter__()
                mutation_entered = True
                previous = _read_project_bytes(base, path)
                existed = previous is not None
        except Exception:
            if mutation_entered and mutation_context is not None:
                mutation_context.__exit__(None, None, None)
            if claim is not None and claim_token is not None:
                access.session.rollback()
                access.release_claim(claim, claim_token=claim_token)
            coordination_context.close()
            raise
        instructions_context = _InstructionsWriteContext(
            project=project,
            access=access,
            existed=existed,
            previous=previous,
            claim=claim,
            claim_token=claim_token,
            mutation_context=mutation_context,
            coordination_context=coordination_context,
        )
    try:
        # The selector only chooses an already-pinned scoped project handle.
        st = _write_project_bytes(project_name, path, encoded, scoped)
    except (OSError, ValueError) as exc:
        if instructions_context is not None:
            _compensate_instruction_write(
                instructions_context,
                project_name,
                path,
                scoped,
            )
        if isinstance(exc, PrivateFolderRefused):
            # Its message names the entry and what to do; the app answers 409.
            raise
        raise HTTPException(status_code=404, detail="File not found")
    except Exception:
        if instructions_context is not None:
            _compensate_instruction_write(
                instructions_context,
                project_name,
                path,
                scoped,
            )
        raise
    response = {"path": path.value, "size": st.st_size, "modified": st.st_mtime}
    _record_artifact_folder_write(scoped, project_name=project_name, path=path)
    if instructions_context is not None:
        project = instructions_context.project
        access = instructions_context.access
        existed = instructions_context.existed
        key = project_resource_key(project.id)
        action = "clear" if not body.strip() else "update"
        try:
            if (
                instructions_context.claim is not None
                and instructions_context.claim_token is not None
            ):
                finalized = access.finalize_claim(
                    instructions_context.claim,
                    instructions_context.claim_token,
                    action="create" if body.strip() else "clear",
                )
                if finalized is None:
                    raise RuntimeError(
                        "Project-instruction claim changed before it could be finalized"
                    )
            elif access.has_attribution(PROJECT_INSTRUCTIONS, key) or existed:
                # Existing attributed and legacy files both retain their
                # original creator semantics while recording this editor.
                access.record_update(
                    PROJECT_INSTRUCTIONS,
                    key,
                    action=action,
                )
        except Exception:
            _compensate_instruction_write(
                instructions_context,
                project_name,
                path,
                scoped,
            )
            raise
        try:
            response.update(
                _instructions_fields_from_access(
                    project,
                    access,
                    modified=st.st_mtime,
                )
            )
        finally:
            _close_instruction_context(instructions_context)
    return response


# Unset fields stay out of each result: a written file has no error, a refused
# one no size.
@router.post(
    "/{project_name}/files/upload",
    response_model=ProjectUploadResponse,
    response_model_exclude_unset=True,
    dependencies=[Depends(require(WindowProof))],
)
async def upload_project_files(
    project_name: str,
    scope: ScopeDep,
    files: list[UploadFile] = File(...),
):
    # The project lookup and the writes run together on the file store's
    # threads. Each upload is copied there from its own spool in chunks of
    # UPLOAD_COPY_CHUNK_BYTES, one file at a time and only once the project is
    # found, so a request's memory stays flat whatever a file's size.
    from cowork.services.content_safety import ContentSafetySettings, MAX_FILE_BYTES, check_file_bytes
    if not ContentSafetySettings().required:
        return await run_efs_unit(partial(_write_uploads, project_name=project_name, uploads=files), scope=scope)
    from io import BytesIO
    approved = []
    total = 0
    try:
        for upload in files:
            data = await upload.read(MAX_FILE_BYTES + 1)
            total += len(data)
            if total > MAX_FILE_BYTES:
                raise HTTPException(413, 'These files are too large for a safety check.')
            await check_file_bytes(data, content_type=upload.content_type or '', purpose='input', scope=scope)
            # The writer gets exactly the checked bytes, not the mutable spool.
            approved.append(UploadFile(BytesIO(data), filename=upload.filename, headers=upload.headers))
        return await run_efs_unit(partial(_write_uploads, project_name=project_name, uploads=approved), scope=scope)
    finally:
        for upload in approved:
            await upload.close()


def _write_uploads(scoped: ScopedSession, *, project_name: str, uploads: list[UploadFile]) -> ProjectUploadResponse:
    _require_project_editor(project_name, scoped)
    results: list[ProjectUploadResult] = []
    with _opened_project_directory_inventory(scoped) as inventory:
        selected_project_name = os.path.basename(project_name)
        if (
            not selected_project_name
            or selected_project_name != project_name
            or selected_project_name in {".", ".."}
            or "\\" in selected_project_name
            or "\x00" in selected_project_name
        ):
            raise HTTPException(status_code=404, detail="Project not found")
        directory = next(
            (
                opened
                for server_name, opened in inventory
                if secrets.compare_digest(server_name, selected_project_name)
            ),
            None,
        )
        if directory is None:
            raise HTTPException(status_code=404, detail="Project not found")

        for upload in uploads:
            if not upload.filename:
                results.append(ProjectUploadResult(name="", ok=False, error="filename missing"))
                continue
            safe_name = os.path.basename(upload.filename).strip()
            if not safe_name or safe_name.startswith("."):
                results.append(ProjectUploadResult(name=upload.filename, ok=False, error="invalid filename"))
                continue
            # A cloud turn's agent reads ordinary files only, so a file it
            # would never get is refused rather than left for no turn to read.
            if scoped.scope.org_mode and not ordinary_path((safe_name,)):
                results.append(ProjectUploadResult(name=safe_name, ok=False, error=NOT_A_PROJECT_FILE_NAME))
                continue
            try:
                written = _write_bytes_at_project_root(
                    root=directory,
                    path=_ValidatedProjectPath((safe_name,)),
                    source=checked_upload(upload.file, safe_name),
                )
                results.append(ProjectUploadResult(name=safe_name, ok=True, size=written.st_size))
            except UnsupportedFileType as exc:
                results.append(ProjectUploadResult(name=safe_name, ok=False, error=exc.detail))
            except Exception as exc:
                logger.error("Failed to write file %s: %s", safe_name, exc)
                results.append(ProjectUploadResult(name=safe_name, ok=False, error="File write failed"))
    return ProjectUploadResponse(results=results)


_SHAREPOINT_IMPORT_FIELDS = frozenset({"connection", "site", "drive_id", "folder", "item_ids"})
_IMPORTS_RUNNING: set[UUID] = set()
_IMPORTS_LOCK = threading.Lock()
_SHAREPOINT_IMPORT_STATUS = {
    SharePointErrorKind.INVALID: status.HTTP_400_BAD_REQUEST,
    SharePointErrorKind.TENANT_NOT_FOUND: status.HTTP_409_CONFLICT,
    SharePointErrorKind.APP_NOT_FOUND: status.HTTP_409_CONFLICT,
    SharePointErrorKind.KEY_REJECTED: status.HTTP_409_CONFLICT,
    SharePointErrorKind.SITE_NOT_GRANTED: status.HTTP_404_NOT_FOUND,
    SharePointErrorKind.ITEM_NOT_FOUND: status.HTTP_404_NOT_FOUND,
    SharePointErrorKind.THROTTLED: status.HTTP_429_TOO_MANY_REQUESTS,
    SharePointErrorKind.UNREACHABLE: status.HTTP_502_BAD_GATEWAY,
    SharePointErrorKind.TOO_MANY_FILES: status.HTTP_413_CONTENT_TOO_LARGE,
    SharePointErrorKind.TOO_LARGE: status.HTTP_413_CONTENT_TOO_LARGE,
    SharePointErrorKind.BAD_NAME: status.HTTP_422_UNPROCESSABLE_CONTENT,
    SharePointErrorKind.PLAN_TOO_SLOW: status.HTTP_504_GATEWAY_TIMEOUT,
    SharePointErrorKind.IMPORT_TOO_SLOW: status.HTTP_504_GATEWAY_TIMEOUT,
}
_IMPORT_WRITE_STATUS: dict[type[_ImportWriteError], int] = {
    _ImportConflict: status.HTTP_409_CONFLICT,
    _ImportFileInUse: status.HTTP_409_CONFLICT,
    _ImportDiskError: status.HTTP_507_INSUFFICIENT_STORAGE,
    _ImportRestoreFailed: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


@dataclass(frozen=True)
class _SharePointImportRequest:
    connection: str
    site: str
    drive_id: str
    folder: str
    item_ids: list[str]


def _sharepoint_import_request(body: Any) -> _SharePointImportRequest:
    """Validate the import body: exactly its fields, strings, and 1 to 100 distinct item ids.

    Every refusal is a fixed message, never an echo of the body.
    """
    invalid = HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail="Send connection, site, drive_id, folder and item_ids (a list of 1 to 100 ids).",
    )
    if not isinstance(body, dict) or set(body) != _SHAREPOINT_IMPORT_FIELDS:
        raise invalid
    text = {name: body[name] for name in ("connection", "site", "drive_id", "folder")}
    item_ids = body["item_ids"]
    if not all(isinstance(value, str) for value in text.values()):
        raise invalid
    if not isinstance(item_ids, list) or not all(isinstance(value, str) for value in item_ids):
        raise invalid
    distinct = list(dict.fromkeys(item_ids))
    if not 1 <= len(distinct) <= 100:
        raise invalid
    return _SharePointImportRequest(item_ids=distinct, **text)


_RESERVED_IMPORT_FOLDER = "This folder is reserved for Cowork."


def _reserved_import_folder(name: str) -> bool:
    """Whether a top-level project folder is Cowork's own and closed to imports."""
    return name.casefold() in SERVER_PROJECT_FOLDERS


def _opens_anton(root: PinnedDir, name: str) -> bool:
    """Whether the top-level ``name`` opens the project's .anton under another name.

    A Windows volume gives .anton an 8.3 short name such as ANTON~1, which
    has no leading dot, so the import's dot rule lets it through. The import
    refuses it as a folder reserved for Cowork before anything is written,
    and again just before its files move into place (_refuse_an_anton_alias):
    .anton is written only through private_project_folder, and the exact-name
    check in _ProjectImport.check would otherwise refuse it later as a
    variant in case or accents.
    """
    return name != ".anton" and _same_entry(root, name, ".anton") is True


def _refuse_an_anton_alias(root: PinnedDir, tops: Iterable[str]) -> None:
    """Answer 400 when a top-level folder the import writes opens the project's .anton (_opens_anton)."""
    if any(_opens_anton(root, top) for top in tops):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_RESERVED_IMPORT_FOLDER)


def _import_folder_parts(folder: str, scoped: ScopedSession) -> tuple[str, ...]:
    """The destination folder as path parts; ``""`` is the project root."""
    if folder == "":
        return ()
    path = _validated_project_path(folder)
    if any(part.startswith(".") for part in path.parts):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid path")
    if _reserved_import_folder(path.parts[0]):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_RESERVED_IMPORT_FOLDER)
    _require_workspace_path(path, scoped)
    return path.parts


def _detached_root(directory: PinnedDir) -> PinnedDir:
    """A second handle on a pinned project root that outlives the inventory that opened it."""
    if directory.fd is None:
        return PinnedDir(None, directory.path)
    return PinnedDir(os.dup(directory.fd), directory.path)


def _sharepoint_import_error(exc: SharePointError) -> HTTPException:
    """The import response for a SharePoint failure; a stored key that stopped working is one message."""
    detail = str(exc)
    if exc.kind in {
        SharePointErrorKind.TENANT_NOT_FOUND,
        SharePointErrorKind.APP_NOT_FOUND,
        SharePointErrorKind.KEY_REJECTED,
    }:
        detail = _KEY_NO_LONGER_WORKS
    return HTTPException(status_code=_SHAREPOINT_IMPORT_STATUS[exc.kind], detail=detail)


@contextmanager
def _project_import_lock(project_id: UUID) -> Iterator[None]:
    """Let one import at a time run into a project; a second one is refused, not queued."""
    with _IMPORTS_LOCK:
        if project_id in _IMPORTS_RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another import into this project is still running.",
            )
        _IMPORTS_RUNNING.add(project_id)
    try:
        yield
    finally:
        with _IMPORTS_LOCK:
            _IMPORTS_RUNNING.discard(project_id)


@router.post(
    "/{project_name}/files/import/sharepoint",
    dependencies=[Depends(require(DesktopOnly)), Depends(require(WindowProof))],
    response_model=SharePointImportResponse,
)
def import_sharepoint_files(
    project_name: str,
    body: Annotated[Any, Body()],
    scoped: ScopedSessionDep,
) -> SharePointImportResponse:
    """Copy picked files and folders from a SharePoint site into a project.

    Every check that needs the database runs first, then the session is
    closed: the walk and the downloads can take minutes. Files land together
    or not at all (``_ProjectImport``). Desktop only.
    """
    request = _sharepoint_import_request(body)
    key, sites = _stored_connection(scoped.scope, request.connection)
    site_url = _granted_site(request.site, sites)
    folder = _import_folder_parts(request.folder, scoped)
    project = _project_for_name(project_name, scoped)
    with _project_import_lock(project.id), ExitStack() as held:
        with _opened_selected_project_directory(project_name, scoped) as directory:
            root = _detached_root(directory)
        held.callback(root.close)
        scoped.close()
        _refuse_an_anton_alias(root, folder[:1])
        try:
            with SharePointClient(key) as client:
                deadline = client.import_deadline()
                plan = client.plan_import(site_url, request.drive_id, request.item_ids)
                # The top-level folders the import writes: the destination's, or each picked file's.
                tops = folder[:1] or [f.parts[0] for f in plan.files]
                if any(_reserved_import_folder(top) for top in tops):
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_RESERVED_IMPORT_FOLDER)
                _refuse_an_anton_alias(root, tops)
                budget = DownloadBudget()
                sizes: list[int] = []
                with _ProjectImport(root, [(*folder, *f.parts) for f in plan.files]) as writer:
                    writer.check()
                    for index, planned in enumerate(plan.files):
                        writer.stage(
                            index,
                            lambda sink, item_id=planned.item_id: sizes.append(
                                client.download(plan.site, plan.drive_id, item_id, sink, budget, deadline)
                            ),
                        )
                    # A turn can make .anton while the files download, and a
                    # Windows volume can give it a short name such as ANTON~1
                    # that a top-level folder here then opens. The check runs
                    # again, and a refusal here rolls the import back.
                    _refuse_an_anton_alias(root, tops)
                    writer.commit()
        except SharePointError as exc:
            raise _sharepoint_import_error(exc) from exc
        except _ImportWriteError as exc:
            raise HTTPException(status_code=_IMPORT_WRITE_STATUS[type(exc)], detail=str(exc)) from exc
    return SharePointImportResponse(
        imported=[
            SharePointImportedFile(path="/".join((*folder, *planned.parts)), size=size)
            for planned, size in zip(plan.files, sizes, strict=True)
        ],
        skipped=[SharePointSkippedItem(path=item.path, reason=item.reason) for item in plan.skipped],
    )


@router.delete(
    "/{project_name}/files/{path:path}",
    response_model=ProjectFileDeleteResponse,
    dependencies=[Depends(require(WindowProof)), Depends(_authorize_artifact_file_mutation)],
)
async def delete_project_file(
    project_name: str,
    path: ProjectMutationPathDep,
    scope: ScopeDep,
    background_tasks: BackgroundTasks,
    principal: Principal | None = Depends(get_principal),
):
    """Delete a project file. In org mode, once the delete is committed, its
    copies leave every conversation's project-files folder: within
    COPY_PURGE_SECONDS on the request, with no database session held, and
    the conversations that call did not reach after the response."""
    purge = _CopyPurge() if scope.org_mode and ordinary_path(path.parts) else None
    try:
        deleted = await _run_sharing_unit(
            partial(_delete_project_file, project_name=project_name, path=path, principal=principal, purge=purge),
            scope=scope,
        )
        response = ProjectFileDeleteResponse.model_validate(deleted)
        if purge is not None:
            try:
                pending = await run_efs(partial(_remove_project_file_copies, purge, path, scope=scope), scope=scope)
            except FilesystemBusy:
                pending = True
            if pending:
                background_tasks.add_task(_finish_removing_project_file_copies, purge, path, scope=scope)
                purge = None  # The background task owns the handles now.
        return response
    finally:
        if purge is not None and purge.project is not None:
            await run_efs_cleanup(purge.held.close, scope=scope)


def _delete_project_file(
    scoped: ScopedSession,
    *,
    project_name: str,
    path: ProjectMutationPathDep,
    principal: Principal | None,
    purge: _CopyPurge | None = None,
):
    _require_project_editor(project_name, scoped)
    _require_workspace_path(path, scoped)
    classification_base = (
        _project_dir(project_name, scoped) if scoped.scope.org_mode else None
    )
    _reject_generic_project_memory_mutation(
        path,
        scoped,
        base=classification_base,
    )
    _require_artifact_not_hidden_for_mutation(project_name, path, scoped)
    _require_artifact_owner_for_mutation(path, scoped, project_name)
    is_instructions_path = _is_instructions_path(path, classification_base)
    instructions_context: _InstructionsDeleteContext | None = None
    if is_instructions_path:
        project, access, coordination_context = _require_instructions_change(
            project_name,
            scoped,
            principal,
        )
        mutation_context = None
        mutation_entered = False
        try:
            base = Path(project.path)
            if not _is_instructions_path(path, base):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Protected project path changed while the request waited",
                )
            key = project_resource_key(project.id)
            previous = _read_project_bytes(base, path)
            access.recover_stale_claim(
                PROJECT_INSTRUCTIONS,
                key,
                resource_exists=lambda: _read_project_bytes(base, path) is not None,
            )
            if access.claim_is_pending(PROJECT_INSTRUCTIONS, key):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Another write is establishing these project instructions",
                )
            mutation_context = access.mutation_lock(
                PROJECT_INSTRUCTIONS,
                key,
                resource_exists=lambda: _read_project_bytes(base, path) is not None,
            )
            mutation_context.__enter__()
            mutation_entered = True
            previous = _read_project_bytes(base, path)
        except Exception:
            if mutation_entered and mutation_context is not None:
                mutation_context.__exit__(None, None, None)
            coordination_context.close()
            raise
        if mutation_context is None:
            coordination_context.close()
            raise RuntimeError("Project-instruction mutation lock was not established")
        instructions_context = _InstructionsDeleteContext(
            project=project,
            access=access,
            previous=previous,
            mutation_context=mutation_context,
            coordination_context=coordination_context,
        )
    try:
        _delete_project_entry(project_name, path, scoped, purge=purge)
    except HTTPException:
        if instructions_context is not None:
            _close_instruction_context(instructions_context)
        raise
    except (OSError, ValueError):
        if instructions_context is not None:
            _close_instruction_context(instructions_context)
        raise HTTPException(status_code=404, detail="File not found")
    except Exception:
        if instructions_context is not None:
            _close_instruction_context(instructions_context)
        raise
    if instructions_context is not None:
        project = instructions_context.project
        access = instructions_context.access
        try:
            access.record_delete(
                PROJECT_INSTRUCTIONS,
                project_resource_key(project.id),
            )
        except Exception:
            # Same ordering as _compensate_instruction_write: the failed audit
            # commit poisons the session the restore has to read through.
            try:
                access.session.rollback()
            except Exception:
                logger.exception(
                    "Could not roll back the session before restoring bytes"
                )
            try:
                _restore_project_bytes(
                    project_name,
                    path,
                    instructions_context.previous,
                    scoped,
                )
            except Exception:
                logger.exception(
                    "Could not restore project instructions after a failed delete audit"
                )
            _close_instruction_context(instructions_context)
            raise
        _close_instruction_context(instructions_context)
    _forget_artifact_folder_delete(scoped, project_name=project_name, path=path)
    return {"status": "deleted", "path": path.value}


@router.delete(
    "/{project_name}/skill_drafts/{slug}", status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require(WindowProof))],
)
async def delete_skill_draft(
    project_name: str,
    slug: str,
    scope: ScopeDep,
):
    """Remove a staged skill draft once it is Saved (or dismissed).

    Idempotent: a missing draft is a no-op — Save may race the sweep, and a
    lingering draft is the safe default we're clearing, not a hard error. The
    slug is confined to a direct child of the drafts dir (no traversal).
    """
    return await run_efs_unit(partial(_delete_skill_draft, project_name=project_name, slug=slug), scope=scope)


def _delete_skill_draft(
    scoped: ScopedSession,
    *,
    project_name: str,
    slug: str,
):
    _require_project_editor(project_name, scoped)
    safe_slug = os.path.basename(slug)
    if (
        safe_slug != slug
        or safe_slug in {"", ".", ".."}
        or "\\" in safe_slug
        or "\0" in safe_slug
    ):
        raise HTTPException(status_code=400, detail="invalid slug")
    try:
        with _opened_selected_project_directory(project_name, scoped) as project:
            with _opened_pinned_descendant(
                project,
                (".anton", "skill_drafts"),
                create=False,
            ) as drafts:
                disk_name = _existing_entry_name(drafts, safe_slug)
                entry = dir_lstat(drafts, disk_name)
                if stat.S_ISLNK(entry.st_mode) or not stat.S_ISDIR(entry.st_mode):
                    return
                dir_rmtree(drafts, disk_name)
    except HTTPException:
        raise
    except (OSError, ValueError):
        # Idempotent by contract: missing drafts, non-directories, planted
        # symlinks, and best-effort cleanup failures are all no-ops.
        return


@router.post("/preview-mount-file", dependencies=[Depends(require(WindowProof))])
async def preview_mount_file(
    req: _PreviewMountRequest,
    scope: ScopeDep,
):
    listening = current_preview_listener() is not None
    result = await _run_sharing_unit(partial(_preview_mount_file, req=req, need_file_only=listening), scope=scope)
    file_only = result.pop("fileOnly", None)
    # Without a computed fileOnly (the listener appeared after the unit ran) no
    # link is issued, so a folder listing is never granted by default.
    if file_only is not None:
        url = preview_url(
            "project_asset",
            {"token": result["token"], "file": result["entry"] if file_only else "", "page": result["entry"]},
            (result["entry"],),
        )
        if url:
            result["previewUrl"] = url
    return result


def _mount_is_one_file(parent: Path, base: Path) -> bool:
    """Whether a link may read the mounted page alone: its folder is the
    project root, anything under `.anton/`, `conversations/` itself, or a
    folder holding either of them (names compared case-insensitively, as a
    case-insensitive file system resolves them)."""
    rel = tuple(part.casefold() for part in parent.relative_to(base).parts)
    if not rel or ".anton" in rel or rel == (CONVERSATIONS_DIRNAME.casefold(),):
        return True
    try:
        children = {child.name.casefold() for child in parent.iterdir()}
    except OSError:
        # An unreadable folder fails closed: the link reads the page alone.
        return True
    return CONVERSATIONS_DIRNAME.casefold() in children or ".anton" in children


def _preview_mount_file(
    scoped: ScopedSession,
    *,
    req: _PreviewMountRequest,
    need_file_only: bool = False,
):
    base = _project_dir(req.name, scoped)
    target = _safe_relpath(req.path, base)
    _require_workspace_access(target, base, scoped)
    _require_readable_artifact_file(target, base, scoped, project_name=req.name)
    _check_anton_before_reading(base, target)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if target.suffix.lower() not in (".html", ".htm"):
        raise HTTPException(
            status_code=415, detail="Preview mount is only available for HTML files"
        )
    token = _register_preview_mount(
        target,
        base,
        scoped.scope,
        visible_artifacts=_artifacts_visible_to_mount(target, base, scoped, project_name=req.name),
    )
    result = {
        "token": token,
        "entry": target.name,
        "relUrl": f"/projects/preview-asset/{token}/{target.name}",
    }
    if need_file_only:
        result["fileOnly"] = _mount_is_one_file(target.parent, base.resolve())
    return result


@router.get("/preview-asset/{token}/{rel_path:path}")
async def preview_asset(
    token: str, rel_path: str, scope: TenantScope = Depends(get_tenant_scope)
):
    return await run_efs(partial(_preview_asset, token=token, rel_path=rel_path, scope=scope), scope=scope)


def _preview_asset(
    *,
    token: str,
    rel_path: str,
    scope: TenantScope,
    only_file: str = "",
    refuse_service_files_for: str | None = None,
):
    # An unknown token, an expired one and another member's one all answer the
    # same 404: which of the three it was is itself information about somebody
    # else's files.
    mount = _PROJECT_PREVIEW_MOUNTS.get(token)
    if mount is None or mount.expires_at <= time.time() or not mount.readable_by(scope):
        raise HTTPException(
            status_code=404, detail="Preview mount has expired or is unknown"
        )
    parent = mount.parent
    try:
        target = (parent / rel_path).resolve()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid asset path") from exc
    try:
        target.relative_to(parent)
    except ValueError:
        raise HTTPException(
            status_code=403, detail="Asset is outside the mounted directory"
        )
    # Containment in the mounted directory is not ownership. A mount taken on an
    # .html at the project root is parented ABOVE `conversations/`, so every
    # member's workspace hangs off it and the containment check above passes for
    # all of them. Same 404 as an unknown token: which it was is information.
    if not mount.serves(target):
        raise HTTPException(status_code=404, detail="Asset not found")
    # Nor is a mount on a file in a conversation's folder a way into that
    # conversation's copy of the project's files.
    try:
        rel = target.relative_to(mount.project_base).as_posix()
    except ValueError:
        # Inside the mounted directory, which is inside the project, so not
        # reached; serves() above answers for a path outside the project.
        rel = ""
    if _is_project_files_copy(rel, scope):
        raise HTTPException(status_code=404, detail="Asset not found")
    if only_file and target != (parent / only_file).resolve():
        raise HTTPException(status_code=404, detail="Asset not found")
    if refuse_service_files_for is not None:
        if any(
            artifact_bundle.served_path_refused(candidate, refuse_service_files_for, anton_names=False)
            for candidate in (rel_path, target.relative_to(parent).as_posix())
        ):
            raise HTTPException(status_code=404, detail="Asset not found")
        # A cell can hard-link any of the person's files into the project. The
        # page is the file the person chose to open, so it is exempt.
        try:
            if target != (parent / refuse_service_files_for).resolve() and target.lstat().st_nlink != 1:
                raise HTTPException(status_code=404, detail="Asset not found")
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Asset not found") from exc
    # A mount taken on an .html at the project root reaches .anton too.
    _check_anton_before_reading(mount.project_base, target)
    media_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return _pinned_stream(
        target,
        mount.project_base,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=300"},
        scope=scope,
    )


@router.get("/{project_name}/files-raw/{path:path}")
async def download_project_file(
    project_name: str,
    path: str,
    scope: ScopeDep,
):
    return await _run_sharing_unit(partial(_download_project_file, project_name=project_name, path=path), scope=scope)


def _download_project_file(
    scoped: ScopedSession,
    *,
    project_name: str,
    path: str,
):
    base = _project_dir(project_name, scoped)
    target = _safe_relpath(path, base)
    _require_workspace_access(target, base, scoped)
    _require_readable_artifact_file(target, base, scoped, project_name=project_name)
    _check_anton_before_reading(base, target)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    media_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return _pinned_stream(
        target,
        base,
        media_type=media_type,
        headers={"Content-Disposition": attachment_disposition(target.name)},
        scope=scoped.scope,
    )
