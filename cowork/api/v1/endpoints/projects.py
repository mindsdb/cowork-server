import logging
import os
from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse

from cowork.api.v1.permissions import Authenticated, AuthenticatedInOrgMode, WindowProof, require
from cowork.common.logger import log_context
from cowork.db.scoped import ScopedSession, TenantScopeDep, tenant_scope_required
from cowork.db.units import run_db, run_efs_unit
from cowork.harnesses.memory.registry import MemorySlot
from cowork.harnesses.memory.store import PROJECT_SLOTS, ProjectMemoryStore
from cowork.models.project import Project
from cowork.principal import Principal, get_principal
from cowork.schemas.projects import (
    OthersWorkAction,
    ProjectArtifactRemoveRequest,
    ProjectArtifactRemoveResponse,
    ProjectCreateRequest,
    ProjectDeleteImpact,
    ProjectResponse,
    ProjectSharingRequest,
    ProjectSharingResponse,
    ProjectUpdateRequest,
)
from cowork.schemas.shared_resources import ProjectCapabilities
from cowork.api.v1.endpoints.guards import require_local
from cowork.api.v1.endpoints.skills import SkillViewerDep, get_skill_viewer
from cowork.services import project_access as project_sharing
from cowork.services.project_access import ProjectAudience, is_org_general, visibility_applies
from cowork.services.projects import (
    GENERAL_PROJECT,
    ProjectInUseError,
    ProjectNameLockBusyError,
    ProjectNotFoundError,
    ProjectPathNotAllowedError,
    ProjectService,
    display_label,
    is_own_general,
)
from cowork.services.project_location import ProjectLocationRefused
from cowork.services.project_repositories import carries_local_data, refuse_local_data_on_shared_deployments
from cowork.services.shared_resources import (
    PROJECT,
    PROJECT_INSTRUCTIONS,
    PROJECT_MEMORY,
    SHARE_ACTION,
    SKILL,
    SKILL_PROJECT_REFERENCES,
    AttributionSnapshot,
    ResourceDeletion,
    SharedResourceAccess,
    project_memory_resource_key,
    project_resource_key,
)
from cowork.services.sharing_contract import (
    ORG_PRINCIPAL,
    SharedKind,
    ShareRole,
    audience_principals,
    checked_roles,
    team_principal,
    user_principal,
)
from cowork.services.skill_sharing import OrgMemberLookup, get_org_member_lookup
from cowork.services.skills import SkillService
from cowork.services.shared_projects import SharedProjectFiles


# AuthenticatedInOrgMode, declared explicitly: a ScopedSession already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py.
router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

logger = logging.getLogger(__name__)


def _project_memory_slot_has_content(
    store: ProjectMemoryStore,
    slot: MemorySlot,
) -> bool:
    """Whether a project-memory slot holds content, counting unreadable bytes.

    The agent writes these slots, so a slot can hold non-UTF-8 bytes or be a
    planted symlink. ``read_state`` reports that as present but unreadable,
    which still has ownership to guard, so it answers True. Reading through the
    raising helper instead turned a rename or a delete into a 404 carrying a
    decoder message, or a 500, and because this inventory runs on every attempt
    the project could then never be renamed or deleted at all.
    """
    state = store.read_state(slot)
    if not state.readable:
        return True
    return bool(state.content.strip())


def _guard_project_instructions_for_move(
    project: Project,
    access: SharedResourceAccess,
    locks: ExitStack,
    pending_guards: list[tuple[object, str]],
    legacy_guards: list[object],
) -> None:
    """Block instruction first-writes and edits while a project path moves."""
    key = project_resource_key(project.id)
    path = Path(project.path) / ".anton" / "anton.md"
    locks.enter_context(access.coordination_lock(PROJECT_INSTRUCTIONS, key))
    exists = path.is_file()
    access.recover_stale_claim(
        PROJECT_INSTRUCTIONS,
        key,
        resource_exists=lambda: path.is_file(),
    )
    if access.has_attribution(PROJECT_INSTRUCTIONS, key):
        if access.claim_is_pending(PROJECT_INSTRUCTIONS, key):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project instructions are still being written",
            )
        locks.enter_context(
            access.mutation_lock(
                PROJECT_INSTRUCTIONS,
                key,
                resource_exists=lambda: path.is_file(),
            )
        )
        return
    if exists:
        row, created = access.ensure_mutation_identity(PROJECT_INSTRUCTIONS, key)
        if row.pending_claim_token:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project instructions are still being written",
            )
        if created:
            legacy_guards.append(row)
        locks.enter_context(
            access.mutation_lock(
                PROJECT_INSTRUCTIONS,
                key,
                resource_exists=lambda: path.is_file(),
            )
        )
        return
    row, token = access.reserve_claim(PROJECT_INSTRUCTIONS, key)
    if row is None:
        raise RuntimeError("Could not guard project instructions")
    if token is not None:
        pending_guards.append((row, token))
        return
    if row.pending_claim_token:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project instructions are still being written",
        )
    locks.enter_context(
        access.mutation_lock(
            PROJECT_INSTRUCTIONS,
            key,
            resource_exists=lambda: path.is_file(),
        )
    )


def _guard_project_memory_for_move(
    project: Project,
    access: SharedResourceAccess,
    locks: ExitStack,
    pending_guards: list[tuple[object, str]],
    legacy_guards: list[object],
) -> None:
    """Hold both memory slots across a project directory rename."""
    store = ProjectMemoryStore(Path(project.path))
    for slot in sorted(PROJECT_SLOTS, key=lambda item: item.value):
        key = project_memory_resource_key(project.id, slot.value)
        locks.enter_context(access.coordination_lock(PROJECT_MEMORY, key))

        def exists_check(slot=slot):
            return _project_memory_slot_has_content(store, slot)

        meaningful = _project_memory_slot_has_content(store, slot)
        access.recover_stale_claim(
            PROJECT_MEMORY,
            key,
            resource_exists=exists_check,
        )
        if access.has_attribution(PROJECT_MEMORY, key):
            if access.claim_is_pending(PROJECT_MEMORY, key):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Project memory is still being written",
                )
            locks.enter_context(
                access.mutation_lock(
                    PROJECT_MEMORY,
                    key,
                    resource_exists=exists_check,
                )
            )
            continue
        if meaningful:
            row, created = access.ensure_mutation_identity(PROJECT_MEMORY, key)
            if row.pending_claim_token:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Project memory is still being written",
                )
            if created:
                legacy_guards.append(row)
            locks.enter_context(
                access.mutation_lock(
                    PROJECT_MEMORY,
                    key,
                    resource_exists=exists_check,
                )
            )
            continue
        row, token = access.reserve_claim(PROJECT_MEMORY, key)
        if row is None:
            raise RuntimeError("Could not guard project memory")
        if token is not None:
            pending_guards.append((row, token))
            continue
        if row.pending_claim_token:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project memory is still being written",
            )
        locks.enter_context(
            access.mutation_lock(
                PROJECT_MEMORY,
                key,
                resource_exists=exists_check,
            )
        )


@dataclass
class _Viewing:
    """What a project payload needs about the caller in MindsHub mode
    (ENG-4943): each project's audience, and the project they selected.
    ``per_person`` false everywhere else, where payloads read as before."""

    per_person: bool = False
    user_id: str | None = None
    audiences: dict[UUID, ProjectAudience] = field(default_factory=dict)
    selected_id: UUID | None = None


def _viewing(session: ScopedSession, projects: list[Project]) -> _Viewing:
    if not visibility_applies(session.scope):
        return _Viewing()
    own = ProjectService(session).own_default_or_none()
    return _Viewing(
        per_person=True,
        user_id=session.scope.user_id,
        audiences=project_sharing.audiences(session, projects),
        selected_id=project_sharing.selected_project_id(
            session, default_id=own.id if own is not None else None
        ),
    )


def _project_response(
    project: Project,
    access: SharedResourceAccess,
    *,
    snapshots: Mapping[str, AttributionSnapshot] | None = None,
    viewing: _Viewing | None = None,
) -> dict:
    """One project as the API returns it.

    ``snapshots`` is every project attribution row, as a listing reads them
    once (SharedResourceAccess.snapshots); without it, this reads the one row.
    ``viewing`` is the caller's sharing view of every listed project
    (_viewing); without it, this reads the one project's.
    """
    if viewing is None:
        viewing = _viewing(access.session, [project])
    key = project_resource_key(project.id)
    snapshot = access.listed_snapshot(PROJECT, key, snapshots)
    if (
        access.org_mode
        and access.has_trusted_actor
        and snapshot is not None
        and snapshot.may_be_recoverable()
    ):
        access.recover_stale_claim(
            PROJECT,
            key,
            resource_exists=lambda: access.session.get(Project, project.id) is not None,
        )
        snapshot = access.snapshot(PROJECT, key)
    pending = snapshot is not None and snapshot.pending
    creator_id = project.created_by
    audience = viewing.audiences.get(project.id) if viewing.per_person else None
    # The org's General is immutable. A person's built-in "My workspace" is
    # renamed by its label alone and never deleted (ENG-5823).
    org_general = is_org_general(project)
    builtin = is_own_general(project.name)
    can_change_project = access.can_change_project(project, creator_id=creator_id, audience=audience)
    can_change = not pending and not org_general and can_change_project
    # A viewer reads the project; running tasks and changing its files and
    # instructions take its owner or an editor (ENG-5283).
    edits = project_sharing.edits_project(access.session, project, audience=audience)
    directory_is_external = ProjectService(access.session).directory_is_external(project)
    payload = {
        **project.model_dump(),
        "attribution": access.attribution_of(
            snapshot,
            fallback_creator_id=project.created_by,
            fallback_modified_at=project.modified_at,
        ),
        "capabilities": ProjectCapabilities(
            # On a single-user desktop an external Project can change its
            # display label while its directory and lookup name stay put.
            can_rename=can_change and (
                not directory_is_external or (not access.session.scope.partitioned and not tenant_scope_required())
            ),
            can_delete=can_change and not builtin,
            can_edit_instructions=not pending and access.can_edit_project_instructions(project, audience=audience),
            can_run=edits,
            can_write_files=edits,
            directory_is_external=directory_is_external,
            can_share=bool(
                audience is not None and not pending and project_sharing.can_share(project, audience, viewing.user_id)
            ),
            can_set_default=bool(
                audience is not None
                and not pending
                and project_sharing.can_set_default(project, audience, viewing.user_id)
            ),
        ),
    }
    if audience is None:
        payload["access"] = project_sharing.local_access_view(project)
        payload["display_label"] = display_label(project)
        payload["is_default"] = project.name == GENERAL_PROJECT
        payload["is_personal"] = False
        return payload
    payload["access"] = project_sharing.access_view(audience, project_sharing.current_viewer(access.session.scope))
    payload["display_label"] = display_label(project)
    mine = bool(viewing.user_id) and audience.owner_user_id == viewing.user_id
    payload["is_default"] = audience.is_default and mine
    payload["is_personal"] = builtin and mine
    payload["is_active"] = project.id == viewing.selected_id
    return payload


@router.get("/", response_model=list[ProjectResponse])
async def list_projects(
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    # In org tenancy, once the org's general row exists, the listing reads rows
    # only: a database unit, which file store slots held by stuck artifact
    # lookups cannot refuse, and which a stuck mount cannot hold. The org's
    # first listing makes the general folder, which is file store work.
    listed = await run_db(partial(_list_projects, principal=principal), scope=scope)
    if listed is None:
        listed = await run_efs_unit(partial(_list_projects, principal=principal, provision=True), scope=scope)
    return listed


def _list_projects(
    session: ScopedSession,
    *,
    principal: Principal | None,
    provision: bool = False,
) -> list[dict | ProjectResponse] | None:
    # None in org tenancy when the org has no general project yet and
    # `provision` is off: making it is file store work, which a database unit
    # must not do. Outside org tenancy the general project's folder is on a
    # local disk, so it is checked here as before.
    service = ProjectService(session)
    if visibility_applies(session.scope):
        # MindsHub mode (ENG-4943): the person's default project, and their
        # conversations in projects they no longer see given back to their
        # own `personal-<project>`. Both are file store work.
        from cowork.services.project_give_back import give_back_stranded, stranded_project_ids

        # The person's built-in project and default: rows here, folder on first use,
        # so a listing stays a database unit (ENG-4943).
        service.ensure_own_default(make_dir=provision)
        stranded = stranded_project_ids(service, {p.id for p in service.list_projects()})
        if stranded:
            if not provision:
                return None
            give_back_stranded(service, stranded, access=SharedResourceAccess(session, principal))
    elif provision or not session.scope.org_mode:
        # Bootstrap site: adopt the seeded GENERAL project into this org before
        # the first listing (no-op in local mode / once claimed).
        service.ensure_general_for_scope()
    elif service.get_project_by_name_or_none(GENERAL_PROJECT) is None:
        return None
    access = SharedResourceAccess(session, principal)
    projects = service.list_visible_projects()
    viewing = _viewing(session, projects)
    # Read after the projects: create_project commits its claim
    # (SharedResourceAccess.reserve_claim) before ProjectService.create_project
    # commits the project row, so every listed project's claim is in this read.
    snapshots = access.snapshots(PROJECT)
    owned = [
        _project_response(project, access, snapshots=snapshots, viewing=viewing)
        for project in projects
    ]
    return [*owned, *SharedProjectFiles(session).list_projects()]


async def require_local_for_chosen_folder(
    body: ProjectCreateRequest, request: Request
) -> None:
    """A caller-chosen project folder is only accepted over loopback.

    A chosen path plus the project-file endpoints is read and write anywhere
    the server user can reach, so this has to hold on a deployment that is
    local-mode but not local-only.

    ``require_local`` carries it, because it reads the socket the request
    landed on, not only the peer address an ``X-Forwarded-For`` rewrites. The
    configured host can't: the image's CMD passes ``--host 0.0.0.0`` on argv
    and sets no ``COWORK_SERVER_HOST``, so ``AppSettings.host`` still reads its
    loopback default inside the container. The service refuses org
    deployments outright as a second layer.
    """
    if body.path is None and not any(carries_local_data(resource) for resource in body.repositories):
        return
    require_local(request)


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=ProjectResponse,
    dependencies=[Depends(require(WindowProof)), Depends(require_local_for_chosen_folder)],
)
async def create_project(
    request: Request,
    body: ProjectCreateRequest,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    shared = False
    if body.share_with_organization:
        # Asked here rather than as a dependency, so no other create waits for MindsHub. One it can't answer for
        # starts private.
        viewer = await get_skill_viewer(request, scope, principal)
        shared = viewer is not None and viewer.can_share_artifacts_org
    return await run_efs_unit(partial(_create_project, body=body, principal=principal, shared=shared), scope=scope)


def _create_project(
    session: ScopedSession,
    *,
    body: ProjectCreateRequest,
    principal: Principal | None,
    shared: bool = False,
):
    access = SharedResourceAccess(session, principal)
    access.require_actor()
    service = ProjectService(session)
    claim = None
    claim_token = None
    project_id = uuid4() if session.scope.org_mode else None
    try:
        for resource in body.repositories:
            refuse_local_data_on_shared_deployments(resource)
        with ExitStack() as locks:
            try:
                if project_id is not None:
                    locks.enter_context(
                        access.coordination_lock(
                            PROJECT,
                            project_resource_key(project_id),
                        )
                    )
                    claim, claim_token = access.reserve_claim(
                        PROJECT,
                        project_resource_key(project_id),
                    )
                    if claim is None or claim_token is None:
                        raise RuntimeError("Project ownership could not be reserved")
                    # This lock is also the project-name namespace: skill project
                    # validation and every org create/rename observe one canonical
                    # name allocation order across replicas.
                    locks.enter_context(
                        access.coordination_lock(SKILL_PROJECT_REFERENCES, "all")
                    )
                project = service.create_project(
                    body.name,
                    project_id=project_id,
                    path=Path(body.path) if body.path is not None else None,
                    repositories=body.repositories,
                )
                if claim is not None and claim_token is not None:
                    finalized = access.finalize_claim(
                        claim,
                        claim_token,
                        action="create",
                    )
                    if finalized is None:
                        raise RuntimeError("Project ownership changed during creation")
            except Exception:
                session.rollback()
                if project_id is not None:
                    try:
                        service.delete_project(project_id)
                    except Exception:
                        session.rollback()
                    if claim is not None and claim_token is not None:
                        access.release_claim(claim, claim_token=claim_token)
                raise
    except ProjectNameLockBusyError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
        )
    except ProjectPathNotAllowedError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProjectLocationRefused as e:
        from cowork.factory.project_extra_folders import refusal_headers

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e),
            headers=refusal_headers(code=e.code, folder=str(e.folder)),
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    if shared:
        _share_new_project(session, project, access)
    return _project_response(project, access)


def _share_new_project(session: ScopedSession, project: Project, access: SharedResourceAccess) -> None:
    """Share a project its creator just made with everyone at the organization, as an editor. One that fails here
    stays private, which its response says, and its creator shares it from the Share dialog."""
    try:
        project_sharing.stage_audience(
            session, project, owner_user_id=project.created_by, org_allowed=True, team_ids=(), user_ids=(),
            roles={ORG_PRINCIPAL: ShareRole.EDITOR.value},
        )
        access.stage_event(PROJECT, project_resource_key(project.id), action=SHARE_ACTION)
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("A new project stays private: sharing it with the organization failed")


@router.patch("/{project_id}", response_model=ProjectResponse, dependencies=[Depends(require(WindowProof))])
async def update_project(
    project_id: UUID,
    body: ProjectUpdateRequest,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    return await run_efs_unit(
        partial(_update_project, project_id=project_id, body=body, principal=principal), scope=scope
    )


def _update_project(
    session: ScopedSession,
    *,
    project_id: UUID,
    body: ProjectUpdateRequest,
    principal: Principal | None,
):
    service = ProjectService(session)
    access = SharedResourceAccess(session, principal)
    pending_guards: list[tuple[object, str]] = []
    legacy_guards: list[object] = []
    try:
        if not session.scope.partitioned and not tenant_scope_required() and session.get(Project, project_id) is None:
            from cowork.coding.project_identity import resolve_project_id

            project_id = resolve_project_id(session, str(project_id)) or project_id
        current = service.get_project(project_id)
        if body.name is not None and is_org_general(current):
            if body.name.strip().lower() in {current.name.lower(), display_label(current).lower()}:
                # A client selecting the org's General echoes its name.
                # Nothing to rename (ENG-4943).
                body = body.model_copy(update={"name": None})
        elif body.name is not None and is_own_general(current.name):
            typed = body.name.strip().lower()
            selecting = body.is_active is not None
            if typed == display_label(current).lower() or (
                selecting and typed in {GENERAL_PROJECT, current.name.lower()}
            ):
                # A client selecting the built-in project echoes its label, or,
                # as clients from before ENG-5823 do, its slug or `general`.
                body = body.model_copy(update={"name": None})
            elif typed == GENERAL_PROJECT:
                # "General" is the team's project: the built-in one named so
                # would read as the team's again (ENG-5823).
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=BUILTIN_GENERAL_NAME_REFUSAL)
            elif typed == current.name.lower():
                # Its slug is an id, never a name to read.
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=BUILTIN_SLUG_NAME_REFUSAL)
        resource_key = project_resource_key(current.id)
        access.recover_stale_claim(
            PROJECT,
            resource_key,
            resource_exists=lambda: session.get(Project, project_id) is not None,
        )
        if access.claim_is_pending(PROJECT, resource_key):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project creation is still being finalized",
            )
        if body.name is None:
            updated = service.update_project(
                project_id,
                name=None,
                is_active=body.is_active,
            )
        elif not session.scope.org_mode:
            updated = service.update_project(
                project_id,
                name=body.name,
                is_active=body.is_active,
            )
        else:
            with ExitStack() as locks:
                attribution = locks.enter_context(
                    access.mutation_lock(
                        PROJECT,
                        resource_key,
                        fallback_creator_id=current.created_by,
                        resource_exists=lambda: session.get(Project, project_id)
                        is not None,
                    )
                )
                current = service.get_project(project_id)
                # Resolve only after taking the shared project-name/reference
                # namespace. A waiter must see names committed by an earlier
                # create or rename before it chooses a collision suffix.
                locks.enter_context(
                    access.coordination_lock(SKILL_PROJECT_REFERENCES, "all")
                )
                resolved_name = (
                    # The built-in project's folder never moves: a rename is
                    # its label alone (ENG-5823).
                    current.name
                    if is_own_general(current.name)
                    else service.resolve_update_name(current, body.name)
                )
                label_target = service.resolve_display_label(current, body.name)
                label_changes = label_target != (
                    current.display_name or current.name
                )
                if resolved_name == current.name and not label_changes:
                    # Active selection remains member-wide and is not a protected
                    # project mutation, even when the client echoes a normalized or
                    # collision-resolved spelling of the current name.
                    updated = service.update_project(
                        project_id,
                        name=None,
                        is_active=body.is_active,
                    )
                elif resolved_name == current.name:
                    # Same slug, different label. Every pair of Cyrillic names
                    # sanitizes to the same slug (ENG-1676), so this is a real
                    # rename that moves nothing: no directory hop, no skill
                    # reference rewrite, so none of the move machinery below
                    # applies. But the label is what every member sees, so it
                    # must clear the same creator/admin gate as a slug rename
                    # rather than riding the unprotected active-selection path
                    # above.
                    if is_org_general(current):
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail=ORG_GENERAL_IMMUTABLE,
                        )
                    access.require_change_project(
                        current,
                        creator_id=attribution.created_by_id if attribution is not None else None,
                        detail="Only the project creator or an organization admin can rename this project",
                    )
                    updated, label_stage = service.stage_project_update(
                        project_id,
                        resolved_name=None,
                        is_active=body.is_active,
                        display_label=body.name,
                    )
                    try:
                        access.stage_update(
                            PROJECT,
                            resource_key,
                            action="rename",
                            fallback_creator_id=updated.created_by,
                        )
                        updated = service.commit_staged_project_update(
                            updated,
                            label_stage,
                        )
                    except Exception:
                        session.rollback()
                        raise
                else:
                    if is_org_general(current):
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail=ORG_GENERAL_IMMUTABLE,
                        )
                    access.require_change_project(
                        current,
                        creator_id=attribution.created_by_id if attribution is not None else None,
                        detail="Only the project creator or an organization admin can rename this project",
                    )
                    _guard_project_instructions_for_move(
                        current,
                        access,
                        locks,
                        pending_guards,
                        legacy_guards,
                    )
                    _guard_project_memory_for_move(
                        current,
                        access,
                        locks,
                        pending_guards,
                        legacy_guards,
                    )

                    skill_service = SkillService(session.scope)
                    locked_slugs: set[str] = set()
                    # Slugs the listing keeps returning but that no longer
                    # resolve to a complete skill. They must be remembered, or
                    # the re-scan below offers them forever: `list_skills` only
                    # needs a directory holding SKILL.md, while
                    # `has_complete_skill` also rejects symlinks and frontmatter
                    # whose identity has drifted from the directory, so the two
                    # disagree permanently on a half-written skill.
                    skipped_slugs: set[str] = set()
                    # Re-scan after each lock batch. A skill mutation that
                    # started before this rename is either observed here or
                    # completes before its own resource lock is acquired.
                    while True:
                        unlocked = sorted(
                            set(skill_service.project_reference_slugs(current.name))
                            - locked_slugs
                            - skipped_slugs
                        )
                        if not unlocked:
                            break
                        for slug in unlocked:
                            locks.enter_context(access.coordination_lock(SKILL, slug))
                            access.recover_stale_claim(
                                SKILL,
                                slug,
                                resource_exists=lambda slug=slug: (
                                    skill_service.has_complete_skill(slug)
                                ),
                            )
                            try:
                                locks.enter_context(
                                    access.mutation_lock(
                                        SKILL,
                                        slug,
                                        resource_exists=lambda slug=slug: (
                                            skill_service.has_complete_skill(slug)
                                        ),
                                    )
                                )
                            except HTTPException as exc:
                                if exc.status_code == status.HTTP_404_NOT_FOUND:
                                    skipped_slugs.add(slug)
                                    continue
                                raise
                            locked_slugs.add(slug)

                    rewrites = skill_service.prepare_project_reference_rewrites(
                        current.name,
                        resolved_name,
                        slugs=sorted(locked_slugs),
                    )
                    updated, rename_stage = service.stage_project_update(
                        project_id,
                        resolved_name=resolved_name,
                        is_active=body.is_active,
                        display_label=body.name,
                        skill_rewrites=rewrites,
                    )
                    try:
                        access.stage_update(
                            PROJECT,
                            resource_key,
                            action="rename",
                            fallback_creator_id=updated.created_by,
                        )
                        updated = service.commit_staged_project_update(
                            updated,
                            rename_stage,
                        )
                    except Exception:
                        session.rollback()
                        try:
                            service.rollback_project_rename(rename_stage)
                        except Exception:
                            # The service logs individual restore failures.
                            pass
                        raise
    except ProjectNameLockBusyError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
        )
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    finally:
        for row, token in pending_guards:
            try:
                session.rollback()
                access.release_claim(row, claim_token=token)
            except Exception:
                session.rollback()
        for row in legacy_guards:
            try:
                session.rollback()
                access.release_pristine_identity(row)
            except Exception:
                session.rollback()
    return _project_response(updated, access)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require(WindowProof))])
async def delete_project(
    project_id: UUID,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
    others_work: OthersWorkAction = Query("return"),
):
    from cowork.coding.control_errors import StateConflict
    from cowork.coding.project_activity import project_activity

    reservation = nullcontext()
    if not scope.partitioned and not tenant_scope_required():
        reservation = project_activity(str(project_id), deleting=True)
    try:
        with reservation:
            # Return other people's work before taking down the pages that will be deleted.
            if others_work == "return":
                await run_efs_unit(
                    partial(_give_back_before_delete, project_id=project_id, principal=principal), scope=scope
                )
            await _take_down_published_pages(scope, project_id=project_id, principal=principal)
            await run_efs_unit(partial(_delete_project, project_id=project_id, principal=principal), scope=scope)
    except StateConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    _publish_deleted_coordinator()


def _publish_deleted_coordinator() -> None:
    """Have the desktop read its agents again: the deleted project's coordinator is off its Agents list, and the Stop
    batch owes its end (``cowork.factory.deleted_projects``). The project is gone by now, so a failure here leaves the
    delete as it was, and the desktop finds both at its next read."""
    from cowork.dev_setup import local_factory_store
    from cowork.factory.notifier import notifier_for

    try:
        db_uri = local_factory_store()
        if db_uri is not None:
            notifier_for(db_uri=db_uri).publish_state_change()
    except Exception as error:  # noqa: BLE001 - the delete has committed.
        logger.warning("Could not publish a project's delete to the Factory windows",
                       extra={"error_type": type(error).__name__})


ORG_GENERAL_IMMUTABLE = "The General project is immutable"
BUILTIN_GENERAL_NAME_REFUSAL = "General is your team's project name. Pick another name."
BUILTIN_SLUG_NAME_REFUSAL = "That name is reserved. Pick another name."
BUILTIN_PERSONAL_UNDELETABLE = "Your built-in project can't be deleted"


def _refuse_undeletable(project: Project) -> None:
    """403 for a project nobody deletes: the org's General, or a person's
    built-in "My workspace" (ENG-5823)."""
    if is_org_general(project):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ORG_GENERAL_IMMUTABLE)
    if is_own_general(project.name):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=BUILTIN_PERSONAL_UNDELETABLE)


def _deletable_project(session: ScopedSession, *, project_id: UUID, principal: Principal | None) -> Project:
    """The project, once the caller may delete it: the checks `_take_down_plan`
    makes first."""
    service = ProjectService(session)
    try:
        project = service.get_project(project_id)
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    _refuse_undeletable(project)
    SharedResourceAccess(session, principal).require_change_project(
        project,
        detail="Only the project creator or an organization admin can delete this project",
    )
    return project


def _project_owner_id(session: ScopedSession, project: Project) -> str | None:
    return project_sharing.project_audience(session, project).owner_user_id or project.created_by


def _give_back_before_delete(
    session: ScopedSession, *, project_id: UUID, principal: Principal | None
) -> None:
    """MindsHub mode (ENG-4943): give every other person's conversations, and
    the artifacts they own, back to their own `personal-<project>` before the
    project is deleted, instead of deleting them with it. Their owner is the
    project's: what is theirs goes with it."""
    if not visibility_applies(session.scope):
        return
    from cowork.services.artifact_move import FolderMoveRefused
    from cowork.services.project_give_back import give_back_for_delete

    project = _deletable_project(session, project_id=project_id, principal=principal)
    try:
        give_back_for_delete(
            ProjectService(session),
            project,
            _project_owner_id(session, project),
            access=SharedResourceAccess(session, principal),
        )
    except FolderMoveRefused as e:
        session.rollback()
        logger.warning(
            "project delete stopped: other people's work can't move",
            exc_info=True,
            extra=log_context(project_id=project_id),
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_GIVE_BACK_REFUSED) from e
    except OSError as e:
        session.rollback()
        logger.warning(
            "project delete stopped: other people's work didn't move",
            exc_info=True,
            extra=log_context(project_id=project_id),
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=_GIVE_BACK_FAILED) from e


_GIVE_BACK_REFUSED = (
    "The project was not deleted because some work could not be moved safely. "
    "Check the destination and try again."
)
_GIVE_BACK_FAILED = (
    "Could not move other people's work out of this project, so the project was not deleted. "
    "Try again in a moment."
)


@router.get("/{project_id}/delete-impact", response_model=ProjectDeleteImpact)
async def project_delete_impact(
    project_id: UUID,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    """What deleting the project gives back (ENG-4943): each other person's
    conversations and artifacts that move to their own `personal-<project>`
    instead of being deleted. Empty outside MindsHub mode."""
    return await run_efs_unit(
        partial(_project_delete_impact, project_id=project_id, principal=principal), scope=scope
    )


def _project_delete_impact(
    session: ScopedSession, *, project_id: UUID, principal: Principal | None
) -> dict:
    project = _deletable_project(session, project_id=project_id, principal=principal)
    if not visibility_applies(session.scope):
        return {"returned": []}
    from cowork.services.project_give_back import delete_impact

    owner_id = _project_owner_id(session, project)
    try:
        return {"returned": delete_impact(ProjectService(session), project, owner_id).as_list()}
    except OSError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not check all the work in this project. Try again in a moment.",
        ) from e


_TAKE_DOWN_FAILED = (
    "Could not take down the published page of {name}, so the project was not "
    "deleted. Try again in a moment."
)


def _refuse_project_with_code_tasks(session: ScopedSession, project_id: UUID) -> None:
    if session.scope.partitioned or tenant_scope_required():
        return
    from cowork.coding.service import desktop_project_has_tasks

    if desktop_project_has_tasks(str(project_id), session):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Remove this project's coding tasks before deleting the project.",
        )


def _take_down_plan(session: ScopedSession, *, project_id: UUID, principal: Principal | None):
    """The roots of a project its delete takes published pages down from,
    once the caller may delete it: the checks `_delete_project` makes before
    it changes anything, so a refused delete takes no page down. Every
    member's legacy conversation roots are included, since the delete removes
    them all.

    None when the delete leaves the project's folder in place (a folder the
    user chose, or a stored path that is not the derived one): its artifacts
    stay on disk, so their pages stay up too."""
    from cowork.services.artifact_roots import plan_project_roots

    service = ProjectService(session)
    try:
        project = service.get_project(project_id)
        _refuse_undeletable(project)
        if session.scope.org_mode:
            SharedResourceAccess(session, principal).require_change_project(
                project,
                detail="Only the project creator or an organization admin can delete this project",
            )
        _refuse_project_with_code_tasks(session, project_id)
        service._refuse_while_others_use(project_id)
        if not _delete_removes_folder(service, project):
            return None
        return plan_project_roots(session, project_id, include_other_members=True)
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    except ProjectInUseError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e


def _delete_removes_folder(service: ProjectService, project) -> bool:
    """Whether `delete_project` removes this project's folder: only when its
    stored path is the derived one (the same test the delete makes). A folder
    the user chose, or one at a path that does not match, is left in place."""
    path = Path(project.path)
    if not path.exists():
        return True
    try:
        safe = service._project_path(project.name)
    except ValueError:
        return False
    return safe.resolve() == path.resolve()


def _published_folders(plan) -> list[tuple[object, str]]:
    """(source, folder name) of each artifact folder under the plan's roots
    whose publish record still names a live page. A root that fails to list
    raises (``strict``): a page left up under a folder about to be removed
    would have nothing left pointing at it."""
    from cowork.services.artifact_roots import discover_roots
    from cowork.services.artifacts import has_live_pages

    found: list[tuple[object, str]] = []
    for source in discover_roots(plan, strict=True).unfiltered():
        try:
            entries = list(os.scandir(source.base))
        except FileNotFoundError:
            continue
        for entry in sorted(entries, key=lambda item: item.name):
            if entry.is_dir(follow_symlinks=False) and has_live_pages(Path(entry.path)):
                found.append((source, entry.name))
    return found


async def _take_down_published_pages(
    scope, *, project_id: UUID, principal: Principal | None
) -> None:
    """Take down every published page of the project's artifacts before its
    files go, with the take-down an artifact delete uses, so the pages, their
    access rules and their viewer analytics are purged upstream.

    Like an artifact delete, a page that fails to come down aborts: the
    project and its files stay, the pages already down stay recorded as down,
    and the error says which artifact failed, so a retry finishes the job.
    """
    from cowork.api.v1.endpoints.artifacts import take_down_credential
    from cowork.db.units import FilesystemBusy, run_efs
    from cowork.services.artifacts import take_down_artifact_pages

    plan = await run_efs_unit(
        partial(_take_down_plan, project_id=project_id, principal=principal), scope=scope
    )
    if plan is None:
        return
    try:
        folders = await run_efs(partial(_published_folders, plan), scope=scope)
    except OSError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not read the project's artifacts, so the project was not deleted. Try again in a moment.",
        ) from e
    if not folders:
        return
    publish_url, api_key = await take_down_credential(scope)
    for source, folder_name in folders:
        try:
            await take_down_artifact_pages(
                source=source,
                folder_name=folder_name,
                api_key=api_key,
                publish_url=publish_url,
                scope=scope,
            )
        except FileNotFoundError:
            # Gone, or not an artifact folder (no metadata.json): nothing to pin.
            continue
        except (HTTPException, FilesystemBusy):
            raise
        except OSError:
            # The folder or its root could not be opened safely (a link, a
            # replaced directory): the same refusal an artifact delete answers
            # 404 to. Aborting here would leave the project undeletable.
            logger.warning(
                "orphaned_publish project=%s folder=%s reason=folder_unopenable",
                project_id,
                folder_name,
                exc_info=True,
            )
            continue
        except ValueError as e:
            # No publish credential on desktop: the page cannot come down.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{_TAKE_DOWN_FAILED.format(name=repr(folder_name))} ({e})",
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=_TAKE_DOWN_FAILED.format(name=repr(folder_name)),
            ) from e


def _delete_project(
    session: ScopedSession,
    *,
    project_id: UUID,
    principal: Principal | None,
):
    service = ProjectService(session)
    access = SharedResourceAccess(session, principal)
    pending_guards: list[tuple[object, str]] = []
    legacy_guards: list[object] = []
    project_coordination = None
    child_coordination = None
    try:
        project = service.get_project(project_id)
        if not session.scope.org_mode:
            if project.name == GENERAL_PROJECT:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="The General project is immutable",
                )
            _refuse_project_with_code_tasks(session, project_id)
            if not service.delete_project(project_id):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Project not found",
                )
            return
        resource_key = project_resource_key(project.id)
        project_coordination = access.coordination_lock(PROJECT, resource_key)
        project_coordination.__enter__()
        project = service.get_project(project_id)
        session.refresh(project)
        access.recover_stale_claim(
            PROJECT,
            resource_key,
            resource_exists=lambda: session.get(Project, project_id) is not None,
        )
        if access.claim_is_pending(PROJECT, resource_key):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Project creation is still being finalized",
            )
        _refuse_undeletable(project)
        access.require_change_project(
            project,
            detail="Only the project creator or an organization admin can delete this project",
        )

        # Establish every child identity before taking the lock set. Missing
        # children get a pending reservation, which prevents a first writer
        # from appearing between this inventory and the project rmtree.
        child_locks: list[tuple[str, str, object]] = []
        preexisting_attribution: set[tuple[str, str]] = set()
        child_coordination = ExitStack()
        instructions_key = project_resource_key(project.id)
        child_coordination.enter_context(
            access.coordination_lock(PROJECT_INSTRUCTIONS, instructions_key)
        )
        instructions_path = Path(project.path) / ".anton" / "anton.md"
        instructions_exists = instructions_path.is_file()
        access.recover_stale_claim(
            PROJECT_INSTRUCTIONS,
            instructions_key,
            resource_exists=lambda: instructions_path.is_file(),
        )
        instructions_attributed = access.has_attribution(
            PROJECT_INSTRUCTIONS,
            instructions_key,
        )
        if instructions_attributed:
            preexisting_attribution.add((PROJECT_INSTRUCTIONS, instructions_key))
            child_locks.append(
                (
                    PROJECT_INSTRUCTIONS,
                    instructions_key,
                    lambda: instructions_path.is_file(),
                )
            )
        elif instructions_exists:
            row, created = access.ensure_mutation_identity(
                PROJECT_INSTRUCTIONS,
                instructions_key,
            )
            if row.pending_claim_token:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Project instructions are still being written",
                )
            if created:
                legacy_guards.append(row)
            preexisting_attribution.add((PROJECT_INSTRUCTIONS, instructions_key))
            child_locks.append(
                (
                    PROJECT_INSTRUCTIONS,
                    instructions_key,
                    lambda: instructions_path.is_file(),
                )
            )
        else:
            row, token = access.reserve_claim(
                PROJECT_INSTRUCTIONS,
                instructions_key,
            )
            if row is None:
                raise RuntimeError("Could not guard project instructions")
            if token is not None:
                pending_guards.append((row, token))
            elif row.pending_claim_token:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Project instructions are still being written",
                )
            else:
                preexisting_attribution.add((PROJECT_INSTRUCTIONS, instructions_key))
                child_locks.append(
                    (
                        PROJECT_INSTRUCTIONS,
                        instructions_key,
                        lambda: instructions_path.is_file(),
                    )
                )

        memory_store = ProjectMemoryStore(Path(project.path))
        for slot in sorted(PROJECT_SLOTS, key=lambda item: item.value):
            memory_key = project_memory_resource_key(project.id, slot.value)
            child_coordination.enter_context(
                access.coordination_lock(PROJECT_MEMORY, memory_key)
            )
            has_meaningful_memory = _project_memory_slot_has_content(
                memory_store,
                slot,
            )

            def exists_check(slot=slot):
                return _project_memory_slot_has_content(memory_store, slot)

            access.recover_stale_claim(
                PROJECT_MEMORY,
                memory_key,
                resource_exists=exists_check,
            )
            memory_attributed = access.has_attribution(PROJECT_MEMORY, memory_key)

            if memory_attributed:
                preexisting_attribution.add((PROJECT_MEMORY, memory_key))
                child_locks.append((PROJECT_MEMORY, memory_key, exists_check))
            elif has_meaningful_memory:
                row, created = access.ensure_mutation_identity(
                    PROJECT_MEMORY,
                    memory_key,
                )
                if row.pending_claim_token:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Project memory is still being written",
                    )
                if created:
                    legacy_guards.append(row)
                preexisting_attribution.add((PROJECT_MEMORY, memory_key))
                child_locks.append((PROJECT_MEMORY, memory_key, exists_check))
            else:
                row, token = access.reserve_claim(PROJECT_MEMORY, memory_key)
                if row is None:
                    raise RuntimeError("Could not guard project memory")
                if token is not None:
                    pending_guards.append((row, token))
                elif row.pending_claim_token:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Project memory is still being written",
                    )
                else:
                    preexisting_attribution.add((PROJECT_MEMORY, memory_key))
                    child_locks.append((PROJECT_MEMORY, memory_key, exists_check))

        with ExitStack() as locks:
            locks.enter_context(
                access.mutation_lock(
                    PROJECT,
                    resource_key,
                    fallback_creator_id=project.created_by,
                    resource_exists=lambda: session.get(Project, project_id)
                    is not None,
                )
            )
            for kind, key, exists_check in child_locks:
                locks.enter_context(
                    access.mutation_lock(
                        kind,
                        key,
                        resource_exists=exists_check,
                    )
                )

            # Re-read after waiting for all resource locks. Any writer that won
            # before the guard is now reflected in both bytes and attribution.
            project = service.get_project(project_id)
            access.require_change_project(
                project,
                detail="Only the project creator or an organization admin can delete this project",
            )
            instructions_path = Path(project.path) / ".anton" / "anton.md"
            memory_store = ProjectMemoryStore(Path(project.path))
            child_deletions: list[tuple[str, str, str]] = []
            if (
                instructions_path.is_file()
                or (
                    PROJECT_INSTRUCTIONS,
                    instructions_key,
                )
                in preexisting_attribution
            ):
                child_deletions.append(
                    ResourceDeletion(PROJECT_INSTRUCTIONS, instructions_key, "delete")
                )
            for slot in PROJECT_SLOTS:
                memory_key = project_memory_resource_key(project.id, slot.value)
                if (
                    _project_memory_slot_has_content(memory_store, slot)
                    or (
                        PROJECT_MEMORY,
                        memory_key,
                    )
                    in preexisting_attribution
                ):
                    child_deletions.append(
                        ResourceDeletion(PROJECT_MEMORY, memory_key, "clear")
                    )

            deletion_resources = [
                *child_deletions,
                ResourceDeletion(PROJECT, resource_key, "delete"),
            ]
            found = service.delete_project(
                project_id,
                before_commit=lambda: access.stage_deletes(
                    deletion_resources,
                    pending_claim_tokens={token for _row, token in pending_guards},
                ),
            )
            if not found:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Project not found",
                )
    # Only a genuinely absent project is a 404. A blanket ValueError handler
    # also swallowed decode and validation faults raised while inventorying the
    # children, which then answered "not found" for a project that exists.
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProjectInUseError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    finally:
        for row, token in pending_guards:
            try:
                session.rollback()
                access.release_claim(row, claim_token=token)
            except Exception:
                session.rollback()
        for row in legacy_guards:
            try:
                session.rollback()
                access.release_pristine_identity(row)
            except Exception:
                session.rollback()
        if child_coordination is not None:
            child_coordination.close()
        if project_coordination is not None:
            project_coordination.__exit__(None, None, None)


# ── Sharing (ENG-4943) ─────────────────────────────────────────────────────
#
# A project is private to its owner until they share it, with the choices an
# artifact's Share dialog offers: everyone at the org, teams, people. Only in
# MindsHub mode; elsewhere every project in scope is the caller's, as before.
# Who sees a project is cowork.services.project_access's.

PROJECT_SHARING_UNAVAILABLE = "Project sharing is available in organizations only"
PROJECT_SHARING_OWNER_REFUSAL = "Only the project's owner can change who it is shared with."
PROJECT_GENERAL_SHARING_REFUSAL = "The General project's sharing can't be changed"
PROJECT_BUILTIN_SHARING_REFUSAL = "Your built-in project is always private. Create a project to share."
PEOPLE_OUTSIDE_ORG_REFUSAL = "Projects can only be shared with people in your organization"


def _project_org_refusal() -> str:
    from cowork.services.sharing_contract import ARTIFACTS_SHARE_ORG

    return (
        "Sharing a project with everyone in the organization requires the "
        f"{ARTIFACTS_SHARE_ORG} permission or an organization admin."
    )


def _sharing_view(session: ScopedSession, project: Project) -> dict:
    audience = project_sharing.project_audience(session, project)
    return {
        "access": project_sharing.access_view(audience, project_sharing.current_viewer(session.scope)),
        "capabilities": {"canShare": project_sharing.can_share(project, audience, session.scope.user_id)},
    }


def _visible_project_or_404(session: ScopedSession, project_id: UUID) -> Project:
    try:
        return ProjectService(session).get_project(project_id)
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e


def _owned_project(session: ScopedSession, project_id: UUID) -> Project:
    """The project, once the caller is its owner: 404 when they can't see it,
    403 when they see it and don't own it, or it is a General."""
    if not visibility_applies(session.scope):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=PROJECT_SHARING_UNAVAILABLE)
    project = _visible_project_or_404(session, project_id)
    if not project_sharing.owns_project(session, project):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=PROJECT_SHARING_OWNER_REFUSAL)
    if is_org_general(project):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=PROJECT_GENERAL_SHARING_REFUSAL)
    if is_own_general(project.name):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=PROJECT_BUILTIN_SHARING_REFUSAL)
    return project


@router.get("/{project_id}/sharing", response_model=ProjectSharingResponse)
async def get_project_sharing(project_id: UUID, scope: TenantScopeDep):
    """Who the project is shared with, as the caller reads it, and whether
    they may change it (its owner). 404 for a project they can't see."""
    return await run_db(partial(_get_project_sharing, project_id=project_id), scope=scope)


@router.put("/{project_id}/default", response_model=ProjectResponse)
async def set_default_project(
    project_id: UUID,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    """Make the project the caller's default for new tasks (ENG-5823): where
    a task started with no project goes, from voice, Home, a channel or a
    schedule. MindsHub mode only (404 elsewhere, where the one General stays
    everyone's default). The caller must own it (403) and it must be private,
    shared with nobody (409); the org's General is never a default (400). A
    project the caller can't see is 404. Returns the project, now
    ``is_default``; the previous default stops being one in the same
    transaction. Idempotent."""
    return await run_db(partial(_set_default_project, project_id=project_id, principal=principal), scope=scope)


def _set_default_project(session: ScopedSession, *, project_id: UUID, principal: Principal | None) -> dict:
    try:
        project = ProjectService(session).set_default_project(project_id)
    except ProjectNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    except project_sharing.DefaultProjectRefused as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e
    return _project_response(project, SharedResourceAccess(session, principal))


def _get_project_sharing(session: ScopedSession, *, project_id: UUID) -> dict:
    project = _visible_project_or_404(session, project_id)
    if not visibility_applies(session.scope):
        return {
            "access": project_sharing.local_access_view(project),
            "capabilities": {"canShare": False},
        }
    return _sharing_view(session, project)


def _stored_audience(session: ScopedSession, *, project_id: UUID) -> ProjectAudience:
    return project_sharing.project_audience(session, _owned_project(session, project_id))


async def owned_sharing_audience(project_id: UUID, scope: TenantScopeDep) -> ProjectAudience:
    """The project's stored audience, once the caller is its owner
    (_owned_project: 404 for a project they can't see or outside MindsHub
    mode, 403 for anyone else and for a General). A dependency of PUT
    .../sharing declared before the caller's MindsHub teams and permissions,
    so a caller who isn't the owner is refused before MindsHub is asked
    anything."""
    return await run_db(partial(_stored_audience, project_id=project_id), scope=scope)


@router.put(
    "/{project_id}/sharing",
    response_model=ProjectSharingResponse,
)
async def set_project_sharing(
    project_id: UUID,
    body: ProjectSharingRequest,
    scope: TenantScopeDep,
    principal: Principal = Depends(require(Authenticated)),
    # Before the MindsHub reads below: the ownership check.
    stored: Annotated[ProjectAudience, Depends(owned_sharing_audience)] = None,
    # The caller's MindsHub permissions and teams, as skill sharing reads them.
    viewer: SkillViewerDep = None,
    members: Annotated[OrgMemberLookup, Depends(get_org_member_lookup)] = None,
):
    """Set who the project is shared with: its whole audience, and each
    one's role. Owner only (403 otherwise, 404 for a project the caller
    can't see), checked before MindsHub is asked anything; never a General.
    The checks an artifact's Share dialog makes: everyone at the org
    takes ``artifacts.share_org`` (403 ``share_org_required``), a team added
    must be one the caller belongs to (an admin's exempt), the org's default
    team means everyone, and a person added must be a member of the org. A
    refusal that rests on what MindsHub couldn't answer is a 503. ``roles``
    (by principal key) must name only the audience the save leaves, with
    ``viewer`` or ``editor`` (400 otherwise); one it leaves out is an
    ``editor`` (sharing_contract.checked_roles). Clears the migration's
    notice, and records the save as an audit event (``share``). ``notify``
    posts a notice to each person added."""
    from cowork.api.v1.endpoints.skill_sharing import refuse_foreign_teams
    from cowork.services.mindshub_client import PERMISSIONS_UNREACHABLE, MindsHubUnreachable
    from cowork.services.publish import ShareOrgRequired
    from cowork.services.skill_sharing import (
        default_team_as_org,
        members_checked,
        normalize_team_ids,
        normalize_user_ids,
    )

    if viewer is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=PROJECT_SHARING_UNAVAILABLE)
    try:
        team_ids = normalize_team_ids(body.allowed_team_ids, subject="a project")
        user_ids = normalize_user_ids(body.allowed_user_ids, subject="a project")
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    teams = default_team_as_org(team_ids, viewer.default_team_id)
    org_allowed = bool(body.org_allowed or teams.named_default)
    team_ids = teams.team_ids
    me = (viewer.user_id or "").lower()
    user_ids = tuple(u for u in user_ids if u != me)
    if stored.is_default and (org_allowed or team_ids or user_ids):
        # Intentional repeat of stage_audience's check: refuse before MindsHub
        # is asked anything below. The owner's default stays private (ENG-5823).
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=project_sharing.DEFAULT_SHARING_REFUSAL)
    sent_roles = dict(body.roles) if body.roles is not None else None
    if sent_roles is not None:
        # The owner is the owner, whatever the save names them.
        sent_roles.pop(user_principal(me), None)
        if teams.named_default:
            default_role = sent_roles.pop(team_principal(viewer.default_team_id), None)
            if default_role is not None:
                sent_roles.setdefault(ORG_PRINCIPAL, default_role)
    try:
        roles = checked_roles(
            SharedKind.PROJECT,
            sent_roles,
            principals=audience_principals(org_allowed=org_allowed, team_ids=team_ids, user_ids=user_ids),
            kept=dict(stored.roles),
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    refuse_foreign_teams(viewer, [t for t in team_ids if t not in stored.allowed_team_ids])
    if org_allowed and not stored.org_allowed and not viewer.can_share_artifacts_org:
        if not viewer.permissions_known:
            raise MindsHubUnreachable(PERMISSIONS_UNREACHABLE)
        refusal = ShareOrgRequired(_project_org_refusal())
        return JSONResponse(refusal.refusal().model_dump(), status_code=refusal.status_code)
    added_people = [u for u in user_ids if u not in stored.allowed_user_ids]
    if added_people:
        await members_checked(members, added=added_people, refusal=PEOPLE_OUTSIDE_ORG_REFUSAL)
    # A file store unit: the save gives back the conversations of anyone it
    # takes out of the project, which moves their folders.
    return await run_efs_unit(
        partial(
            _save_project_sharing,
            project_id=project_id,
            org_allowed=org_allowed,
            team_ids=team_ids,
            user_ids=user_ids,
            roles=roles,
            principal=principal,
            notify=added_people if body.notify else [],
        ),
        scope=scope,
    )


def _save_project_sharing(
    session: ScopedSession,
    *,
    project_id: UUID,
    org_allowed: bool,
    team_ids: tuple[str, ...],
    user_ids: tuple[str, ...],
    roles: dict[str, str],
    principal: Principal,
    notify: list[str],
) -> dict:
    from cowork.services.project_give_back import give_back_unshared

    # Serialises the save with PUT .../default on the same project
    # (ProjectService.set_default_project), so a project is never shared and
    # someone's default at once.
    project_sharing.lock_project_row(session, project_id)
    project = _owned_project(session, project_id)
    owner_id = _project_owner_id(session, project)
    try:
        project_sharing.stage_audience(
            session,
            project,
            owner_user_id=owner_id,
            org_allowed=org_allowed,
            team_ids=team_ids,
            user_ids=user_ids,
            roles=roles,
        )
        # Audited in the same transaction as the save, as a skill's share is.
        SharedResourceAccess(session, principal).stage_event(
            PROJECT, project_resource_key(project.id), action=SHARE_ACTION
        )
        session.commit()
    except project_sharing.DefaultProjectRefused as e:
        # Made the default since the check before MindsHub was asked.
        session.rollback()
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e
    except Exception:
        session.rollback()
        raise
    # Whoever the save took out gets their conversations back now, so none
    # of them keeps working in a project no longer shared with them.
    give_back_unshared(ProjectService(session), project, owner_id, access=SharedResourceAccess(session, principal))
    if notify:
        _notify_shared(session, project, notify)
    return _sharing_view(session, project)


PROJECT_SHARED_NOTICE = "project.shared"


def _notify_shared(session: ScopedSession, project: Project, user_ids: list[str]) -> None:
    """A notice in each added person's inbox. Best-effort: the share is saved."""
    from cowork.db.scoped import unsafe_unscoped_session
    from cowork.schemas.notices import NoticeDestination, NoticeFallback
    from cowork.services.notices import post_notice

    raw = unsafe_unscoped_session(session)
    label = display_label(project)
    for user_id in user_ids:
        try:
            post_notice(
                raw,
                org_id=session.scope.org_id,
                user_id=user_id,
                kind=PROJECT_SHARED_NOTICE,
                subject=label,
                target={"project_id": str(project.id), "shared_by": session.scope.user_id},
                fallback=NoticeFallback(
                    summary=f"A project was shared with you: {label}",
                    destination=NoticeDestination(kind="project", id=project.id),
                ),
                source_id=str(project.id),
            )
        except Exception:
            raw.rollback()
            logger.warning("Could not post a project-shared notice", exc_info=True)


@router.post(
    "/{project_id}/sharing/notice/dismiss",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def dismiss_project_sharing_notice(project_id: UUID, scope: TenantScopeDep):
    """The owner read the notice that the migration shared their project with
    everyone (ENG-4943): it stops showing, and the project stays shared as it
    is. Owner only."""
    await run_db(partial(_dismiss_notice, project_id=project_id), scope=scope)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _dismiss_notice(session: ScopedSession, *, project_id: UUID) -> None:
    if not visibility_applies(session.scope):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=PROJECT_SHARING_UNAVAILABLE)
    project = _visible_project_or_404(session, project_id)
    if not project_sharing.owns_project(session, project):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=PROJECT_SHARING_OWNER_REFUSAL)
    project_sharing.dismiss_notice(session, project)


# ── Removing someone else's artifact (ENG-4943) ───────────────────────────

ARTIFACT_REMOVE_OWNER_REFUSAL = "Only the project's owner can remove someone else's artifact from it."
ARTIFACT_REMOVE_OWN_REFUSAL = "This artifact is yours: delete it instead."


@router.post(
    "/{project_id}/artifacts/{slug}/remove",
    response_model=ProjectArtifactRemoveResponse,
)
async def remove_project_artifact(
    project_id: UUID,
    slug: str,
    body: ProjectArtifactRemoveRequest,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    """The project's owner removes an artifact someone else owns: ``delete``
    it (the artifact delete, which takes its published page down), or
    ``return`` it to its owner's own `personal-<project>`, with its owner
    record, sharing and published page. ``slug`` is the artifact's id, or its
    folder name, as the artifact delete takes it. 403 for anyone but the
    project's owner, and for an artifact the caller owns or nobody is
    recorded as owning; 404 for a project or artifact they can't see."""
    from cowork.api.v1.endpoints.artifacts import (
        _artifact_delete_ref,
        delete_artifact_for_request,
        resolve_artifact_for_request,
    )

    ref = _artifact_delete_ref(slug)
    await run_db(partial(_require_project_owner, project_id=project_id), scope=scope)
    try:
        source, folder = await resolve_artifact_for_request(
            scope, ref, project_id=project_id, hide_unshared=False, for_return=body.action == "return"
        )
    except OSError as error:
        if body.action != "return":
            raise
        logger.warning(
            "Could not look up the artifact for return", exc_info=True, extra=log_context(project_id=project_id)
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=_RETURN_FAILED) from error
    folder_name = folder.name
    expected_owner = await run_db(partial(_others_artifact_owner, source=source, folder_name=folder_name), scope=scope)
    if body.action == "delete":
        await delete_artifact_for_request(
            scope, ref, project_id=project_id, principal=principal, removed_by_project_owner=True
        )
        return {"action": "delete", "moved_to_project_id": None}
    expected_id = os.path.basename(UUID(ref.artifact_id).hex) if ref.artifact_id is not None else None
    moved_to = await run_efs_unit(
        partial(
            _return_artifact,
            project_id=project_id,
            expected_owner=expected_owner,
            principal=principal,
            source=source,
            folder_name=folder_name,
            expected_id=expected_id,
        ),
        scope=scope,
    )
    return {"action": "return", "moved_to_project_id": moved_to}


def _require_project_owner(session: ScopedSession, *, project_id: UUID) -> None:
    if not visibility_applies(session.scope):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=PROJECT_SHARING_UNAVAILABLE)
    project = _visible_project_or_404(session, project_id)
    if not project_sharing.owns_project(session, project):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ARTIFACT_REMOVE_OWNER_REFUSAL)


def _others_artifact_owner(session: ScopedSession, *, source, folder_name: str) -> str:
    """The recorded owner of an artifact of the project's shared root, when it
    is someone other than the caller."""
    from cowork.services.artifact_ownership import is_project_root, resolve_artifact_owner

    if not is_project_root(source):
        # A legacy per-conversation root: its owner's conversation holds it,
        # and giving the conversation back takes it along.
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ARTIFACT_REMOVE_OWNER_REFUSAL)
    resolution = resolve_artifact_owner(session, source, folder_name)
    if resolution.state != "recorded" or not resolution.owner_user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Artifact owner is unknown")
    if resolution.owner_user_id == session.scope.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ARTIFACT_REMOVE_OWN_REFUSAL)
    return resolution.owner_user_id


_RETURN_REFUSED = "Could not safely give this artifact back. Refresh the project and try again."
_RETURN_FAILED = "Could not give this artifact back to its owner. Try again in a moment."


def _return_artifact(
    session: ScopedSession,
    *,
    project_id: UUID,
    principal: Principal | None,
    source,
    folder_name: str,
    expected_id: str | None,
    expected_owner: str | None = None,
) -> UUID:
    """Give the artifact back in one file store unit: the project's owner,
    the artifact's recorded owner and, for an id, the artifact the folder
    holds are all checked again here, beside the move. A failure leaves
    nothing behind (give_back_artifact) and answers 404 when the artifact is
    gone, 409 when something in its way can't be moved past safely, and 503
    when the file store fails."""
    from cowork.services.artifact_move import FolderMoveRefused
    from cowork.services.project_give_back import give_back_artifact

    _require_project_owner(session, project_id=project_id)
    owner_id = _others_artifact_owner(session, source=source, folder_name=folder_name)
    service = ProjectService(session)
    project = service.get_project(project_id)
    try:
        if expected_owner is not None and owner_id != expected_owner:
            raise FolderMoveRefused("The artifact owner changed while waiting for the return")
        dest = give_back_artifact(
            service,
            project,
            folder_name,
            owner_id,
            access=SharedResourceAccess(session, principal),
            expected_id=expected_id,
        )
    except FileNotFoundError as e:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found") from e
    except FolderMoveRefused as e:
        session.rollback()
        logger.warning(
            "artifact return stopped: it can't move safely", exc_info=True, extra=log_context(project_id=project_id)
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_RETURN_REFUSED) from e
    except OSError as e:
        session.rollback()
        logger.warning(
            "artifact return stopped: the file store failed", exc_info=True, extra=log_context(project_id=project_id)
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=_RETURN_FAILED) from e
    return dest.id
