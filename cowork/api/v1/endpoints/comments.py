"""Artifact-comments endpoints: local journal or a proxy to the cloud service.

Mounted at /api/v1/artifact-comments. The renderer sends no MindsHub credential (the
proxy attaches it upstream, see comments_proxy). On the desktop, writes ask for the
window proof and reads don't.

Publishing is what switches the source. The renderer always addresses an
artifact by its canonical `artifact/<uuid>` key, which - since the stable-key
publish flow - is ALSO the scope the published page uses, so the key cannot
decide the route. The publication record can: a live `restricted` publication
has an access rule in auth and threads in the cloud service, and nothing else
does.
"""

from __future__ import annotations

import json
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from cowork.api.v1.artifact_scope import AdoptedRowsDep
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.services.artifact_identity import resolve_artifact_folder
from cowork.services.artifact_roots import ProjectRow, adopted_artifacts_sources, artifacts_sources_for_scan
from cowork.services.comments_proxy import forward_comments_rest, forward_comments_stream
from cowork.services.comments_scope import published_comments_route
from cowork.services.local_artifact_comments import (
    check_time_anchor,
    handle_local_comments,
    local_comments_stream,
)

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]

#: First segment of the canonical `artifact/<uuid>` key. Only a key in that
#: shape names a local artifact; anything else is already a cloud scope.
CANONICAL_USER_DIR = "artifact"


def _org_mode() -> bool:
    from cowork.common.settings.app_settings import get_app_settings

    return get_app_settings().tenancy_mode == "org"


def resolve_comments_route(
    user_dir: str,
    report_id: str,
    *,
    tenant_scope: TenantScope | None = None,
    adopted: tuple[ProjectRow, ...] = (),
) -> tuple[str, str] | None:
    """Upstream scope for this artifact, or None to use the local journal.

    Org tenancy has no local journal. Existing SQL aliases translate local
    metadata IDs into auth-issued cloud IDs; external/historical cloud keys
    still go through inference's own live authorization.

    A key that is not `artifact/<uuid>` is already a cloud scope - the
    historical `{user_dir}/{report_id}` composite - and is forwarded unchanged
    too. The renderer stopped minting those, but an OTA renderer can lag the
    main process by a release and still hold one from an older card, and it
    addresses a real published artifact.

    Otherwise the answer comes from `.published.json`. Anything unresolvable -
    an unknown id, a folder outside the authorized roots, a duplicated identity
    - falls back to local, where the existing handler raises the user-facing
    404/409. Failing OPEN toward the proxy would send the user's credential
    upstream for an artifact we could not even identify.
    """
    if _org_mode():
        if user_dir == CANONICAL_USER_DIR and tenant_scope is not None and tenant_scope.org_mode:
            from cowork.services.artifact_access import ArtifactAccessUnavailable
            from cowork.services.artifact_authorization_identity import existing_authorization_key

            try:
                local_id = UUID(report_id).hex
                key = existing_authorization_key(local_id, tenant_scope)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail="Artifact not found") from exc
            except ArtifactAccessUnavailable as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            if key:
                return tuple(key.split("/", 1))
        return user_dir, report_id
    if user_dir != CANONICAL_USER_DIR:
        return user_dir, report_id
    # Only canonical artifact identities may reach the local identity index.
    # Historical composite scopes take the branch above and stay unchanged.
    # Canonicalizing here also means dashed and undashed URL spellings use one
    # lookup key without ever treating the request segment as a folder name.
    try:
        artifact_id = UUID(report_id).hex
    except (ValueError, TypeError, AttributeError):
        return None
    # The caller's own artifacts roots only: another person's artifact id is
    # unresolvable here and falls back to the local journal's 404.
    try:
        _source, folder, _metadata = resolve_artifact_folder(
            artifacts_sources_for_scan(scope=tenant_scope) + adopted_artifacts_sources(adopted), artifact_id
        )
    except Exception:
        return None
    return published_comments_route(str(folder), scope=tenant_scope, adopted=adopted)


def _local_report_id_for_request(user_dir: str, report_id: str) -> str | None:
    """Canonical local id, or ``None`` when this request is cloud-routed.

    An invalid id under the local ``artifact`` namespace used to fall through
    into the file-backed comments service, which rejected it only after another
    identity-index lookup. Refuse it at the HTTP boundary instead. Noncanonical
    user directories and all org-mode keys remain opaque cloud identifiers for
    backward compatibility.
    """
    if _org_mode() or user_dir != CANONICAL_USER_DIR:
        return None
    try:
        return UUID(report_id).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact not found",
        ) from exc


@router.get("/{user_dir}/{report_id}/stream")
async def comments_stream(
    user_dir: str, report_id: str, request: Request, scope: ScopeDep, adopted: AdoptedRowsDep
):
    # SSE — registered before the catch-all so it isn't swallowed by {subpath:path}.
    local_report_id = _local_report_id_for_request(user_dir, report_id)
    route = await run_in_threadpool(
        resolve_comments_route, user_dir, report_id, tenant_scope=scope, adopted=adopted
    )
    if route is None:
        # ``route is None`` is possible only in desktop's canonical namespace,
        # where the boundary helper always returns a UUID.
        assert local_report_id is not None
        return await local_comments_stream(local_report_id, scope=scope, adopted=adopted)
    return await forward_comments_stream(request, route[0], route[1])


async def _comments_rest(
    user_dir: str, report_id: str, subpath: str, request: Request, scope: TenantScope,
    adopted: tuple[ProjectRow, ...],
):
    # threads (list/create/edit/delete), replies (add/edit/delete), status.
    local_report_id = _local_report_id_for_request(user_dir, report_id)
    route = await run_in_threadpool(
        resolve_comments_route, user_dir, report_id, tenant_scope=scope, adopted=adopted
    )
    if route is None:
        assert local_report_id is not None
        return await handle_local_comments(
            request, local_report_id, subpath, scope=scope, adopted=adopted
        )
    await _refuse_a_bad_time_anchor(request, subpath)
    return await forward_comments_rest(request, route[0], route[1], subpath)


async def _refuse_a_bad_time_anchor(request: Request, subpath: str) -> None:
    """A new cloud thread's time anchor (ENG-6072) is checked here, as the
    local journal checks it, so both answer a bad one with the same 422.
    Anything else in the body, and a body that is not JSON, goes upstream
    unchanged for the cloud service to judge. Starlette keeps the body it
    read, so the proxy forwards these same bytes."""
    if request.method != "POST" or [part for part in subpath.split("/") if part] != ["threads"]:
        return
    try:
        body = json.loads(await request.body())
    except ValueError:
        return
    if isinstance(body, dict):
        check_time_anchor(body.get("selector"))


@router.get("/{user_dir}/{report_id}/{subpath:path}")
async def comments_read(
    user_dir: str, report_id: str, subpath: str, request: Request, scope: ScopeDep, adopted: AdoptedRowsDep
):
    return await _comments_rest(user_dir, report_id, subpath, request, scope, adopted)


# A write to a published artifact's comments reaches the cloud comments
# service with the person's MindsHub credential, and a local one changes the
# person's journal; a caller holding the bearer token alone must make neither.
@router.api_route(
    "/{user_dir}/{report_id}/{subpath:path}",
    methods=["POST", "PATCH", "DELETE"],
    dependencies=[Depends(require(WindowProof))],
)
async def comments_write(
    user_dir: str, report_id: str, subpath: str, request: Request, scope: ScopeDep, adopted: AdoptedRowsDep
):
    return await _comments_rest(user_dir, report_id, subpath, request, scope, adopted)
