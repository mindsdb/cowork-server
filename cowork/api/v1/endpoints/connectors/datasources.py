"""Cloud datasource connection management, relayed to auth.

Every route here is a relay. Nothing on this path opens a session, touches a
vault or stages a submission: auth holds the encrypted credential and derives
owner and org from the caller's own bearer, so no identity is ever read from
the body or the query. Outside org mode the whole surface answers 404.

Capture obeys the deployment's capability policy, the same one the submission
relay and the capability response read, so a method this deployment does not
run cannot be stored through the side door. Reading and deleting stay open, so
switching a method off never traps a connection captured while it was on.

Create, edit and retry then drive one validation attempt and answer with what
auth records, because a connection nobody probed is pending forever and the
interface excludes it from every conversation.

The list stays an array of the connections the caller manages, so an app from
before sharing reads it unchanged. The connections shared with the caller, and
whether they may share, come from their own route, which that app never calls.
The organization's switch is changed from a web sign-in only, as the
organization's appearance is: an API key gets 403.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
from cowork.common.settings.app_settings import OAuthSettings
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.principal import hub_credential_for, is_session_jwt
from cowork.schemas.connectors import (
    DatasourceConnectionResponse,
    DatasourceCreateRequest,
    DatasourceEditRequest,
    DatasourceSharedResponse,
    DatasourceSharingRequest,
    DatasourceSharingResponse,
    OrgConnectionSharingUpdate,
    OrgConnectionSharingView,
)
from cowork.services.connectors.datasource_validation import validate_and_reread
from cowork.services.connectors.datasources import (
    normalize_datasource_input,
    require_cloud_method_enabled,
)
from cowork.services.connectors.oauth import auth_proxy
from cowork.services.skill_sharing import normalize_team_ids, normalize_user_ids

ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]

SIGN_IN_TO_CHANGE = "Sign in to Cowork on the web to change this setting."


async def _require_org(scope: ScopeDep) -> None:
    """Refuse the whole surface outside org mode: a desktop caller gets 404.

    A router dependency rather than a handler call, because FastAPI validates
    the body first: an in-handler check lets a malformed desktop request
    answer 422 and advertise the routes and their field names.
    """
    if not scope.org_mode:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="not available outside org deployments"
        )


router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(_require_org)])


@router.post("/", response_model=DatasourceConnectionResponse, status_code=status.HTTP_201_CREATED)
async def create_datasource_connection(
    body: DatasourceCreateRequest, request: Request
) -> DatasourceConnectionResponse:
    """Store a new datasource credential in auth's encrypted vault."""
    require_cloud_method_enabled(body.connector_id, body.method)
    payload = normalize_datasource_input(body)
    result = await auth_proxy.proxy_datasource_create(request, OAuthSettings(), payload)
    return DatasourceConnectionResponse.model_validate(await validate_and_reread(result, request))


@router.get("/", response_model=list[DatasourceConnectionResponse])
async def list_datasource_connections(request: Request) -> list[DatasourceConnectionResponse]:
    """List the caller's own datasource connections as masked metadata."""
    items = await auth_proxy.proxy_datasource_list(request, OAuthSettings())
    return [DatasourceConnectionResponse.model_validate(item) for item in items]


@router.get("/shared", response_model=DatasourceSharedResponse)
async def list_shared_datasource_connections(request: Request) -> DatasourceSharedResponse:
    """The connections others shared with the caller, and whether the caller
    may share: empty and null while datasource sharing is off."""
    overview = await auth_proxy.proxy_datasource_overview(request, OAuthSettings())
    shared = overview.get("shared_with_you")
    sharing = overview.get("sharing")
    return DatasourceSharedResponse.model_validate(
        {
            "shared_with_you": shared if isinstance(shared, list) else [],
            "sharing": sharing if isinstance(sharing, dict) else None,
        }
    )


def _session_credential(request: Request, scope: TenantScope) -> str:
    """The caller's MindsHub credential, refused with 403 unless it is a web sign-in."""
    credential = hub_credential_for(request, org_mode=scope.org_mode, org_id=scope.org_id)
    if not is_session_jwt(credential):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SIGN_IN_TO_CHANGE)
    return credential


async def _org_switch(request: Request, scope: TenantScope, *, enabled: bool | None) -> dict:
    """Relay the organization's switch; auth's 401 is answered as 403, never as a sign-out."""
    try:
        return await auth_proxy.proxy_org_connection_sharing(
            scope.org_id or "", request, OAuthSettings(), enabled=enabled
        )
    except HTTPException as refused:
        if refused.status_code == status.HTTP_401_UNAUTHORIZED:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SIGN_IN_TO_CHANGE) from refused
        raise


@router.get("/org-sharing", response_model=OrgConnectionSharingView)
async def get_org_connection_sharing(request: Request, scope: ScopeDep) -> OrgConnectionSharingView:
    """Whether members may share their connections, and how many they share;
    404 while datasource sharing is off, 403 to anyone who cannot manage the organization."""
    _session_credential(request, scope)
    return OrgConnectionSharingView.model_validate(await _org_switch(request, scope, enabled=None))


@router.put("/org-sharing", response_model=OrgConnectionSharingView)
async def put_org_connection_sharing(
    body: OrgConnectionSharingUpdate, request: Request, scope: ScopeDep
) -> OrgConnectionSharingView:
    """Let members share their connections, or stop them; auth cuts off everyone
    using a member's shared connection when it is turned off."""
    _session_credential(request, scope)
    return OrgConnectionSharingView.model_validate(
        await _org_switch(request, scope, enabled=body.members_can_share_connections)
    )


@router.put("/{connection_id}/sharing", response_model=DatasourceSharingResponse)
async def share_datasource_connection(
    connection_id: int, body: DatasourceSharingRequest, request: Request
) -> DatasourceSharingResponse:
    """Replace who besides its managers may use the connection; auth decides who may share."""
    try:
        payload = {
            "org_allowed": body.org_allowed,
            "allowed_team_ids": list(normalize_team_ids(body.allowed_team_ids, subject="a connection")),
            "allowed_user_ids": list(normalize_user_ids(body.allowed_user_ids, subject="a connection")),
        }
    except ValueError as invalid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(invalid)) from invalid
    if body.name is not None:
        payload["name"] = body.name
    if body.description is not None:
        payload["description"] = body.description
    result = await auth_proxy.proxy_datasource_share(connection_id, request, OAuthSettings(), payload)
    return DatasourceSharingResponse.model_validate(result)


@router.get("/{connection_id}", response_model=DatasourceConnectionResponse)
async def get_datasource_connection(connection_id: int, request: Request) -> DatasourceConnectionResponse:
    """Read masked metadata for one owned connection."""
    result = await auth_proxy.proxy_datasource_detail(connection_id, request, OAuthSettings())
    return DatasourceConnectionResponse.model_validate(result)


@router.patch("/{connection_id}", response_model=DatasourceConnectionResponse)
async def edit_datasource_connection(
    connection_id: int, body: DatasourceEditRequest, request: Request
) -> DatasourceConnectionResponse:
    """Edit a connection, guarded by the revision the caller read."""
    require_cloud_method_enabled(body.connector_id, body.method)
    payload = normalize_datasource_input(body)
    payload["expected_revision"] = body.expected_revision
    result = await auth_proxy.proxy_datasource_edit(connection_id, request, OAuthSettings(), payload)
    # Auth keeps a connection verified only when the edit left its credential
    # untouched, as a rename does; probing it again would dial the same database.
    if result.get("status") == "verified":
        return DatasourceConnectionResponse.model_validate(result)
    return DatasourceConnectionResponse.model_validate(await validate_and_reread(result, request))


@router.delete("/{connection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_datasource_connection(connection_id: int, request: Request) -> Response:
    """Delete an owned connection and its stored credential."""
    await auth_proxy.proxy_datasource_delete(connection_id, request, OAuthSettings())
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{connection_id}/validation-retry", response_model=DatasourceConnectionResponse)
async def retry_datasource_validation(connection_id: int, request: Request) -> DatasourceConnectionResponse:
    """Start a new validation attempt for an owned connection."""
    result = await auth_proxy.proxy_datasource_retry(connection_id, request, OAuthSettings())
    return DatasourceConnectionResponse.model_validate(await validate_and_reread(result, request))
