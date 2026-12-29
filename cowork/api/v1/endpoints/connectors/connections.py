from __future__ import annotations

import json
import logging
from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from cowork import app_secret
from cowork.api.v1.permissions import AuthenticatedInOrgMode, LoopbackDesktopOnly, WindowProof, require
from cowork.common.settings.app_settings import ConnectorSettings, OAuthSettings, TurnQueueSettings
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import run_db, run_efs, unit_session
from cowork.schemas.connectors import (
    ConnectionDetailResponse,
    ConnectionSummaryResponse,
    DirectSaveRequest,
    DirectSaveResponse,
    PatchPickedFilesBody,
    TOOL_CONTEXT_DESCRIPTION_CHARS,
    ToolContextRequest,
    ToolContextResponse,
)
from cowork.services.connectors import app_held, org_tool_context, slack_rest
from cowork.services.connectors.catalog import ConnectorCatalog
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.custom_mcp import CUSTOM_MCP_ENGINE, is_connection_id, is_custom_mcp
from cowork.services.connectors.developer_validation import (
    DeveloperCredentialError,
    DeveloperProviderUnavailable,
    validate_developer_connection,
)
from cowork.services.connectors.identity import oauth_default_label
from cowork.services.connectors.layered_vault import SHARED_CONNECTION_REFUSAL, SharedConnectionError
from cowork.services.connectors.oauth import auth_proxy
from cowork.services.connectors.oauth.google import oauth_service
from cowork.services.connectors.persist import own_vault_for_scope, own_vault_root, persist_connection, vault_for_scope
from cowork.services.connectors.sealed_vault import RecordTooLargeError, ReservedFieldError
from cowork.services.connectors.sharepoint import ENGINE as SHAREPOINT, generic_setup_refusal

_log = logging.getLogger("cowork.connectors.connections")
router = APIRouter()

# Every route resolves the tenant scope: in org mode the vault is per member
# (own_vault_root), and must never be read/written through the unscoped
# module-level `service` singleton on an org request.
ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]


def require_app_secret(request: Request) -> None:
    """While the server holds the desktop app's secret, refuse a caller that
    doesn't send it: these routes change what an MCP connection may do, and
    a COWORK_AUTH_TOKEN kept in cowork-home's .env, as a launch without the
    launch hand-off keeps it, is readable by agent code on the same machine.
    A no-op otherwise."""
    if app_secret.get_app_secret() is None:
        return
    if not app_secret.matches(request.headers.get(app_secret.HEADER)):
        # Names the refusal in the request log (cowork.common.request_logging),
        # and in the header a client reads, as WindowProof does.
        reason = "app_secret_required"
        request.state._request_log_reason = reason
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=reason, headers={"X-Cowork-Reason": reason}
        )


def _refuse_unchangeable(scope: TenantScope, engine: str, name: str) -> None:
    """Refuse every change to a connection the caller can't change
    (ConnectionsService.can_change): the operator's managed ones, one someone
    else shares, and where connections are shared one the caller didn't
    create. Before any other step: a delete's OAuth revoke would otherwise
    reach the provider first. The vault refuses the write itself too
    (LayeredDataVault), answered with the same 403 by create_app's handler."""
    if not ConnectionsService(scope).can_change(engine, name):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SHARED_CONNECTION_REFUSAL)


# AuthenticatedInOrgMode: in org mode this forwards to auth_proxy.proxy_catalogue,
# no DB check of its own.
# Confirmed: auth's own /v1/oauth/catalogue view requires authentication
# (IsAuthenticated) independently of anything cowork-server does.
@router.get(
    "/", response_model=list[ConnectionSummaryResponse], dependencies=[Depends(require(AuthenticatedInOrgMode))]
)
async def list_connections(scope: ScopeDep, request: Request):
    if scope.org_mode:
        # No durable local vault to read in org mode — same forwarded-
        # credential proxy as the OAuth Connector Lifecycle endpoints.
        # auth's catalogue already carries every connection (it's the same
        # data ConnectWorkflowView's org-mode connector list reads), so no
        # separate "list connections" endpoint is needed on auth's side.
        catalogue = await auth_proxy.proxy_catalogue(request, OAuthSettings())
        # The card reads a missing status as healthy, like the local vault's
        # list, so only the one actionable state is passed on; auth's
        # "active" would otherwise render as an unknown status.
        built_in = [
            ConnectionSummaryResponse(
                engine=c["engine"],
                name=c["name"],
                user_label=c.get("user_label"),
                status="needs_reconnect" if c.get("status") == "needs_reconnect" else None,
                method=c.get("method"),
                access_mode=c.get("access_mode"),
            )
            for item in catalogue.get("items", [])
            for c in item.get("connections", [])
        ]
        return built_in + await _org_custom_mcp_connections(request)
    specs = await run_db(lambda session: ConnectorCatalog(session).get_connectors(), scope=scope)
    return ConnectionsService(scope).list(specs)


async def _org_custom_mcp_connections(request: Request) -> list[ConnectionSummaryResponse]:
    """The member's own custom MCP servers from auth, as connection rows, when the setting is on.

    Empty, with a warning, when auth cannot list them (its setting off answers
    404): the built-in connectors must list whatever happens here.
    """
    if not TurnQueueSettings().custom_mcp_enabled:
        return []
    try:
        answer = await auth_proxy.proxy_custom_mcp("GET", "/connections", request, OAuthSettings())
    except HTTPException as exc:
        _log.warning("custom MCP servers left out of the connection list: auth answered %s", exc.status_code)
        return []
    items = answer.get("items")
    if not isinstance(items, list):
        _log.warning("custom MCP servers left out of the connection list: auth's answer has no list")
        return []
    rows = []
    for item in items:
        if not isinstance(item, dict) or not is_connection_id(item.get("name")):
            continue
        label = item.get("label") if isinstance(item.get("label"), str) else None
        server_url = item.get("server_url") if isinstance(item.get("server_url"), str) else None
        rows.append(ConnectionSummaryResponse(
            engine=CUSTOM_MCP_ENGINE,
            name=item["name"],
            label=label,
            user_label=label,
            server_url=server_url,
            status="needs_reconnect" if item.get("status") == "needs_reconnect" else None,
        ))
    return rows


def _anton_tool_context():
    """anton's MCP tool-context helper, or ``None`` when the installed anton
    predates it, so an older anton shows no sizes instead of failing."""
    try:
        # Optional: only anton releases with the helper have this module.
        from anton.core.mcp.tool_context import describe_mcp_tool_context_async
    except ImportError:
        return None
    return describe_mcp_tool_context_async


def _display_description(text: str) -> str:
    """The display copy of a tool description: a text over
    TOOL_CONTEXT_DESCRIPTION_CHARS is cut there and ends with an ellipsis, so
    the panel never shows a cut description as complete."""
    if len(text) <= TOOL_CONTEXT_DESCRIPTION_CHARS:
        return text
    return text[:TOOL_CONTEXT_DESCRIPTION_CHARS] + "…"


def _tool_context_response(rows: list[dict]) -> ToolContextResponse:
    """The route's answer for anton's rows, each description cut for display."""
    for row in rows:
        for tool in row["tools"]:
            tool["description"] = _display_description(tool["description"])
    return ToolContextResponse(connections=rows)


# AuthenticatedInOrgMode, and the app secret where the server holds one: the
# route opens a live session to each MCP server with its stored token, which
# other code on the desktop must not trigger (as the custom MCP routes).
@router.post(
    "/tool-context",
    response_model=ToolContextResponse,
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require_app_secret)],
)
async def connection_tool_context(body: ToolContextRequest, scope: ScopeDep, request: Request):
    """The MCP tools each of the caller's connections would send with a
    message, with estimated sizes, leaving out the chat's turned-off ones.

    Input: the chat's turned-off connections (at most
    MAX_TOOL_CONTEXT_DISABLED). Output: one entry per MCP connection, in turn
    order, with tool names as the turn registers them. Opens and closes one
    MCP session per connection, except for org mode's custom servers, whose
    tools auth holds. An anton without the helper answers an empty list.
    """
    describe = _anton_tool_context()
    if describe is None:
        return ToolContextResponse(connections=[])
    hidden = frozenset((item.engine, item.name) for item in body.disabled_connections)
    if scope.org_mode:
        return _tool_context_response(await org_tool_context.member_tool_context(request, hidden, describe))

    def _read() -> tuple[object, list[dict]]:
        """The scope's turn vault without the hidden connections, and its
        connection list; runs on the file store's threads (run_efs)."""
        vault = app_held.scoped_turn_vault(scope, hidden)
        return vault, vault.list_connections()

    vault, connections = await run_efs(_read, scope=scope)
    return _tool_context_response(await describe(vault, connections))


# Non-secret fields surfaced from auth's connection-detail response —
# mirrors anton's TurnKeyDataVault._TURNKEY_RESPONSE_FIELDS allowlist (minus
# access_token, which this read-only detail view never needs to hold).
# `status`/`_picked_files` are handled separately below, not through this
# passthrough allowlist: `status` because "" is a valid absent-value here
# but "active"/"needs_reconnect" are never falsy, so the shared `if
# detail.get(k)` guard is fine for it too; `_picked_files` because its shape
# has to change (see below) rather than being a straight passthrough.
_ORG_CONNECTION_DETAIL_FIELDS = ("account_email", "token_type", "scope", "expires_at", "status")


# AuthenticatedInOrgMode: in org mode this forwards to
# auth_proxy.proxy_connection_detail, no DB check of its own.
# Confirmed: auth's own /v1/oauth/{engine}/{name} view requires authentication
# (IsAuthenticated) independently of anything cowork-server does.
@router.get(
    "/{engine}/{name}", response_model=ConnectionDetailResponse, dependencies=[Depends(require(AuthenticatedInOrgMode))]
)
async def get_connection(engine: str, name: str, scope: ScopeDep, request: Request):
    if scope.org_mode:
        # ENG-2097: this used to call proxy_token, whose fixed response
        # shape never carried _picked_files — files persisted correctly via
        # patch_picked_files below, they just had no read path back to this
        # panel. proxy_connection_detail is a real read of the stored row
        # instead (no refresh/provider call as a side effect), and as a
        # bonus also surfaces a stuck connection's real status instead of
        # proxy_token's 403 — closing the "known limitation" this comment
        # used to describe.
        detail = await auth_proxy.proxy_connection_detail(engine, name, request, OAuthSettings())
        fields = {k: detail[k] for k in _ORG_CONNECTION_DETAIL_FIELDS if detail.get(k)}
        # Desktop's local vault stores this as a JSON-encoded string
        # (ConnectionsService._load_picked_files/merge_picked_files) —
        # CustomizeView.jsx's JSON.parse(fields._picked_files) expects that
        # same shape, not the native list auth's Data Vault holds it as.
        fields["_picked_files"] = json.dumps(detail.get("picked_files") or [])
        # Same shape as desktop: `method` at the top, `_access_mode` among the
        # fields, which the panel's Tool access control reads.
        if detail.get("_access_mode"):
            fields["_access_mode"] = detail["_access_mode"]
        return ConnectionDetailResponse(engine=engine, name=name, method=detail.get("_method"), fields=fields)
    record = ConnectionsService(scope).get(engine, name)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")
    return record


# LoopbackDesktopOnly: the callers are Electron's main process and a renderer
# path gated behind !host.isWeb, both over 127.0.0.1, and the route writes
# vault credentials with no principal to attribute them to. No hosted caller
# uses it, so an org deployment refuses it outright.
@router.post(
    "/save",
    response_model=DirectSaveResponse,
    dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof))],
)
def save_connection_direct(body: DirectSaveRequest, scope: ScopeDep):
    """Persist credentials to the vault without running a probe.
    Used after an OAuth PKCE flow (Electron main-process PKCE) where the
    token exchange already succeeded. Electron verifies the token and resolves
    account_email (and, where the provider's identity fetcher in
    cowork/src/main/oauth-identity.ts supplies one, account_name) before
    calling this endpoint."""
    return _persist_direct_connection(body, scope, dict(body.values))


# LoopbackDesktopOnly: the caller is Code's connector setup panel
# (cowork src/renderer/cowork/code/CodeConnectorsView.tsx, through
# api.js validateAndSaveConnector), and Code mode only exists on desktop
# (host.ts: codeModeAvailable = isElectron && bridge.codeModeAvailable), so
# every call is loopback. Same restriction as its sibling /save.
@router.post(
    "/validate-and-save",
    response_model=DirectSaveResponse,
    dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof))],
)
def validate_and_save_developer_connection(body: DirectSaveRequest, scope: ScopeDep):
    """Validate a Code developer-tool credential before storing it.

    Built-in OAuth has already been verified by its token exchange and keeps
    using ``/save``.  This route is for the personal-token fallback shown when
    a desktop build has no hosted OAuth client configured.
    """
    _refuse_custom_mcp(body.connector_id)
    _refuse_sharepoint(body.connector_id, scope)
    try:
        identity = validate_developer_connection(body.connector_id, body.method, body.values)
    except DeveloperCredentialError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except DeveloperProviderUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    values = {**body.values, **identity.as_fields()}
    return _persist_direct_connection(body, scope, values)


def _refuse_new_slack_mcp(body: DirectSaveRequest, scope: TenantScope) -> None:
    """While Slack's `mcp` method is switched off, refuse a new connection with
    it; a reconnect of an existing one still saves."""
    if body.connector_id != "slack" or body.method != "mcp" or OAuthSettings().slack_connector_enabled:
        return
    name = body.name.strip()
    existing = ConnectionsService(scope).runtime_fields("slack", name) if body.replace_existing and name else None
    if existing is not None and existing.get("_method") == "mcp":
        return
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Slack sign-in is not available in this build yet.")


def _refuse_sharepoint(connector_id: str, scope: TenantScope) -> None:
    """Refuse SharePoint here: only its own routes save it, after checking the key with Microsoft."""
    if connector_id == SHAREPOINT:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=generic_setup_refusal(scope.org_mode))


def _refuse_custom_mcp(engine: str) -> None:
    """409 for ``custom_mcp``: its settings and token are written only through
    its own app-secret routes, never through a generic connection writer."""
    if is_custom_mcp(engine):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="custom_mcp_reserved")


def _names_custom_connection(scope: TenantScope, engine: str, name: str) -> bool:
    """Whether ``engine``/``name`` reach a custom MCP connection: by their own
    form, or by the record the vault resolves them to, which other spellings
    (case, punctuation the file name drops) reach on a case-insensitive disk."""
    if is_custom_mcp(engine) and is_connection_id(name):
        return True
    try:
        record = own_vault_for_scope(scope).read_record(engine, name)
    except OSError:
        # Unreadable here means unreadable to the delete too; ask for the secret.
        return True
    return bool(record) and is_custom_mcp(str(record.get("engine"))) and is_connection_id(str(record.get("name")))


def _persist_direct_connection(
    body: DirectSaveRequest,
    scope: TenantScope,
    values: dict,
) -> dict[str, object]:
    _refuse_custom_mcp(body.connector_id)
    _refuse_sharepoint(body.connector_id, scope)
    _refuse_new_slack_mcp(body, scope)
    with unit_session(scope=scope) as session:
        known = ConnectorCatalog(session).get_connector(body.connector_id)
    if known is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown connector: {body.connector_id}")
    if body.name.strip():
        _refuse_unchangeable(scope, body.connector_id, body.name.strip())
    if body.method in {"browser_oauth_builtin", "oauth"} or values.get("refresh_token"):
        values["auth_type"] = "oauth"
    vault = vault_for_scope(scope)
    if body.method == "mcp" and app_held.active():
        vault = app_held.AppHeldVault(source=vault, root=own_vault_root(scope))
    try:
        # default_label gives a brand-new OAuth connection's tile a
        # meaningful title (the account/org/workspace name the provider
        # returned) instead of no label at all — but only for
        # a genuinely new connection; it can never clobber a label the user
        # already set on a reconnect (see persist_connection's default_label
        # docs). Mirrors the same wiring in oauth/google.py's callback(),
        # the analogous save path for a non-Electron (web) OAuth flow — both
        # reuse oauth_default_label() rather than hand-rolling this fallback
        # independently.
        slug = persist_connection(
            body.connector_id,
            body.method,
            body.name,
            values,
            replace_existing=body.replace_existing,
            spec_form=known.form.model_dump() if known.custom else None,
            default_label=oauth_default_label(values, body.connector_id),
            # HubSpot's MCP connector has no connect-time read/write/none
            # picker (see the HubSpot blueprint tab, Stage 0) — every new
            # connection defaults to "read". Seeded only on a genuinely new
            # connection; a reconnect (HubSpot session expiring, user
            # re-authorizing) must not silently reset an "edit access"
            # upgrade to "write" back to "read".
            # While app-held, only the secret-guarded routes set the mode (AppHeldVault).
            default_fields={"_access_mode": "read"} if body.method == "mcp" and not app_held.active() else None,
            vault=vault,
            scope=scope,
        )
    except (SharedConnectionError, RecordTooLargeError, ReservedFieldError):
        # A derived name that lands on a connection the caller can't change,
        # a sealed record too large to read back, or a field named like the
        # sealed mark: create_app's handlers answer them with 403 and 422,
        # not the 500 below.
        raise
    except Exception:
        _log.exception("Failed to save connection %s", body.connector_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to save connection.")
    saved = vault.read_record(body.connector_id, slug) or {}
    user_label = str(saved.get("fields", {}).get("_user_label", "")).strip() or None
    return {"ok": True, "name": slug, "label": slug, "user_label": user_label}


# AuthenticatedInOrgMode: in org mode this forwards to auth_proxy.proxy_delete,
# no DB check of its own.
# Confirmed: auth's own /v1/oauth/{engine}/{name} view requires authentication
# (IsAuthenticated) independently of anything cowork-server does.
@router.delete(
    "/{engine}/{name}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))],
)
async def delete_connection(engine: str, name: str, scope: ScopeDep, request: Request):
    if scope.org_mode:
        # No local vault to delete from in org mode — same forwarded-
        # credential proxy as the other OAuth Connector Lifecycle endpoints.
        await auth_proxy.proxy_delete(engine, name, request, OAuthSettings())
        return
    if _names_custom_connection(scope, engine, name):
        # Deleting it drops its held settings, after which the app removes its
        # keychain entries; only the app, which revokes the token first, may.
        require_app_secret(request)
    _refuse_unchangeable(scope, engine, name)
    try:
        # revoke() makes a blocking provider HTTP call (up to its own 10s
        # timeout) - off the event loop, since this handler is now async for
        # the org-mode branch above and FastAPI no longer threadpools it.
        await run_in_threadpool(oauth_service.revoke, engine, name, ConnectorSettings(), OAuthSettings(), scope=scope)
    except Exception:
        _log.exception("Failed to revoke token for %s/%s", engine, name)
    if not ConnectionsService(scope).delete(engine, name):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")


# Fields written to vault by this endpoint. refresh_token is intentionally
# excluded — it is stored in the OS keychain by Electron Main, never in vault.
_PATCH_TOKEN_VAULT_FIELDS = {"access_token", "expires_at", "status"}


class PatchTokenBody(BaseModel):
    access_token: str | None = None
    expires_at: str | None = None
    refresh_token: str | None = None  # accepted from Electron but not persisted to vault
    status: str | None = None


# LoopbackDesktopOnly: the only caller is Electron main's token-refresh.ts,
# always over 127.0.0.1, and an org deployment refuses the route before the
# handler runs. The in-body org-mode refusal below stays as a second check.
@router.patch(
    "/{engine}/{name}/token",
    dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof)), Depends(require_app_secret)],
)
def patch_connection_token(engine: str, name: str, body: PatchTokenBody, scope: ScopeDep):
    """Partially update token fields on a vault entry.

    Called by Electron Main after a successful token refresh (access_token +
    expires_at) or to mark a connection as needs_reconnect (status). refresh_token
    is accepted in the request body but never written to the vault — it is stored
    exclusively in the OS keychain by Electron Main.

    Returns 404 if the vault entry does not exist (connection was deleted while
    Electron was mid-refresh; caller should discard silently).

    Desktop-only: org mode's token lifecycle is auth's job — get_valid_access_token
    auto-refreshes on read, there is no client-side refresh loop to report back
    here. Electron main's own token-refresh.ts always targets the local desktop
    sidecar, never cowork-server, so no org-mode caller reaches this route today.
    Guarded explicitly so a future org-mode caller added here by mistake fails
    loudly instead of silently writing to the wrong (non-durable) vault.
    """
    _refuse_custom_mcp(engine)
    if scope.org_mode:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Token refresh is not applicable in org mode; auth manages the token lifecycle server-side.",
        )
    _refuse_unchangeable(scope, engine, name)
    updates = {
        k: v for k, v in body.model_dump().items()
        if v is not None and k in _PATCH_TOKEN_VAULT_FIELDS
    }
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one of access_token, expires_at, or status is required.",
        )
    service = ConnectionsService(scope)
    if "access_token" in updates and app_held.active() and _method_of(service, engine, name) == "mcp":
        service.hold_app_held(
            engine, name, {"access_token": updates.pop("access_token"), "expires_at": updates.get("expires_at")}
        )
        if not updates:
            return {"ok": True}
    if not service.patch_token(engine, name, updates):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")
    return {"ok": True}


def _method_of(service: ConnectionsService, engine: str, name: str) -> str | None:
    try:
        return service.method(engine, name)
    except LookupError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.") from None


# AuthenticatedInOrgMode: in org mode this forwards to auth_proxy.proxy_picked_files,
# no DB check of its own.
# Confirmed: auth's own /v1/oauth/{engine}/{name}/picked-files view requires
# authentication (IsAuthenticated) independently of anything cowork-server does.
@router.patch("/{engine}/{name}/picked-files", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def patch_picked_files(engine: str, name: str, body: PatchPickedFilesBody, scope: ScopeDep, request: Request):
    """Merge Google-Picker-granted files into the connection's persisted
    `_picked_files` list. Called right after the user picks files —
    drive.file scope only covers files the app created, so this is the
    record of what else the user has explicitly granted.

    Org mode: the local vault file this otherwise writes to isn't durable
    or shared across replicas, so the merge happens in auth's Data Vault
    instead — same forwarded-credential proxy mechanism as the OAuth
    Connector Lifecycle endpoints. See cowork-server's Google Drive File
    Picker blueprint item."""
    files = [f.model_dump(by_alias=True, exclude_none=True) for f in body.files]
    if scope.org_mode:
        merged = await auth_proxy.proxy_picked_files(engine, name, files, request, OAuthSettings())
        return {"ok": True, "files": merged}
    _refuse_unchangeable(scope, engine, name)
    merged = ConnectionsService(scope).merge_picked_files(engine, name, files)
    if merged is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")
    return {"ok": True, "files": merged}


# Engines whose picked files auth can untag in org mode.
_ORG_PICKED_FILE_REMOVAL_ENGINES = frozenset({"notion"})


# AuthenticatedInOrgMode: reachable from both desktop and hosted web. In org
# mode a Notion page is untagged in auth's Data Vault, which checks the
# forwarded credential itself. Other engines still hit the local vault there,
# which in org mode is not the connection's real store, so Remove does not
# stick for them yet (auth has no route for them).
@router.delete(
    "/{engine}/{name}/picked-files/{file_id}",
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))],
)
async def delete_picked_file(
    engine: str, name: str, file_id: str, project: str, scope: ScopeDep, request: Request = None,
):
    """Untag one file from `project` — the "un-pick" counterpart to
    patch_picked_files, used by the Project files rail's delete action on
    a reference row. Only removes the file from `project`'s rail;
    if the file is tagged to other projects too, it stays visible there
    (see remove_picked_file's docstring)."""
    if scope.org_mode and engine in _ORG_PICKED_FILE_REMOVAL_ENGINES:
        try:
            remaining = await auth_proxy.proxy_remove_picked_file(engine, name, file_id, project, request, OAuthSettings())
        except HTTPException as exc:
            # Already removed, say from another tab: the Remove is done. The
            # remaining list isn't known without another call, and the
            # renderer doesn't read it.
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                raise
            return {"ok": True}
        return {"ok": True, "files": remaining}
    # The caller's vault is files on disk, on the shared file store where
    # hosted, so its read and write run on the file store's threads.
    remaining = await run_efs(
        partial(_remove_picked_file, scope=scope, engine=engine, name=name, file_id=file_id, project=project),
        scope=scope,
    )
    if remaining is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")
    return {"ok": True, "files": remaining}


def _remove_picked_file(
    *, scope: TenantScope, engine: str, name: str, file_id: str, project: str
) -> list[dict] | None:
    _refuse_unchangeable(scope, engine, name)
    return ConnectionsService(scope).remove_picked_file(engine, name, file_id, project)


_ACCESS_MODES = {"read", "write", "none"}


class PatchAccessModeBody(BaseModel):
    access_mode: str


# AuthenticatedInOrgMode: same guard as delete_connection above, copied
# deliberately rather than just its dual-branch shape — this is the only
# thing standing between an arbitrary caller and rewriting another user's
# tool-access mode (see the HubSpot blueprint tab, "found during a later
# review pass"). Not LoopbackDesktopOnly like /save: the "edit access" affordance
# this backs must work identically from Electron and from the web SPA
# (CustomizeView.jsx), same as patch_picked_files above.
@router.patch(
    "/{engine}/{name}/access-mode",
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof)), Depends(require_app_secret)],
)
async def patch_access_mode(engine: str, name: str, body: PatchAccessModeBody, scope: ScopeDep, request: Request):
    """Change a connection's read/write/none MCP tool-access mode after it's
    already connected. Introduced for HubSpot's MCP connector — the only
    connector with an editable-after-connect access setting so far, since
    every new connection defaults to "read" with no connect-time picker
    (see the HubSpot blueprint tab, Stage 0). No PKCE, no reconnect, no
    provider round-trip — a purely local write, same shape as
    patch_picked_files above. A Slack REST connection has no mode to change."""
    _refuse_custom_mcp(engine)
    if body.access_mode not in _ACCESS_MODES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"access_mode must be one of {sorted(_ACCESS_MODES)}.",
        )
    if scope.org_mode:
        return await auth_proxy.proxy_access_mode(engine, name, body.access_mode, request, OAuthSettings())
    _refuse_unchangeable(scope, engine, name)
    service = ConnectionsService(scope)
    fields = service.runtime_fields(engine, name)
    if fields is not None and slack_rest.is_slack_rest(engine, fields):
        # Slack grants the token every scope the app has; no mode narrows it.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This Slack connection always reads and writes.")
    if app_held.active() and _method_of(service, engine, name) == "mcp":
        service.hold_app_held(engine, name, {"access_mode": body.access_mode})
        return {"ok": True, "access_mode": body.access_mode}
    if not service.patch_token(engine, name, {"_access_mode": body.access_mode}):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")
    return {"ok": True, "access_mode": body.access_mode}


class AppHeldBody(BaseModel):
    access_token: str | None = None
    expires_at: str | None = None
    access_mode: str | None = None


# LoopbackDesktopOnly: the only caller is Electron main, over 127.0.0.1,
# after every server start and every connect of an MCP connection, and an org
# deployment refuses the route before the handler runs. The in-body org-mode
# refusal below stays as a second check.
@router.put(
    "/{engine}/{name}/app-held",
    dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof)), Depends(require_app_secret)],
)
def put_app_held(engine: str, name: str, body: AppHeldBody, scope: ScopeDep):
    """Hold an MCP connection's access token and access mode in server memory
    (app_held). Once both are held, they are removed from the vault file; the
    app keeps the mode in the OS keychain and can push both again after a
    restart."""
    _refuse_custom_mcp(engine)
    if scope.org_mode or not app_held.active():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="app_secret_protocol_off")
    _refuse_unchangeable(scope, engine, name)
    service = ConnectionsService(scope)
    if _method_of(service, engine, name) != "mcp":
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Not an MCP connection.")
    if body.access_mode is not None and body.access_mode not in _ACCESS_MODES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"access_mode must be one of {sorted(_ACCESS_MODES)}.",
        )
    service.hold_app_held(engine, name, body.model_dump())
    return {"ok": True, "stripped": service.strip_app_held(engine, name)}
