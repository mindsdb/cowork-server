"""Org-mode relay: forward OAuth connector lifecycle + token calls to `auth`.

In org/cloud deployments cowork-server never talks to Google directly and
never touches the local vault for OAuth-builtin connectors — it's a
transparent relay to `auth`'s own `/v1/oauth/...` endpoints, authenticated
with the caller's own Bearer/session credential (the same one the gateway
already validated to populate `principal.py`'s trusted identity headers).
No separate service identity: `auth`'s public `/v1/...` routes accept that
credential directly via its generic JWT-or-API-key handling.

See the "OAuth Proxy + Data Vault" blueprint (cowork-server tab, OAuth
Connector Lifecycle + Google Drive File Picker) for the design this ports.
Local-mode desktop flow (`oauth/google.py: OAuthService`) is untouched —
this module is only ever reached from the org-mode branch of the
connectors/oauth endpoints.

A second relay family lives here too: the datasource connection routes,
which forward the same caller credential to auth's `/v1/datasources...`
endpoints.
"""
from __future__ import annotations

from urllib.parse import quote

import httpx
from fastapi import HTTPException, Request, status

from cowork.common.settings.app_settings import OAuthSettings

_TIMEOUT_SECONDS = 10.0


def _auth_base_url(settings: OAuthSettings) -> str:
    base = settings.auth_service_base_url
    if not base:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OAuth is not configured for this deployment (auth_service_base_url unset).",
        )
    return base.rstrip("/")


def _forwarded_headers(request: Request) -> dict[str, str]:
    # Every request reaching here already passed cowork-server's own
    # identity enforcement (TrustedHeaderMiddleware), so a missing
    # Authorization header would be a caller bug, not something to paper
    # over here — let auth reject it with its own 401.
    auth_header = request.headers.get("authorization")
    return {"authorization": auth_header} if auth_header else {}


async def _relay(
    method: str,
    path: str,
    *,
    request: Request,
    settings: OAuthSettings,
    params: dict | None = None,
    json_body: dict | None = None,
    keep_code: bool = False,
    code_key: str = "code",
) -> dict:
    url = f"{_auth_base_url(settings)}{path}"
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            resp = await client.request(
                method, url, params=params, json=json_body, headers=_forwarded_headers(request),
            )
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=f"auth service unreachable: {exc}",
        ) from exc
    if resp.status_code >= 400:
        # Relay auth's own status + detail verbatim (e.g. 401 on a bad/expired
        # credential, 404 on an unknown service, 403 on needs_reconnect) rather
        # than collapsing everything to a generic error. A valid-JSON body
        # that isn't an object (e.g. from a proxy/WAF in front of auth) falls
        # back to the raw text same as a non-JSON body, rather than raising
        # an unhandled AttributeError out of this relay.
        try:
            body = resp.json()
            detail = body.get("detail", resp.text) if isinstance(body, dict) else resp.text
        except (ValueError, RecursionError):
            body, detail = None, resp.text
        # Datasource callers pass keep_code so auth's machine-readable code
        # (invalid_connection, stale_version) survives the hop; OAuth callers
        # do not, because auth's token view also returns a code and their
        # error shape is already relied on. auth's custom MCP routes name their
        # code `error`; those callers pass code_key and get the same shape.
        if keep_code and isinstance(body, dict) and body.get(code_key):
            detail = {"code": body[code_key], "message": detail}
        raise HTTPException(status_code=resp.status_code, detail=detail)
    # Every route but disconnect returns a JSON object; disconnect's 204 has
    # no body at all. Anything else is a broken answer, never a 500 here.
    if not resp.text:
        return {}
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        body = None
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail="auth answered something other than a JSON object",
        )
    return body


async def proxy_start(service: str, request: Request, settings: OAuthSettings, body: dict) -> dict:
    return await _relay(
        "POST", f"/v1/oauth/{service}/start", request=request, settings=settings, json_body=body,
    )


async def proxy_status(state: str, request: Request, settings: OAuthSettings) -> dict:
    return await _relay(
        "GET", "/v1/oauth/status", request=request, settings=settings, params={"state": state},
    )


async def proxy_finish(completion: str, request: Request, settings: OAuthSettings) -> dict:
    # keep_code: the finish page tells "started by someone else" apart from an
    # expired link by auth's code (login_not_yours, wrong_organization, expired,
    # failed), which auth names `error`; it arrives as detail.code.
    return await _relay(
        "POST", "/v1/oauth/finish", request=request, settings=settings,
        json_body={"completion": completion}, keep_code=True, code_key="error",
    )


async def proxy_catalogue(request: Request, settings: OAuthSettings) -> dict:
    # auth's counterpart to OAuthService.get_catalogue() — same shape
    # ({"items": [...]}), scoped server-side to the caller's own org/user
    # via the forwarded credential rather than a query param.
    return await _relay("GET", "/v1/oauth/catalogue", request=request, settings=settings)


async def proxy_picked_files(engine: str, name: str, files: list[dict], request: Request, settings: OAuthSettings) -> list[dict]:
    """Merge Google-Picker-granted files into a connection's persisted
    picked-files list, via auth's Data Vault (org mode has no durable local
    vault to write this to). Same shape/semantics as the local
    ConnectionsService.merge_picked_files this replaces — dedup by file id,
    union the `projects` list on conflict — just executed by auth."""
    result = await _relay(
        "PATCH", f"/v1/oauth/{engine}/{name}/picked-files",
        request=request, settings=settings, json_body={"files": files},
    )
    return result.get("files", [])


async def proxy_connection_detail(engine: str, name: str, request: Request, settings: OAuthSettings) -> dict:
    """Read-only connection metadata via auth's Data Vault (org mode has no
    local vault of its own to read from): status, non-secret token fields,
    and the connection's persisted Google-Picker file grant. No refresh, no
    provider call as a side effect — unlike proxy_token, this is a plain
    read of the stored row, so it's what get_connection's org-mode branch
    uses instead (ENG-2097: proxy_token's fixed response shape never carried
    the picked-files grant, so it had persisted server-side but had no read
    path back to this panel)."""
    return await _relay("GET", f"/v1/oauth/{engine}/{name}", request=request, settings=settings)


async def proxy_remove_picked_file(
    engine: str, name: str, file_id: str, project: str, request: Request, settings: OAuthSettings,
) -> list[dict]:
    """Untag one picked file from `project` in auth's Data Vault, dropping
    it once no project is left. auth supports this for Notion pages only."""
    result = await _relay(
        "DELETE", f"/v1/oauth/{engine}/{name}/picked-files/{quote(file_id, safe='')}",
        request=request, settings=settings, params={"project": project},
    )
    return result.get("files", [])


async def proxy_delete(engine: str, name: str, request: Request, settings: OAuthSettings) -> None:
    """Disconnect a connection via auth's Data Vault (org mode has no local
    vault of its own to delete from). auth 404s on an unknown connection,
    relayed verbatim by `_relay`."""
    await _relay("DELETE", f"/v1/oauth/{engine}/{name}", request=request, settings=settings)


async def proxy_access_mode(engine: str, name: str, access_mode: str, request: Request, settings: OAuthSettings) -> dict:
    """Change a connection's read/write/none tool-access mode via auth's
    Data Vault (org mode has no local vault of its own to write this to).
    Introduced for HubSpot's MCP connector's "edit access" affordance (no
    other connector has an editable-after-connect setting yet) — auth's
    `PATCH /v1/oauth/{engine}/{name}/access-mode` view is Stage 3 work and
    may not exist yet; until it ships this cleanly 404s via `_relay`, same
    as any other not-yet-implemented auth route."""
    return await _relay(
        "PATCH", f"/v1/oauth/{engine}/{name}/access-mode",
        request=request, settings=settings, json_body={"access_mode": access_mode},
    )


async def proxy_token(engine: str, request: Request, settings: OAuthSettings, *, name: str = "") -> dict:
    """Mint a live access token for `engine` via auth's turn-key endpoint,
    reused here (not just by anton) since its authorization is deliberately
    generic — "does an active connection exist for the resolved user/org."
    Used by the Google Drive Picker route.

    `name` disambiguates when an org has more than one connection for this
    engine — auth auto-resolves a lone connection without it, but 400s on an
    ambiguous one. Optional: callers that only ever have one connection to
    pick from (or that intentionally let auth auto-resolve) can omit it."""
    return await _relay(
        "POST", f"/v1/oauth/{engine}/token", request=request, settings=settings,
        json_body={"name": name} if name else {},
    )


# Datasource connection management. Same relay, same forwarded bearer, but
# auth's `/v1/datasources...` routes instead of `/v1/oauth/...`: auth derives
# owner and org from that bearer, so no identity ever travels in the body.
# These paths carry no trailing slash because auth's urls.py registers them
# without one and the client here does not follow redirects.


async def proxy_datasource_create(request: Request, settings: OAuthSettings, payload: dict) -> dict:
    return await _relay(
        "POST", "/v1/datasources", request=request, settings=settings, json_body=payload, keep_code=True,
    )


async def proxy_datasource_overview(request: Request, settings: OAuthSettings) -> dict:
    """auth's whole list answer: {"items": [...]}, plus "shared_with_you" and
    "sharing" while datasource sharing is on (sharing absent when auth could
    not read the caller's roles)."""
    return await _relay("GET", "/v1/datasources", request=request, settings=settings, keep_code=True)


async def proxy_datasource_list(request: Request, settings: OAuthSettings) -> list[dict]:
    """auth answers with {"items": [...]}; callers here want the rows."""
    items = (await proxy_datasource_overview(request, settings)).get("items", [])
    return items if isinstance(items, list) else []


async def proxy_datasource_share(
    connection_id: int, request: Request, settings: OAuthSettings, payload: dict
) -> dict:
    """Replace who besides its managers may use the connection; auth decides
    whether the caller may share, and answers 404 while sharing is off."""
    return await _relay(
        "PUT", f"/v1/datasources/{connection_id}/sharing",
        request=request, settings=settings, json_body=payload, keep_code=True,
    )


# The organization's switch. Unlike the routes above, auth registers this path
# with its trailing slash.


async def proxy_org_connection_sharing(
    org_id: str, request: Request, settings: OAuthSettings, *, enabled: bool | None = None
) -> dict:
    """Read the switch, or set it when ``enabled`` is given. auth answers 404
    while datasource sharing is off and 403 to a caller who cannot manage the
    organization."""
    path = f"/v1/organizations/{quote(org_id, safe='')}/connection-sharing/"
    if enabled is None:
        return await _relay("GET", path, request=request, settings=settings, keep_code=True)
    return await _relay(
        "PUT", path, request=request, settings=settings,
        json_body={"members_can_share_connections": enabled}, keep_code=True,
    )


async def proxy_datasource_detail(connection_id: int, request: Request, settings: OAuthSettings) -> dict:
    return await _relay(
        "GET", f"/v1/datasources/{connection_id}", request=request, settings=settings, keep_code=True,
    )


async def proxy_datasource_edit(
    connection_id: int, request: Request, settings: OAuthSettings, payload: dict
) -> dict:
    return await _relay(
        "PATCH", f"/v1/datasources/{connection_id}",
        request=request, settings=settings, json_body=payload, keep_code=True,
    )


async def proxy_datasource_delete(connection_id: int, request: Request, settings: OAuthSettings) -> None:
    await _relay(
        "DELETE", f"/v1/datasources/{connection_id}", request=request, settings=settings, keep_code=True,
    )


async def proxy_datasource_retry(connection_id: int, request: Request, settings: OAuthSettings) -> dict:
    return await _relay(
        "POST", f"/v1/datasources/{connection_id}/validation-retry",
        request=request, settings=settings, keep_code=True,
    )


# Custom API connections. A member lists and deletes their own here, on the same
# forwarded bearer; nobody creates one through this relay: cowork-server does,
# on auth's internal route, only after the connection's check passed.


async def proxy_custom_connection_list(request: Request, settings: OAuthSettings) -> list[dict]:
    """auth answers with {"items": [...]}; callers here want the rows."""
    result = await _relay("GET", "/v1/custom-connections", request=request, settings=settings, keep_code=True)
    items = result.get("items", [])
    return items if isinstance(items, list) else []


async def proxy_custom_connection_delete(connection_id: int, request: Request, settings: OAuthSettings) -> None:
    await _relay(
        "DELETE", f"/v1/custom-connections/{connection_id}", request=request, settings=settings, keep_code=True,
    )


# Custom MCP servers a member adds on web. Same relay and forwarded bearer; auth
# runs the whole sign-in and answers its refusals as {"error", "detail"}, whose
# code these callers keep. `name` is checked as a connection id by the caller.


async def proxy_custom_mcp(
    method: str, path: str, request: Request, settings: OAuthSettings, *,
    params: dict | None = None, json_body: dict | None = None,
) -> dict:
    """Relay one call to auth's ``/v1/custom-mcp...`` routes, keeping auth's error code.

    Input: the method, the path under ``/v1/custom-mcp``, the member's request
    and an optional query or body. Output: auth's JSON answer, ``{}`` for a 204.
    Raises ``HTTPException`` with auth's status and ``{"code", "message"}``.
    """
    return await _relay(
        method, f"/v1/custom-mcp{path}", request=request, settings=settings,
        params=params, json_body=json_body, keep_code=True, code_key="error",
    )
