"""Canonical settings endpoints.

- GET /          — list all settings with metadata
- PUT /{key}     — upsert a single setting
- DELETE /{key}  — delete a setting
- POST /validate — check if an API key is configured for the active provider
- GET /configured — quick boolean check
- GET /install-status — static "installed" response
- GET /reveal-key/{name} — return the unmasked API key for a provider
- POST /test-providers — ping provider APIs to check connectivity
- POST /validate-provider — validate credentials for a specific provider
- POST /test-decision-model — send one decision to the organization's decision model
- POST /test-web-search — run one search on the organization's web search provider
"""
from __future__ import annotations

import json
import logging
import threading
from functools import partial
from typing import Annotated, Any, Literal, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlmodel import Session
from starlette.concurrency import run_in_threadpool

from cowork.app_secret import desktop_minds_api_origin
from cowork.api.v1.endpoints.guards import require_local_in_desktop_mode
from cowork.api.v1.permissions import (
    AuthenticatedInOrgMode,
    LoopbackDesktopOnly,
    OpenByDesign,
    WindowProof,
    require,
)
from cowork.coding.project_models import canonical_model_id, refuse_router_model
from cowork.common.paths import cowork_home
from cowork.common.private_project import PrivateFolderRefused, shown_from_home
from cowork.common.urls import url_origin
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.session import get_session
from cowork.db.units import run_db
from cowork.handlers.jev_route import is_web_address
from cowork.principal import Principal, caller_bearer, can_manage_org, get_principal
from cowork.schemas.base import CamelRequest
from cowork.schemas.settings import (
    ProviderPingResponse,
    ProviderProbeCard,
    ProviderProbeDenial,
    SettingResponse,
    SettingsBulkUpsertRequest,
    SettingUpsertRequest,
)
from cowork.services.providers import (
    MODEL_RESTRICTED_REASON,
    MODEL_VALUE_SETTINGS,
    ZDR_RESTRICTED_REASON,
    check_config_status,
    fetch_minds_models,
    fetch_org_model_catalog,
    matches_desktop_origin,
    model_value_rejection,
    ping_providers,
    resolve_stored_key,
    router_display,
    router_model_ids,
    validate_provider as validate_provider_svc,
    warm_enabled_model_map,
    zdr_blocked_ids,
)
from cowork.services.model_list_refresh import note_saved_model_list_refreshed, persist_catalog_maps
from cowork.services.org_branding import remove_brand_skill
from cowork.services.settings import SettingService, unit_setting_service

logger = logging.getLogger(__name__)
from cowork.common.settings.app_settings import (
    CATALOG_ROLE_NAMES,
    DIRECT_EFFORT_CATALOG,
    RECOMMENDED_MODELS,
    RECOMMENDED_PAIR,
    default_minds_api_host,
    get_app_settings,
    read_settings_text,
    settings_file_may_be_read,
    write_settings_file,
)
from cowork.common.settings.user_settings import (
    Provider,
    UserSettings,
    inference_api_key_str,
    minds_role_start_models,
    mindshub_url_configured,
    provider_api_key_str,
    setting_is_org_scoped,
)

router = APIRouter()

SessionDep = Annotated[Session, Depends(get_session)]
# Tenant scope for every settings read/write (local mode → LOCAL_SCOPE).
ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]
PrincipalDep = Annotated[Principal | None, Depends(get_principal)]


def _require_org_admin_for(keys, scope: TenantScope, principal: Principal | None) -> None:
    """Org-level settings (provider keys, model policy, budgets) are admin-owned:
    in org mode, a caller-supplied write to any org-classified key needs the
    manage-organization role. Personal keys and local mode are untouched. 403,
    not 404 — the key names are public schema, only the write is privileged.
    System-derived writes are exempt (see the minds_model_enabled refresh in
    recommended_models) — the caller can't steer the stored value."""
    if not scope.org_mode:
        return
    org_keys = [k for k in keys if setting_is_org_scoped(k)]
    if org_keys and not can_manage_org(principal):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"changing organization settings ({', '.join(sorted(org_keys))}) requires an org admin",
        )


# AuthenticatedInOrgMode, not OpenByDesign: SettingService masks every
# sensitive field to null (_to_response, cowork/services/settings.py), so no
# key value escapes — but the row it reads is deployment-global (`settings` is
# in _TENANCY_DEFERRED_TABLES, cowork/db/scoped.py), and what is left after
# masking is still this deployment's configuration: which providers are set,
# their base URLs, the model choices. "No secret leaks" is a bound on the
# damage, not a reason the route needs no caller.
@router.get(
    "/", response_model=list[SettingResponse], dependencies=[Depends(require(AuthenticatedInOrgMode))]
)
def list_settings(session: SessionDep, scope: ScopeDep) -> list[SettingResponse]:
    return SettingService(session, scope).list_settings()


def _reject_malformed_role_defaults(updates: dict[str, Any]) -> None:
    """400 on a ``minds_role_defaults`` write that is not role -> model id.

    The endpoint below writes this map itself, from the catalog, but the key is a
    declared `UserSettings` field like any other, so `PUT /settings/{key}` accepts
    it too and its values become the model every role with no explicit pick starts
    on. Resolution filters the map when it reads it, which turns a bad hand-write
    into every role silently falling back to the compiled table; failing the write
    says which part was wrong instead.

    Catalog membership is deliberately NOT checked here (see the writer inventory
    in `cowork/services/providers.py`): the value is derived from the catalog in the
    first place, and `_enabled_aware_default` discards a model the availability map
    does not affirm.
    """
    raw = (updates or {}).get("minds_role_defaults")
    if raw is None or not isinstance(raw, str) or not raw.strip():
        return
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="minds_role_defaults must be a JSON object of agent role -> model id",
        ) from None
    bad = None
    if not isinstance(parsed, dict):
        bad = "must be a JSON object of agent role -> model id"
    elif unknown := sorted(k for k in parsed if k not in CATALOG_ROLE_NAMES):
        bad = f"names no agent role: {', '.join(unknown)}"
    elif empty := sorted(k for k, v in parsed.items() if not isinstance(v, str) or not v.strip()):
        bad = f"gives no model id for: {', '.join(empty)}"
    if bad:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"minds_role_defaults {bad}"
        )


_ROLE_PROVIDER_KEYS = ("planning_provider", "coding_provider", "router_provider")
_OWN_MODEL_CREDENTIAL_KEYS = (
    "anthropic_api_key",
    "openai_api_key",
    "gemini_api_key",
    "openai_compatible_api_key",
    "openai_base_url",
)


def _is_mindshub(provider: object) -> bool:
    """Whether a provider value names MindsHub, in any spelling a client sends.

    The one place that decides this: the role fields arrive as ``minds_cloud``,
    but the renderer's ``providers_json`` and ``model_overrides`` entries say
    ``minds-cloud``, so dashes, capitals and surrounding spaces all count.
    """
    return str(provider or "").strip().lower().replace("-", "_") == Provider.MINDS_CLOUD.value


def _reject_own_model_in_org(scope: TenantScope, updates: dict[str, Any]) -> None:
    """400 on a write that would run an organization on its own model provider.

    Org mode runs every turn on MindsHub with a key minted for the turn
    (``turnqueue/producer.py``), so another provider, its endpoint or its key
    is never used there. Accepting one only left Settings showing a provider
    that cannot run. Clearing a value (an empty string or a DELETE) is still
    allowed, so an organization holding such rows can remove them. Local mode,
    which runs the person's own provider, is unaffected.
    """
    if not scope.org_mode:
        return
    refused: list[str] = []
    for key, value in (updates or {}).items():
        if value is None or value == "***":
            continue
        if key in _ROLE_PROVIDER_KEYS:
            if str(value).strip() and not _is_mindshub(value):
                refused.append(key)
        elif key in _OWN_MODEL_CREDENTIAL_KEYS:
            if str(value).strip():
                refused.append(key)
        elif key in ("providers_json", "model_overrides"):
            try:
                parsed = json.loads(value) if isinstance(value, str) and value.strip() else None
            except ValueError:
                continue  # malformed JSON is the field validation's to refuse
            if key == "providers_json" and isinstance(parsed, list):
                named = [c.get("type") for c in parsed if isinstance(c, dict)]
            elif key == "model_overrides" and isinstance(parsed, dict):
                named = [o.get("providerType") for o in parsed.values() if isinstance(o, dict)]
            else:
                named = []
            if any(p and not _is_mindshub(p) for p in named):
                refused.append(key)
    if refused:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "This organization's agent runs on MindsHub, so it can't use another "
                f"model provider, endpoint or key ({', '.join(sorted(refused))})."
            ),
        )


async def _reject_unservable_models(
    scope: TenantScope,
    updates: dict[str, Any],
    request: Request | None = None,
) -> None:
    """400 on a model value the configured provider's live catalog doesn't list.

    Applied to both HTTP settings writers (ENG-1358). Every model write in the
    product travels over one of them — the Settings picker, the desktop
    onboarding's ``syncModelsToDb``, cowork-enterprise's container entrypoint,
    and a hand-rolled ``PUT /settings/planning_model`` alike — which is the
    point: the ENG-597 lesson is that a check added to one writer is defeated by
    the writer nobody enumerated. The two API paths that DON'T come here (the
    .env→DB seed in ``migrations`` and ``POST /settings/raw``) deliberately
    exclude model keys already (ENG-739), so they can't carry one in.

    Scope limit, stated because the inventory above reads broader than it is:
    this is an HTTP-layer check. ``SettingService.upsert_setting`` / ``save_all``
    / ``bulk_upsert`` called IN-PROCESS bypass it. No in-process caller writes a
    model key today (``channels.py`` writes ``channels_harness``,
    ``recommended_models`` writes ``minds_model_enabled`` and
    ``minds_model_restricted``); moving the check down
    would need those sync methods to become async.

    Resolution uses ``load_pending`` — the state the write PRODUCES, not the one
    it replaces. See that method for why the pre-write DB is the wrong question.

    Soft-fail lives in ``model_value_rejection``: anything short of a real
    catalog that definitively lacks the id allows the write.
    """
    candidates = {
        k: v
        for k, v in (updates or {}).items()
        if k in MODEL_VALUE_SETTINGS and isinstance(v, str) and v not in ("", "***")
    }
    if not candidates:
        return
    settings = await run_db(
        lambda session: unit_setting_service(session).load_pending(updates), scope=scope
    )
    for key, value in candidates.items():
        rejection = await model_value_rejection(
            settings,
            key,
            value,
            org_id=scope.org_id if scope and scope.org_mode else None,
            user_id=scope.user_id if scope and scope.org_mode else None,
            bearer_token=caller_bearer(request),
        )
        if rejection:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=rejection
            )


async def _reject_router_for_code(scope: TenantScope, updates: dict[str, Any]) -> None:
    """400 on a router model (Auto) as Code's model: Code runs one fixed model."""
    value = (updates or {}).get("coding_agent_model")
    if not isinstance(value, str) or value in ("", "***"):
        return
    settings = await run_db(lambda session: unit_setting_service(session).load_pending(updates), scope=scope)
    routers = router_model_ids(settings, org_id=scope.org_id, user_id=scope.user_id)
    try:
        refuse_router_model(canonical_model_id(value), routers)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


_SEARCH_URL_UNSUPPORTED = (
    "A custom web search endpoint needs a newer agent than this server runs. Leave the endpoint "
    "blank to use the provider's own."
)


def _web_search_url_refusal(url: str) -> str | None:
    """Why a ``web_search_base_url`` can't be used, or None. Blank is fine:
    the provider's own. Otherwise an http(s) address with a host and no user
    name, as for the decision model's endpoint, on an anton that takes one."""
    if not url.strip():
        return None
    if not is_web_address(url=url.strip()):
        return "The web search endpoint must be a full web address, starting with https://, with no user name in it."
    from cowork.common.settings.user_settings import search_base_url_supported

    return None if search_base_url_supported() else _SEARCH_URL_UNSUPPORTED


def _reject_unusable_web_search_url(*, updates: dict[str, Any]) -> None:
    """400 on saving a ``web_search_base_url`` that can't be used
    (`_web_search_url_refusal`). Clearing it is always fine."""
    updates = updates or {}
    raw = updates.get("web_search_base_url")
    refusal = _web_search_url_refusal(raw) if isinstance(raw, str) else None
    if refusal is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=refusal)


def _reject_decision_model_url_without_host(*, updates: dict[str, Any]) -> None:
    """400 on saving a ``decision_model_url`` that isn't an http(s) URL with a
    host and no user, such as ``decisions.example.com/v1`` typed without its
    scheme: the gate can't send to it and anton's browser config refuses it,
    and a user part would keep a password in a setting that isn't secret.
    Blank clears it. A check on the write, not on the field, so a value stored
    before this check still loads, and reading settings never fails on it."""
    raw = (updates or {}).get("decision_model_url")
    if not isinstance(raw, str) or not raw.strip():
        return
    if not is_web_address(url=raw.strip()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The decision model's endpoint must be a full web address, starting with https://, with no user name in it.",
        )


def _reject_approvals_off_stamp(*, keys: list[str]) -> None:
    """400 on a write that names ``browser_approve_steps_off_at``: only
    SettingService stamps it (``_stamp_approvals_off``), when a write turns
    browser step approvals off. A client's value, such as 0, would have the
    app approve steps held before the person turned approvals off."""
    if "browser_approve_steps_off_at" in keys:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="browser_approve_steps_off_at is set by the server when browser step approvals go off.",
        )


def _turns_on(updates: dict[str, Any], key: str) -> bool:
    value = (updates or {}).get(key)
    return isinstance(value, str) and value.strip().lower() in ("true", "1", "yes", "on")


async def _reject_browser_that_cant_run(
    scope: TenantScope, updates: dict[str, Any], request: Request | None = None,
) -> None:
    """400 on turning the browser on where it can't run: with no decisions
    model to pick its steps (`jev_route.decisions_available`), or on the web
    with an LLM other than MindsHub, whose browser router takes only a
    MindsHub credential. Read from the state the write produces, so a request
    that sets up the organization's decision model and turns the browser on
    together passes. Only a write that turns it on: a decision model removed
    later leaves the switch stored as on, and the browser reads as off
    (`browser.browser_runs`)."""
    if not _turns_on(updates, "browser_enabled"):
        return
    from cowork.handlers.jev_route import decisions_available
    from cowork.services import browser

    settings = await run_db(lambda session: unit_setting_service(session).load_pending(updates), scope=scope)
    if browser.on_web() and not browser.llm_on_mindshub(settings):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The browser needs MindsHub as the model provider.",
        )
    from cowork.services.mindshub_zdr import ZdrState, browser_zdr_state

    if decisions_available(settings):
        zdr = await browser_zdr_state(scope=scope, settings=settings, org_bearer=caller_bearer(request))
        if zdr is ZdrState.ON:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "The browser can't use Jev on MindsHub while zero data retention is on. "
                    "It needs a decision model of the organization's own."
                ),
            )
        if zdr is ZdrState.UNKNOWN:
            # Unknown still counts as on, without saying ZDR is on.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The browser can't be turned on right now. Try again shortly.",
            )
        return
    if browser.own_decisions_unused(settings):
        # Set up, but this deployment's browser can't ask it, as status
        # reports (`BrowseStatus.own_decisions_unused`).
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "The browser can't use the organization's own decision model here yet. "
                "It needs Jev on MindsHub until it can."
            ),
        )
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            "The browser needs a decisions model: Jev on MindsHub, or a decision model of the "
            "organization's own (its endpoint URL and API key)."
        ),
    )


# AuthenticatedInOrgMode, declared explicitly: SettingService's write path
# already fails closed on its own (_require_writable -> MissingTenantScopeError
# -> 401, cowork/services/settings.py) whenever org mode has no org in scope.
# Declaring it too makes the requirement visible to a route walker. Org-admin
# gating on org-scoped keys stays in _require_org_admin_for below — it's
# conditional on which keys are in the request body, not a blanket per-route
# check a declared dependency can express.
def _forget_voice_computer(scope, keys) -> None:
    """Turning computer control on or off takes effect on the next voice call."""
    from cowork.services import computer

    if computer.CALL_CACHE_SETTINGS.intersection(keys):
        computer.forget_for_call(scope)


@router.put("/", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
async def bulk_upsert_settings(
    body: SettingsBulkUpsertRequest,
    scope: ScopeDep,
    principal: PrincipalDep,
    request: Request = None,
):
    """Upsert many settings in one transaction (all-or-nothing).

    The Settings form saves through here: either every value validates and is
    written, or the request 400s and nothing is written. Replaces the per-key
    PUT loop, which could leave the DB half-written on a partial failure.
    """
    # Skipped values (None/"***") are never written — don't let them trip the gate.
    live_keys = [k for k, v in (body.values or {}).items() if v is not None and v != "***"]
    _require_org_admin_for(live_keys, scope, principal)
    _reject_own_model_in_org(scope, body.values or {})
    # Before anything is staged, so a bad model id 400s with nothing written —
    # same all-or-nothing contract as the field validation below.
    _reject_approvals_off_stamp(keys=live_keys)
    _reject_malformed_role_defaults(body.values or {})
    _reject_decision_model_url_without_host(updates=body.values or {})
    _reject_unusable_web_search_url(updates=body.values or {})
    await _reject_unservable_models(scope, body.values or {}, request)
    await _reject_router_for_code(scope, body.values or {})
    await _reject_browser_that_cant_run(scope, body.values or {}, request)
    try:
        updated = await run_db(
            lambda session: unit_setting_service(session).save_all(body.values), scope=scope
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    _forget_voice_computer(scope, live_keys)
    return {"updated": updated}


# AuthenticatedInOrgMode, declared explicitly: same _require_writable
# fail-closed reasoning as bulk_upsert_settings above.
@router.put(
    "/{key}",
    response_model=SettingResponse,
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))],
)
async def upsert_setting(
    key: str,
    body: SettingUpsertRequest,
    scope: ScopeDep,
    principal: PrincipalDep,
    request: Request = None,
) -> SettingResponse:
    _require_org_admin_for([key], scope, principal)
    _reject_own_model_in_org(scope, {key: body.value})
    _reject_approvals_off_stamp(keys=[key])
    _reject_malformed_role_defaults({key: body.value})
    _reject_decision_model_url_without_host(updates={key: body.value})
    _reject_unusable_web_search_url(updates={key: body.value})
    await _reject_unservable_models(scope, {key: body.value}, request)
    await _reject_router_for_code(scope, {key: body.value})
    await _reject_browser_that_cant_run(scope, {key: body.value}, request)
    try:
        saved = await run_db(
            lambda session: unit_setting_service(session).upsert_setting(key, body.value),
            scope=scope,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    _forget_voice_computer(scope, [key])
    return saved


# AuthenticatedInOrgMode, declared explicitly: same _require_writable
# fail-closed reasoning as bulk_upsert_settings above.
@router.delete("/{key}", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
def delete_setting(key: str, session: SessionDep, scope: ScopeDep, principal: PrincipalDep):
    _require_org_admin_for([key], scope, principal)
    try:
        deleted = SettingService(session, scope).delete_setting(key)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Setting '{key}' is not set",
        )
    _forget_voice_computer(scope, [key])
    return {"ok": True}


# ── Provider validation & testing ────────────────────────────────────


# AuthenticatedInOrgMode, same reasoning as list_settings above: no key value
# is returned, but the provider and model names that are belong to the
# deployment-global config rather than to the caller.
@router.post("/validate", dependencies=[Depends(require(AuthenticatedInOrgMode))])
def validate_settings(session: SessionDep, scope: ScopeDep):
    s = SettingService(session, scope).load()
    cs = check_config_status(s)
    return {
        "status": "ok" if cs["configReady"] else "needs_config",
        "configReady": cs["configReady"],
        "configError": cs["configError"],
        "provider": s.planning_provider.value,
        "model": s.planning_model,
    }


# AuthenticatedInOrgMode, same reasoning as validate_settings above: a
# provider name and a configured flag are still the deployment's config.
@router.get("/configured", dependencies=[Depends(require(AuthenticatedInOrgMode))])
def check_configured(session: SessionDep, scope: ScopeDep):
    s = SettingService(session, scope).load()
    if s.minds_api_key is not None:
        return {"configured": True, "provider": "minds-cloud"}
    if s.anthropic_api_key is not None:
        return {"configured": True, "provider": "anthropic"}
    if s.openai_api_key is not None:
        return {"configured": True, "provider": "openai"}
    # gemini / openai-compatible have dedicated key slots now — a user who
    # configured only one of those (no shared openai key) must still read as
    # configured (this endpoint gates app startup).
    if s.gemini_api_key is not None:
        return {"configured": True, "provider": "gemini"}
    if s.openai_compatible_api_key is not None:
        return {"configured": True, "provider": "openai-compatible"}
    return {"configured": False, "provider": ""}


# WindowProof, with no class before it: contradictory_routes refuses
# OpenByDesign beside it, so tests/test_open_by_design_pin.py pins this route
# with the open ones. In org mode the route is a deliberate no-op
# (credentials are org-owned there, see the docstring) and needs no caller,
# and WindowProof is a no-op there too. In local mode it DELETES every
# stored credential, so the desktop half takes the same loopback restriction
# as reveal-key and /raw (require_local_in_desktop_mode below), and the same
# window proof as DELETE /{key}, so agent code holding the bearer token can't
# sign the person out. The only caller is Electron main's sign-out (cowork
# src/main/sign-out.ts), which sends the proof over 127.0.0.1; without the
# loopback guard, a plain POST from any page or network peer signs the
# desktop install out.
@router.post(
    "/logout",
    dependencies=[Depends(require_local_in_desktop_mode), Depends(require(WindowProof))],
)
def logout_clear_credentials(session: SessionDep, scope: ScopeDep):
    """Clear all stored credentials from the DB (desktop sign-out flow, so
    ``/health`` returns ``config_ready: false``; preferences are kept).

    Org mode: a no-op. Credentials are org-owned there — one member signing
    out must not wipe the keys the whole org runs on.
    """
    if scope.org_mode:
        return {"ok": True, "deleted": []}
    deleted = SettingService(session, scope).clear_credentials()
    # The org's Brand guidelines skill was the signed-in org's.
    try:
        remove_brand_skill(scope)
    except Exception:
        logger.exception(
            "Could not remove the Brand guidelines skill on sign-out",
            extra={"event": "org_branding_skill_remove_failed"},
        )
    return {"ok": True, "deleted": deleted}


# OpenByDesign, standalone reason: hardcoded stub response, nothing to
# expose.
@router.get("/install-status", dependencies=[Depends(require(OpenByDesign))])
def install_status():
    return {"antonInstalled": True, "serverDepsReady": True}


# LoopbackDesktopOnly: returns an unmasked provider secret, so the credential
# is the caller being on this machine, not who they are. Only the desktop app
# calls it. An org deployment refuses it outright: loopback inside a hosted pod
# says nothing about which member is calling, and no hosted caller needs it.
@router.get(
    "/reveal-key/{name}", dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof))]
)
def reveal_key(name: str, session: SessionDep, scope: ScopeDep):
    name_map = {
        "anthropic": Provider.ANTHROPIC,
        "openai": Provider.OPENAI,
        "gemini": Provider.GEMINI,
        "openai-compatible": Provider.OPENAI_COMPATIBLE,
        "minds": Provider.MINDS_CLOUD,
        "minds-cloud": Provider.MINDS_CLOUD,
    }
    provider = name_map.get(name.lower())
    if provider is None:
        raise HTTPException(status_code=404, detail="Unknown key name")
    s = SettingService(session, scope).load()
    # provider_api_key_str applies the gemini/openai-compatible → openai fallback.
    return {"value": provider_api_key_str(s, provider)}


class _TestProvidersBody(BaseModel):
    providers: Optional[list[ProviderProbeCard]] = None


#: Provider types whose ping target comes out of the request body instead of
#: a hardcoded vendor host (``ping_provider``, cowork/services/providers.py).
#: Every other type is pinned to api.anthropic.com / api.openai.com /
#: generativelanguage.googleapis.com and cannot be aimed anywhere.
_BODY_SUPPLIED_URL_FIELD = {"openai-compatible": "baseUrl", "minds-cloud": "mindsUrl"}


# The guard below compares origins (url_origin) rather than whole URL strings,
# because the question it asks is which party receives the key, and that is
# the host. Comparing whole strings refused hosts this deployment does reach:
# a stored URL may carry a path where the body sends the host alone, which is
# what ``minds_url`` does whenever no row was written and ``default_minds_url``
# supplies ``<host>/v1``. ``minds_chat_base_url`` (cowork/services/providers.py)
# resolves both spellings to the same request, so they were never two targets.
# The body field is whatever the caller sent, and a ``providers_json`` card
# holds whatever was stored, so a URL url_origin can't parse reads as "no
# origin": that refuses a caller's URL and drops a stored one from the
# allowlist instead of 500-ing the whole batch.


def _minds_fallback_url(settings: UserSettings) -> str | None:
    """Where a minds-cloud probe with no URL goes: None keeps the default
    MindsHub host. A self-hosted server uses only the ``minds_url`` its
    operator set, and "" refuses when there is none."""
    if get_app_settings().deployment_kind != "self-hosted":
        return None
    return settings.minds_url.strip() if mindshub_url_configured(settings) else ""


def _stored_origins_for(settings: UserSettings, ptype: str) -> set[str]:
    """Every ping target this deployment has actually stored for ``ptype``.

    The provider cards in ``providers_json`` are what the Settings UI edits
    and each carries its own ``baseUrl``, so a deployment can legitimately
    hold several. The scalar ``openai_base_url``/``minds_url`` settings are
    included too, since a config written before the cards existed only has
    those.

    On a self-hosted server minds-cloud has only the ``minds_url`` its operator
    set: the renderer stores a card naming the default host there, which the
    operator never chose.
    """
    if ptype == "minds-cloud" and (fallback := _minds_fallback_url(settings)) is not None:
        return {url_origin(fallback)} - {""}
    origins = set()
    try:
        cards = json.loads(settings.providers_json or "[]")
    except (ValueError, TypeError):
        cards = []
    # Decoding is not the same as getting a list to walk: `json.loads("null")`
    # succeeds and hands back None, and a bare number decodes to an int. Both
    # are storable, because providers_json is a plain string setting with no
    # shape validation on write.
    if not isinstance(cards, list):
        cards = []
    field = _BODY_SUPPLIED_URL_FIELD.get(ptype)
    for card in cards:
        if not isinstance(card, dict):
            continue
        # `.get(key, "")` hands back a stored null rather than the default,
        # and a card carrying `"type": null` is storable: providers_json is a
        # plain string setting with no shape validation on write.
        if (card.get("type") or "").replace("_", "-") != ptype:
            continue
        # Parse on the way in, not on the way out: a card's URL is whatever
        # was stored, and an unhashable one never even reaches a set.
        origins.add(url_origin(card.get(field)))
    if ptype == "openai-compatible":
        origins.add(url_origin(settings.openai_base_url))
    if ptype == "minds-cloud":
        origins.add(url_origin(settings.minds_url))
        # A minds-cloud ping that omits mindsUrl goes here (``ping_provider``,
        # cowork/services/providers.py), so naming this host is a destination
        # the caller already reaches, not a new one.
        origins.add(url_origin(default_minds_api_host()))
    return {o for o in origins if o}


# AuthenticatedInOrgMode, and a URL check underneath it. The permission stops
# an anonymous caller spending the deployment's stored keys on probes;
# _foreign_ping_url_field below stops ANY caller, member included, choosing
# the host a stored key is sent to. Two layers because they answer different
# questions and the second one is the one that was missing.
@router.post(
    "/test-providers",
    response_model=ProviderPingResponse,
    dependencies=[Depends(require(AuthenticatedInOrgMode))],
)
async def test_providers(
    scope: ScopeDep, body: _TestProvidersBody | None = None
) -> dict[str, Any]:
    """Ping the given (or all stored) providers and return connectivity results.

    Read-only: a test is a point-in-time check and no longer writes to the DB.
    Persisting made a "test" a silent write, and a stored green dot could
    outlive a revoked key or a drained wallet and read as passing when it no
    longer was (ENG-335). Callers render the returned results directly.

    An ``apiKey`` of ``""`` or ``"***"`` means "use the stored one", which is
    how the Settings UI re-tests a provider it only ever received masked. That
    substitution is what makes the URL check below load-bearing: without it a
    caller who never knew the key could still choose the host it is sent to.

    ``providerStatusReasons`` names why the MindsHub gateway refused a
    minds-cloud probe, in the gateway's own reason words, so the Settings
    notice can tell a velocity limit or the free-Air fuse from an empty wallet.
    A refused provider was never pinged, so it gets no reason.

    Returns the dumped model rather than the model, so a direct caller can
    still subscript the result by its wire keys.
    """
    s = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
    minds_fallback_url = _minds_fallback_url(s)

    if body and body.providers is not None:
        providers = list(body.providers)
    else:
        # Build a minimal providers list from stored keys
        providers = []
        if s.anthropic_api_key is not None:
            providers.append(ProviderProbeCard(type="anthropic", api_key=""))
        if s.openai_api_key is not None:
            providers.append(ProviderProbeCard(type="openai", api_key=""))
        if s.minds_api_key is not None and minds_fallback_url != "":
            providers.append(ProviderProbeCard(type="minds-cloud", api_key="", minds_url=s.minds_url))

    pingable: list[ProviderProbeCard] = []
    refused: dict[str, str] = {}
    origin = desktop_minds_api_origin()
    for card in providers:
        use_stored_key = card.api_key in ("***", "")
        if origin is not None and card.type.replace("_", "-") == "minds-cloud":
            if card.minds_url and not matches_desktop_origin(url=card.minds_url, origin=origin):
                refused[card.type] = "The MindsHub URL does not match the active desktop deployment."
                continue
            # New and stored keys use the same launch origin. The probe appends its own path.
            card = card.model_copy(update={"minds_url": origin})
        elif use_stored_key:
            field = _foreign_ping_url_field(s, card)
            if field is not None:
                # Refusing the request outright would blank every other
                # provider's status dot, because both callers send the whole
                # configured list in one call. ping_provider already reports
                # per provider, so this joins its results as an ordinary
                # failure and the refused provider is never pinged at all.
                refused[card.type] = (
                    f"cannot test a stored key against a {field} this deployment has not saved"
                )
                continue
        if use_stored_key:
            card = card.model_copy(update={"api_key": resolve_stored_key(s, card.type)})
        pingable.append(card)

    # ping_provider still reads the card's wire keys from a plain dict.
    results = await ping_providers(
        [card.model_dump(by_alias=True) for card in pingable], minds_fallback_url=minds_fallback_url
    )
    statuses, details = results.statuses, results.details
    for ptype, reason in refused.items():
        # setdefault, not update: ping_providers keys by type, so two cards of
        # one type collapse into a single slot. Overwriting would report a card
        # that pinged perfectly well as failed.
        statuses.setdefault(ptype, "fail")
        details.setdefault(ptype, reason)
    return ProviderPingResponse(
        provider_status=statuses,
        provider_status_details=details,
        provider_status_reasons={
            t: ProviderProbeDenial(code=d.reason, reset_at=d.reset_at)
            for t, d in results.denials.items()
        },
    ).model_dump(by_alias=True)


def _foreign_ping_url_field(settings: UserSettings, provider: ProviderProbeCard) -> str | None:
    """The body field aiming a STORED key at a host this deployment never saved.

    Returns the field name to refuse on, or ``None`` when the ping may go
    ahead. ``settings`` rows are deployment-global (``settings`` is in
    ``_TENANCY_DEFERRED_TABLES``, cowork/db/scoped.py), so the key being
    substituted is the whole deployment's. Sending it to an arbitrary
    ``baseUrl``/``mindsUrl`` would hand it to whoever asked. Omitting the URL
    is fine and keeps the ``/test-providers`` body the Settings UI already
    sends working: ``ping_provider`` then sends a minds-cloud probe to the
    vendor host, and answers ``missing base URL`` for an openai-compatible one
    rather than reaching for the stored value. A URL that is present but names
    no host is refused, since there is nothing to compare. On a self-hosted
    server a minds-cloud key has one host, the operator's ``minds_url``
    (``_minds_fallback_url``): an omitted URL goes there, or is refused without it.
    """
    ptype = provider.type.replace("_", "-")
    field = _BODY_SUPPLIED_URL_FIELD.get(ptype)
    if field is None:
        return None
    # By wire name, the way `_BODY_SUPPLIED_URL_FIELD` and the stored cards
    # spell it. ProviderProbeCard has already refused a URL that is not a string.
    supplied = provider.model_dump(by_alias=True)[field]
    if supplied is None or supplied == "":
        return None
    if url_origin(supplied) in _stored_origins_for(settings, ptype):
        return None
    return field


class _TestDecisionModelBody(CamelRequest):
    # Each one left out is the stored one's.
    url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


#: How long Settings' test waits on a decision endpoint: longer than a turn's
#: gate waits, since a person is watching and a cold endpoint is still a
#: working one.
_DECISION_TEST_TIMEOUT_S = 10.0


# AuthenticatedInOrgMode, and admin-only in org mode like the settings it
# tests: the decision model is the organization's, set by an admin, and the
# route makes the server send a request to a URL in the body. The stored key
# only ever goes to the stored URL (the `_foreign_ping_url_field` rule): a
# body that names another URL brings its own key. On the hosted server the
# request goes out as the gate's does, https only, to a vetted public address
# (`jev_route._post_pinned`).
@router.post("/test-decision-model", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def check_decision_model(body: _TestDecisionModelBody, scope: ScopeDep, principal: PrincipalDep):
    """Send one minimal decision request to the organization's decision
    model, the one in the body over the stored one, so Settings can tell
    whether it answers before the browser relies on it. 200 either way:
    ``{"ok", "error", "ms"}``, with ``error`` the gate's error class
    (``http_401``, ``timeout``, ``malformed_response``, ...)."""
    _require_org_admin_for(["decision_model_url"], scope, principal)
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.handlers import jev_route

    stored = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
    stored_url = (stored.decision_model_url or "").strip()
    url = (body.url or "").strip() or stored_url
    key = (body.api_key or "").strip()
    if not key or key == "***":
        if url != stored_url:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Enter the API key for this endpoint.",
            )
        key = stored.decision_model_api_key.get_secret_value() if stored.decision_model_api_key else ""
    if not url or not key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Enter the decision model's endpoint URL and API key.",
        )
    if not is_web_address(url=url):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="That isn't a web address.")
    model = (body.model or "").strip() or stored.decision_model or TurnQueueSettings().jev_route_model
    result = await jev_route.probe(
        jev_route.JevTarget(url=url, api_key=key), model=model, timeout_seconds=_DECISION_TEST_TIMEOUT_S,
    )
    return {"ok": not result.error, "error": result.error or None, "ms": result.ms}


class _TestWebSearchBody(CamelRequest):
    provider: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None


# AuthenticatedInOrgMode, admin-only in org mode, and the stored key only to
# the stored endpoint, as /test-decision-model: the route makes the server send
# a request to a URL the body may name. On the hosted server it goes out
# through the vetted egress (https, public addresses only).
@router.post("/test-web-search", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def check_web_search_provider(body: _TestWebSearchBody, scope: ScopeDep, principal: PrincipalDep):
    """Run one tiny search where the organization's web searches run, the
    provider in the body over the stored one, so Settings can tell whether it
    works. 200 either way: ``{"ok", "error", "ms"}``, ``error`` a short
    message that never carries a key. "mindshub" takes no key: it searches
    on MindsHub with the caller's own MindsHub access; "none" has nothing to test."""
    _require_org_admin_for(["web_search_provider"], scope, principal)
    from cowork.common.settings.user_settings import WebSearchProvider
    from cowork.handlers import fast_search

    stored = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
    stored_provider = stored.resolved_web_search_provider.value
    provider = (body.provider or "").strip() or stored_provider
    if provider == WebSearchProvider.MINDSHUB.value:
        return await _probe_mindshub_search(stored, scope)
    if provider not in (WebSearchProvider.EXA.value, WebSearchProvider.BRAVE.value):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="There is no web search to test.")
    stored_url = (stored.web_search_base_url or "").strip()
    url = stored_url if body.base_url is None else body.base_url.strip()
    if provider == WebSearchProvider.BRAVE.value:
        url = ""
    refusal = _web_search_url_refusal(url)
    if refusal is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=refusal)
    key = (body.api_key or "").strip()
    if not key or key == "***":
        if provider != stored_provider or (provider == WebSearchProvider.EXA.value and url != stored_url):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter the API key for this search provider.")
        key = stored.web_search_api_key.get_secret_value() if stored.web_search_api_key else ""
    if not key:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter the API key for this search provider.")
    return await fast_search.probe(fast_search.SearchTarget(base_url=url, api_key=key, kind=provider))


async def _probe_mindshub_search(stored, scope: TenantScope) -> dict:
    """One MindsHub search, on a key minted for it and revoked after on the
    web (as content safety's check does), else on the stored MindsHub key.
    400 when this deployment has no MindsHub access to search with."""
    import asyncio
    from uuid import uuid4

    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.common.settings.user_settings import Provider, inference_api_key_str
    from cowork.handlers import fast_search
    from cowork.services.providers import minds_chat_base_url

    if scope.org_mode and scope.org_id and scope.user_id and TurnQueueSettings().is_remote:
        from cowork.turnqueue.producer import mint_llm_block, revoke_turn_key_quietly

        correlation_id = f"search-check-{uuid4()}"
        try:
            block = await mint_llm_block(
                org_id=scope.org_id, user_id=scope.user_id, correlation_id=correlation_id,
                settings=TurnQueueSettings(), workspace_id=getattr(stored, "hub_workspace_id", "") or None,
                ttl_seconds=60,
            )
            return await fast_search.probe(fast_search.SearchTarget(base_url=block["base_url"], api_key=block["api_key"]))
        finally:
            try:
                async with asyncio.timeout(2):
                    await revoke_turn_key_quietly(correlation_id)
            except Exception:
                pass
    key = inference_api_key_str(stored, Provider.MINDS_CLOUD)
    if not key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="MindsHub search needs this server signed in to MindsHub.",
        )
    return await fast_search.probe(fast_search.SearchTarget(base_url=minds_chat_base_url(stored.minds_url), api_key=key))


class _ValidateProviderBody(CamelRequest):
    provider: str
    api_key: str
    base_url: Optional[str] = None
    model: Optional[str] = None


# AuthenticatedInOrgMode, not OpenByDesign: it reads no stored value beyond a
# self-hosted server's `minds_url`, but that answers the wrong question. The route makes the
# server issue a request to a caller-supplied base_url with a caller-supplied
# Authorization header and returns the upstream status, so from inside an org
# pod an anonymous caller could use it to probe cluster-internal addresses
# they cannot reach directly. OpenByDesign's bar is "would this be a problem
# with no layer in front of it", and this would.
@router.post("/validate-provider", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def validate_provider_endpoint(body: _ValidateProviderBody, scope: ScopeDep):
    minds_fallback_url = None
    if body.provider == "minds" and not body.base_url and get_app_settings().deployment_kind == "self-hosted":
        s = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
        minds_fallback_url = _minds_fallback_url(s)
    return await validate_provider_svc(
        body.provider, body.api_key, body.base_url, body.model, minds_fallback_url=minds_fallback_url
    )


def _fill_missing(target: dict, extra: dict, *, skip: Optional[set[str]] = None) -> None:
    """Add only the keys `target` doesn't already have (first writer wins).

    `skip` reserves ids the later writer may not fill even where `target` has no
    entry for them, for a map whose gaps carry meaning of their own.
    """
    for key, value in extra.items():
        if skip and key in skip:
            continue
        target.setdefault(key, value)


_REFRESH_SCOPES = ("all", "minds")


# AuthenticatedInOrgMode, not OpenByDesign: in org mode the MindsHub overlay
# needs the caller's own bearer, scope.org_id and scope.user_id
# (fetch_org_model_catalog below). So this is not a static catalog read for an
# anonymous caller, and it should not read as one.
@router.get("/recommended-models", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def recommended_models(
    request: Request,
    scope: ScopeDep,
    refresh: bool = False,
    refresh_scope: str = "all",
    principal: PrincipalDep = None,
):
    """Per-provider model picker options for the Settings UI, and the image
    picker's (`imageModels`, `imageModelDefault`).

    Returns the static `RECOMMENDED_MODELS`/`RECOMMENDED_PAIR` maps, with
    the `minds-cloud` bucket and `imageModels` overlaid by MindsHub's live
    `/v1/models` listing: in org mode the caller's own catalog, on the desktop
    when a Minds key + URL are stored. When that listing fails (it lists no
    chat model), both lists come from the availability maps the last good
    listing stored (`minds_model_enabled`, `minds_image_model_enabled`), in
    the order stored, and `modelEnabled` carries those maps, so every model
    they lock stays locked. Nothing is written on that path. With no stored
    map, or no listing to ask, `minds-cloud` keeps the static list, which is
    empty. `mindsCatalog` names the source of a non-empty `minds-cloud` list:
    "live" for the listing, "stored" for the stored map. It is left out when
    no listing ran, or when it failed with nothing stored.

    `refresh=true` bypasses the listing caches so a top-up shows at once;
    `refresh_scope=minds` limits that to MindsHub, any other value means all."""
    recommended = {k: list(v) for k, v in RECOMMENDED_MODELS.items()}
    pair = {k: list(v) for k, v in RECOMMENDED_PAIR.items()}

    # `modelEfforts` maps a model id → {"efforts": [...], "default": "..."} and is
    # the single capability surface for the UI: a model accepts an effort level
    # iff it has an entry here. Direct (BYOK) provider levels are hand-maintained
    # in DIRECT_EFFORT_CATALOG; minds-cloud levels come live from /v1/models and
    # win on any key collision.
    model_efforts: dict[str, dict] = {k: dict(v) for k, v in DIRECT_EFFORT_CATALOG.items()}

    # `modelEnabled` maps a model id → bool. MindsHub lists models the org's
    # wallet can't currently pay for / whose free allowance is exhausted (marked
    # enabled:false) so the picker can show them as locked, with an "add credits"
    # affordance; a model absent from this map is treated as available. Additive
    # alongside modelEfforts — consumers that ignore it keep working.
    model_enabled: dict[str, bool] = {}

    # `modelDisabledReasons` maps a model id that `modelEnabled` marks false to
    # the gateway's reason for it: "model_restricted" (an admin in the org
    # restricted it, so credits cannot unlock it), "wallet_empty",
    # "included_allowance_exhausted" or "budget_exceeded" (a spending budget
    # is spent, which credits cannot lift either). Filled from the MindsHub listing only,
    # never from a custom endpoint: a BYO base URL must not be able to label a
    # model "restricted by your admin". A model absent from this map keeps
    # today's locked, add-credits treatment.
    model_disabled_reasons: dict[str, str] = {}

    # `modelCoveredByTier` maps a model id to the cheapest subscription tier
    # whose included allowance covers it: "free", "plus" or "pro" (ENG-4186).
    # Display-only, since `modelEnabled` decides usability: the
    # picker shows the tier on covered rows and offers it as the upgrade on a
    # `model_not_in_tier` lock. Filled from the MindsHub listing only, like
    # `modelDisabledReasons`. A model absent from it has no tier to show.
    model_covered_by_tier: dict[str, str] = {}

    # `modelLabels` maps a model id → MindsHub's human-readable display label.
    # Display-only: the picker uses this to render the option text, but the id
    # remains the value used for selection/storage/resolution everywhere else.
    # A model absent from this map falls back to the client's id-derived label.
    model_labels: dict[str, str] = {}

    # Grouping metadata for the picker:
    #   modelProviders id → the provider serving the model ("anthropic"), which
    #                  decides its section.
    #   modelFamilies  id → the moving alias the model belongs to. Dense for every
    #                  model MindsHub describes, and equal to the id on a moving
    #                  alias, so `families[id] == id` marks a model "latest" and
    #                  anything else names the alias it is a frozen version of.
    #
    # Both are keyed by model id ALONE and are NOT scoped to the minds-cloud
    # bucket — population is gated on a MindsHub key being configured, with no
    # reference to which provider the user actually selected. So they are empty
    # only for a user with no MindsHub key at all, NOT for a user on BYOK.
    #
    # A consumer must therefore decide per model, by looking its id up, and must
    # not read "the map is non-empty" as "this model is described". For
    # `modelLabels`/`modelEnabled` an absent key is a benign fallback, but for
    # `modelFamilies` absence is actively interpreted: read as "is its own head" it
    # tags every BYOK model "latest", including dated snapshots that never move.
    model_providers: dict[str, str] = {}
    model_families: dict[str, str] = {}

    # Every model id MindsHub listed, whether or not it described it. The custom
    # endpoint overlay below reserves these ids for the grouping maps.
    minds_ids: set[str] = set()

    # `imageModels` is MindsHub's image models (`kind: "image"`), in its order:
    # the image picker's whole list, and never in `recommendedModels`, whose
    # lists feed the chat pickers. Their lock state, reasons, labels and grouping
    # ride the id-keyed maps above with the chat models'. Empty with no MindsHub
    # key, or from a MindsHub that predates `kind`.
    image_models: list[str] = []
    # `videoModels` (ENG-6075): MindsHub's video models (`kind: "video"`), kept
    # like `imageModels`. Empty from a MindsHub without the video API.
    video_models: list[str] = []
    # `audioModels` (ENG-6108): MindsHub's audio models (`kind: "audio"`:
    # music, sound effects, voice-over), kept like `videoModels`.
    audio_models: list[str] = []
    # `musicModels`: the audio models that make music, for the music picker.
    music_models: list[str] = []

    # `decisionModels` is MindsHub's decisions models (`kind: "decision"`: Jev,
    # and Liquid's d1 models once the catalog publishes them), in its order: the
    # decision-model picker's whole list. Never in `recommendedModels`: they
    # can't chat. Lock state and labels ride `modelEnabled` / `modelLabels`.
    # Empty with no MindsHub key, or from a MindsHub that lists none.
    decision_models: list[str] = []

    # `routerModels` is the `minds-cloud` ids that are routers (`kind: "router"`,
    # such as `auto`): offered for every chat role and the composer, never as a
    # default. Empty with no MindsHub key or no router.
    router_models: list[str] = []

    # `mindsCatalog` says where the `minds-cloud` list came from, so the app can
    # keep retrying a stored one: "live" when the MindsHub listing listed chat
    # models, "stored" when it failed and the stored map filled the list. Left
    # out when no listing ran, or when it failed with nothing stored, so an
    # empty list reads as it always has.
    minds_catalog: Literal["live", "stored"] | None = None

    s = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
    listing = None
    if scope.org_mode:
        # Org catalog: operator endpoint + the caller's own bearer, cached per
        # org and caller. Never the stored key or s.minds_url (both
        # tenant-settable), or a member's JWT could be forwarded to an
        # admin-chosen host.
        token = caller_bearer(request)
        if token and scope.org_id and scope.user_id:
            listing = await fetch_org_model_catalog(
                org_id=scope.org_id, user_id=scope.user_id, bearer_token=token,
                refresh=refresh,
            )
    elif (minds_key := inference_api_key_str(s, Provider.MINDS_CLOUD)) and s.minds_url and mindshub_url_configured(s):
        # Desktop / BYOK: the key turns bill with (the pinned turn key on a
        # desktop), so the listing answers for the organization being billed.
        listing = await fetch_minds_models(s.minds_url, minds_key, force_refresh=refresh, mindshub=True)
    if listing is not None:
        live = listing.ids
        live_efforts = listing.efforts
        live_enabled = listing.enabled
        live_labels = listing.labels
        live_role_defaults = listing.role_defaults
        # Routers are offered only when enabled for the caller: a locked one is hidden, not shown locked.
        hidden_routers = {r for r in listing.router_models if live_enabled.get(r) is False}
        # A failed router fetch says nothing: offer the stored routers this member may use.
        stored_member_map = s._minds_enabled_map()
        carried_routers = [] if listing.routers_known else [
            r for r in stored_member_map if r in s._minds_router_ids() and stored_member_map[r] is True
            and r not in (live or ())
        ]
        if live:
            recommended["minds-cloud"] = [m for m in live if m not in hidden_routers] + carried_routers
            minds_catalog = "live"
            # Cache the availability map so model-default resolution
            # (UserSettings._minds_enabled_map) can avoid locked models without
            # a network call in the turn path. Adding credits re-enables the
            # canonical defaults on the next settings load. The guarded write
            # (never clobber a good map with {}, order-preserving, change-only)
            # is shared with the startup / credential-sync warm via
            # persist_enabled_model_map so the invariants can't drift.
            #
            # Guard on `live_enabled` (the map we actually write), NOT `live`
            # (the id list): a gateway that returns ids without `enabled` flags
            # yields `live` non-empty but `live_enabled == {}`, and writing {}
            # would wipe a previously-good map — re-locking the canonical
            # default, i.e. the exact bug this PR fixes.
            #
            # Intentionally ungated by _require_org_admin_for: the value is
            # system-derived (MindsHub, via admin-set key/URL), so a member can
            # trigger this refresh but can't steer what's stored — and gating it
            # would leave the map stale. persist_catalog_maps writes it.
        # Cache the catalog's declared per-role defaults, so a default moved in
        # the config reaches this install on its next settings load with no client
        # release (UserSettings._minds_role_default_map).
        #
        # Its own writer rather than the one above, because the availability map
        # carries rules this one has no use for: that map is densified over the
        # served catalogue and pruned of retired ids, since resolution reads key
        # absence there as "not served". Here every key is a role we serve.
        #
        # Outside the `if live:` block on purpose. That block is gated on the id
        # list, and a gateway can publish role defaults while listing nothing we
        # recognise; nested, the defaults would be dropped for exactly that
        # gateway.
        await run_db(
            partial(
                persist_catalog_maps, prior=s, listing=listing, write_availability=bool(live)
            ),
            scope=scope,
        )
        if live:
            note_saved_model_list_refreshed(scope)
        # The picker asks the server which model each role starts on, so it has to
        # be told the same answer resolution will give. Left on the compiled table,
        # the two disagree the moment a default moves in config and the user sees
        # one model in Settings while turns run another — and the desktop writes
        # this pair back as explicit model pins when a save repoints a role onto
        # MindsHub, so a wrong value here does not stay a display bug.
        #
        # Read from the map resolution will read, which is the live one when the
        # gateway published defaults and the stored one otherwise. Not gated on
        # `live_role_defaults`: a gateway that stops sending `default_for` leaves a
        # good cache in place, resolution keeps using it, and a pair rebuilt from
        # the compiled table would then contradict every turn.
        declared_roles = live_role_defaults or s._minds_role_default_map()
        if declared_roles:
            # Routers never start a role, so they leave the walk.
            routers = set(listing.router_models) | s._minds_router_ids()
            start_map = live_enabled or s._minds_enabled_map()
            pair["minds-cloud"] = minds_role_start_models(
                declared=declared_roles,
                enabled_map={k: v for k, v in start_map.items() if k not in routers},
                blocked=zdr_blocked_ids(listing) if live_enabled else s._minds_zdr_blocked_ids(),
            )
        model_efforts.update(live_efforts)
        model_enabled.update({k: v for k, v in live_enabled.items() if k not in hidden_routers})
        model_enabled.update(listing.image_models)
        model_disabled_reasons.update(
            {k: v for k, v in listing.disabled_reasons.items() if k not in hidden_routers}
        )
        model_covered_by_tier.update(listing.covered_by_tier)
        model_labels.update(live_labels)
        model_providers.update(listing.providers)
        model_families.update(listing.families)
        minds_ids.update(live or ())
        minds_ids.update(listing.image_models)
        image_models = list(listing.image_models)
        model_enabled.update(listing.video_models)
        minds_ids.update(listing.video_models)
        video_models = list(listing.video_models)
        model_enabled.update(listing.audio_models)
        minds_ids.update(listing.audio_models)
        audio_models = list(listing.audio_models)
        music_models = [m for m in audio_models if "music" in listing.audio_roles.get(m, ())]
        model_enabled.update(listing.decision_models)
        minds_ids.update(listing.decision_models)
        decision_models = list(listing.decision_models)
        if live:
            router_models = [r for r in listing.router_models if r not in hidden_routers] + carried_routers
            model_enabled.update(dict.fromkeys(carried_routers, True))
            # A carried router keeps the label the last router fetch gave it ("Auto").
            for r in carried_routers:
                shown = router_display(r)
                if "label" in shown:
                    model_labels.setdefault(r, shown["label"])
                if "provider" in shown:
                    model_providers.setdefault(r, shown["provider"])
        if not live:
            # The listing failed: it timed out, answered an error, or listed no
            # chat model, which fetch_minds_models caches as a failure. Show the
            # maps the last good listing stored instead, so a signed-in user
            # keeps a picker. They are this member's view: a stored `False`
            # (wallet lock, or this member's restriction laid over the org map)
            # stays `False` here. Read only: the writes above took the failed
            # listing, never these stored maps, and nothing here writes.
            stored_routers = s._minds_router_ids()
            # A router this member may not use is hidden, as in the live path.
            stored_chat = {
                k: v for k, v in stored_member_map.items() if not (k in stored_routers and v is False)
            }
            if stored_chat:
                recommended["minds-cloud"] = list(stored_chat)
                minds_catalog = "stored"
                model_enabled.update(stored_chat)
                minds_ids.update(stored_chat)
                router_models = [mid for mid in stored_chat if mid in stored_routers]
            if not image_models:
                stored_images = s._minds_image_enabled_map()
                image_models = list(stored_images)
                model_enabled.update(stored_images)
                minds_ids.update(stored_images)
            if not decision_models:
                stored_decisions = s._minds_decision_enabled_map()
                decision_models = list(stored_decisions)
                model_enabled.update(stored_decisions)
                minds_ids.update(stored_decisions)
            # This member's restrictions are stored on their own, so the picker
            # can still say "Restricted" rather than offer credits, which cannot
            # lift an admin's rule.
            restricted = {mid for mid in s._minds_restricted_ids() if model_enabled.get(mid) is False}
            model_disabled_reasons.update(dict.fromkeys(restricted, MODEL_RESTRICTED_REASON))
            # Same for the ids zero data retention rules out, so credits aren't offered for them either.
            zdr_blocked = {mid for mid in s._minds_zdr_blocked_ids() if model_enabled.get(mid) is False}
            model_disabled_reasons.update(dict.fromkeys(zdr_blocked - restricted, ZDR_RESTRICTED_REASON))
        if not video_models and (not live or not listing.videos_known):
            # The listing failed, or only its video fetch did: the stored map.
            stored_videos = s._minds_video_enabled_map()
            video_models = list(stored_videos)
            model_enabled.update(stored_videos)
            minds_ids.update(stored_videos)
        if not audio_models and (not live or not listing.audios_known):
            stored_audio = s._minds_audio_enabled_map()
            audio_models = list(stored_audio)
            # The stored map keeps no roles: the music default and the pick are what's known.
            music_models = [m for m in dict.fromkeys((s._audio_model_default("music"), s.music_model)) if m in stored_audio]
            model_enabled.update(stored_audio)
            minds_ids.update(stored_audio)

    # Overlay a configured custom OpenAI-compatible endpoint the same way as
    # minds-cloud. The provider card's own baseUrl is authoritative — the
    # shared openai_base_url setting is also reused by gemini/openai — so read
    # it from providers_json. fetch_minds_models is just an OpenAI-compatible
    # /models fetch and returns None on failure, leaving the bucket empty so
    # the picker falls back to a free-text model input.
    # Org mode skips the overlay. An organization can neither save nor run this
    # provider (see _reject_own_model_in_org), and the hosted server must not
    # fetch a URL an organization stored.
    try:
        provider_cards = json.loads(s.providers_json or "[]")
    except (ValueError, TypeError):
        provider_cards = []
    oc_card = next(
        (
            c for c in provider_cards
            if isinstance(c, dict)
            and c.get("type") in ("openai-compatible", "openai_compatible")
            and (c.get("baseUrl") or "").strip()
        ),
        None,
    )
    if oc_card and not scope.org_mode:
        # Read the openai-compatible key via provider_api_key_str so a user who
        # set a dedicated openai_compatible_api_key is used (falls back to the
        # shared openai_api_key), matching how the provider is actually built.
        oc_key = provider_api_key_str(s, Provider.OPENAI_COMPATIBLE)
        oc_listing = await fetch_minds_models(
            oc_card["baseUrl"].strip(), oc_key,
            force_refresh=refresh and refresh_scope != "minds",
        )
        live = oc_listing.ids
        live_efforts = oc_listing.efforts
        live_enabled = oc_listing.enabled
        live_labels = oc_listing.labels
        if live:
            recommended["openai-compatible"] = live
        # These maps are keyed by model id alone, not by (provider, id), so a
        # custom endpoint serving an id MindsHub also serves would other-
        # wise decide that model's label, effort levels and locked state for the
        # minds-cloud bucket too — letting a BYO base URL rename or lock a
        # MindsHub model in the picker. MindsHub is fetched first and wins.
        # Labels and effort levels skip every id MindsHub listed, described or
        # not: a failed listing lists the stored ids with neither, and the
        # custom endpoint's answer for one of them describes its own model, not
        # MindsHub's. The locked state keeps the first-writer rule.
        _fill_missing(model_efforts, live_efforts, skip=minds_ids)
        _fill_missing(model_enabled, live_enabled)
        _fill_missing(model_labels, live_labels, skip=minds_ids)
        # modelDisabledReasons is left alone on purpose: only MindsHub may say
        # an admin restricted a model (see where it is declared above). So is
        # modelCoveredByTier: only MindsHub knows which tier covers a model.
        # Same precedence for the grouping metadata, for the same reason: a BYO
        # endpoint must not be able to move a MindsHub model into another vendor's
        # section or relabel it as an old version of something. But here the
        # reservation is every id MindsHub LISTED, not just the ids it described,
        # because MindsHub can serve a model and say nothing about it:
        #
        #   - deployed ahead of the MindsHub release that publishes these fields,
        #     both MindsHub maps are empty for every model it serves, so a custom
        #     endpoint answering `{"id": "sonnet", "family": "haiku"}` would file
        #     MindsHub's own sonnet under haiku as an older version of it;
        #   - a MindsHub row carrying a family but no usable provider is recorded
        #     in families only (see fetch_minds_models), never in providers, so a
        #     custom endpoint's provider would pick that model's section.
        #
        # In both cases MindsHub's silence is its answer, and the app degrades on
        # it correctly (no section / no "latest" tag); a BYO endpoint's answer for
        # a model it doesn't serve is a wrong one, not a better one.
        #
        # Not covered here, because it can't be: when the MindsHub fetch fails,
        # recommendedModels["minds-cloud"] comes back with the stored ids, or []
        # with none stored, which the app's overlayLists skips so the picker keeps
        # the minds ids it already holds. The stored ids are reserved above, but
        # nothing stores their grouping metadata, so these maps come back
        # describing the custom endpoint's ids only and the app's overlayMap swaps
        # its held map out wholesale. The minds ids lose their grouping metadata
        # until a fetch succeeds again.
        reserved_ids = minds_ids | model_providers.keys() | model_families.keys()
        _fill_missing(model_providers, oc_listing.providers, skip=reserved_ids)
        _fill_missing(model_families, oc_listing.families, skip=reserved_ids)

    # Which model the pre-Anton route gate will actually run on (ENG-1851), so
    # the Settings row can show it instead of inferring it from the provider —
    # the UI ships OTA ahead of or behind this server, and its idea of the
    # row's provider can differ from `_resolve_provider`'s. Reloaded after the
    # persists above so the availability map and role defaults just written
    # are what resolve, exactly as the next turn will see them. `model` is
    # None when the gate has nothing to run on (openai-compatible with no
    # model picked): that turn delegates without a gate call.
    gate_settings = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
    gate_provider = gate_settings.resolved_router_provider
    gate = {
        # The UI's provider type is the enum value hyphenated ("minds-cloud").
        "provider": gate_provider.value.replace("_", "-"),
        "model": gate_settings.resolved_gate_model,
        "followsRouterPick": gate_provider is Provider.OPENAI_COMPATIBLE,
    }
    # Which gate decides turns now (jev_route.gate_mode, the function turns
    # use), so Settings can show the decision-model section and say what it
    # does. `gate` above stays for UIs that predate this; they ship OTA apart
    # from this server.
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.handlers.jev_route import decision_model_for, decisions_model, gate_mode

    # `decisions`: what picks the shared browser's steps ("mindshub", "own"),
    # or None, and the browser doesn't run. "own" only where the organization's
    # model reaches this deployment's browser at a URL it takes
    # (`jev_route.decisions_model`), while `mode` stays the turn
    # gate's, which asks that model wherever it is set. `canSetDecisionModel`: whether
    # the caller may edit the organization's own decision model, as for the
    # provider and its keys (`_require_org_admin_for`): an organization admin,
    # or anyone on a local server, where the person is the admin.
    from cowork.services.mindshub_zdr import ZdrState, zdr_state_for

    mode = gate_mode(gate_settings)
    # Read once wherever something ZDR turns off could run: Jev gating turns or picking
    # the browser's steps, or a role on MindsHub (Jev classify, voice calls).
    on_mindshub = (
        mode == "jev"
        or decisions_model(gate_settings) == "mindshub"
        or Provider.MINDS_CLOUD in (gate_settings.resolved_planning_provider, gate_settings.resolved_coding_provider)
    )
    zdr_state = (
        await zdr_state_for(scope=scope, settings=gate_settings, org_bearer=caller_bearer(request))
        if on_mindshub else ZdrState.OFF
    )
    zdr = zdr_state is not ZdrState.OFF
    routing = {
        "mode": mode, "routerProvider": gate["provider"],
        # Under ZDR MindsHub refuses Jev, so the browser has no decisions model unless the org set its own.
        "decisions": decisions_model(gate_settings, zdr_on=zdr),
        "canSetDecisionModel": not scope.org_mode or can_manage_org(principal),
        # The decisions model every decision asks now (`jev_route.decision_model_for`):
        # the one chosen (`decision_model`) while MindsHub lists it, else the default.
        "decisionModel": decision_model_for(gate_settings),
    }

    # Under ZDR Jev, classify and voice are off whatever their switches say, so Settings shows them off and disabled.
    # `zdrState` tells an unreadable answer ("unknown") from ZDR being on, so Settings doesn't name ZDR for it.
    if on_mindshub:
        routing["zdr"] = zdr
        routing["zdrState"] = zdr_state.value

    # No image picker where Anton's images won't go to MindsHub: a pick there does nothing.
    if not gate_settings._images_go_to_mindshub():
        image_models = []
        video_models = []
        audio_models = []
        music_models = []
    from cowork.services.audio_generation import audio_availability
    from cowork.services.video_generation import video_availability

    video = await video_availability(
        gate_settings, scope=scope, org_bearer=caller_bearer(request), listed=bool(video_models),
        # The answer read above when it was read, else video reads its own.
        zdr_state=zdr_state if on_mindshub else None,
    )
    audio = await audio_availability(
        gate_settings, scope=scope, org_bearer=caller_bearer(request), listed=bool(audio_models),
        zdr_state=zdr_state if on_mindshub else None,
    )

    return {
        "recommendedModels": recommended,
        "recommendedPair": pair,
        "imageModels": image_models,
        "routerModels": router_models,
        # What an unset `image_model` resolves to, from the same reload as the
        # gate below, so the picker's default is the model a turn would use.
        # Left out while MindsHub lists no image model (a gateway that has not
        # published them yet), so the picker has nothing to show.
        **({"imageModelDefault": gate_settings._image_model_default()} if image_models else {}),
        "videoModels": video_models,
        **({"videoModelDefault": default} if video_models and (default := gate_settings._video_model_default()) else {}),
        # Whether video can be generated now and, when not, why (ENG-6075):
        # {"available", "reason", "message"?, "model", "choices"}.
        "video": video,
        "audioModels": audio_models,
        "musicModels": music_models,
        **({"musicModelDefault": default} if audio_models and (default := gate_settings._audio_model_default("music")) else {}),
        # Whether music, sound effects and voice-overs can be generated now
        # and, when not, why (ENG-6108): {"available", "reason", "message"?,
        # "models": {music, sound_effects, voiceover}, "voice": {id, name}|null}.
        "audio": audio,
        "decisionModels": decision_models,
        # What an unset or unlisted `decision_model` resolves to (Jev), left out
        # while MindsHub lists no decisions model.
        **({"decisionModelDefault": TurnQueueSettings().jev_route_model} if decision_models else {}),
        "modelEfforts": model_efforts,
        "modelEnabled": model_enabled,
        "modelDisabledReasons": model_disabled_reasons,
        "modelCoveredByTier": model_covered_by_tier,
        # The refresh_scope values this server honours, for a newer UI on an older server.
        "refreshScopes": list(_REFRESH_SCOPES),
        "modelLabels": model_labels,
        "modelProviders": model_providers,
        "modelFamilies": model_families,
        **({"mindsCatalog": minds_catalog} if minds_catalog else {}),
        "gate": gate,
        "routing": routing,
        # The model each role runs on now, which differs from the saved pick while that model is unavailable.
        "resolvedModels": {
            "planning": gate_settings.resolved_planning_model,
            "coding": gate_settings.resolved_coding_model,
            "router": gate_settings.resolved_router_model,
        },
        # Whether the caller may change organization settings, so the UI shows them read-only otherwise.
        "canManageOrg": not scope.org_mode or can_manage_org(principal),
    }


# ── Raw .env access (legacy, used by Onboarding) ─────────────────────

_ENV_PATH = cowork_home() / ".env"


def _parse_dotenv_content(content: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        result[key.strip()] = val.strip().strip('"').strip("'")
    return result


def _read_env_dict(*, for_update: bool = False) -> dict[str, str]:
    """Return the settings for display, or require a successful read before a partial update."""
    try:
        text = read_settings_text(_ENV_PATH, for_update=for_update)
    except (OSError, UnicodeError):
        if for_update:
            raise
        return {}
    return {} if text is None else _parse_dotenv_content(text)


# LoopbackDesktopOnly: /raw dumps the dotenv verbatim, every provider secret
# in it. Loopback-only, and desktop-only because the dotenv is
# deployment-global state no org boundary divides.
@router.get("/raw", dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof))])
def read_raw_settings():
    # /raw dumps the dotenv verbatim (all provider secrets) — same loopback
    # restriction as reveal-key, and desktop-only (deployment-global state).
    return _read_env_dict()


class _RawSettingsBody(BaseModel):
    content: str


#: One raw settings merge at a time in this process: each reads .env, merges
#: and writes it back, so two at once would drop one's keys.
_RAW_SETTINGS_LOCK = threading.Lock()


def _merge_raw_settings(*, content: str, session: Session) -> None:
    """Merge the dotenv ``content`` into the Cowork home's .env, and sync its recognised keys to the database first.

    write_raw_settings runs it on a worker thread, under _RAW_SETTINGS_LOCK,
    so two saves never interleave their read and write. A value the database
    sync refuses (ValueError) answers 400 and leaves .env untouched; any
    other failure answers 500. A .env the server may not read or change
    (settings_file_may_be_read) answers 409, and so does one whose folder
    sits on a FUSE mount another account made, or one whose mount can't be
    checked, which write_settings_file refuses with a message that says
    which, after the database sync.
    """
    from cowork.migrations import sync_env_vars_to_db

    with _RAW_SETTINGS_LOCK:
        try:
            may_read = settings_file_may_be_read(_ENV_PATH)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="The existing settings could not be checked.") from exc
        if not may_read:
            # Another account's file, or a link to one, that an older build let
            # it plant in the desktop's Cowork home. The merge would read its keys
            # into the database and write the file back as the user's own, which
            # the settings chain then reads from the next start on.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"{shown_from_home(_ENV_PATH)} belongs to another account on this computer, or is a link "
                    "to a file that isn't yours, so Cowork won't change it. Remove it, or ask an "
                    "administrator to, and try again."
                ),
            )
        incoming = _parse_dotenv_content(content)

        try:
            existing = _read_env_dict(for_update=True)
            existing.update(incoming)

            # Sync recognised ANTON_* vars to the DB first. If validation fails,
            # leave the legacy .env untouched so the DB remains authoritative.
            sync_env_vars_to_db(session, existing)

            _ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
            lines = [f"{k}={v}" for k, v in existing.items()]
            # A 0600 file. On the desktop a new one is renamed over the name, so
            # a link or a second name at .env is replaced, never written through;
            # a managed server's file is written in place, as before
            # (write_settings_file).
            write_settings_file(_ENV_PATH, text="\n".join(lines) + "\n")
        except UnicodeDecodeError as e:
            raise HTTPException(status_code=500, detail="The existing settings could not be read.") from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except PrivateFolderRefused as e:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail="Settings could not be saved.") from e


# LoopbackDesktopOnly: same reasoning as GET /raw above, and this one writes.
@router.post("/raw", dependencies=[Depends(require(LoopbackDesktopOnly)), Depends(require(WindowProof))])
async def write_raw_settings(body: _RawSettingsBody, session: SessionDep):
    """Merge dotenv content into ~/.cowork/.env and sync recognised keys to the DB.

    Uses key-level merge (not full overwrite) because callers like the
    OAuth token refresh only send a subset of keys — a full overwrite
    would wipe model config and other settings from .env.

    The .env persists for the standalone ``anton`` CLI and is read by
    ``GET /raw``; the DB is authoritative for cowork-server.  By syncing
    to both we keep them consistent regardless of which frontend code
    path writes settings (onboarding, OAuth token refresh, etc.)."""
    # Writing the dotenv lands provider secrets on disk and syncs them into
    # global settings rows — loopback-only, and desktop-only. The merge reads
    # and writes the file and the database, and on the desktop the write
    # syncs the file and its folder to disk, so it runs on a worker thread.
    await run_in_threadpool(_merge_raw_settings, content=body.content, session=session)

    # If this write lands a MindsHub key, warm the availability map now — before
    # any first turn — so a free-tier default resolves to an affordable model
    # instead of 402'ing on message one (ENG-748). NOTE: the Electron desktop
    # sign-in does NOT reach here — it writes .env directly and syncs keys via
    # per-key PUTs (see cowork minds-auth.ts), so the desktop first-turn gap is
    # closed by the boot warm in server.py, not this seam. This covers the
    # non-Electron dotenv-import callers (standalone anton, direct /raw). Keep
    # it: it's the correct place to warm for any caller that does POST here, and
    # it's fail-open. Best-effort: never let a warm failure break the save the
    # client is waiting on, and log message-only (the warm frames hold the API
    # key, which RICH_LOGGING's tracebacks_show_locals would render).
    try:
        await warm_enabled_model_map(session)
    except Exception as exc:
        logger.debug("post-credential-sync model-map warm failed (non-fatal): %s", exc)

    return {"ok": True}


# NOTE: .env → DB migration now runs at server startup via
# cowork.migrations.migrate_env_to_db(), called from dev_setup.
