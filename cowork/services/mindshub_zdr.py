"""Whether the caller's organization has Zero Data Retention (ZDR) on.

Read from ``zdr_mode`` on the caller's entitlements, through the same cached
read as their permissions (cowork.services.mindshub_teams).
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urlsplit

from cowork.common.settings.app_settings import OAuthSettings, default_minds_auth_host, get_app_settings
from cowork.services.mindshub_teams import ZdrState, fetch_mindshub_permissions, recent_org_zdr_state

logger = logging.getLogger(__name__)

# How long an org's last ZDR answer here stands in when a read fails or a push read none of its own.
LAST_ZDR_ANSWER_MAX_AGE_S = 30 * 60
PUSH_ZDR_ANSWER_MAX_AGE_S = LAST_ZDR_ANSWER_MAX_AGE_S


def zdr_org_id(scope) -> str:
    """The org a ZDR read is for: the scope's in org tenancy, else the desktop's mounted org ("" when none)."""
    if scope.org_mode:
        return scope.org_id or ""
    from cowork.common.settings.runtime_credential import get_organization

    return get_organization() or ""


async def zdr_state(*, bearer_token: str, org_id: str, user_id: str) -> ZdrState:
    """ZDR for the caller's organization. A failed or missing read falls back to the org's
    last answer here, so an auth blip doesn't switch features off; UNKNOWN when there is none."""
    state = ZdrState.UNKNOWN
    if bearer_token:
        permissions = await fetch_mindshub_permissions(bearer_token=bearer_token, org_id=org_id, user_id=user_id)
        state = permissions.zdr_state
    if state is ZdrState.UNKNOWN:
        state = recent_org_zdr_state(org_id, max_age_s=LAST_ZDR_ANSWER_MAX_AGE_S)
    return state


async def zdr_on(*, bearer_token: str, org_id: str, user_id: str) -> bool:
    """True when ZDR is on for the caller's organization, or can't be read:
    under ZDR MindsHub refuses non-ZDR models, so unknown counts as on."""
    return await zdr_state(bearer_token=bearer_token, org_id=org_id, user_id=user_id) is not ZdrState.OFF


def self_hosted_auth_host_unchosen(settings) -> bool:
    """Whether a self-hosted server has no auth host the operator chose for a ZDR read with its
    stored MindsHub key: ``AUTH_SERVICE_BASE_URL``, or the default one when ``MINDS_URL`` is its
    API host. Without ``MINDS_URL`` there is none. The read never goes to ``MINDS_URL`` itself."""
    from cowork.common.settings.user_settings import mindshub_url_configured

    if get_app_settings().deployment_kind != "self-hosted":
        return False
    if not mindshub_url_configured(settings):
        return True
    if OAuthSettings().auth_service_base_url:
        return False
    auth_host, swapped = re.subn(r"^api([.-])", r"auth\1", (urlsplit(settings.minds_url).hostname or "").lower())
    return not swapped or auth_host != (urlsplit(default_minds_auth_host()).hostname or "")


def self_hosted_skips_zdr(settings) -> bool:
    """Whether a self-hosted server must not read ZDR for the agent's turns: no role runs on
    MindsHub, or ``self_hosted_auth_host_unchosen``.

    A skipped read answers UNKNOWN, and callers that ask ``zdr_on`` count it as on. So Jev stays
    off, and when the router runs on MindsHub the first take is skipped and every turn runs the
    full agent. ``AUTH_SERVICE_BASE_URL`` gives such a server a read of its own."""
    from cowork.common.settings.user_settings import Provider

    if get_app_settings().deployment_kind != "self-hosted":
        return False
    roles = (settings.resolved_planning_provider, settings.resolved_coding_provider, settings.resolved_router_provider)
    return Provider.MINDS_CLOUD not in roles or self_hosted_auth_host_unchosen(settings)


async def zdr_state_for(
    *, scope, settings, org_bearer: str = "", turn_key: str = "", runs_on_mindshub: bool = False,
) -> ZdrState:
    """``zdr_state`` asked as the caller: their bearer on the web, else the turn's key or the stored MindsHub key.

    ``runs_on_mindshub``: the caller (Code mode) runs on MindsHub whatever the agent's roles are."""
    from cowork.common.settings.user_settings import Provider, provider_api_key_str

    skip = self_hosted_auth_host_unchosen(settings) if runs_on_mindshub else self_hosted_skips_zdr(settings)
    if skip:
        return ZdrState.UNKNOWN
    if scope.org_mode and org_bearer:
        bearer = org_bearer
    else:
        bearer = turn_key or provider_api_key_str(settings, Provider.MINDS_CLOUD)
    return await zdr_state(bearer_token=bearer or "", org_id=scope.org_id or "", user_id=scope.user_id or "")


async def zdr_on_for(*, scope, settings, org_bearer: str = "", turn_key: str = "") -> bool:
    """``zdr_state_for`` as a yes/no; unknown counts as on."""
    state = await zdr_state_for(scope=scope, settings=settings, org_bearer=org_bearer, turn_key=turn_key)
    return state is not ZdrState.OFF


async def browser_zdr_state(*, scope, settings, org_bearer: str = "", turn_key: str = "") -> ZdrState:
    """``browser_zdr_on`` that tells a failed or unreadable answer (UNKNOWN) from ZDR being on."""
    from cowork.handlers.jev_route import browser_needs_zdr

    if not browser_needs_zdr(settings):
        return ZdrState.OFF
    try:
        return await zdr_state_for(scope=scope, settings=settings, org_bearer=org_bearer, turn_key=turn_key)
    except Exception:
        logger.warning("Could not read ZDR for the browser; keeping it off", exc_info=True)
        return ZdrState.UNKNOWN


async def browser_zdr_on(*, scope, settings, org_bearer: str = "", turn_key: str = "") -> bool:
    """``zdr_on_for`` for the browser, asked only when its steps would go to Jev on MindsHub.

    False without a read otherwise; an unreadable answer counts as on, which only keeps the browser off."""
    from cowork.handlers.jev_route import browser_needs_zdr

    if not browser_needs_zdr(settings):
        return False
    try:
        return await zdr_on_for(scope=scope, settings=settings, org_bearer=org_bearer, turn_key=turn_key)
    except Exception:
        logger.warning("Could not read ZDR for the browser; keeping it off", exc_info=True)
        return True


def push_zdr_on(org_id: str | None, zdr: ZdrState | None = None) -> bool:
    """Whether a push for *org_id* must leave user content out: *zdr* when the push read it,
    else the org's last answer read here (fallback); unknown or none counts as on."""
    if zdr is not None:
        return zdr is not ZdrState.OFF
    try:
        return recent_org_zdr_state(org_id or "", max_age_s=PUSH_ZDR_ANSWER_MAX_AGE_S) is not ZdrState.OFF
    except Exception:
        logger.warning("Could not read ZDR for a push; leaving its content out", exc_info=True)
        return True


async def zdr_state_quietly(*, bearer_token: str, org_id: str, user_id: str) -> ZdrState:
    """``zdr_state`` that never raises: a failed read is UNKNOWN."""
    try:
        return await zdr_state(bearer_token=bearer_token, org_id=org_id, user_id=user_id)
    except Exception:
        logger.warning("Could not read ZDR", exc_info=True)
        return ZdrState.UNKNOWN


def zdr_known_on_blocking(*, bearer_token: str, org_id: str = "", user_id: str = "") -> bool:
    """For code mode's worker threads: True only when MindsHub says ZDR is on.
    False when it can't be read, and on an event loop thread, which must not block."""
    import asyncio

    if not bearer_token:
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        logger.warning("Skipped a blocking ZDR read on the event loop")
        return False
    state = asyncio.run(zdr_state_quietly(bearer_token=bearer_token, org_id=org_id, user_id=user_id))
    return state is ZdrState.ON
