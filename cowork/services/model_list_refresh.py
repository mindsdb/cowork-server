"""The saved copy of the MindsHub model list, and refreshing it before unattended turns.

Model resolution reads the org's saved list (``minds_model_enabled``,
``minds_model_zdr_blocked``, ...) without a network call. Only the client's
``recommended-models`` load refreshes it, so a channel message or a scheduled
run, which nobody watches, refreshes it here first when it is older than
``SAVED_MODEL_LIST_MAX_AGE_S``: otherwise a change such as an admin turning
zero data retention on leaves those turns picking a model MindsHub refuses.

Refreshed as the turn's identity: on the web with a short-lived minted key
(the org keeps no stored one), on the desktop with the stored key. A failed
refresh is logged and the turn goes on with the saved copy.

A turn refused for zero data retention (web, desktop, channel or scheduled)
refreshes it at once, in the background, so the next turn picks a model
MindsHub allows.
"""

from __future__ import annotations

import asyncio
import logging
import time
from functools import partial
from uuid import uuid4

from cowork.common.settings.user_settings import mindshub_url_configured
from cowork.db.scoped import ScopedSession, TenantScope, unsafe_unscoped_session
from cowork.services.providers import (
    MindsModelListing,
    carried_router_ids,
    fetch_minds_models,
    persist_enabled_model_map,
    persist_decision_model_map,
    persist_image_model_map,
    persist_video_model_map,
    persist_audio_model_map,
    persist_member_restrictions,
    persist_org_model_availability,
    persist_role_defaults_map,
    persist_router_models,
    persist_zdr_blocked,
)

logger = logging.getLogger(__name__)

# How old the saved list may be before an unattended turn refreshes it.
SAVED_MODEL_LIST_MAX_AGE_S = 5 * 60
# The most a refresh may hold up the turn: the key mint, the listing and the writes.
_REFRESH_TIMEOUT_S = 15.0
# Long enough for the one listing call; revoked right after anyway.
_LISTING_KEY_TTL_S = 60
# The shortest gap between two refusal-driven refreshes of one saved list: a burst asks once,
# and two refusal refreshes of the same list can't overlap. A staleness refresh still can.
ZDR_REFUSAL_REFRESH_DEBOUNCE_S = _REFRESH_TIMEOUT_S + 5.0
# After a failed refusal refresh, the next refusal waits this long instead, so a failing MindsHub isn't hammered.
ZDR_REFUSAL_FAILURE_BACKOFF_S = 5.0


# (org_id, user_id) -> when this process last refreshed (or tried to refresh) that saved list.
_refreshed_at: dict[tuple[str | None, str | None], float] = {}
# (org_id, user_id) -> when a ZDR refusal last asked for a refresh.
_refusal_refreshed_at: dict[tuple[str | None, str | None], float] = {}
# Strong references, so a running refresh isn't garbage-collected; discarded on completion.
_background: set[asyncio.Task[None]] = set()
# (org_id, user_id) -> that list's refusal refresh while it runs, for a caller that must wait on it.
_in_flight: dict[tuple[str | None, str | None], asyncio.Task[None]] = {}


def _key(scope: TenantScope) -> tuple[str | None, str | None]:
    return (scope.org_id, scope.user_id)


def note_saved_model_list_refreshed(scope: TenantScope) -> None:
    """Record that the saved list for *scope* was just written from a live listing."""
    _refreshed_at[_key(scope)] = time.monotonic()


def persist_catalog_maps(
    session: ScopedSession, *, prior, listing: MindsModelListing, write_availability: bool
) -> None:
    """The catalog's writes, as one unit: the availability maps when the listing
    named any model, then the role defaults.

    Org mode splits the availability write. The listing is the caller's own
    (auth applies the model rules for their org, workspace and team), and the
    map is an org row every member's resolution reads, so the caller's
    restricted models are stored for the caller alone. A desktop install has
    one member and keeps them in the map. Both store the restricted ids in
    ``minds_model_restricted``, which a failed listing reads to keep their reason.
    """
    raw = unsafe_unscoped_session(session)
    scope = session.scope
    if not listing.routers_known:
        # Routers are carried from what is stored now: ``prior`` was read before the
        # fetch, and may predate a newer write, such as another member's picker load.
        # This narrows the race rather than closing it (no row lock); the next load fixes it.
        from cowork.services.settings import unit_setting_service

        prior = unit_setting_service(session).load()
    if write_availability:
        if scope.org_mode:
            persist_org_model_availability(raw, scope, prior=prior, listing=listing)
        else:
            persist_enabled_model_map(
                raw, scope, prior.minds_model_enabled, listing.enabled, listing.ids,
                carried=carried_router_ids(prior, listing),
            )
            persist_image_model_map(raw, scope, prior.minds_image_model_enabled, listing)
            persist_video_model_map(raw, scope, prior.minds_video_model_enabled, listing)
            persist_audio_model_map(raw, scope, prior.minds_audio_model_enabled, listing)
            persist_decision_model_map(raw, scope, prior.minds_decision_model_enabled, listing)
            persist_member_restrictions(raw, scope, prior=prior, listing=listing)
        persist_zdr_blocked(
            raw, scope, prior.minds_model_zdr_blocked, listing, carried=carried_router_ids(prior, listing)
        )
        persist_router_models(raw, scope, prior.minds_router_models, listing)
    persist_role_defaults_map(raw, scope, prior.minds_role_defaults, listing.role_defaults)


async def refresh_saved_model_list_if_stale(scope: TenantScope) -> None:
    """Refresh *scope*'s saved model list when older than SAVED_MODEL_LIST_MAX_AGE_S. Never raises.

    Stamped before the refresh, so a busy channel's next messages, and a
    MindsHub that keeps failing, wait out the window rather than ask again."""
    key = _key(scope)
    now = time.monotonic()
    last = _refreshed_at.get(key)
    if last is not None and now - last < SAVED_MODEL_LIST_MAX_AGE_S:
        return
    _refreshed_at[key] = now
    await _refresh_quietly(scope)


async def refresh_saved_model_list_after_zdr_refusal(scope: TenantScope) -> None:
    """Refresh *scope*'s saved model list whatever its age, at most once per
    ZDR_REFUSAL_REFRESH_DEBOUNCE_S. Never raises.

    Only a successful refresh resets the staleness clock, and a failed one shortens
    the debounce to ZDR_REFUSAL_FAILURE_BACKOFF_S, so the next refusal soon tries again."""
    key = _key(scope)
    now = time.monotonic()
    last = _refusal_refreshed_at.get(key)
    if last is not None and now - last < ZDR_REFUSAL_REFRESH_DEBOUNCE_S:
        return
    _refusal_refreshed_at[key] = now
    if not await _refresh_quietly(scope) and _refusal_refreshed_at.get(key) == now:
        _refusal_refreshed_at[key] = now - ZDR_REFUSAL_REFRESH_DEBOUNCE_S + ZDR_REFUSAL_FAILURE_BACKOFF_S


def schedule_refresh_after_zdr_refusal(scope: TenantScope) -> None:
    """Start the refusal-driven refresh as a background task, so the turn's error isn't held up. Never raises."""
    key = _key(scope)
    running = _in_flight.get(key)
    if running is not None and not running.done():
        return
    try:
        task = asyncio.get_running_loop().create_task(refresh_saved_model_list_after_zdr_refusal(scope))
    except Exception:
        logger.warning("Could not schedule a saved model list refresh after a ZDR refusal", exc_info=True)
        return
    _background.add(task)
    _in_flight[key] = task
    task.add_done_callback(partial(_forget, key))


def _forget(key: tuple[str | None, str | None], task: asyncio.Task[None]) -> None:
    _background.discard(task)
    if _in_flight.get(key) is task:
        del _in_flight[key]


async def await_refresh_in_flight(scope: TenantScope, *, timeout: float = _REFRESH_TIMEOUT_S) -> None:
    """Wait, at most *timeout*, for *scope*'s running refusal refresh, if any. Never raises."""
    task = _in_flight.get(_key(scope))
    if task is None or task.done():
        return
    await asyncio.wait({task}, timeout=timeout)


async def cancel_background_refreshes(*, timeout: float = 3.0) -> None:
    """Cancel the refusal refreshes still running, for shutdown; each revokes its minted key as it ends."""
    tasks = list(_background)
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.wait(tasks, timeout=timeout)


async def _refresh_quietly(scope: TenantScope) -> bool:
    """Whether the refresh saved a fresh list. Never raises."""
    try:
        async with asyncio.timeout(_REFRESH_TIMEOUT_S):
            return await _refresh(scope)
    except Exception as exc:
        # Message only: the frames hold a MindsHub key.
        logger.warning("Could not refresh the saved model list; using the saved copy: %s", type(exc).__name__)
        return False


async def _refresh(scope: TenantScope) -> bool:
    from cowork.db.units import run_db
    from cowork.services.settings import unit_setting_service

    if scope.org_mode and not scope.org_id:
        logger.debug("Not refreshing the saved model list: an org-mode scope with no org")
        return False
    prior = await run_db(lambda session: unit_setting_service(session).load(), scope=scope)
    # Org mode always runs on MindsHub (UserSettings._resolve_provider).
    if scope.org_mode:
        listing = await _org_listing(scope, workspace_id=prior.hub_workspace_id or None)
    elif prior.minds_api_key is not None and prior.minds_url and mindshub_url_configured(prior):
        listing = await fetch_minds_models(
            prior.minds_url, prior.minds_api_key.get_secret_value(), force_refresh=True, mindshub=True,
        )
    else:
        logger.debug("Not refreshing the saved model list: no stored MindsHub key")
        return False
    if listing.ids is None and not listing.enabled:
        # Nothing came back: keep the saved copy.
        logger.debug("Not refreshing the saved model list: MindsHub listed no models")
        return False
    await run_db(
        partial(persist_catalog_maps, prior=prior, listing=listing, write_availability=bool(listing.ids)),
        scope=scope,
    )
    note_saved_model_list_refreshed(scope)
    return True


async def _org_listing(scope: TenantScope, *, workspace_id: str | None) -> MindsModelListing:
    """The org catalog as the turn's identity, on a key minted for this one call and revoked after."""
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.services.providers import _org_catalog_url
    from cowork.turnqueue.producer import mint_llm_block, revoke_turn_key_quietly

    correlation_id = f"model-list-{uuid4()}"
    try:
        block = await mint_llm_block(
            org_id=scope.org_id, user_id=scope.user_id, correlation_id=correlation_id,
            settings=TurnQueueSettings(), workspace_id=workspace_id, ttl_seconds=_LISTING_KEY_TTL_S,
        )
        return await fetch_minds_models(
            _org_catalog_url(), block["api_key"], force_refresh=True, mindshub=True,
            tenant_key=scope.org_id, user_id=scope.user_id,
        )
    finally:
        try:
            async with asyncio.timeout(2):
                await revoke_turn_key_quietly(correlation_id)
        except Exception:
            pass


def reset_for_tests() -> None:
    _refreshed_at.clear()
    _refusal_refreshed_at.clear()
    _background.clear()
    _in_flight.clear()
