"""Remote turn producer: enqueue a whole-turn job, tail the reply stream,
and emit SSE frames for the turn.

Emits `response.created`, one `response.output_text.delta` per `turn_delta`
reply, and closes the buffer only on a terminal reply (`turn_completed` or
`turn_failed`) with a final `response.completed` frame. No S3, no
heartbeat. Wired into the responses handler in a later task.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from functools import partial
from typing import Any, TYPE_CHECKING, NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError
from redis.exceptions import RedisError

from cowork.build_info import KEY_ANTON_VERSION, account_ids, build_trace_metadata, supported_kwargs, surface
from cowork.handlers.turn_errors import (
    BALANCE_USE_CODES,
    BUDGET_EXCEEDED_CODE,
    MODEL_NOT_IN_TIER_CODE,
    RESET_AT_CODES,
    WINDOW_ALLOWANCE_EXHAUSTED_CODE,
    balance_off_message,
    clean_balance_use,
    clean_budget_model,
    clean_budget_period,
    clean_budget_scope,
    clean_plan_window,
    clean_required_tier,
    WORKER_UNRESPONSIVE_TYPE_NAME,
    remote_error_label,
    remote_turn_error,
)
from cowork.coding.reasoning import advertised_levels
from cowork.schemas.turn_skills import TurnSkillEntry, TurnSkills, turn_skills_wire
from cowork.services.user_progress import user_progress
from cowork.preview_policy import preview_policy
from cowork.services.providers import cached_org_model_catalog, minds_chat_base_url, router_model_ids
from cowork.db.scoped import TenantScope, scope_for_identity
from cowork.db.units import run_db
from cowork.services import decisions_proxy, product_permissions
from cowork.services.connectors.custom_connectors import MemberTurnTemplate, member_turn_templates
from cowork.services.connectors.notion_pages import describe_project_pages
from cowork.services.connectors.specs._registry import registry
from cowork.streaming.registry import registry as stream_registry
from cowork.services.mindshub_teams import ZdrState
from cowork.services.product_permissions import require_product_permission
from cowork.turnqueue.auth_keys import (
    CUSTOM_GRANTS_ROUTE,
    CUSTOM_MCP_GRANTS_ROUTE,
    DATASOURCE_CONNECTIONS_ROUTE,
    DATASOURCE_GRANTS_ROUTE,
    auth_switched_off,
    list_active_connections,
    list_custom_api_connections,
    list_custom_mcp_connections,
    list_verified_datasource_connections,
    mint_turn_key,
    mint_turn_key_details,
    register_custom_api_grants,
    register_custom_mcp_grants,
    register_datasource_grants,
    revoke_turn_key,
)
from cowork.services.connectors.custom_mcp import CUSTOM_MCP_ENGINE, is_connection_id
from cowork.turnqueue.models import (
    CUSTOM_API_PROTOCOL_VERSION,
    CUSTOM_MCP_PROTOCOL_VERSION,
    MAX_CUSTOM_API_CONNECTIONS,
    MAX_CUSTOM_MCP_BLOCK_BYTES,
    MAX_CUSTOM_MCP_CONNECTIONS,
    MAX_CUSTOM_MCP_TOOLS,
    MAX_DATASOURCE_CONNECTIONS,
    TurnJob,
    TurnJobHeader,
    TurnReply,
    TurnReplyHeader,
    is_connection_engine,
    is_connection_label,
    is_custom_connector_id,
)
from cowork.streaming.cancellation import stop_controller_turn
from cowork.streaming.liveness import WORKER_ALIVE_PHASE
from cowork.streaming.turn_index import record_channel_turn
from cowork.turnqueue.redis_client import (
    REDIS_BLOCK_MS,
    cancel_cause_key,
    cancel_flag_key,
    get_redis,
    reply_stream_key,
    send_once,
    xread_blocking,
)
from cowork.common.settings.app_settings import TurnQueueSettings, default_turn_minds_api_host

if TYPE_CHECKING:
    from collections.abc import Callable

    from cowork.common.settings.user_settings import UserSettings

logger = logging.getLogger(__name__)

# The pod reads the request as one line and truncates at 10 MiB (anton's
# MAX_REQUEST_BYTES); a truncated line won't parse. Margin covers the newline +
# controller-added fields.
_MAX_REQUEST_BYTES = 10 * 1024 * 1024
_REQUEST_BYTES_MARGIN = 64 * 1024
# The project a turn runs in when its conversation's project could not be
# read: the org's default one.
_DEFAULT_WORKSPACE_PATH = "projects/general"


class RemoteWorkspace(BaseModel):
    """The project a remote turn runs in: its id, which travels on the job,
    and its path relative to the org root, which the pod joins to its own
    mount (ResponsesHandler._remote_workspace)."""

    model_config = ConfigDict(frozen=True)

    project_id: str
    workspace_rel_path: str
    # Picked Notion pages are tagged with project names, as on desktop.
    project_name: str | None = None


def _multi_file_param() -> dict[str, bool]:
    """``{"multi_file_artifacts": True}`` while COWORK_MULTI_FILE_ARTIFACTS
    is on, else nothing: the pod's anton reads it as its own
    ``multi_file_artifacts`` setting (ENG-5509)."""
    from cowork.common.settings.app_settings import get_app_settings

    return {"multi_file_artifacts": True} if getattr(get_app_settings(), "multi_file_artifacts", False) is True else {}


def _trace_block(*, user_id: str | None = None, org_id: str | None = None) -> dict[str, str]:
    """Attribution the pod cannot work out for itself, for the job's params.

    Kept tiny and total-failure-tolerant: telemetry must never be the reason a
    turn does not start, and an absent block reads as "no attribution" on the
    pod side rather than an error. That is also what lets the three repos in
    this chain deploy in any order.

    ``user_id`` / ``org_id`` are the turn's gateway-verified principal. They
    go as ``user_id`` / ``organization_id`` so anton can key ``turn_completed``
    on the account (ENG-2121); UUIDs only, anything else is left out. A pod
    anton from before ENG-2121 forwards unknown keys into the per-turn
    Langfuse metadata, where the gateway's own verified user and org already
    sit, so that skew adds nothing the trace does not already hold.
    """
    try:
        resolved = surface()
        block = build_trace_metadata({"surface": resolved} if resolved else None)
        block.update(account_ids(user_id, org_id))
        # Drop OUR anton version: the pod runs a different anton entirely (its
        # own pinned `minds-anton-scratchpad` image, bumped independently of
        # this server's vendored dep), so the value would be wrong on the wire.
        # It is harmless today only because anton overwrites it when building
        # its headers — shipping a knowingly-wrong value and relying on a
        # downstream overwrite is a trap for whoever touches that overwrite.
        # ENG-1279 sends it in-process as a fallback for antons too old to
        # self-report; the pod image is never that old.
        block.pop(KEY_ANTON_VERSION, None)
        return block
    except Exception:  # pragma: no cover - defensive: never block a turn
        logger.warning("could not build the turn's trace attribution", exc_info=True)
        return {}


def _limits_block(settings: UserSettings) -> dict[str, int]:
    """The per-task limits this tenant's turns run under, for the job's params:
    the same values the desktop harness overlays for an in-process turn, the
    deployment defaults while the tenant's limits switch is off and its own
    values once it's on."""
    from cowork.common.settings.user_settings import effective_turn_limits

    return effective_turn_limits(settings)._asdict()


def _request_wire_size(params: dict) -> int:
    """Bytes the controller's request line will occupy for these params."""
    return len(json.dumps(params, separators=(",", ":")).encode("utf-8"))


def _unlock_skills(host_tools: list[dict] | None) -> set[str]:
    """The skills these host tools wait for (``unlock_skill``)."""
    return {spec["unlock_skill"] for spec in host_tools or () if spec.get("unlock_skill")}


def _shed_skills(params: dict, *, size: int, budget: int, always_on: bool) -> int:
    """Drop the skills block's on-demand skills (or, with ``always_on``, its
    always-on ones) one at a time from the end of the block until the request
    fits; the request's size after. The block holds Cowork's own skills
    first (cowork.host_skills), so they go last of the on-demand ones, then
    the always-on skills, the ones shared with everyone before the team ones, then the
    on-demand ones by slug (cowork.services.skills.build_turn_skills), so the
    on-demand skills go in reverse slug order, and the always-on ones team
    skills first. The block itself stays, empty at worst: it is the pod's
    whole recallable set, so a turn that sheds skills has fewer, never a
    fallback to a mounted skills tree. A skill one of the request's host tools
    waits for (``unlock_skill``) is never shed: without it that tool could
    never be unlocked."""
    skills = params.get("skills")
    if size <= budget or not isinstance(skills, dict):
        return size
    skills = params["skills"] = dict(skills)
    unlocking = _unlock_skills(params.get("host_tools"))
    ranked = [
        slug for slug, entry in skills.items()
        if slug not in unlocking and TurnSkillEntry.model_validate(entry).always_on is always_on
    ]
    for slug in reversed(ranked):
        if size <= budget:
            break
        # The entry's own bytes, ``"slug":{...}``, and the comma before or
        # after it when another entry is left.
        entry_bytes = _request_wire_size({slug: skills.pop(slug)}) - 2
        size -= entry_bytes + (1 if skills else 0)
    return size


def _shed_brand_logo(params: dict, *, size: int, budget: int, original: int, conversation_id: str) -> int:
    """Drop the brand's logo when the request is over ``budget``; the
    request's size after. Pages then build without the logo. The rest of the
    brand is a few KB and stays."""
    brand = params.get("brand")
    if size <= budget or not isinstance(brand, dict) or "logo_data_uri" not in brand:
        return size
    params["brand"] = {key: value for key, value in brand.items() if key != "logo_data_uri"}
    logger.warning(
        "[producer] dropped the org's logo from a turn's request: the request line was over its cap",
        extra={
            "event": "turn_brand_logo_dropped",
            "conversation_id": conversation_id,
            "request_bytes": original,
            "cap_bytes": budget,
        },
    )
    return _request_wire_size(params)


def _fit_request(params: dict, conversation_id: str) -> dict:
    """Shed what is optional until the request fits, least needed first: the
    skills recalled on demand, one at a time from the end of the block, which
    orders them by slug, Cowork's own last; then the brand's logo (_shed_brand_logo); then
    project memory; then the always-on skills one at a time, team ones
    before the ones shared with everyone (_shed_skills). Then warn if the
    request still will not fit.

    Personal/global memory lives on read-only mounts. Project memory
    does not: the worker mounts only this conversation's workspace, so its two
    shared slots ride the request again. They are the one optional block we can
    deterministically shed as a unit without changing the user's input or
    history (and without serving rules but silently losing lessons).

    If the required fields alone exceed the envelope, report that explicitly.
    The pod would otherwise truncate the line into invalid JSON; history
    windowing remains the upstream fix for that required-payload case.
    """
    budget = _MAX_REQUEST_BYTES - _REQUEST_BYTES_MARGIN
    size = original = _request_wire_size(params)
    skill_count = len(params["skills"]) if isinstance(params.get("skills"), dict) else 0
    size = _shed_skills(params, size=size, budget=budget, always_on=False)
    size = _shed_brand_logo(params, size=size, budget=budget, original=original, conversation_id=conversation_id)
    if size > budget and params.pop("memory", None) is not None:
        logger.warning(
            "[producer] dropped project memory from a turn's request: the request line was over its cap",
            extra={
                "event": "turn_memory_dropped",
                "conversation_id": conversation_id,
                "request_bytes": original,
                "cap_bytes": budget,
            },
        )
        size = _request_wire_size(params)
    size = _shed_skills(params, size=size, budget=budget, always_on=True)
    if isinstance(params.get("skills"), dict) and len(params["skills"]) < skill_count:
        logger.warning(
            "[producer] shed skills from a turn's request: the request line was over its cap",
            extra={
                "event": "turn_skills_shed",
                "conversation_id": conversation_id,
                "count": skill_count - len(params["skills"]),
                "request_bytes": original,
                "cap_bytes": budget,
            },
        )
    if size > budget:
        logger.warning(
            "[producer] turn %s request line is %d bytes, over the %d-byte cap; "
            "project memory is already absent, so this needs history windowing upstream",
            conversation_id, size, budget,
        )
    return params


def _new_correlation_id() -> str:
    return str(uuid.uuid4())


def turn_zdr_blocked(user_settings, org_id: str | None = None) -> frozenset[str]:
    """The models ZDR rules out for the caller: the saved blocked list, plus the free model when
    the org's last ZDR answer is on (that covers a saved list that predates ZDR being turned on)."""
    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.common.settings.user_settings import UserSettings
    from cowork.services.mindshub_teams import recent_org_zdr_state
    from cowork.services.mindshub_zdr import LAST_ZDR_ANSWER_MAX_AGE_S

    if not isinstance(user_settings, UserSettings):
        return frozenset()
    blocked = user_settings._minds_zdr_blocked_ids()
    if org_id and recent_org_zdr_state(org_id, max_age_s=LAST_ZDR_ANSWER_MAX_AGE_S) is ZdrState.ON:
        blocked = blocked | {MINDS_FREE_MODEL}
    return blocked


def _video_zdr_on(org_id: str | None) -> bool:
    """Whether the org's last zero data retention answer, read recently in
    this process, is on. Only then does a turn go without a video model (or
    the audio models, ENG-6108): an
    unknown answer still hands it over, since inference refuses a ZDR org's
    clip itself, and the turn's settings already drop a ZDR-blocked model."""
    from cowork.services.mindshub_teams import recent_org_zdr_state
    from cowork.services.mindshub_zdr import LAST_ZDR_ANSWER_MAX_AGE_S

    return bool(org_id) and recent_org_zdr_state(org_id, max_age_s=LAST_ZDR_ANSWER_MAX_AGE_S) is ZdrState.ON


def turn_coding_model(
    user_settings, org_id: str | None = None, blocked: frozenset[str] | None = None,
) -> str | None:
    """None (the free model) unless ZDR blocks it; then the caller's resolved coding model when it
    runs on MindsHub and ZDR allows it, else the first model ZDR allows."""
    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.common.settings.user_settings import Provider, UserSettings, _first_available_model

    if not isinstance(user_settings, UserSettings):
        return None
    if blocked is None:
        blocked = turn_zdr_blocked(user_settings, org_id)
    if MINDS_FREE_MODEL not in blocked:
        return None
    if getattr(user_settings, "resolved_coding_provider", None) is Provider.MINDS_CLOUD:
        # A saved list that predates ZDR can still resolve onto the free model; skip any blocked pick.
        resolved = user_settings.resolved_coding_model
        if resolved and resolved not in blocked:
            return resolved
    enabled = {m: en for m, en in user_settings._minds_fallback_map().items() if m not in blocked}
    return _first_available_model(enabled, blocked)


async def mint_llm_block(*, org_id: str | None, user_id: str | None,
                         correlation_id: str, settings: TurnQueueSettings,
                         workspace_id: str | None = None, ttl_seconds: int | None = None,
                         coding_model: str | None = None,
                         zdr_blocked: frozenset[str] = frozenset()) -> dict:
    """Mint a short-TTL MindsHub turn key and build the job's `llm` block.

    The mint call is authenticated with the internal shared secret
    (`X-Internal-Auth`) only - there is no per-tenant credential to look up or
    send. `org_id`/`user_id` (the request principal's identity) tell auth
    which tenant the key is scoped to; auth resolves them itself, so no
    per-user provider key is needed or read here. `workspace_id` is the
    caller's active MindsHub workspace (`UserSettings.hub_workspace_id`), if
    they have picked one; omitted otherwise, so the key binds to the
    organization's Default the way it always has. `ttl_seconds` overrides
    the turn's key lifetime for a key minted for something shorter than a
    turn (the mid-task message check, ENG-4194).
    """
    api_key = await mint_turn_key(
        user_id=user_id, org_id=org_id, correlation_id=correlation_id,
        ttl_seconds=ttl_seconds or settings.turn_key_lifetime_seconds, settings=settings,
        workspace_id=workspace_id,
    )
    return _build_llm_block(api_key, settings, coding_model, zdr_blocked, org_id=org_id)


def _build_llm_block(
    api_key: str, settings: TurnQueueSettings, user_coding_model: str | None = None,
    zdr_blocked: frozenset[str] = frozenset(), *, org_id: str | None = None,
) -> dict:
    base_url = settings.minds_base_url or minds_chat_base_url(default_turn_minds_api_host())
    block = {"provider": "minds-cloud", "api_key": api_key, "base_url": base_url}
    # Must be a MINDS alias (the pod runs on minds-cloud). The deployment override wins unless ZDR
    # blocks it, then the caller's resolved coding model, then the free-bucket model.
    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    override = settings.minds_coding_model
    if override and override in zdr_blocked:
        logger.info(
            "[producer] skipping the deployment coding model %s: ZDR blocks it for org %s", override, org_id,
        )
        override = ""
    coding_model = override or user_coding_model or MINDS_FREE_MODEL
    if coding_model in zdr_blocked:
        # No model ZDR allows is known; MindsHub will refuse this one.
        logger.warning("[producer] no ZDR-allowed coding model for org %s; using blocked %s", org_id, coding_model)
    if coding_model:
        block["coding_model"] = coding_model
    return block


class TurnLlm(NamedTuple):
    """A web or channel turn's llm block, with what the job needs to know about its key."""

    block: dict
    #: The key's public prefix, which auth binds datasource and custom API
    #: grants to; None when neither setting is on.
    turn_key_id: str | None
    #: The lifetime auth minted the key for: the turn's, or the untimed one
    #: when auth refused that (auth_keys._request_turn_key).
    ttl_seconds: int


async def mint_turn_llm(
    *, org_id: str | None, user_id: str | None, correlation_id: str, settings: TurnQueueSettings,
    workspace_id: str | None = None, coding_model: str | None = None,
    zdr_blocked: frozenset[str] = frozenset(),
) -> TurnLlm:
    """Mint a turn's key for its lifetime and build the job's `llm` block.

    The routing gate and stream_remote_replies both mint through here, so the
    job always knows the lifetime auth gave the key.
    """
    minted = await mint_turn_key_details(
        user_id=user_id,
        org_id=org_id,
        correlation_id=correlation_id,
        ttl_seconds=settings.turn_key_lifetime_seconds,
        settings=settings,
        workspace_id=workspace_id,
    )
    return TurnLlm(
        block=_build_llm_block(minted.key, settings, coding_model, zdr_blocked, org_id=org_id),
        turn_key_id=minted.prefix if settings.needs_turn_key_id else None,
        ttl_seconds=minted.ttl_seconds,
    )


async def _mint_oauth_block(*, org_id: str | None, user_id: str | None,
                            disabled: list[dict] | None,
                            settings: TurnQueueSettings) -> dict | None:
    """Build everything the job's `oauth` block needs except the turn key —
    the list of connections anton is allowed to use this turn. Deliberately
    doesn't take the turn key `mint_turn_llm` mints: this function's own
    network call (listing active connections) never uses it, only the final
    block does, so the caller runs the two mints concurrently and folds the
    turn key in afterward instead of sequencing this behind the llm mint.

    `disabled` mirrors the desktop path's `disabled_connections` — the same
    general per-conversation concept (`cowork/schemas/conversations.py`),
    just not previously threaded into this remote-producer path.

    None when there's nothing to offer this turn: no org context (local/
    desktop callers never reach this path), auth has no active connections
    for this org, or every connection is disabled — an absent block is the
    pod's existing signal for "no connector tokens available," same as
    before this feature existed.
    """
    if not org_id or not user_id:
        return None
    try:
        connections = await list_active_connections(org_id=org_id, user_id=user_id, settings=settings)
    except Exception:
        # Never block a turn over connector availability — see _trace_block's
        # identical reasoning above. A turn that can't reach the connections
        # list still runs, just without connector tools this time.
        logger.warning(
            "[producer] could not list active connections for org %s; oauth block omitted",
            org_id, exc_info=True,
        )
        return None
    if disabled:
        disabled_keys = {(d.get("engine"), d.get("name")) for d in disabled if d.get("datasource_id") is None}
        connections = [c for c in connections if (c.get("engine"), c.get("name")) not in disabled_keys]
    if not connections:
        return None
    # No base_url here (ENG-2128): it used to carry
    # settings.auth_internal_base_url, but anton's TurnKeyDataVault
    # constructs it positionally and never bound the keyword-only base_url
    # override, so the value was dead on the wire — anyone changing
    # auth_internal_base_url would see it flow into the payload and
    # reasonably conclude it took effect, when the pod was always resolving
    # the auth host from its own ANTON_CLOUD_AUTH_BASE_URL env var instead
    # (set per environment by scratchpad-controller). Decided to drop it
    # rather than wire it up: ANTON_CLOUD_AUTH_BASE_URL is already the
    # correct, working, per-environment source, and nothing today needs
    # cowork-server to steer the auth host per-request.
    return {
        "connections": connections,
    }


class _ConnectorKeyUnavailable(Exception):
    """The connector key could not be minted for a reason other than an auth
    service that doesn't know the purpose yet."""


def _purpose_not_supported(exc: BaseException) -> bool:
    """Whether the auth service refused the mint for its ``purpose``: a 400
    whose JSON body names the field, as an auth without the connector_token
    purpose answers. The mint raises ProductPermissionUnavailable from it."""
    cause = exc.__cause__
    if not isinstance(cause, httpx.HTTPStatusError) or cause.response.status_code != 400:
        return False
    try:
        body = cause.response.json()
    except (ValueError, RecursionError):
        return False
    return isinstance(body, dict) and "purpose" in body


async def _mint_connector_key(*, org_id: str, user_id: str, correlation_id: str,
                              settings: TurnQueueSettings, workspace_id: str | None) -> str | None:
    """A connector-token key for anton's own token fetches.

    None falls back to the turn key, only when the auth service predates the
    connector_token purpose: there the turn key still fetches MCP tokens. Any
    other failure raises _ConnectorKeyUnavailable, and the turn runs without
    its MCP connections rather than hand their tokens to the turn key.
    """
    try:
        return await mint_turn_key(
            user_id=user_id, org_id=org_id, correlation_id=correlation_id,
            ttl_seconds=settings.turn_key_lifetime_seconds, settings=settings,
            purpose="connector_token", workspace_id=workspace_id,
        )
    except Exception as exc:
        if _purpose_not_supported(exc):
            logger.info(
                "[producer] auth has no connector_token purpose correlation_id=%s; using the turn key",
                correlation_id,
            )
            return None
        raise _ConnectorKeyUnavailable() from exc


async def _oauth_block_and_connector_key(*, org_id: str | None, user_id: str | None,
                                         disabled: list[dict] | None, correlation_id: str,
                                         settings: TurnQueueSettings,
                                         workspace_id: str | None) -> tuple[dict | None, str | None]:
    """The oauth connections, then a connector key when one of them is MCP.

    The auth service hands an MCP engine's token only to a connector-token
    key, which anton alone holds; the scratchpad keeps the turn key, so cell
    code can't fetch the token and skip the connection's access mode.

    Chained so the key is minted only for turns that need it, while the pair
    still runs alongside the turn-key mint."""
    oauth_connections = await _mint_oauth_block(
        org_id=org_id, user_id=user_id, disabled=disabled, settings=settings,
    )
    connections = (oauth_connections or {}).get("connections") or []
    mcp_engines = registry.mcp_engines()
    if not any(c.get("engine") in mcp_engines for c in connections):
        return oauth_connections, None
    try:
        connector_key = await _mint_connector_key(
            org_id=org_id, user_id=user_id, correlation_id=correlation_id,
            settings=settings, workspace_id=workspace_id,
        )
    except _ConnectorKeyUnavailable:
        logger.warning(
            "[producer] connector key mint failed correlation_id=%s; MCP connections left out of this turn",
            correlation_id, exc_info=True,
        )
        others = [c for c in connections if c.get("engine") not in mcp_engines]
        return ({**oauth_connections, "connections": others} if others else None), None
    return oauth_connections, connector_key


def _connection_count(block: Any) -> int:
    """How many connections a turn block lists (``{"connections": [...]}``), 0 for none."""
    connections = block.get("connections") if isinstance(block, dict) else None
    return len(connections) if isinstance(connections, list) else 0


def _connectors_block(oauth_connections: dict | None, project_name: str | None = None) -> dict | None:
    """The turn's `connectors` block: {engine: {"usage_notes": ...}} for the
    engines of this turn's connections whose spec declares usage notes. None
    when there is nothing to send; the key is then left out of params, like
    `oauth`.

    Built from the same, already disabled-filtered, connection list as the
    `oauth` block: anton renders notes only for engines its vault connects,
    and on web that vault is built from `oauth` alone.

    Notion's notes also list the pages added to this turn's project, the
    same text the desktop harness puts in its prompt.
    """
    connections = (oauth_connections or {}).get("connections") or []
    notes = registry.usage_notes_for(dict.fromkeys(c.get("engine") for c in connections))
    pages = describe_project_pages(_project_notion_pages(connections, project_name))
    if pages:
        notes = {**notes, "notion": (notes.get("notion", "") + pages).strip()}
    return {engine: {"usage_notes": text} for engine, text in notes.items()} or None


def custom_usage_prefix(
    connector_id: str,
    connection_ids: list[int],
    field_names: tuple[str, ...],
    optional_names: frozenset[str] = frozenset(),
) -> str:
    """The fixed paragraph the producer puts before a custom connector's notes.

    Input: the connector id, its connections' ids in this turn, and its
    template's field names (empty when unknown) and which of them a member
    may leave unset, listed as "<name> (optional; this connection may not hold it)". Output: how to call it with
    ``call_minds_api``, that no credential value reaches the turn, and the
    path rules. Built from ids and names only, never a value. No side effects.
    """
    ids = ", ".join(str(connection_id) for connection_id in connection_ids)
    noun = "connection" if len(connection_ids) == 1 else "connections"
    call_id = str(connection_ids[0]) if len(connection_ids) == 1 else "connection_id"
    listed = [
        f"{name} (optional; this connection may not hold it)" if name in optional_names else name
        for name in field_names
    ]
    fields = f" Fields: {', '.join(listed)}." if listed else ""
    return (
        f"Custom {noun} {ids} ({connector_id}).{fields} No credential value reaches this turn: "
        f"call it with call_minds_api({call_id}, path, query=None, headers=None) and the gateway "
        "adds the credentials. Every path starts at the API's host and includes any version, "
        "such as /v2/eod; a ?name=value part goes in query. The user typed only the host."
    )


async def _with_custom_usage_notes(connectors_block: dict | None, scope: TenantScope,
                                   custom_api_block: dict) -> dict | None:
    """The connectors block plus, per custom connector of this turn, the producer's prefix and the template's notes.

    Field names and notes come from the member's own rows only
    (member_turn_templates). Every custom connector gets the prefix; a
    template gone, one that no longer parses, or a database that cannot
    answer leaves out its field names and notes, never the prefix or the turn.
    Built-in notes win a key clash, as before.
    """
    ids_by_connector: dict[str, list[int]] = {}
    for connection in custom_api_block["connections"]:
        ids_by_connector.setdefault(connection["connector_id"], []).append(connection["connection_id"])
    templates: dict[str, MemberTurnTemplate] = {}
    try:
        templates = await run_db(partial(member_turn_templates, connector_ids=list(ids_by_connector)), scope=scope)
    except Exception:
        logger.warning("[producer] custom connector field names and notes left out: the database did not answer",
                       exc_info=True)
    merged: dict[str, dict] = {}
    for connector_id, connection_ids in ids_by_connector.items():
        template = templates.get(connector_id)
        text = custom_usage_prefix(
            connector_id, connection_ids,
            template.field_names if template else (), template.optional_names if template else frozenset(),
        )
        if template is not None and template.notes:
            text += "\n\n" + template.notes
        merged[connector_id] = {"usage_notes": text}
    merged.update(connectors_block or {})
    return merged or None


def _project_notion_pages(connections: list[dict], project_name: str | None) -> dict[str, list[dict]]:
    """Notion pages tagged to `project_name`, keyed by connection name: the
    same rule as ConnectionsService.picked_files_by_project on desktop."""
    if not project_name:
        return {}
    by_connection: dict[str, list[dict]] = {}
    for c in connections:
        if c.get("engine") != "notion" or not isinstance(c.get("picked_files"), list):
            continue
        scoped = [
            f for f in c["picked_files"]
            if isinstance(f, dict) and project_name in (f.get("projects") or [])
        ]
        if scoped:
            by_connection[str(c.get("name"))] = scoped
    return by_connection


def _oauth_connections_wire(connections: list[dict]) -> list[dict]:
    # The pod's vault needs only engine and name; picked pages go in `connectors`.
    return [{k: v for k, v in c.items() if k != "picked_files"} for c in connections]


def _refuse_datasource_grants(reason: str, *, route: str) -> product_permissions.ProductPermissionUnavailable:
    """Name the failed check for the operator, who otherwise sees the same
    permission_unavailable for an outage, a malformed row and a bad binding.
    ``route`` is the auth call whose answer failed the check, or the one it
    skipped. The reason is a fixed phrase: never the key, the producer secret or a row."""
    return product_permissions.permission_unavailable(route=route, cause=reason)


def _datasource_connection_refs(
    connections: list[dict], disabled: list[dict] | None, *, with_labels: bool = False, scheduled: bool = False,
) -> list[dict]:
    """The grant set: every verified connection auth listed, minus the
    conversation's disabled ones. A disabled entry carries ``engine`` and
    ``name``; auth's ``connector_id`` is the same value, so the join is exact.

    An entry also carrying a ``datasource_id`` is matched by that id, which
    survives a rename. Once the id is gone from the listing, its datasource
    was deleted, and the entry falls back to its name: one added again under
    that name gets a new id and must stay left out.

    An entry marked ``shared`` names a connection another member shared and
    matches only its id, never a name. A name matches only the person's own
    connections (auth's ``editable`` is not false), so an own and a shared
    connection with one name are never confused. A shared connection's ref
    carries ``shared: true``."""
    disabled = [
        entry for entry in disabled or []
        if not (isinstance(entry, dict) and entry.get("shared") is True and not entry.get("datasource_id"))
    ]
    disabled_keys = {
        (entry.get("engine"), entry.get("name")) for entry in disabled
        if isinstance(entry, dict) and entry.get("datasource_id") is None
    }
    disabled_ids = {
        (entry.get("engine"), entry["datasource_id"]) for entry in disabled
        if isinstance(entry, dict) and entry.get("datasource_id")
    }
    # Old saved exclusions lack a stable id. A renamed datasource may now
    # have any label, so omit its engine's datasources until the list is saved again.
    legacy_engines = {engine for engine, _ in disabled_keys} if scheduled else set()
    listed_ids = {(c.get("connector_id"), c.get("id")) for c in connections if isinstance(c, dict)}
    disabled_keys |= {
        (entry.get("engine"), entry.get("name")) for entry in disabled
        if isinstance(entry, dict) and entry.get("datasource_id") and entry.get("shared") is not True
        and (entry.get("engine"), entry["datasource_id"]) not in listed_ids
    }
    refs: list[dict] = []
    seen: set[int] = set()
    for connection in connections:
        if not isinstance(connection, dict):
            raise _refuse_datasource_grants(
                "listing carries a connection that is not an object", route=DATASOURCE_CONNECTIONS_ROUTE,
            )
        connection_id = connection.get("id")
        credential_version = connection.get("credential_version")
        if (
            not isinstance(connection.get("connector_id"), str)
            or not connection["connector_id"]
            or not isinstance(connection.get("name"), str)
            or not connection["name"]
            or connection.get("status") != "verified"
        ):
            raise _refuse_datasource_grants(
                "listing carries a connection without verified metadata", route=DATASOURCE_CONNECTIONS_ROUTE,
            )
        if (
            isinstance(connection_id, bool)
            or not isinstance(connection_id, int)
            or connection_id < 1
            or isinstance(credential_version, bool)
            or not isinstance(credential_version, int)
            or credential_version < 1
            or connection_id in seen
        ):
            raise _refuse_datasource_grants(
                "listing carries a malformed or repeated connection reference", route=DATASOURCE_CONNECTIONS_ROUTE,
            )
        seen.add(connection_id)
        engine = connection["connector_id"]
        shared = connection.get("editable") is False
        if (engine, connection_id) in disabled_ids or (
            not shared and (engine in legacy_engines or (engine, connection["name"]) in disabled_keys)
        ):
            continue
        ref = {"connection_id": connection_id, "credential_version": credential_version}
        if with_labels:
            ref.update(_connection_labels(connection))
        if shared:
            ref["shared"] = True
        refs.append(ref)
    # Auth caps what is registered, so the cap applies after the disabled ones are gone.
    if len(refs) > MAX_DATASOURCE_CONNECTIONS:
        raise _refuse_datasource_grants(
            "more enabled connections than a grant set may hold", route=DATASOURCE_CONNECTIONS_ROUTE,
        )
    return refs


def _same_identifier(echoed: object, ours: str) -> bool:
    """Auth serialises ids through UUID fields, lowercase and hyphenated; compare canonical forms."""
    if not isinstance(echoed, str):
        return False
    try:
        return uuid.UUID(echoed) == uuid.UUID(ours)
    except ValueError:
        return echoed == ours


def _connection_labels(connection: dict) -> dict[str, str]:
    """The connection's ``label`` and ``engine``, each only when the queue check accepts it; anton cleans them for the prompt."""
    labels: dict[str, str] = {}
    if is_connection_label(connection["name"]):
        labels["label"] = connection["name"]
    if is_connection_engine(connection["connector_id"]):
        labels["engine"] = connection["connector_id"]
    return labels


async def _mint_datasource_block(*, org_id: str | None, user_id: str | None,
                                 correlation_id: str, turn_key_id: str | None,
                                 disabled: list[dict] | None,
                                 settings: TurnQueueSettings, scheduled: bool = False,
                                 conversation_id: str | None = None) -> dict | None:
    """Register verified datasource grants before a datasource block is queued.

    With ``conversation_id``, what the turn was granted is left on its run
    handle for a scheduled run's report (``_record_datasource_grants``).
    """
    if not settings.datasource_enabled or not org_id or not user_id:
        return None
    # A datasource-enabled dispatch without the key prefix is a producer
    # misconfiguration; it fails here rather than reaching auth without it.
    if not isinstance(turn_key_id, str) or not turn_key_id.strip():
        raise _refuse_datasource_grants(
            "dispatch carries no turn key prefix", route=DATASOURCE_CONNECTIONS_ROUTE,
        )
    for attempt in (1, 2):
        try:
            connections = await list_verified_datasource_connections(
                org_id=org_id, user_id=user_id, turn_key_id=turn_key_id, settings=settings
            )
        except Exception:
            # Never fail a turn over datasource availability, for the same reason
            # _mint_oauth_block does not: a turn that cannot reach the listing
            # still runs, just without databases. The checks below stay closed,
            # because those are answers that contradict this turn rather than
            # answers that did not arrive.
            logger.warning(
                "[producer] could not list verified datasource connections for org %s; datasource block omitted",
                org_id, exc_info=True,
            )
            return None
        refs = _datasource_connection_refs(
            connections, disabled, with_labels=settings.datasource_labels_enabled, scheduled=scheduled,
        )
        listed = {c.get("id"): c for c in connections if isinstance(c, dict)}
        if not refs:
            _record_datasource_grants(conversation_id, [])
            return None
        try:
            response = await register_datasource_grants(
                user_id=user_id,
                org_id=org_id,
                correlation_id=correlation_id,
                turn_key_id=turn_key_id,
                connection_ids=[ref["connection_id"] for ref in refs],
                settings=settings,
            )
        except product_permissions.ProductPermissionUnavailable as refused:
            if not _access_changed(refused):
                raise
            if attempt == 2:
                # Access moved under the turn twice: it runs without databases,
                # as a listing failure does, and its report names none.
                logger.warning(
                    "[producer] datasource grants refused twice for org %s; datasource block omitted", org_id,
                )
                return None
            # A connection lost its access, or changed, between the listing and
            # the registration: list again, so the turn gets what is left.
            continue
        break
    if (
        not _same_identifier(response.get("user_id"), user_id)
        or not _same_identifier(response.get("organization_id"), org_id)
        or response.get("turn_key_id") != turn_key_id
        or not _same_identifier(response.get("correlation_id"), correlation_id)
        or response.get("audience") != "datasource-gateway"
        or response.get("purpose") != "execute"
    ):
        raise _refuse_datasource_grants(
            "grant response binding does not match this turn", route=DATASOURCE_GRANTS_ROUTE,
        )
    grants = response.get("grants")
    if not isinstance(grants, list):
        raise _refuse_datasource_grants("grant response carries no grant list", route=DATASOURCE_GRANTS_ROUTE)
    returned = {
        (grant.get("connection_id"), grant.get("credential_version"))
        for grant in grants
        if isinstance(grant, dict)
    }
    expected = {(ref["connection_id"], ref["credential_version"]) for ref in refs}
    if returned != expected or len(grants) != len(expected):
        raise _refuse_datasource_grants(
            "grants differ from the requested connection references", route=DATASOURCE_GRANTS_ROUTE,
        )
    _record_datasource_grants(
        conversation_id,
        [
            {
                "id": ref["connection_id"],
                "name": listed[ref["connection_id"]]["name"],
                "connector_id": listed[ref["connection_id"]]["connector_id"],
                "shared": ref.get("shared") is True,
            }
            for ref in refs
        ],
    )
    return {"protocol_version": 1, "connections": refs}


#: Auth's answers to a grant registration that mean access moved since the
#: listing: a connection no longer the person's to use, or changed (409). A 404
#: also covers a turn key that is gone, which the second registration repeats.
_ACCESS_CHANGED_STATUSES = frozenset({404, 409})


def _access_changed(refused: product_permissions.ProductPermissionUnavailable) -> bool:
    """Whether auth refused the grants because access moved, not for a quota or an outage."""
    cause = refused.auth_cause
    return cause is not None and cause.status_code in _ACCESS_CHANGED_STATUSES


def _record_datasource_grants(conversation_id: str | None, granted: list[dict]) -> None:
    """Leave what the turn was granted, as ``{id, name, connector_id, shared}``,
    on its run handle.

    The scheduler reads it once the turn ends (``_run_evidence``). Left unset,
    the handle's ``None`` means the turn never learned what it may use.
    """
    if conversation_id is None:
        return
    handle = stream_registry.get(conversation_id)
    if handle is not None:
        handle.datasource_grants = granted



def _custom_api_connection_refs(connections: list[dict], disabled: list[dict] | None) -> list[dict] | None:
    """The custom API connections auth listed, minus the conversation's disabled ones.

    None, logged, when the listing contradicts itself (not verified, malformed,
    repeated, or a connector id or name the pod would refuse): the turn then
    runs without custom connections, as it does when auth cannot list them.
    Past MAX_CUSTOM_API_CONNECTIONS, the lowest ids are kept.
    """
    disabled_keys = {
        (entry.get("engine"), entry.get("name")) for entry in (disabled or [])
        if isinstance(entry, dict) and entry.get("datasource_id") is None
    }
    refs: list[dict] = []
    seen: set[int] = set()
    for connection in connections:
        if not isinstance(connection, dict):
            logger.warning("[producer] custom API connections left out: the listing carries a non-object")
            return None
        connection_id = connection.get("id")
        if (
            not is_custom_connector_id(connection.get("connector_id"))
            or not is_connection_label(connection.get("name"))
            or connection.get("status") != "verified"
            or isinstance(connection_id, bool)
            or not isinstance(connection_id, int)
            or connection_id < 1
            or connection_id in seen
        ):
            logger.warning("[producer] custom API connections left out: the listing carries a malformed "
                           "or repeated connection")
            return None
        seen.add(connection_id)
        if (connection["connector_id"], connection["name"]) in disabled_keys:
            continue
        refs.append({"connection_id": connection_id, "connector_id": connection["connector_id"],
                     "name": connection["name"]})
    refs.sort(key=lambda ref: ref["connection_id"])
    if len(refs) > MAX_CUSTOM_API_CONNECTIONS:
        logger.warning("[producer] %d custom API connections listed; the first %d by id are kept",
                       len(refs), MAX_CUSTOM_API_CONNECTIONS)
        refs = refs[:MAX_CUSTOM_API_CONNECTIONS]
    return refs


def _refuse_custom_api(reason: str) -> product_permissions.ProductPermissionUnavailable:
    """Name the failed check of auth's grant answer for the operator; a fixed
    phrase, never a key or a row."""
    return product_permissions.permission_unavailable(route=CUSTOM_GRANTS_ROUTE, cause=reason)


async def _mint_custom_api_block(*, scope: TenantScope, correlation_id: str, turn_key_id: str | None,
                                 disabled: list[dict] | None, settings: TurnQueueSettings) -> dict | None:
    """The member's custom API connections for this turn, with grants bound to its turn key.

    None, logged, when the turn cannot carry them: outside org mode, the
    setting off, no turn key prefix (a channel turn), no producer key, a
    listing that failed or contradicts itself, or a grant call auth refused.
    The turn then runs without custom connections. Only a grant answer that
    contradicts this turn fails it.

    Returns:
        ``{"connections": [{connection_id, connector_id, name, credential_version}]}``;
        the caller adds ``protocol_version``. Versions are the grants', not the listing's.

    Raises:
        ProductPermissionUnavailable: the grant answer names another member,
            organization, key, correlation, scope or connection set.
    """
    org_id, user_id = scope.org_id, scope.user_id
    if not settings.custom_api_enabled or not scope.org_mode or not org_id or not user_id:
        return None
    if not isinstance(turn_key_id, str) or not turn_key_id.strip():
        logger.info("[producer] custom API connections left out: the turn has no turn key prefix")
        return None
    if not settings.datasource_producer_key_id or not settings.datasource_producer_key:
        logger.warning("[producer] custom API connections left out: the producer key is not configured")
        return None
    try:
        connections = await list_custom_api_connections(
            org_id=org_id, user_id=user_id, turn_key_id=turn_key_id, settings=settings
        )
    except product_permissions.ProductPermissionUnavailable:
        logger.warning("[producer] custom API connections left out: auth could not list them", exc_info=True)
        return None
    refs = _custom_api_connection_refs(connections, disabled)
    if not refs:
        return None
    requested = [ref["connection_id"] for ref in refs]
    try:
        response = await register_custom_api_grants(
            user_id=user_id, org_id=org_id, correlation_id=correlation_id, turn_key_id=turn_key_id,
            connection_ids=requested, settings=settings,
        )
    except product_permissions.ProductPermissionUnavailable:
        logger.warning("[producer] custom API connections left out: auth refused their grants", exc_info=True)
        return None
    if (
        not _same_identifier(response.get("user_id"), user_id)
        or not _same_identifier(response.get("organization_id"), org_id)
        or response.get("turn_key_id") != turn_key_id
        or not _same_identifier(response.get("correlation_id"), correlation_id)
        or response.get("audience") != "custom-api"
        or response.get("purpose") != "fetch"
    ):
        raise _refuse_custom_api("grant response binding does not match this turn")
    grants = response.get("grants")
    if not isinstance(grants, list):
        raise _refuse_custom_api("grant response carries no grant list")
    versions: dict[int, int] = {}
    for grant in grants:
        connection_id = grant.get("connection_id") if isinstance(grant, dict) else None
        version = grant.get("credential_version") if isinstance(grant, dict) else None
        if (
            isinstance(connection_id, bool) or not isinstance(connection_id, int)
            or isinstance(version, bool) or not isinstance(version, int) or version < 1
            or connection_id in versions
        ):
            raise _refuse_custom_api("grant response carries a malformed grant")
        versions[connection_id] = version
    if set(versions) != set(requested):
        raise _refuse_custom_api("grants differ from the requested connections")
    return {"connections": [{**ref, "credential_version": versions[ref["connection_id"]]} for ref in refs]}


def _leave_out_custom_mcp(conversation_id: str, reason: str, *, exc_info: bool = False,
                          expected: bool = False) -> None:
    """Log the one event line of a turn whose custom MCP block was left out; ``reason`` is a fixed word.

    ``expected`` logs at info a leave-out that every turn of its kind has, as the custom API twin does.
    """
    log = logger.info if expected else logger.warning
    log(
        "[producer] custom MCP servers left out of a turn: %s",
        reason,
        exc_info=exc_info,
        extra={"event": "turn_custom_mcp_left_out", "conversation_id": conversation_id, "reason": reason},
    )


def _custom_mcp_connections(answer: dict, disabled: list[dict] | None) -> list[dict] | None:
    """The listed custom MCP servers in the job's shape, minus the conversation's disabled ones.

    Input: auth's whole listing answer. Output: one entry per server, by id,
    each definition kept as the string auth served; never parsed here. None
    when the answer breaks the listing contract anywhere: the caller then
    leaves the whole block out, never one server. No side effects.
    """
    items = answer.get("items")
    if not isinstance(items, list) or len(items) > MAX_CUSTOM_MCP_CONNECTIONS:
        return None
    disabled_names = {
        entry.get("name") for entry in (disabled or [])
        if isinstance(entry, dict) and entry.get("engine") == CUSTOM_MCP_ENGINE
    }
    connections: list[dict] = []
    seen_ids: set[int] = set()
    seen_names: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return None
        connection_id, name, tools = item.get("id"), item.get("name"), item.get("tools")
        if (
            isinstance(connection_id, bool)
            or not isinstance(connection_id, int)
            or connection_id < 1
            or connection_id in seen_ids
            or not is_connection_id(name)
            or name in seen_names
            or not isinstance(item.get("label"), str)
            or not isinstance(tools, list)
            or not tools
            or not all(isinstance(text, str) for text in tools)
        ):
            return None
        seen_ids.add(connection_id)
        seen_names.add(name)
        if name in disabled_names:
            continue
        connections.append({"connection_id": connection_id, "name": name, "label": item["label"], "tools": tools})
    connections.sort(key=lambda connection: connection["connection_id"])
    return connections


def _custom_mcp_block_bytes(connections: list[dict]) -> int:
    """The UTF-8 bytes of every definition text, auth's own measure.

    Raises ``ValueError`` (``UnicodeEncodeError``) for a text holding a lone surrogate.
    """
    return sum(len(text.encode("utf-8")) for connection in connections for text in connection["tools"])


def _auth_custom_mcp_off(exc: product_permissions.ProductPermissionUnavailable) -> bool:
    """Whether a failed custom MCP call failed on auth's switched-off answer, an expected leave-out."""
    cause = exc.__cause__
    return isinstance(cause, httpx.HTTPStatusError) and auth_switched_off(cause.response)


def _custom_mcp_grant_reason(exc: product_permissions.ProductPermissionUnavailable) -> str:
    """The leave-out reason of a failed grant call, read from the status of auth's answer."""
    cause = exc.__cause__
    status = cause.response.status_code if isinstance(cause, httpx.HTTPStatusError) else None
    if status == 429:
        return "grant_quota"
    if status == 409:
        return "grant_conflict"
    return "grant_refused"


def _refuse_custom_mcp(reason: str) -> product_permissions.ProductPermissionUnavailable:
    """Name the failed check of auth's grant answer for the operator; a fixed phrase, never a key, a row or a definition."""
    return product_permissions.permission_unavailable(route=CUSTOM_MCP_GRANTS_ROUTE, cause=reason)


async def _mint_custom_mcp_block(*, scope: TenantScope, conversation_id: str, correlation_id: str,
                                 turn_key_id: str | None, disabled: list[dict] | None,
                                 settings: TurnQueueSettings) -> dict | None:
    """The member's custom MCP servers for this turn, each with its switched-on definitions and a grant.

    None when the turn cannot carry them: the setting off or outside a member's
    org turn (no event), or, with one ``turn_custom_mcp_left_out`` line naming
    the reason, no turn key prefix, no producer key, auth's custom MCP switch
    off, a listing that failed or breaks the contract, a block over the
    backstop, or a grant call auth refused. Only the switch being off and the
    missing prefix log at info: every turn has them. A member with no server,
    or every server disabled, gets None and no event. The turn then runs
    without custom MCP tools.

    Returns:
        The whole ``custom_mcp`` block. Versions are the grants', not the listing's.

    Raises:
        ProductPermissionUnavailable: the grant answer names another member,
            organization, key, correlation, scope or connection set.
    """
    org_id, user_id = scope.org_id, scope.user_id
    if not settings.custom_mcp_enabled or not scope.org_mode or not org_id or not user_id:
        return None
    if not isinstance(turn_key_id, str) or not turn_key_id.strip():
        _leave_out_custom_mcp(conversation_id, "no_turn_key_prefix", expected=True)
        return None
    if not settings.datasource_producer_key_id or not settings.datasource_producer_key:
        _leave_out_custom_mcp(conversation_id, "no_producer_key")
        return None
    try:
        answer = await list_custom_mcp_connections(
            org_id=org_id, user_id=user_id, turn_key_id=turn_key_id, settings=settings
        )
    except product_permissions.ProductPermissionUnavailable as exc:
        if _auth_custom_mcp_off(exc):
            _leave_out_custom_mcp(conversation_id, "auth_disabled", expected=True)
        else:
            _leave_out_custom_mcp(conversation_id, "listing_failed", exc_info=True)
        return None
    connections = _custom_mcp_connections(answer, disabled)
    if connections is None:
        _leave_out_custom_mcp(conversation_id, "listing_malformed")
        return None
    if not connections:
        return None
    try:
        size = _custom_mcp_block_bytes(connections)
    except ValueError:
        _leave_out_custom_mcp(conversation_id, "listing_malformed")
        return None
    # auth's member ceiling keeps a real block inside both; past either, anton would drop it.
    tool_count = sum(len(connection["tools"]) for connection in connections)
    if size > MAX_CUSTOM_MCP_BLOCK_BYTES or tool_count > MAX_CUSTOM_MCP_TOOLS:
        _leave_out_custom_mcp(conversation_id, "over_backstop")
        return None
    requested = [connection["connection_id"] for connection in connections]
    try:
        response = await register_custom_mcp_grants(
            user_id=user_id, org_id=org_id, correlation_id=correlation_id, turn_key_id=turn_key_id,
            connection_ids=requested, settings=settings,
        )
    except product_permissions.ProductPermissionUnavailable as exc:
        if _auth_custom_mcp_off(exc):
            _leave_out_custom_mcp(conversation_id, "auth_disabled", expected=True)
        else:
            _leave_out_custom_mcp(conversation_id, _custom_mcp_grant_reason(exc), exc_info=True)
        return None
    if (
        not _same_identifier(response.get("user_id"), user_id)
        or not _same_identifier(response.get("organization_id"), org_id)
        or response.get("turn_key_id") != turn_key_id
        or not _same_identifier(response.get("correlation_id"), correlation_id)
        or response.get("audience") != "custom-mcp"
        or response.get("purpose") != "call"
    ):
        raise _refuse_custom_mcp("grant response binding does not match this turn")
    grants = response.get("grants")
    if not isinstance(grants, list):
        raise _refuse_custom_mcp("grant response carries no grant list")
    versions: dict[int, int] = {}
    for grant in grants:
        connection_id = grant.get("connection_id") if isinstance(grant, dict) else None
        version = grant.get("credential_version") if isinstance(grant, dict) else None
        if (
            isinstance(connection_id, bool) or not isinstance(connection_id, int)
            or isinstance(version, bool) or not isinstance(version, int) or version < 1
            or connection_id in versions
        ):
            raise _refuse_custom_mcp("grant response carries a malformed grant")
        versions[connection_id] = version
    if set(versions) != set(requested):
        raise _refuse_custom_mcp("grants differ from the requested connections")
    return {
        "protocol_version": CUSTOM_MCP_PROTOCOL_VERSION,
        "connections": [
            {
                "connection_id": connection["connection_id"],
                "name": connection["name"],
                "label": connection["label"],
                "credential_version": versions[connection["connection_id"]],
                "tools": connection["tools"],
            }
            for connection in connections
        ],
    }

# What the reply loop reports when the worker stops answering. Shaped like the
# pod's own scrubbed "ExceptionType: message" errors so remote_turn_error can
# classify it, and built from the type name that function branches on so the two
# cannot drift. It maps to WORKER_UNRESPONSIVE_CODE, which the client renders
# differently from anton_error because nothing ran.
UNRESPONSIVE_WORKER_ERROR = (
    f"{WORKER_UNRESPONSIVE_TYPE_NAME}: the turn worker stopped responding"
)
# What the reply loop reports when a reply's number is below the last one it
# applied: a second run of the same job is replying, and the two runs' answers
# would mix. Shaped like the pod's errors, so remote_turn_error classifies it
# as a failure with the generic message.
SECOND_RUN_ERROR = "TurnRunRepeated: a second run of this turn's job sent replies"
#: How many of the newest entries of a conversation's job stream the producer
#: reads back after a job XADD whose reply it lost. A conversation's turns run
#: one at a time, so a job that landed is among the last few.
_JOB_READBACK_COUNT = 5

# Replies a turn streams to the client before it ends; each needs the
# workspace authorized first. `TurnReply.kind` lists the kinds it accepts.
_STREAMED_REPLY_KINDS = (
    "turn_delta", "turn_step", "turn_memory", "turn_memory_forget", "turn_skill", "turn_connector",
    "turn_history", "turn_compaction",
)


async def _job_queued(*, r, job_stream: str, correlation_id: str) -> bool:
    """Whether the job for ``correlation_id`` is among the newest entries of
    ``job_stream``. Raises when Redis cannot be read."""
    for _entry_id, fields in await r.xrevrange(job_stream, count=_JOB_READBACK_COUNT):
        try:
            if TurnJobHeader.model_validate_json(fields["payload"]).correlation_id == correlation_id:
                return True
        except (KeyError, ValidationError):
            continue
    return False


async def _queued_after_a_failed_send(
    *, r, job: TurnJob, job_stream: str, turn_id: str | None,
) -> bool:
    """After a job XADD that failed without saying whether Redis applied it
    (a lost reply, or one slower than the socket timeout), whether the job is
    queued.

    Reads the job stream back. When the job is not there, or the read fails
    too, writes the turn's cancel flag before answering False, so a copy the
    controller picks up later stops at its first check rather than run with
    nobody reading its replies. A resend would not be safe: the controller
    skips a repeated job only after its first run ended normally.

    A job that is no turn's (``turn_id`` None) gets no flag here. Its sender
    knows whether the job may be canceled (``agent_pods``).
    """
    try:
        queued = await _job_queued(r=r, job_stream=job_stream, correlation_id=job.correlation_id)
    except RedisError:
        queued = False
    logger.warning(
        "A controller job's XADD failed without saying whether Redis applied it; read the job stream back.",
        extra={
            "event": "remote_job_send_unconfirmed", "operation": job.op,
            "outcome": "queued" if queued else "unconfirmed" if turn_id is None else "canceled",
            "conversation_id": job.conversation_id, "request_id": job.correlation_id,
        },
    )
    if not queued and turn_id is not None:
        await stop_controller_turn(job.correlation_id, turn_id=turn_id, reason="job_send_unconfirmed")
    return queued


async def enqueue_job(*, r, job: TurnJob, jobs_stream: str, turn_id: str | None) -> str:
    """Queue ``job`` for the controller, once, and return the entry of its reply stream to read after.

    ``turn_id`` names the turn a turn's job runs, and is None for any other
    job. Raises the ``RedisError`` of a send that the job stream doesn't show,
    once a turn's cancel flag is written.
    """
    # Read replies from after the reply stream's newest entry as it is now,
    # before the job is queued. The controller cannot answer a job that is not
    # queued yet, so every reply to this job lands after that entry, and the
    # earlier jobs' replies the stream still holds (until the conversation has
    # been quiet for an hour) are never read.
    tail = await r.xrevrange(job.reply_stream, count=1)
    last_id = tail[0][0] if tail else "0-0"
    # Registry first: a conversation whose stream exists but isn't registered would
    # be invisible to the controller. The reverse is harmless, it prunes empty queues.
    registry_key = f"{jobs_stream}:queues"
    await r.sadd(registry_key, job.conversation_id)
    job_stream = f"{jobs_stream}:{job.conversation_id}"
    try:
        # Sent at most once: an XADD resent after its reply was lost would
        # queue the job twice, and the controller would run it twice.
        with send_once():
            await r.xadd(job_stream, {"payload": job.model_dump_json()})
    except RedisError:
        if not await _queued_after_a_failed_send(
            r=r, job=job, job_stream=job_stream, turn_id=turn_id,
        ):
            raise
    # Registered again: the controller retires a drained queue by deleting its
    # stream and its registry entry in one script. One that ran between the
    # SADD and the XADD above left this job in a new stream nobody reads. The
    # new stream has no consumer group, so the script never retires it, and
    # the controller creates the group when it next reads.
    await r.sadd(registry_key, job.conversation_id)
    return last_id


def _remote_reset_at(*, code: str, value: object) -> str | None:
    """The worker's ``reset_at`` for a failed turn, or None to leave it off.

    anton's worker sends the gate's reset instant on a billing stop the gate
    timed, and scratchpad-controller forwards it beside ``error``. It is kept
    only for the codes whose card offers waiting (``RESET_AT_CODES``) and only
    as an instant with a UTC offset: a naive time names a different moment in
    every timezone, so the card would count down to the wrong one. Returned in
    ``datetime.isoformat()``'s extended form, which a browser's ``Date``
    parses; Python also accepts compact forms that it does not.
    """
    if code not in RESET_AT_CODES or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.isoformat()


def step_stream_events(data: dict) -> list:
    """Reconstruct anton Stream* events from one `turn_step` reply.

    The output feeds the same `format_responses_stream` the in-process path
    uses, so remote turns render steps/thinking identically to desktop."""
    from anton.core.llm.provider import (
        LLMResponse,
        StreamAskUser,
        StreamAskUserAnswered,
        StreamBrowserSession,
        StreamComplete,
        StreamContextCompacted,
        StreamTaskProgress,
        StreamToolResult,
        StreamToolUseDelta,
        StreamToolUseEnd,
        StreamToolUseStart,
        StreamTurnEnded,
        ToolCall,
    )
    from anton.core.interaction.elicit import AskAnswer, AskOption

    step = data.get("step")
    if step == "tool_start":
        return [StreamToolUseStart(id=data.get("id") or "", name=data.get("name") or "")]
    if step == "tool_end":
        tool_id = data.get("id") or ""
        args = data.get("args") or ""
        events: list = []
        if args:
            # The pod accumulated the args deltas; replay them as one delta so
            # the formatter's join produces the same payload as in-process.
            events.append(StreamToolUseDelta(id=tool_id, json_delta=args))
        events.append(StreamToolUseEnd(id=tool_id))
        return events
    if step == "progress":
        return [StreamTaskProgress(
            phase=data.get("phase") or "",
            message=data.get("message") or "",
            eta_seconds=data.get("eta_seconds"),
            id=data.get("id"),
            ok=data.get("ok"),
        )]
    if step == "tool_result":
        return [StreamToolResult(
            name=data.get("name") or "",
            content=data.get("content") or "",
            action=data.get("action"),
            id=data.get("id"),
        )]
    if step == "compacted":
        return [StreamContextCompacted(message=data.get("message") or "")]
    if step == "browser":
        # The agent opened the person's browser session. Its id and the show
        # flag only: any other field the line carries, a viewer link included,
        # is dropped, so nothing that opens the browser is ever stored with the turn.
        from cowork.services.browser_contract import SESSION_ID

        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            return []
        show = supported_kwargs(StreamBrowserSession, show=True) if data.get("show") is True else {}
        return [StreamBrowserSession(session_id=session_id, **show)]
    if step == "round_end":
        # Only stop_reason and tool_calls truthiness drive the formatter's
        # round-break decision; a placeholder call carries the truthiness.
        calls = [ToolCall(id="", name="", input={})] if data.get("had_tool_calls") else []
        return [StreamComplete(response=LLMResponse(
            content="", tool_calls=calls, stop_reason=data.get("stop_reason"),
        ))]
    if step in ("ask_user", "ask_user_answered"):
        question_id = data.get("id")
        if not isinstance(question_id, str) or not question_id:
            return []
        if step == "ask_user":
            timeout_s = data.get("timeout_s")
            options = tuple(
                AskOption(
                    value=str(option.get("value") or ""),
                    label=str(option.get("label") or option.get("value") or ""),
                    detail=str(option.get("detail") or ""),
                )
                for option in data.get("options") or []
                if isinstance(option, dict)
            )
            from cowork.harnesses.anton_harness.elicitor import RemoteAskRequest

            summary = data.get("summary")
            return [StreamAskUser(id=question_id, request=RemoteAskRequest(
                summary=summary if question_id.startswith("write:") and isinstance(summary, str) else "",
                prompt=str(data.get("prompt") or ""),
                kind="choice",
                timeout_s=(
                    timeout_s
                    if isinstance(timeout_s, int) and not isinstance(timeout_s, bool)
                    else None
                ),
                options=options,
                select="many" if data.get("select") == "many" else "one",
                allow_custom=data.get("allow_custom") is not False,
            ))]
        return [StreamAskUserAnswered(id=question_id, answer=AskAnswer(
            status=str(data.get("status") or "error"),
            values=tuple(v for v in data.get("values") or [] if isinstance(v, str)),
            text=str(data.get("text") or ""),
        ))]
    if step == "web_sources":
        # What one of the agent's searches found (ENG-6076); a line with no
        # usable source is dropped.
        from cowork.harnesses.anton_harness.web_sources import step_from_wire

        found = step_from_wire(data)
        return [found] if found is not None else []
    if step == "served_models":
        from cowork.harnesses.anton_harness.served_models import ServedModels, calls_from_wire

        calls = calls_from_wire(data.get("calls"))
        return [ServedModels(calls=calls)] if calls else []
    if step == "turn_ended":
        ended_by = data.get("ended_by")
        return [StreamTurnEnded(ended_by=ended_by)] if isinstance(ended_by, str) and ended_by else []
    # `addon` steps (ENG-4194) are relayed only after a check this sync
    # mapping can't make: that the addon is one this server accepted for the
    # turn (turnqueue.addons.relay_addon_step, which the web turn's relay
    # calls). A channel turn takes no mid-task messages, so it renders none.
    # `ask_user_answer_rejected` is the pod's verdict on one answer; only
    # /answer reads it (turnqueue/answers.py), nothing renders it.
    return []


def _saved_planning_effort(user_settings, model: str) -> str | None:
    """The effort saved in Settings for the planning model, while that model is the one running.

    The rule a desktop turn applies (providers.build_llm_client): a model the
    turn runs instead of the saved one, picked in the composer or swapped in
    by resolution when the balance can't pay, doesn't take an effort chosen
    for another model.
    """
    saved = getattr(user_settings, "planning_reasoning_effort", None)
    return saved if saved and getattr(user_settings, "planning_model", None) == model else None


def _turn_effort(model: str, picked: str | None, user_settings, *, org_id: str | None,
                 user_id: str | None) -> str | None:
    """The effort a web turn sends: the pick when the model offers it, else the
    saved planning effort (``_saved_planning_effort``) when the model offers
    that, else None for the model's default. The order the composer's pill
    names (resolveEffort), so a stale pick left on a task falls to the saved
    effort, not past it. A router (``auto``) takes no effort."""
    if model in router_model_ids(user_settings, org_id=org_id, user_id=user_id):
        return None
    return (
        _offered_effort(model, picked, org_id=org_id, user_id=user_id)
        or _offered_effort(model, _saved_planning_effort(user_settings, model), org_id=org_id, user_id=user_id)
    )


def _offered_effort(model: str, effort: str | None, *, org_id: str | None,
                    user_id: str | None) -> str | None:
    """``effort`` when ``model`` advertises it, else None so the pod keeps its default.

    Reads the org's cached model listing, the one the composer offered levels
    from. Without a listing the effort is kept; the pod falls back to its
    configured effort if the provider refuses it.
    """
    if not effort or not org_id or not user_id:
        return effort or None
    offered = advertised_levels(model, cached_org_model_catalog(org_id=org_id, user_id=user_id))
    if offered is None or effort in offered:
        return effort
    logger.warning("dropping the selected reasoning effort: model %s does not offer it", model)
    return None


#: Reasoning efforts from least to most, for picking a model's lowest.
_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
#: The least effort a fast call takes when its model offers it. "none" turns
#: reasoning off altogether on the families that offer it (GPT-5.x), and
#: "minimal" there loses instruction-following a grounded answer relies on
#: (citing only the numbered sources, delegating when they don't answer);
#: "low" keeps that and still starts in about a second.
_FAST_EFFORT_FLOOR = "low"


def lowest_offered_effort(model: str, user_settings, *, org_id: str | None, user_id: str | None,
                          current: str | None) -> str | None:
    """The least reasoning effort ``model`` advertises on MindsHub, but not
    below ``_FAST_EFFORT_FLOOR`` when it offers that or more, for a call
    that must start fast (the grounded direct answer): None for a router
    (``auto``) or a model that takes no effort, and ``current`` when the
    listing doesn't know the model, as ``_offered_effort`` keeps a pick it
    can't check. The listing is the org member's with ``org_id`` and
    ``user_id``, else the desktop's (``router_model_ids`` reads the same)."""
    from cowork.common.settings.user_settings import Provider, inference_api_key_str
    from cowork.services.providers import cached_minds_models

    if model in router_model_ids(user_settings, org_id=org_id, user_id=user_id):
        return None
    if org_id and user_id:
        listing = cached_org_model_catalog(org_id=org_id, user_id=user_id)
    else:
        key = inference_api_key_str(user_settings, Provider.MINDS_CLOUD)
        listing = cached_minds_models(user_settings.minds_url, api_key=key) if key else None
    offered = advertised_levels(model, listing)
    if offered is None:
        return current
    if not offered:
        return None
    known = [level for level in offered if level in _EFFORT_ORDER]
    if not known:
        return offered[0]
    floor = _EFFORT_ORDER.index(_FAST_EFFORT_FLOOR)
    above = [level for level in known if _EFFORT_ORDER.index(level) >= floor]
    return min(above or known, key=_EFFORT_ORDER.index)


#: A scope that takes longer than this is logged: every web turn waits on it.
_SLOW_SCOPE_MS = 1000


async def _scoped_browser_block(
    *, scope, conversation_id: str, turn_key: str, project_id: str | None, zdr_on: bool | None = None,
) -> dict | None:
    """The job's browser block, or None when the turn gets no browser.

    *zdr_on*: the handler's ZDR answer; None reads it with the turn key when the
    browser would ask Jev on MindsHub, which ZDR rules out.

    Wherever the web has a router, every turn's key is scoped with it before
    the job is queued, since the router turns a key it hasn't scoped away and
    takes only one scope per key. A turn with a browser is scoped to the
    task's session and the project's saved tabs, which also starts the
    person's browser, so it is likely up by the time the agent reaches for
    it. A turn without one (the person switched the browser off, or no person
    stands behind the turn) is scoped to no session, so code in the turn that
    holds its key can't scope it to a session of its own. A refused or failed
    scope leaves the turn without a browser rather than failing it, and logs
    ``browser_scope_failed``, or ``browser_scope_not_entitled`` at info for a
    person the browser isn't for. No alert reads either yet.
    """
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.units import run_on_unit_threads
    from cowork.services import browser, browser_contract

    router = browser.router_url()
    if not router or not turn_key:
        return None
    from cowork.services.mindshub_zdr import browser_zdr_on

    user_settings = await run_on_unit_threads(partial(get_user_settings, scope))
    if zdr_on is None:
        zdr_on = await browser_zdr_on(scope=scope, settings=user_settings, turn_key=turn_key)
    config = browser.turn_block(
        user_settings,
        user_id=scope.user_id, conversation_id=conversation_id, project_id=project_id, zdr_on=zdr_on,
    )
    started = time.monotonic()
    try:
        await browser.scope_turn(turn_key=turn_key, router=router, config=config)
    except browser.BrowserServiceError as exc:
        elapsed_ms = round((time.monotonic() - started) * 1000)
        if exc.detail.code == browser_contract.NOT_ENTITLED:
            # The router reads the person's entitlement on every scope, so an
            # organization that switched the browser off answers this on each
            # of its members' turns: expected, not a failure.
            logger.info(
                "[producer] the person may not use the browser; the turn runs without one",
                extra={"event": "browser_scope_not_entitled", "conversation_id": conversation_id,
                       "elapsed_ms": elapsed_ms},
            )
        else:
            logger.warning(
                "[producer] the browser router did not scope the turn; it runs without a browser",
                extra={"event": "browser_scope_failed", "conversation_id": conversation_id,
                       "status_code": exc.status, "reason": exc.detail.code, "with_browser": config is not None,
                       "elapsed_ms": elapsed_ms},
            )
        return None
    except Exception as exc:
        # A turn must not fail over the browser.
        logger.warning(
            "[producer] scoping the turn failed; it runs without a browser",
            extra={"event": "browser_scope_failed", "conversation_id": conversation_id,
                   "reason": type(exc).__name__, "with_browser": config is not None},
        )
        return None
    elapsed_ms = round((time.monotonic() - started) * 1000)
    if elapsed_ms > _SLOW_SCOPE_MS:
        logger.info(
            "[producer] the browser router took a while to scope the turn",
            extra={"event": "browser_scope_slow", "conversation_id": conversation_id, "elapsed_ms": elapsed_ms},
        )
    return config.to_dict() if config is not None else None


async def _admit_decisions_proxy(
    r, browser_block: dict | None, *, turn_key: str, turn_key_ttl_seconds: int, org_id: str | None,
    user_id: str | None, correlation_id: str,
) -> dict | None:
    """The browser block as the job carries it. One that names the decisions
    proxy (the organization's own decision model, through this server) needs
    the turn's key recorded first, which is how the proxy knows the key and
    its organization (cowork.services.decisions_proxy). If that fails the
    block goes without the proxy, and the pod's browser asks Jev on MindsHub
    rather than a proxy that would refuse its key."""
    if not browser_block or not browser_block.get("decisions_proxy"):
        return browser_block
    try:
        if not turn_key or not org_id or not user_id:
            raise ValueError("no turn key or identity to record")
        await decisions_proxy.admit(
            r, turn_key=turn_key, org_id=org_id, user_id=user_id, correlation_id=correlation_id,
            ttl_seconds=turn_key_ttl_seconds,
        )
    except Exception as exc:
        logger.warning(
            "[producer] could not record the turn for the decisions proxy; its browser asks Jev on MindsHub",
            extra={"event": "decisions_proxy_admit_failed", "correlation_id": correlation_id,
                   "error_type": type(exc).__name__},
        )
        return {k: v for k, v in browser_block.items() if k != "decisions_proxy"}
    return browser_block


async def revoke_turn_key_quietly(correlation_id: str) -> None:
    """Revoke the key the routing gate minted for a turn that never runs,
    logging rather than raising: a failed revoke leaves it to its own expiry."""
    await _revoke_turn_key_at_turn_end(correlation_id, TurnQueueSettings())


async def stream_remote_replies(*, conversation_id: str, org_id: str | None,
                                user_id: str | None, input_text: str,
                                model: str | None,
                                memory_writable: bool,
                                turn_id: int = 0,
                                history: list | None = None,
                                memory: dict | None = None,
                                skills: TurnSkills | None = None,
                                workspace: RemoteWorkspace | None = None,
                                correlation_id: str | None = None,
                                run_id: str | None = None,
                                llm: TurnLlm | None = None,
                                disabled: list[dict] | None = None,
                                started_at: str | None = None,
                                interactive: bool = False,
                                scheduled: bool = False,
                                tool_messages: bool = False,
                                connector_drafts: bool = False,
                                preview_checks: bool = False,
                                host_tools: list[dict] | None = None,
                                writable_artifacts: list[str] | None = None,
                                ui_locale: str | None = None,
                                brand: dict | None = None,
                                reasoning_effort: str | None = None,
                                memory_off: bool = False,
                                zdr: ZdrState | None = None,
                                note_zdr: Callable[[ZdrState], None] | None = None):
    """Mint, enqueue, then yield this turn's replies as (kind, data) tuples.

    Yields turn_delta / turn_step / turn_memory in arrival order and ends with
    exactly one terminal: turn_completed, or turn_failed (classified with the
    same (code, message) the caller streams and persists; synthesized locally
    when the worker goes quiet past the idle timeout).
    `correlation_id`/`llm` reuse a turn key the routing gate already minted
    (mint_turn_llm), with its prefix and the lifetime auth minted it for.
    `interactive` tells the pod it may ask `ask_user` questions (web UI turns;
    channel turns never).
    `tool_messages` tells the pod the client renders a tool's message to the
    user (the cowork UI does; channel turns never).
    `memory_writable` tells the pod whether this server applies the memory
    saves and removals it sends (cowork.handlers.responses.turn_memory_writable);
    with False its memory tools answer that memory is read-only. Required, so
    every caller decides it: a wrong False makes the pod refuse a save this
    server would apply, and a wrong True makes it report one that is dropped.
    `connector_drafts` asks for the pod's connector template tool. It reaches
    the job only with the deployment setting on, in org mode, for a turn with
    a user; the caller passes it only where a member sees and saves the card.
    `preview_checks` lets the pod's artifact editor ask the app's open
    preview whether an edit runs (ENG-4227, turnqueue/preview_checks.py).
    Only with `interactive`: the answer reaches the pod on the stdin an
    interactive turn keeps open. Channel turns never.
    `host_tools` are tools this server runs for the pod
    (turnqueue/host_tools.py), sent only with `interactive`: their answers
    reach the pod on the stdin an interactive turn keeps open, and only for
    a persistent workspace: the doc tools write into the project's folder from
    this server whatever the pod mounts, but without artifact.manage the
    caller may not change artifacts, and the turn end records nothing for a
    workspace that is not persistent. Channel turns never send them.
    `writable_artifacts` are the slugs of the project's artifacts the turn's
    user owns, newest first (artifact_writable). scratchpad-controller
    mounts them writable when it keeps the shared artifacts root read-only.
    Always sent, empty for a workspace that is not persistent: the
    controller reads a missing list as an empty one too.
    `ui_locale` is the app's language (cowork.common.ui_locale), which the
    pod's anton replies in when the user's message does not say; None for a
    turn with no request behind it.
    `brand` is the org's brand for the pod's artifact builders
    (cowork.services.org_branding.turn_brand, ENG-5738), its logo a data:
    URI; None without one. `_fit_request` sheds its logo before project
    memory when a request is over its cap.
    `workspace` is the project the turn runs in; None runs it in the org's
    default project with no project on the job.
    `skills` is the caller's visible skills, each with `always_on` set on the
    ones the pod puts in its prompt every turn
    (cowork.services.skills.build_turn_skills). Always sent, None as an empty
    block: the pod recalls only what the block names, and a request without
    one would let it fall back to a mounted org skills tree
    (cowork.handlers.responses.remote_turn_skills).
    `reasoning_effort` is the composer's pick for this turn; None takes the
    effort saved for the planning model while that model runs, else the
    pod's configured default.
    `memory_off` tells the controller this turn's settings say memory reads
    are off, so it mounts no global memory tier for the pod, on a new pod
    and on a reused one whose mount disagrees. A controller that predates
    this field drops it and keeps mounting the person's global tier, which
    anton reads straight off disk unaffected by whether `memory` above
    carries project slots: the controller change has to ship first, or a
    memory-off turn still gets the old global mount.
    `zdr` is the caller's ZDR state when the handler already has it; None reads it here.
    `note_zdr` is handed the state the turn ran with, for its push."""
    settings = TurnQueueSettings()
    scope = scope_for_identity(org_id=org_id, user_id=user_id)
    try:
        await require_product_permission(scope, "product.execute")
        workspace_mode = (
            "persistent" if await product_permissions.has_product_permission(scope, "artifact.manage")
            else "ephemeral"
        )
    except product_permissions.ProductPermissionUnavailable as exc:
        # Raised to every caller, a channel turn and a scheduled run among
        # them, so it is logged here, before any of them answers it.
        product_permissions.report_permission_unavailable(exc)
        raise
    r = get_redis()
    corr = correlation_id or _new_correlation_id()
    # A flag left by an earlier turn would cancel this one on its first line,
    # and its cause would turn this turn's own Stop into a stall.
    # A registry-owned run is already cancellable. Clearing its flag here
    # would erase a disconnect that arrived while dispatch prepared the job.
    if run_id is None:
        await r.delete(cancel_flag_key(corr), cancel_cause_key(corr))
    reply_stream = reply_stream_key(conversation_id)

    # No client-picked model → the deployment's resolved default (org mode: the
    # free-bucket model). Resolved here so the model reaching the pod is always
    # a valid minds alias, independent of any harness's built-in default.
    if not model:
        from cowork.common.settings.user_settings import get_user_settings
        from cowork.db.units import run_on_unit_threads

        model = (await run_on_unit_threads(partial(get_user_settings, scope))).resolved_planning_model

    # Independent network round trips (llm's turn-key mint, oauth's active-
    # connections list) — run concurrently rather than paying both latencies
    # in sequence on every turn's hot path. Skipped for llm when a turn key
    # was already minted upstream (the `llm` param), since there's nothing
    # to overlap with in that case.
    # An outage here happens before anything is queued. Reported as a
    # turn_failed so both callers stream permission_unavailable, not a generic error.
    try:
        from cowork.common.settings.user_settings import get_user_settings
        from cowork.db.units import run_on_unit_threads

        user_settings = await run_on_unit_threads(partial(get_user_settings, scope))
        reasoning_effort = _turn_effort(model, reasoning_effort, user_settings, org_id=org_id, user_id=user_id)
        workspace_id = getattr(user_settings, "hub_workspace_id", "") or None
        oauth_connections_coro = _oauth_block_and_connector_key(
            org_id=org_id, user_id=user_id, disabled=disabled, correlation_id=corr,
            settings=settings, workspace_id=workspace_id,
        )
        if llm is not None:
            llm_block, turn_key_id, key_ttl_seconds = llm
            oauth_connections, connector_key = await oauth_connections_coro
        else:
            # Both run to the end, so a connector key minted beside a failed
            # turn-key mint is known here and revoked rather than left live.
            zdr_blocked = turn_zdr_blocked(user_settings, org_id)
            llm_result, oauth_result = await asyncio.gather(
                mint_turn_llm(org_id=org_id, user_id=user_id, correlation_id=corr, settings=settings,
                              workspace_id=workspace_id, coding_model=turn_coding_model(user_settings, org_id, zdr_blocked),
                              zdr_blocked=zdr_blocked),
                oauth_connections_coro,
                return_exceptions=True,
            )
            if isinstance(oauth_result, BaseException):
                raise oauth_result
            oauth_connections, connector_key = oauth_result
            if isinstance(llm_result, BaseException):
                if connector_key:
                    await _revoke_turn_key_at_turn_end(corr, settings)
                raise llm_result
            llm_block, turn_key_id, key_ttl_seconds = llm_result
        # Independent auth round trips, run together so custom connections add
        # no turn start time. All run to the end; the datasource failure wins.
        datasource_result, custom_api_result, custom_mcp_result = await asyncio.gather(
            _mint_datasource_block(
                org_id=org_id,
                user_id=user_id,
                correlation_id=corr,
                turn_key_id=turn_key_id,
                disabled=disabled,
                settings=settings,
                scheduled=scheduled,
                conversation_id=conversation_id,
            ),
            _mint_custom_api_block(
                scope=scope, correlation_id=corr, turn_key_id=turn_key_id, disabled=disabled, settings=settings,
            ),
            _mint_custom_mcp_block(
                scope=scope, conversation_id=conversation_id, correlation_id=corr, turn_key_id=turn_key_id,
                disabled=disabled, settings=settings,
            ),
            return_exceptions=True,
        )
        for result in (datasource_result, custom_api_result, custom_mcp_result):
            if isinstance(result, BaseException):
                raise result
        datasource_block, custom_api_connections = datasource_result, custom_api_result
        custom_mcp_block = custom_mcp_result
    except product_permissions.ProductPermissionUnavailable as exc:
        product_permissions.report_permission_unavailable(exc)
        logger.warning(
            "[producer] turn setup unavailable conversation=%s correlation_id=%s", conversation_id, corr,
            exc_info=True,
        )
        yield "turn_failed", _setup_permission_failure()
        return

    # The user's image model, resolved against what the wallet can pay for, rides
    # on whichever block reaches the pod: Anton reads `llm["image_model"]` and,
    # without it, falls back to the catalog's default image model. None until the
    # cached catalog lists an image model (image_model_for_agent), so a MindsHub
    # that has not published its image models yet is not handed one it cannot
    # serve.
    image_model = getattr(user_settings, "image_model_for_agent", None)
    if image_model and "image_model" not in llm_block:
        llm_block = {**llm_block, "image_model": image_model}
    # The video model (ENG-6075), unless zero data retention
    # is known on: video models are not covered by it (_video_zdr_on).
    video_model = getattr(user_settings, "video_model_for_agent", None)
    if video_model and "video_model" not in llm_block and not _video_zdr_on(org_id):
        llm_block = {**llm_block, "video_model": video_model}
    # The audio models and the remembered voice (ENG-6108), the same way.
    audio_models = getattr(user_settings, "audio_models_for_agent", None)
    if audio_models and "audio_models" not in llm_block and not _video_zdr_on(org_id):
        llm_block = {**llm_block, "audio_models": dict(audio_models)}
        if user_settings.voiceover_voice is not None:
            llm_block["voiceover_voice"] = user_settings.voiceover_voice

    # anton fetches connector tokens with the connector key when the turn has
    # an MCP connection, else with the turn key llm_block already carries. The
    # connector key goes only here, never into llm_block or the scratchpad.
    # Org/cloud mode only: local-mode turns never reach this function.
    oauth_block = (
        {
            **oauth_connections,
            "connections": _oauth_connections_wire(oauth_connections.get("connections") or []),
            "turn_key": connector_key or llm_block.get("api_key", ""),
        }
        if oauth_connections
        else None
    )
    connectors_block = _connectors_block(
        oauth_connections, workspace.project_name if workspace is not None else None,
    )
    custom_api_block = (
        {"protocol_version": CUSTOM_API_PROTOCOL_VERSION, **custom_api_connections}
        if custom_api_connections
        else None
    )
    if custom_api_block:
        connectors_block = await _with_custom_usage_notes(connectors_block, scope, custom_api_block)
    browser_block = await _scoped_browser_block(
        scope=scope, conversation_id=conversation_id, turn_key=llm_block.get("api_key", ""),
        project_id=workspace.project_id if workspace is not None else None,
        zdr_on=None if zdr is None else zdr is not ZdrState.OFF,
    )
    browser_block = await _admit_decisions_proxy(
        r, browser_block, turn_key=llm_block.get("api_key", ""), turn_key_ttl_seconds=key_ttl_seconds,
        org_id=org_id, user_id=user_id, correlation_id=corr,
    )

    # Org-relative, never absolute. cowork-server sees the shared tree at
    # <root>/<org_id> while the pod mounts its own org's access point AT
    # <root>, so the two sit at different depths and an absolute path from
    # here is wrong inside the pod. Each side joins its own root.
    #
    # Personal/global memory is mounted read-only. Project memory is
    # outside the conversation-scoped workspace mount, so send only that tier on
    # the wire. Filtering here as well as in ResponsesHandler keeps a future
    # caller from accidentally serializing private global memory into the job.
    project_memory = memory.get("project") if isinstance(memory, dict) else None
    memory_block = (
        {"project": project_memory}
        if isinstance(project_memory, dict) and project_memory
        else None
    )
    workspace_rel_path = workspace.workspace_rel_path if workspace is not None else _DEFAULT_WORKSPACE_PATH
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.units import run_on_unit_threads

    # The organization's Jev opt-out and per-task limits, read here so every
    # remote turn carries them: web UI, scheduled and channel turns alike. Off
    # the loop: a turn with no settings snapshot, such as a channel turn, reads
    # them through a session of its own.
    turn_settings = await run_on_unit_threads(partial(get_user_settings, scope))
    jev_decisions = getattr(turn_settings, "jev_decisions_enabled", True) is not False
    jev_classify = getattr(turn_settings, "jev_classify_enabled", True) is not False
    # Under ZDR MindsHub refuses Jev and drops native web search, so the pod neither checks
    # completion nor classifies with Jev, and its scratchpad has no web_search(). Read even with Jev off.
    if zdr is None:
        from cowork.services.mindshub_zdr import zdr_state_for

        try:
            zdr = await zdr_state_for(scope=scope, settings=turn_settings, turn_key=llm_block.get("api_key", ""))
        except Exception:
            logger.warning("Could not read ZDR for the remote turn", exc_info=True)
            zdr = ZdrState.UNKNOWN
    if note_zdr is not None:
        note_zdr(zdr)
    # Unknown counts as on: it only skips Jev and the browser's MindsHub steps.
    zdr_on = zdr is not ZdrState.OFF
    jev_decisions = jev_decisions and not zdr_on
    jev_classify = jev_classify and not zdr_on
    # Chart blocks, inline artifacts and widgets (ENG-4684): the cowork UI
    # draws them, so on unless the agent setting turned them off (ENG-4904).
    inline_visuals = getattr(turn_settings, "inline_visuals", True) is not False
    # "Suggest next steps" (ENG-5349): on unless the agent setting turned it off.
    proactive_mode = getattr(turn_settings, "proactive_mode", True) is not False
    # With it on, what the person has done so far: one DB unit, plus the
    # connections this turn already listed. The plan needs the person's own
    # MindsHub token, which a queued turn does not hold, so it is left out.
    progress = await user_progress(
        scope, conversation_id,
        connectors_total=sum(_connection_count(block) for block in (
            oauth_connections, datasource_block, custom_api_connections, custom_mcp_block)),
    ) if proactive_mode else {}
    # A key shorter than the time-limited window comes from an auth that
    # refused that window (auth_keys._request_turn_key), so the turn runs
    # untimed: no "Keep going" ask the key couldn't outlive.
    time_limit = settings.time_limit_seconds if key_ttl_seconds >= settings.turn_key_lifetime_seconds else 0
    offer_connector_drafts = bool(
        connector_drafts and settings.connector_drafts_enabled and scope.org_mode and user_id
    )
    offered_host_tools = host_tools if host_tools and interactive and workspace_mode == "persistent" else None
    params = {"input": input_text, "workspace_path": workspace_rel_path.lstrip("/"),
              "workspace_mode": workspace_mode,
              "model": model, "history": history or [], "llm": llm_block,
              # Web UI turns only: the pod then registers ask_user and takes
              # answers on stdin, which /answer feeds through Redis.
              "interactive": interactive,
              # The runner owns this reporting tool. Only an actual scheduled
              # turn gets excluded labels. Its connector blocks stay filtered.
              **({"scheduled": True} if scheduled and not interactive else {}),
              **({"scheduled_excluded_connectors": [
                  {"engine": connection["engine"], "name": connection["name"]} for connection in disabled
              ]} if scheduled and disabled and not interactive else {}),
              # The cowork UI renders a tool's message to the user as an
              # agent message; without this the pod hands it to the agent.
              "tool_messages": tool_messages,
              # The pod teaches inline charts and widgets only with a JSON true;
              # an older pod ignores the key.
              "inline_visuals": inline_visuals,
              # An older pod ignores the key.
              "proactive_mode": proactive_mode,
              **({"user_progress": progress} if progress else {}),
              **({"connector_drafts": True} if offer_connector_drafts else {}),
              # The pod asks the app's preview to check its edits only when
              # this is a real true, and only an interactive turn keeps the
              # stdin its answer comes back on (scratchpad-controller#134
              # relays it; an older controller drops it and the pod never asks).
              **({"preview_checks": True} if preview_checks and interactive else {}),
              # Tools this server runs for the pod; their answers come back on stdin.
              **({"host_tools": host_tools} if offered_host_tools else {}),
              # The turn user's own artifacts (artifact_writable); the controller
              # mounts them writable when the shared root is read-only.
              "writable_artifacts": list(writable_artifacts or []) if workspace_mode == "persistent" else [],
              # False when the organization opted out of Jev: the pod's
              # completion check then never asks it. A controller that
              # predates the field drops it, and the pod keeps Jev on.
              "jev_decisions": jev_decisions,
              # False when the organization turned off labelling texts with
              # Jev: the pod's scratchpad then has no classify(). A controller
              # that predates the field drops it, and the pod keeps it on.
              "jev_classify": jev_classify,
              # False when ZDR is known on: the pod's scratchpad then has no web_search().
              # A controller that doesn't relay it yet, or an older pod, keeps the helper.
              "web_search": zdr is not ZdrState.ON,
              # COWORK_MULTI_FILE_ARTIFACTS (ENG-5509): the pod's anton may
              # build a page as a folder. Sent only while on; a controller
              # or pod that predates it drops it and builds single-file pages.
              **_multi_file_param(),
              # The app's language (ENG-4149), read by anton's TurnRequestV1.
              # Absent without one. scratchpad-controller relays it to the pod
              # (mindsdb/scratchpad-controller#124, which merges first).
              **({"ui_locale": ui_locale} if ui_locale else {}),
              # The org's brand (ENG-5738), read by anton's TurnRequestV1.
              # Absent without one. scratchpad-controller relays it to the
              # pod; a controller or pod that predates it drops it.
              **({"brand": brand} if brand else {}),
              # The hosts the turn's pages may load from, read by anton's
              # TurnRequestV1. A controller or pod that predates it drops it.
              "preview_policy": preview_policy(),
              **({"memory": memory_block} if memory_block else {}),
              # False when this server drops every memory save and removal
              # the turn sends: memory off, its mode "off", a comparison side
              # or an organization's channel turn. The pod's memory tools then
              # answer read-only. A controller or pod that predates the field
              # keeps memory writable, as before.
              "memory_writable": memory_writable,
              **({"memory_off": True} if memory_off else {}),
              # Only the skills the caller sees, and the pod's whole
              # recallable set, so always present, even empty.
              # Less any skill only dropped host tools wait for: it would unlock nothing.
              "skills": turn_skills_wire({slug: entry for slug, entry in (skills or {}).items()
                                          if slug not in _unlock_skills(host_tools) - _unlock_skills(offered_host_tools)}),
              # Absent entirely (not an empty dict) when there's nothing to
              # offer — see _mint_oauth_block's docstring for why.
              **({"oauth": oauth_block} if oauth_block else {}),
              # Agent-facing usage notes for this turn's connected engines; absent
              # entirely when none has notes.
              **({"connectors": connectors_block} if connectors_block else {}),
              **({"datasource": datasource_block} if datasource_block else {}),
              # The member's own verified custom API connections, by id, with
              # grants bound to this turn's key; never a field value.
              **({"custom_api": custom_api_block} if custom_api_block else {}),
              # The member's custom MCP servers with grants bound to this turn's
              # key and each switched-on definition as auth stored it; never a token.
              **({"custom_mcp": custom_mcp_block} if custom_mcp_block else {}),
              # Conversation creation time, ISO 8601. The pod is fresh every
              # turn and would otherwise stamp today's date into the system
              # prompt, changing the cached prefix at midnight.
              **({"started_at": started_at} if started_at else {}),
              # Already dropped above when the model does not offer it; the pod
              # applies the rest to the planning model only.
              **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
              # The browser router, the task's session and the project's
              # saved-tabs key, with no credential: the pod reaches the router
              # with the `llm` turn key, which _scoped_browser_block scoped to
              # this session and project. Absent when the turn has no browser.
              **({"browser": browser_block} if browser_block else {}),
              # The per-task limits (steps, auto-continues, tokens) this turn
              # runs under, and its time limit when one is set: anton asks at it
              # and ends with a summary, and the controller raises its backstop
              # above it. Without them the pod runs on anton's built-in defaults,
              # whatever the tenant set.
              "limits": {
                  **_limits_block(turn_settings),
                  **({"max_turn_seconds": time_limit} if time_limit else {}),
              },
              # Trace attribution for the pod (ENG-1459). The remote turn runs in
              # a scratchpad pod that has no cowork-server installed, so nothing
              # there can derive the surface, this server's version, or its
              # install channel — measured on prod, 0 of 68 cloud traces carried
              # any of them. Same helper the in-process path uses, so the two
              # cannot drift. Observability only; the pod must never act on it.
              "trace": _trace_block(user_id=user_id, org_id=org_id)}
    params = _fit_request(params, conversation_id)

    job = TurnJob(
        # An older controller rejects this operation instead of silently
        # ignoring workspace_mode and granting a writable persistent mount.
        op="anton_turn_v2",
        conversation_id=conversation_id,
        correlation_id=corr,
        reply_stream=reply_stream,
        organization_id=org_id,
        user_id=user_id,
        project_id=workspace.project_id if workspace is not None else None,
        params=params,
    )
    last_id = await enqueue_job(r=r, job=job, jobs_stream=settings.jobs_stream, turn_id=str(turn_id))
    # Any replica can now find this turn: its turn_id to open the buffer, its
    # correlation_id to cancel it, its org to authorize the caller. Recorded
    # here rather than after the first buffer record, because this generator
    # does not own the buffer; _shared_turn covers the gap between the two.
    # A turn with a run id was recorded by RunRegistry.start, which holds the
    # conversation's claim; one without is skipped while such a run holds it.
    if run_id is None:
        await record_channel_turn(
            conversation_id=conversation_id, turn_id=turn_id, correlation_id=corr,
            org_id=org_id, user_id=user_id, client=r,
        )

    authorized_workspace_mode = None
    idle_timeout = settings.reply_idle_timeout_seconds
    last_reply_at = time.monotonic()
    # The counter of the last reply applied. The controller numbers each
    # turn's replies, counting up by one, and a reply its retried XADD wrote
    # twice repeats a number.
    last_n: int | None = None
    # Set once a reply ends the turn: finished, failed or abandoned. A Stop
    # cancels this generator before any reply comes, and shows as the turn's
    # cancel flag instead (_stopped). A generator closed before either (the
    # client went away) leaves the turn running on the worker, and its key
    # with it.
    ended = False
    try:
        while True:
            resp = await xread_blocking(
                r=r, streams={reply_stream: last_id}, count=100, block_ms=REDIS_BLOCK_MS,
            )
            if not resp:
                # Unbounded, this loop spun forever whenever the worker was down:
                # only a terminal reply ends the turn, so the SSE response never
                # ended. Bound the wait and fail the turn.
                if idle_timeout > 0 and time.monotonic() - last_reply_at > idle_timeout:
                    code, message = remote_turn_error(UNRESPONSIVE_WORKER_ERROR)
                    logger.warning(
                        "Remote turn abandoned: no reply for %.0fs conversation=%s correlation_id=%s",
                        idle_timeout, conversation_id, corr,
                    )
                    ended = True
                    yield "turn_failed", {"error": UNRESPONSIVE_WORKER_ERROR,
                                          "code": code, "message": message}
                    return
                continue
            for _stream, entries in resp:
                for entry_id, fields in entries:
                    last_id = entry_id
                    if TurnReplyHeader.model_validate_json(fields["payload"]).correlation_id != corr:
                        # Skipped before its kind is validated: an earlier turn
                        # still finishing after Stop or the idle timeout can write
                        # a kind this build does not know, and that must not fail
                        # this turn. Deliberately does NOT refresh the idle clock:
                        # liveness means "this turn is progressing", and another
                        # turn's replies say nothing about ours.
                        continue
                    reply = TurnReply.model_validate_json(fields["payload"])
                    if reply.n is not None and last_n is not None:
                        numbers = {
                            "conversation_id": conversation_id, "request_id": corr,
                            "last_reply_n": last_n, "reply_n": reply.n,
                        }
                        if reply.n == last_n:
                            logger.warning(
                                "Dropped a repeated remote turn reply",
                                extra={"event": "remote_reply_repeat_dropped", **numbers},
                            )
                            continue
                        if reply.n < last_n:
                            # One run's publishes are serialized, so its numbers
                            # never go back: a second run of the job is replying.
                            logger.warning(
                                "A second run of a remote turn's job sent replies; the turn fails.",
                                extra={"event": "remote_reply_second_run", **numbers},
                            )
                            code, message = remote_turn_error(SECOND_RUN_ERROR)
                            ended = True
                            yield "turn_failed", {"error": SECOND_RUN_ERROR, "code": code, "message": message}
                            return
                        if reply.n > last_n + 1:
                            # Applied: the answer lacks only the reply that never
                            # reached the stream (a failover or an eviction lost it).
                            logger.warning(
                                "A remote turn reply skipped a number; a reply went missing.",
                                extra={"event": "remote_reply_gap", **numbers},
                            )
                    if reply.n is not None:
                        last_n = reply.n
                    last_reply_at = time.monotonic()
                    kind = reply.kind
                    data = reply.data or {}
                    if kind == "progress" and data.get("phase") == "workspace_authorized":
                        resolved_mode = data.get("workspace_mode")
                        if (
                            resolved_mode not in ("persistent", "ephemeral")
                            or (workspace_mode == "ephemeral" and resolved_mode != "ephemeral")
                            or (authorized_workspace_mode is not None and resolved_mode != authorized_workspace_mode)
                        ):
                            ended = True
                            yield "turn_failed", _workspace_permission_failure()
                            return
                        authorized_workspace_mode = resolved_mode
                        authorized = {"phase": "workspace_authorized", "workspace_mode": resolved_mode}
                        # An older controller sends no mount; the caller then
                        # assumes the root may have been writable.
                        if data.get("artifacts_mount") in ("ro", "rw"):
                            authorized["artifacts_mount"] = data["artifacts_mount"]
                        yield "progress", authorized
                        continue
                    if kind == "progress" and data.get("phase") == WORKER_ALIVE_PHASE:
                        # The caller decides whether the turn has been quiet long
                        # enough to show it; this loop only passes it on.
                        yield "progress", {"phase": WORKER_ALIVE_PHASE}
                        continue
                    if kind == "error" or (
                        (kind in _STREAMED_REPLY_KINDS or kind == "turn_completed")
                        and authorized_workspace_mode is None
                    ):
                        # Unsupported v2 operations and missing mount-policy
                        # acknowledgements are terminal, never a fallback turn.
                        ended = True
                        yield "turn_failed", _workspace_permission_failure()
                        return
                    if kind == "turn_failed":
                        if data.get("code") == "permission_unavailable":
                            ended = True
                            yield "turn_failed", _workspace_permission_failure()
                            return
                        # Classify once; the SSE frame and the persisted events
                        # log must carry the same (code, message), and the same
                        # reset_at. An older worker sends no reset_at, and its
                        # frame stays as it was.
                        # A newer worker names a spent budget's scope and period; kept for that code only.
                        budget_scope = clean_budget_scope(data.pop("budget_scope", None))
                        budget_period = clean_budget_period(data.pop("budget_period", None))
                        budget_model = clean_budget_model(data.pop("budget_model", None))
                        # ENG-4186: which plan window is spent, and which tier
                        # covers a model the plan does not. Each kept for its
                        # own code only, like the budget fields.
                        window = clean_plan_window(data.pop("window", None))
                        required_tier = clean_required_tier(data.pop("required_tier", None))
                        # "off" when balance use beyond the plan is off; inert until the worker sends it.
                        balance_use = clean_balance_use(data.pop("balance_use", None))
                        code, message = remote_turn_error(data.get("error"), budget_scope, budget_period, budget_model)
                        data = {**data, "code": code, "message": message}
                        reset_at = _remote_reset_at(code=code, value=data.pop("reset_at", None))
                        if reset_at is not None:
                            data["reset_at"] = reset_at
                        if code == BUDGET_EXCEEDED_CODE and budget_scope is not None:
                            data["budget_scope"] = budget_scope
                        if code == BUDGET_EXCEEDED_CODE and budget_period is not None:
                            data["budget_period"] = budget_period
                        if code == BUDGET_EXCEEDED_CODE and budget_model is not None:
                            data["budget_model"] = budget_model
                        if code == WINDOW_ALLOWANCE_EXHAUSTED_CODE and window is not None:
                            data["window"] = window
                        if code == MODEL_NOT_IN_TIER_CODE and required_tier is not None:
                            data["required_tier"] = required_tier
                        if code in BALANCE_USE_CODES and balance_use is not None:
                            data["balance_use"] = balance_use
                            data["message"] = balance_off_message(code, window, reset_at)
                        logger.warning(
                            "Remote turn failed conversation=%s correlation_id=%s error_type=%s error_code=%s",
                            conversation_id, corr, remote_error_label(error=data.get("error")), code,
                        )
                    if kind in ("turn_completed", "turn_failed"):
                        ended = True
                    if kind in _STREAMED_REPLY_KINDS or kind in ("turn_completed", "turn_failed"):
                        yield kind, data
                    if kind in ("turn_completed", "turn_failed"):
                        return
    finally:
        if llm_block.get("api_key") and (ended or await _stopped(r, corr)):
            await _revoke_turn_key_at_turn_end(corr, settings)
            if browser_block and browser_block.get("decisions_proxy"):
                await decisions_proxy.forget(r, correlation_id=corr)


async def _stopped(r, corr: str) -> bool:
    """Whether the turn was stopped. The cancel route writes the turn's cancel
    flag before it cancels this generator, and the worker stops the turn when
    it reads the flag, so the turn is over though no reply said so. A failed
    read leaves the key to its own expiry."""
    try:
        return bool(await r.exists(cancel_flag_key(corr)))
    except Exception as exc:
        logger.warning(
            "[producer] could not read the turn's cancel flag; its key lives to its expiry",
            extra={"event": "turn_key_revoke_failed", "correlation_id": corr, "error_type": type(exc).__name__},
        )
        return False


async def _revoke_turn_key_at_turn_end(corr: str, settings: TurnQueueSettings) -> None:
    """The turn key dies with its turn, so code that ran in the turn can't use
    it afterwards, at the browser router or anywhere else. Best effort: a
    failed revoke leaves the key to its own expiry, and the turn's answer is
    already out. With no internal auth configured, no key was minted here
    either (mint refuses without it), so there is nothing to revoke."""
    if not settings.auth_internal_base_url or not settings.auth_internal_secret:
        return
    try:
        await revoke_turn_key(instance_id=corr, settings=settings)
    except Exception as exc:
        logger.warning(
            "[producer] could not revoke the turn key at turn end; it lives to its expiry",
            extra={"event": "turn_key_revoke_failed", "correlation_id": corr, "error_type": type(exc).__name__},
        )


def _setup_permission_failure() -> dict:
    """The terminal payload for a turn whose key, connections or grants auth could not provide."""
    return {
        "error": "ProductPermissionUnavailable: turn setup could not be authorized",
        **product_permissions.ProductPermissionUnavailable().detail,
    }


def _workspace_permission_failure() -> dict:
    """Keep worker policy failures on the same unavailable contract as admission."""
    return {
        "error": "WorkspacePermissionUnavailable: worker storage authority could not be verified",
        **product_permissions.ProductPermissionUnavailable().detail,
    }
