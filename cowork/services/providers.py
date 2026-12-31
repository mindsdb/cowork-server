"""Provider service — testing, validation, and config-readiness checks."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import time
from collections import OrderedDict
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Optional, TypedDict
from urllib.parse import urlparse

import httpx
from pydantic import SecretStr

from cowork.app_secret import desktop_minds_api_origin
from cowork.build_info import supported_kwargs, surface
from cowork.coding.inference_trace import SURFACE_TAG_PREFIX
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import (
    AUDIO_ROLES,
    CATALOG_ROLE_NAMES,
    LIVE_VOICE_ROLE,
    IMAGE_ROLE,
    VIDEO_ROLE,
    default_minds_api_host,
)
from cowork.handlers.turn_errors import WORKSPACE_READ_ONLY_USER_MESSAGE, GatewayDenial, gateway_denial
from cowork.schemas.mindshub_usage import PLAN_TIERS, is_one_of
from cowork.services.connectors.egress import (
    EgressHostNotPublic,
    EgressHostUnresolved,
    EgressRefused,
    PublicAddressTransport,
)
from cowork.services.mindshub_client import sweep_cache

if TYPE_CHECKING:
    from cowork.common.settings.app_settings import OpenAICompatibleAPI
    from cowork.common.settings.user_settings import Provider, UserSettings

logger = logging.getLogger(__name__)

# Model used to probe MindsHub connectivity/auth (health test + onboarding
# validation). MUST be universally callable: MindsHub bills per model (a model
# the org's wallet can't pay for is denied), so probing a paid model would fail
# for an out-of-credits account even though the key is valid. mindshub_air is
# the free included model (drawn from the included allowance), so it resolves
# without depending on wallet balance — the probe then reflects reachability +
# key validity only, not billing availability. Probing a paid model here caused
# ENG-576 ("MindsHub failed its last test" / "Invalid API key" false-negatives).
MINDS_PROBE_MODEL = "mindshub_air"

# Marks a request as our own background call on the user's key, not activity
# they asked for, so the customer's Traces list hides it by default: the
# connectivity/health-check pings below. Read by mindshub_inference; it is
# our own header and means nothing to a non-Minds endpoint, so it is only ever
# sent to a Minds host.
MINDS_REQUEST_KIND_HEADER = "X-Minds-Request-Kind"
MINDS_REQUEST_KIND_PROBE = "probe"

# Langfuse tag on every MindsHub connectivity probe. The gateway files a call
# with no Langfuse headers as direct-API use, so without it a user who only
# opened Settings is counted as an API user. Tags alone make the gateway treat
# the call as first-party; no `harness` is claimed because no agent runs here,
# and no session or turn because a ping belongs to no conversation.
PROBE_TRACE_TAG = "provider-ping"


def _minds_probe_headers() -> dict[str, str]:
    """The probe marker plus the probe's Langfuse identity, for a MindsHub host only."""
    resolved_surface = surface()
    tags = [PROBE_TRACE_TAG]
    headers = {MINDS_REQUEST_KIND_HEADER: MINDS_REQUEST_KIND_PROBE}
    if resolved_surface:
        tags.append(f"{SURFACE_TAG_PREFIX}{resolved_surface}")
        headers["Langfuse-Metadata"] = json.dumps({"surface": resolved_surface}, separators=(",", ":"))
    headers["Langfuse-Tags"] = ",".join(tags)
    return headers


def minds_chat_base_url(minds_url: str) -> str:
    """Derive the OpenAI-compatible chat base URL from a raw minds_url.

    mdb.ai needs /api/v1, api.mindshub.ai needs /v1.  If the URL
    already ends with /v1, return it as-is.
    """
    base = minds_url.rstrip("/")
    if base.endswith("/v1"):
        return base
    host = (_url_host(base if "://" in base else f"//{base}") or "").rstrip(".")
    return f"{base}/api/v1" if host == "mdb.ai" or host.endswith(".mdb.ai") else f"{base}/v1"


def is_minds_host(url: str | None) -> bool:
    """True when `url` points at a MindsHub inference host.

    Used to decide whether a probe that omitted its model should fall back to
    MINDS_PROBE_MODEL rather than to a generic OpenAI default that MindsHub does
    not serve.

    Compares the parsed hostname, never a substring of the whole URL: a
    substring test matches `mindshub.ai.example.test` and a `?next=` parameter
    carrying our host, and the base URL here is partly user-supplied (the
    openai-compatible card's own field). Covers the prod host, the per-env
    `api.<env>.mindshub.ai` / `api-<ns>.dev.mindshub.ai` hosts, and the legacy
    `mdb.ai` host.

    A self-hosted gateway on some other hostname does not match, the same
    limitation `build_llm_client` documents where it states the MindsHub flavor
    outright instead of deriving it from the URL. The consequence here is only
    that such a caller keeps today's generic default.

    Matching the `mdb.ai` host chooses the model, not the path. The
    openai-compatible probe appends `/v1` generically and never applies
    minds_chat_base_url's `mdb.ai` -> `/api/v1` rule, so a bare `mdb.ai` base
    with no version segment is still probed at a path that host does not serve.
    """
    raw = (url or "").strip()
    if not raw:
        return False
    # A bare `api.mindshub.ai/v1` has no scheme, so urlparse would read the whole
    # thing as a path and find no hostname. Prefixing `//` makes it a netloc.
    #
    # The try is load-bearing, not defensive: `.hostname` raises ValueError on an
    # unbalanced `[` or `]`, this runs in validate_provider OUTSIDE
    # validate_openai_compatible's except, and base_url is free text off the
    # provider card. Without it, `baseUrl: "["` leaves the service layer and the
    # endpoint answers 500 where it used to answer ok:false. The TypeScript copy
    # guards the same case with try/catch around `new URL`.
    try:
        parsed = urlparse(raw if "//" in raw else f"//{raw}")
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    return host in ("mindshub.ai", "mdb.ai") or host.endswith((".mindshub.ai", ".mdb.ai"))


def _url_host(url: str) -> str | None:
    """The URL's hostname, or None when it has none or cannot be parsed.

    `.hostname` raises ValueError on an unbalanced `[` or `]`, the same case
    `is_minds_host` guards, and a stored provider URL is free text nothing
    validates.
    """
    try:
        return urlparse(url).hostname
    except ValueError:
        return None


# Prod publish host. The view host serves the publishing API (/upload, /list,
# /delete/{id}, /versions, /activate); prod's api host (api.mindshub.ai) does
# not. So prod, plus anything we can't map to a non-prod MindsHub env, falls
# back here.
PUBLISH_FAILSAFE_URL = "https://view.mindshub.ai"


def publish_url_for_desktop_origin(*, origin: str) -> str:
    if origin == "https://api.mindshub.ai":
        return PUBLISH_FAILSAFE_URL
    # Dev, staging and per-PR APIs serve the publish routes themselves.
    # A private deployment owns its publisher on this exact origin too.
    return origin


def desktop_publish_url() -> str | None:
    """The publisher for the desktop's launched API, or None on other servers."""
    origin = desktop_minds_api_origin()
    return publish_url_for_desktop_origin(origin=origin) if origin is not None else None


def matches_desktop_origin(*, url: str | None, origin: str) -> bool:
    """Whether a provider URL names the launched origin without embedded credentials."""
    launched = httpx.URL(origin)
    try:
        provider = httpx.URL(url or "")
    except httpx.InvalidURL:
        return False
    # HTTPX normalizes hosts and default ports. Callers append their own paths.
    return not provider.userinfo and (provider.scheme, provider.netloc) == (launched.scheme, launched.netloc)


def desktop_minds_credentials(*, settings: UserSettings) -> tuple[str, str] | None:
    """The launch origin and its credential for desktop comments and publishing."""
    from cowork.common.settings.user_settings import Provider, provider_api_key

    origin = desktop_minds_api_origin()
    if origin is None:
        return None

    key = settings.minds_api_key
    if matches_desktop_origin(url=settings.openai_base_url, origin=origin):
        key = provider_api_key(settings, Provider.OPENAI_COMPATIBLE) or key
    return origin, key.get_secret_value() if isinstance(key, SecretStr) else key or ""


# The former prod publish host. It serves the same API but is being retired
# for publishing, while saved settings may still name it.
LEGACY_PUBLISH_HOST = "4nton.ai"


def normalize_publish_url(publish_url: str | None) -> str | None:
    """`publish_url` with the retired 4nton.ai host replaced by the prod
    publish host; any other URL is returned unchanged."""
    try:
        host = (urlparse(publish_url or "").hostname or "").lower().rstrip(".")
    except ValueError:
        # `.hostname` raises on an unbalanced bracket; see `is_minds_host`.
        return publish_url
    return PUBLISH_FAILSAFE_URL if host == LEGACY_PUBLISH_HOST else publish_url


def publish_url_for_endpoint(endpoint_url: str | None) -> str:
    """Publish base URL for the MindsHub env the given endpoint points at.

    The publish API (root-mounted ``/upload``, ``/list``, ``/delete/{id}``) is
    served on the *non-prod* MindsHub api hosts, so a provider pointed at
    ``api.<env>.mindshub.ai`` (dev/staging) publishes to that same host. Prod
    (``api.mindshub.ai``) has no publish routes, and anything unrecognised
    (mdb.ai, a custom endpoint, empty) falls back to the prod publish host,
    ``view.mindshub.ai``. anton appends the route path; an explicit
    `publish_url` / `ANTON_PUBLISH_URL` overrides this.
    """
    host = (urlparse(endpoint_url or "").hostname or "").lower()
    if host.startswith("api.") and host.endswith(".mindshub.ai") and host != "api.mindshub.ai":
        return f"https://{host}"
    return PUBLISH_FAILSAFE_URL


def is_mindshub_publish_url(publish_url: str | None) -> bool:
    """True when `publish_url` is MindsHub's own publishing service.

    Only MindsHub's service can run a full-stack artifact. A service an operator
    points `ANTON_PUBLISH_URL` or the `publish_url` setting at, such as one a
    customer built from the publishing specification, stores static bundles
    only. Matches the hosts `publish_url_for_endpoint` can return (MindsHub
    hosts, via `is_minds_host`); a retired `4nton.ai` URL counts as the prod
    publish host it maps to.
    """
    return is_minds_host(normalize_publish_url(publish_url))


# Gemini speaks OpenAI-compatible at Google's endpoint — NOT api.openai.com.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


async def _current_runtime_minds_credential() -> str:
    """Return the desktop's current MindsHub credential for one LLM request.

    Providers built from a handed-over runtime credential must not fall back to
    the seed captured when the chat session was created. That seed can be an
    expired access token after the desktop refreshes or signs out.
    """
    credential = runtime_credential.get_inference_credential()
    if credential is None:
        raise _provider_auth_error(
            "The MindsHub credential for this organization is not available."
        )
    return credential


def _provider_auth_error(message: str) -> ConnectionError:
    """Anton's typed 401, or the bare ConnectionError an older anton maps to.

    Imported lazily so a version-skewed anton loses the typed discriminator
    rather than failing this module's import and taking the whole server's boot
    with it. `handlers/turn_errors.is_auth_error` reads both shapes.
    """
    try:
        from anton.core.llm.provider import ProviderAuthError

        return ProviderAuthError(message)
    except Exception:
        return ConnectionError(f"Invalid API key — {message}")


def provider_base_url(
    provider: str, *, openai_base_url: str = "", minds_url: str = ""
) -> str | None:
    """Single source of truth for a provider's inference base URL.

    Returns the base URL the OpenAIProvider should use, or ``None`` to let the
    SDK use its built-in default (direct Anthropic/OpenAI hosts).

    The crux: ``openai_base_url`` is a *shared* DB slot reused by the openai,
    gemini, and openai-compatible cards. Only **openai-compatible** legitimately
    needs a user-supplied base. If openai or gemini were allowed to read that
    shared slot, a value left behind by a prior provider setup (e.g. MindsHub
    writing ``https://api.mindshub.ai/v1``) would silently misroute the next
    provider's request — and its API key — to the wrong vendor. So each
    provider's base is derived deterministically here and never inherited:

      - anthropic / openai → ``None`` (SDK default host; never the shared slot)
      - gemini             → Google's OpenAI-compatible endpoint
      - minds-cloud        → derived from the dedicated ``minds_url`` slot
      - openai-compatible  → the shared slot (this is the one that owns it)

    openai-compatible with an *empty* base returns None, NOT api.openai.com:
    forcing a BYO endpoint's key onto OpenAI's host would leak that key to the
    wrong vendor. An empty openai-compatible base is a misconfiguration that
    config_status surfaces ("Set a base URL") rather than silently routing.
    """
    p = (provider or "").replace("_", "-")
    if p == "minds-cloud":
        return minds_chat_base_url(minds_url)
    if p == "gemini":
        return GEMINI_BASE_URL
    if p == "openai-compatible":
        return openai_base_url or None
    # anthropic, openai → SDK default; never inherit the shared openai_base_url.
    return None


# ── Live model listing ───────────────────────────────────────────────

# MindsHub exposes an OpenAI-compatible `/v1/models` route. We surface
# that list in the Settings model picker so cowork tracks whatever the
# router currently supports instead of a hand-maintained constant —
# app_settings.RECOMMENDED_MODELS["minds-cloud"] is intentionally empty,
# so this live list is the only source of minds-cloud model names. The
# deprecated MindsHub sentinel aliases are hidden from this route by design.
#
# Short-lived so a top-up (or running out) reaches the picker within seconds.
# Failures are cached too, so an undeployed route doesn't cost every load a fetch.
_MINDS_MODELS_TTL = 15.0        # successful MindsHub fetch (``mindshub=True``)
_CUSTOM_MODELS_TTL = 300.0      # successful fetch from a BYO custom endpoint
_MINDS_MODELS_FAIL_TTL = 30.0   # negative result (down / not deployed)
# For MindsHub, force_refresh retries a cached failure once it is this old, so a
# picker open during an outage can wait up to the fetch budget (_MINDS_MODELS_TIMEOUT_S).
_MINDS_MODELS_FORCED_RETRY_S = 5.0
# How long an expired success stays readable through `cached_minds_models`.
_MINDS_MODELS_RETAIN_S = 300.0
# Past this many entries the least recently used goes (org mode holds one per
# member). Sized well above the members one pod serves in the retain window.
_MINDS_MODELS_CACHE_MAX = 512
# Derived rather than restated, so raising a TTL cannot start dropping fresh entries.
_MINDS_MODELS_MAX_TTL_S = max(
    _MINDS_MODELS_TTL, _CUSTOM_MODELS_TTL, _MINDS_MODELS_FAIL_TTL, _MINDS_MODELS_RETAIN_S
)
# Hard TOTAL budget for one /v1/models fetch. httpx.Timeout is per-operation, so
# `follow_redirects` chains and trickled responses (each chunk under the per-op
# read timeout) can otherwise run far past it — minutes, unbounded. This fetch
# sits on the desktop boot path before the socket binds, so it must have a real
# ceiling; the outer asyncio.wait_for below enforces it.
_MINDS_MODELS_TIMEOUT_S = 6.0


class MindsModelListing(NamedTuple):
    """What one `/v1/models` fetch yields, keyed by model id where it's a map.

    A named tuple rather than a plain tuple because the picker needs six pieces
    of this, and positional unpacking of five same-typed dicts is a silent
    field-order bug waiting to happen in a stubbed test.

    ``ids`` is None on any failure, which is how the caller knows to keep the
    list it already has instead of emptying the picker. The maps are keyed by
    model id and are empty (never None) whenever the gateway doesn't publish that
    field — a plain OpenAI-compatible endpoint publishes none of
    ``labels``/``providers``/``families``.

    ``ids`` and ``enabled`` are the chat models only. The image models are in
    ``image_models``; the display maps (``labels``, ``providers``, ``families``,
    ``disabled_reasons``) describe both, keyed by id.
    """

    ids: Optional[list[str]]
    efforts: dict[str, dict]
    enabled: dict[str, bool]
    # MindsHub's human-readable `label` ("Claude Sonnet 5"). Display-only.
    labels: dict[str, str]
    # The provider serving the model ("anthropic", "fireworks", …), so the picker
    # can group the catalog into sections. Who serves it, not who trained it: one
    # serving provider fronts several vendors' models.
    providers: dict[str, str]
    # The moving alias each model belongs to, defaulted to the id itself.
    # ``families[id] == id`` means the version behind this alias moves, which is
    # what the picker tags "latest"; anything else names the moving alias this
    # row is a frozen version of.
    families: dict[str, str]
    # Agent role -> the model id the catalog declares as that role's default,
    # inverted from the per-row ``default_for`` list. Keyed by role rather than by
    # model id, unlike every other map here, because that is the question asked of
    # it: resolution wants "what starts the planning role", not "which roles does
    # this model lead". Empty whenever the gateway publishes no defaults, which
    # includes every gateway that predates the field and every plain
    # OpenAI-compatible endpoint.
    #
    # Required rather than defaulted, like every other field here. A NamedTuple
    # default is one object shared by every instance that omits it, which is the
    # hazard ``_empty_listing`` is a factory to avoid; a default would reintroduce
    # it for the sake of not touching three test fakes.
    role_defaults: dict[str, str]
    # Why a model the ``enabled`` map (or ``image_models``) marks false is
    # unavailable, in the gateway's own reason words: "model_restricted" (an
    # admin in the org restricted it), "wallet_empty",
    # "included_allowance_exhausted" or "budget_exceeded" (a spending budget
    # is spent). Keyed only by ids one of those marks false, so the maps cannot
    # disagree. Empty whenever the gateway publishes no reasons, which includes
    # every MindsHub that predates the field and every plain OpenAI-compatible
    # endpoint. Required for the same reason as ``role_defaults``.
    disabled_reasons: dict[str, str]
    # Every `kind: "image"` row, in the gateway's order -> whether the caller may
    # use it (True when the row publishes no `enabled`, as for chat). Dense, unlike
    # ``enabled``, so its keys are the image picker's list. Never in ``ids``: an
    # image model offered to a chat role errors every turn, and the chat roles'
    # first-enabled fallback must never land on one. Empty for every gateway that
    # predates `kind` and every plain OpenAI-compatible endpoint, which is right:
    # a row without `kind` is a chat model unless it is an embeddings one.
    # Required for the same reason as ``role_defaults``.
    image_models: dict[str, bool]
    # Model id -> the cheapest subscription tier whose included allowance
    # covers it ("free", "plus" or "pro"), from the row's `covered_by_tier`
    # (ENG-4186). Absent for a row that sends null or nothing, which includes
    # every MindsHub that predates the field. Display-only: it never decides
    # whether a model is usable; ``enabled`` and ``disabled_reasons`` do.
    # Required for the same reason as ``role_defaults``.
    covered_by_tier: dict[str, str]
    # The `kind: "router"` ids (MindsHub's `auto`), enabled or not, in the gateway's order.
    # Also in ``ids``/``enabled`` for every chat role; never a default or fallback.
    # An immutable default, so the shared-default hazard above does not apply.
    router_models: tuple[str, ...] = ()
    # False when the `?kind=router` fetch failed: the listing then says nothing about routers.
    routers_known: bool = True
    # Every `kind: "decision"` row (Jev, and Liquid's d1 models once the catalog
    # publishes them), in the gateway's order -> whether the caller may use it
    # (True when the row publishes no `enabled`). Never in ``ids``: a decisions
    # model can't chat. The decision-model picker's whole list, and what the
    # chosen ``decision_model`` is checked against (``jev_route.decision_model_for``).
    # Read-only and defaulted to an immutable empty map, so the shared-default
    # hazard above does not apply.
    decision_models: Mapping[str, bool] = MappingProxyType({})
    # Every `kind: "video"` row (ENG-6075), in the gateway's order -> whether the
    # caller may use it, like ``image_models``: the video picker's whole list and
    # what the video role resolves against, never in ``ids``. Read-only and
    # defaulted like ``decision_models``.
    video_models: Mapping[str, bool] = MappingProxyType({})
    # False when the optional `?kind=video` fetch failed: the listing then says
    # nothing about video models, and the stored map is kept.
    videos_known: bool = True
    # Every `kind: "audio"` row (ENG-6108: music, sound effects, voice-over),
    # kept like ``video_models``, with its own optional fetch.
    audio_models: Mapping[str, bool] = MappingProxyType({})
    audios_known: bool = True
    # Which audio roles each audio model serves (ENG-6108): its row's `roles`,
    # plus any it is the default for, so Settings can list the music models alone.
    audio_roles: Mapping[str, tuple[str, ...]] = MappingProxyType({})


def _empty_listing() -> MindsModelListing:
    """The "we got nothing" listing: ``ids`` None, every map empty.

    One place to build it, so the failure paths don't each repeat the literals
    that have to agree. A factory rather than a shared constant because a
    failure is also cached, per base URL: handing every entry the same dict
    objects means one in-place write downstream would corrupt the cached failure
    of every gateway at once. Nothing mutates them today.
    """
    return MindsModelListing(None, {}, {}, {}, {}, {}, {}, {}, {}, {})


# The `kind` a `/v1/models` row carries for an image-generation model.
_IMAGE_KIND = "image"
# And for a video-generation model (ENG-6075).
_VIDEO_KIND = "video"
# And for an audio model (ENG-6108).
_AUDIO_KIND = "audio"
# The roles each generating kind's rows may claim, and only those rows; a chat
# row claims the chat roles.
_KIND_ROLES = {_IMAGE_KIND: {IMAGE_ROLE}, _VIDEO_KIND: {VIDEO_ROLE}, _AUDIO_KIND: {*AUDIO_ROLES, LIVE_VOICE_ROLE}}
_GENERATING_ROLES = set().union(*_KIND_ROLES.values())
# The `kind` of a decisions model (Jev, d1), asked at /v1/decisions, never for chat.
DECISION_KIND = "decision"
# The `kind` of a smart router (`auto`), which picks a model per request.
ROUTER_KIND = "router"
# The router fetch's own budget, inside the listing's, so a slow one costs only the routers.
_ROUTER_MODELS_TIMEOUT_S = 4.0
# How long the listing waits for the router fetch once the chat and image fetches are done.
_ROUTER_MODELS_GRACE_S = 0.5
# Label and provider of each router a router fetch last named, so a carried one still shows "Auto".
_router_display: dict[str, dict[str, str]] = {}


def router_display(model_id: str) -> dict[str, str]:
    """The ``label`` and ``provider`` a router fetch last gave ``model_id``, or {}."""
    return _router_display.get(model_id, {})

# The listing's ``disabled_reason`` for a model an admin's model rule restricts
# for the caller. Unlike the billing reasons, it is true for the caller alone
# (see ``persist_org_model_availability``).
MODEL_RESTRICTED_REASON = "model_restricted"
# The reason for a model zero data retention rules out for the whole org.
ZDR_RESTRICTED_REASON = "zdr_restricted"


class _ListingCacheKey(NamedTuple):
    """Whose ``/v1/models`` answer one ``_minds_models_cache`` entry holds."""

    base_url: str
    # The org id for an org-scoped catalog (the `enabled` map is
    # wallet-specific), None for a single-user/BYOK fetch.
    tenant_key: str | None
    # The caller's user id when the gateway answers per caller, None when the
    # answer depends on the credential alone. The org catalog is per caller:
    # auth resolves each row's `enabled` and `disabled_reason` from the model
    # rules for the caller's org, workspace and team, so two members of one org
    # can get different rows. The user id rather than the bearer, because the
    # bearer rotates and every rotation would add an entry.
    user_id: str | None
    # The credential the listing was fetched with, when no tenant scopes the
    # entry, else None. A desktop install has no tenant and no user id, so
    # without it an account switch in the running process is served the
    # previous account's rows (its Restricted and Needs-credits locks) for the
    # TTL, and recommended_models persists them. Held as a SecretStr, which
    # compares and hashes by value but prints as asterisks, so a repr or log of
    # the key never shows it. Nothing is derived from it: the key is the same
    # value the settings object already holds in memory.
    credential: SecretStr | None
    # A fetch that did not ask for `?kind=image` (not MindsHub): its listing has no
    # image models, so a MindsHub read must never be served it.
    chat_only: bool = False


def _listing_cache_key(
    *, base_url: str, api_key: str, tenant_key: str | None, user_id: str | None, chat_only: bool = False
) -> _ListingCacheKey:
    """The entry a fetch writes and a cached read looks up, built in one place."""
    credential = SecretStr(api_key) if tenant_key is None else None
    return _ListingCacheKey(base_url, tenant_key, user_id, credential, chat_only)


# LRU order; entries are (stored_at, listing), (failed_at, empty), or after a failure
# that kept the last success, (stored_at, last_success, failed_at).
_minds_models_cache: OrderedDict[_ListingCacheKey, tuple] = OrderedDict()


def _failed_at(entry: tuple) -> float | None:
    """When this entry's latest fetch failed, or None if it succeeded."""
    if len(entry) > 2:
        return entry[2]
    return None if entry[1].ids else entry[0]


def _store_listing(key: _ListingCacheKey, listing: MindsModelListing) -> None:
    """Cache ``listing`` under ``key``: expired entries go first, then any past the cap.

    Swept on write, the one place the cache grows, with the MindsHub client's
    ``sweep_cache``. A departed caller's entry is never read or
    overwritten again, so nothing else would drop it.
    """
    _store_entry(key, (time.monotonic(), listing))


def _latest_stamp(entry: tuple) -> float:
    """An entry's most recent write, so a late failure isn't swept with its old success."""
    return max(entry[0], entry[2]) if len(entry) > 2 else entry[0]


def _store_failure(key: _ListingCacheKey) -> None:
    """Record a failed fetch, keeping a retained success readable by ``cached_minds_models``."""
    now = time.monotonic()
    prior = _minds_models_cache.get(key)
    if prior and prior[1].ids and now - prior[0] < _MINDS_MODELS_RETAIN_S:
        _store_entry(key, (prior[0], prior[1], now))
    else:
        _store_entry(key, (now, _empty_listing()))


def _store_entry(key: _ListingCacheKey, entry: tuple) -> None:
    sweep_cache(_minds_models_cache, max_ttl_s=_MINDS_MODELS_MAX_TTL_S, stamp=_latest_stamp)
    _minds_models_cache[key] = entry
    _minds_models_cache.move_to_end(key)
    while len(_minds_models_cache) > _MINDS_MODELS_CACHE_MAX:
        _minds_models_cache.popitem(last=False)


# Substrings that identify an embeddings model by id, used only for endpoints
# that don't flag one. OpenAI's /v1/models has no field for it, so a BYO
# openai-compatible endpoint (or OpenAI itself) lists `text-embedding-3-small`
# indistinguishably from a chat model. Kept to the "embedding"/"embed" word
# rather than family names (bge, gte, e5) so a chat model is never dropped by a
# coincidence; a family-named embeddings model just stays in the list, which is
# the pre-existing behavior.
_EMBEDDING_ID_HINTS = ("text-embedding", "embedding-", "-embedding", "-embed-", "embed-")


def _is_embedding_row(row: dict, model_id: str) -> bool:
    """Whether a /v1/models row is an embeddings model rather than a chat one.

    MindsHub marks these explicitly with `"embedding": true`, and that flag is
    authoritative in both directions — an endpoint that says false is believed.
    Only when the field is absent entirely does the id get inspected.
    """
    if "embedding" in row:
        return bool(row.get("embedding"))
    lowered = model_id.lower()
    return any(hint in lowered for hint in _EMBEDDING_ID_HINTS)


def cached_minds_model_label(model_id: str) -> str | None:
    """The catalog label for ``model_id`` from a cached MindsHub ``/v1/models`` listing, or None.

    Labels are catalog-wide, so any MindsHub caller's listing answers. Only entries fetched from the
    operator's MindsHub URL count, so a user's custom endpoint can never rename a MindsHub model.
    """
    try:
        trusted_base = minds_chat_base_url(_org_catalog_url())
        entries = list(_minds_models_cache.items())
    except Exception:
        return None
    for key, entry in reversed(entries):
        if getattr(key, "chat_only", True) or getattr(key, "base_url", None) != trusted_base:
            continue
        listing = entry[1] if len(entry) > 1 else None
        label = getattr(listing, "labels", {}).get(model_id) if listing is not None else None
        if label:
            return label
    return None


def budget_model_label(model: str) -> str:
    """The catalog label for a budget's model alias, or the alias when the catalog has none."""
    return cached_minds_model_label(model) or model


def cached_minds_models(
    minds_url: str,
    tenant_key: str | None = None,
    *,
    user_id: str | None = None,
    api_key: str = "",
) -> MindsModelListing | None:
    """The last successful ``/v1/models`` listing for this gateway, even past its TTL.

    A synchronous read for callers that cannot await the fetch (the coding
    endpoints run in a threadpool) and need only what the gateway advertises per
    model, which changes on the gateway's release cadence rather than the cache
    TTL's. None until a fetch has succeeded; a later failure keeps the last success
    readable (``_store_failure``). An expired entry is read
    until a sweep drops it, so it may be older than the retain window. ``tenant_key``,
    ``user_id`` and ``api_key`` pick the entry the same way they do in
    ``fetch_minds_models``: with no ``tenant_key``, the entry is the one fetched
    with this ``api_key``.

    Not a use for the least-recently-used order: this runs in a threadpool, and
    reordering the cache from there would race the event loop's writes.
    """
    if not minds_url:
        return None
    cached = _minds_models_cache.get(
        _listing_cache_key(
            base_url=minds_chat_base_url(minds_url),
            api_key=api_key,
            tenant_key=tenant_key,
            user_id=user_id,
        )
    )
    if not cached or not cached[1].ids:
        return None
    return cached[1]


async def fetch_minds_models(
    minds_url: str,
    api_key: str,
    *,
    force_refresh: bool = False,
    mindshub: bool = False,
    tenant_key: str | None = None,
    user_id: str | None = None,
) -> MindsModelListing:
    """Fetch supported models from MindsHub's OpenAI-compatible `/v1/models`.

    Returns a :class:`MindsModelListing`. ``ids`` is the model-id list (or None
    on any failure, where ``recommended_models`` lists the stored availability
    maps instead), ``efforts`` maps
    a model id to ``{"efforts": [...], "default": "..."}`` for every model that
    advertises ``reasoning_efforts``, ``enabled`` maps a model id to its
    ``enabled`` flag, ``labels`` maps a model id to MindsHub's human-readable
    ``label`` string, and ``providers``/``families`` carry the picker's grouping
    metadata: the provider serving the model, and which moving alias it belongs
    to. MindsHub marks a model the org's wallet can't currently pay for / whose
    free allowance is spent as ``"enabled": false`` so the picker can show it as
    locked with an "add credits" affordance; a model missing from ``enabled`` is
    treated as available. It also marks a model an admin in the org restricted
    as ``"enabled": false``, and ``disabled_reasons`` carries the row's
    ``disabled_reason`` so the picker can tell that lock from a billing one.
    ``labels`` is purely a display aid for the picker — the
    model id remains the value used everywhere else (selection, storage,
    resolution); a model missing from ``labels`` falls back to the client's
    id-derived label. Embedding and decision models are dropped entirely — they
    share this listing but cannot serve planning/coding roles. Image models
    cannot either, so they are kept out of ``ids``/``enabled`` and listed in
    ``image_models`` instead.

    ``force_refresh`` skips a cached success. ``mindshub`` (MindsHub callers only) uses the
    short success TTL and lets force_refresh retry a failure older than 5s.

    ``tenant_key`` and ``user_id`` scope the cache entry (see
    ``_ListingCacheKey``): pass the org id for an org-scoped catalog, and the
    caller's user id too when the gateway answers per caller. With no
    ``tenant_key`` the entry is scoped by ``api_key`` itself, held as a ``SecretStr``.

    Never raises and never runs longer than ``_MINDS_MODELS_TIMEOUT_S`` — a
    slow/degraded gateway (hang, redirect loop, trickled body) returns an empty
    listing that is negatively cached, so callers on the boot path can't hang.
    Each fetch that fails logs one ``model_listing_fetch_failed`` line, at
    WARNING for MindsHub; a read of the cached failure logs nothing. For
    MindsHub, a readable answer that lists no chat model counts as a failure.
    """
    if not minds_url or not api_key:
        return _empty_listing()
    base = minds_chat_base_url(minds_url)
    cache_key = _listing_cache_key(
        base_url=base, api_key=api_key, tenant_key=tenant_key, user_id=user_id, chat_only=not mindshub
    )

    now = time.monotonic()
    cached = _minds_models_cache.get(cache_key)
    if cached:
        failed_at = _failed_at(cached)
        if failed_at is not None:
            retry = force_refresh and mindshub
            window = _MINDS_MODELS_FORCED_RETRY_S if retry else _MINDS_MODELS_FAIL_TTL
            if now - failed_at < window:
                _minds_models_cache.move_to_end(cache_key)
                return _empty_listing()
        elif not force_refresh and now - cached[0] < (
            _MINDS_MODELS_TTL if mindshub else _CUSTOM_MODELS_TTL
        ):
            _minds_models_cache.move_to_end(cache_key)
            return cached[1]

    def _remember(val: MindsModelListing) -> MindsModelListing:
        if val.ids:
            _store_listing(cache_key, val)
        else:
            _store_failure(cache_key)
        return val

    async def _fetch(query: str = "") -> httpx.Response:
        # `max_redirects` low (not the httpx default of 20) so a same-origin
        # redirect loop can't multiply the per-op timeout into a long stall;
        # the endpoint is hit directly at `/models/` so no real redirect is
        # expected. The outer wait_for is the true ceiling.
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(_MINDS_MODELS_TIMEOUT_S),
            follow_redirects=True,
            max_redirects=2,
        ) as client:
            # Trailing slash is required: the MindsHub router serves the
            # listing at `/models/` and a recent minds-inference release
            # stopped cleanly redirecting the slashless `/models`, which
            # left this fetch empty and emptied the model picker. Hitting
            # `/models/` directly is what the other frameworks' shared
            # model-catalog helper already does.
            return await client.get(
                f"{base}/models/{query}",
                headers={"Authorization": f"Bearer {api_key}"},
            )

    def _rows(r: httpx.Response) -> Optional[list]:
        # OpenAI shape: {"object": "list", "data": [{"id": "...", ...}]}.
        # Accept a bare list too, defensively. Each row may carry the non-standard
        # extension fields `reasoning_efforts` (list), `default_reasoning_effort`
        # (str), `enabled` (bool), and `label` / `provider` / `family` (str) —
        # OpenAI clients ignore unknown keys; we surface them for the picker.
        # A body that is not JSON is an unexpected body, not a request error.
        # json.JSONDecodeError and UnicodeDecodeError are both ValueErrors.
        try:
            data = r.json()
        except ValueError:
            return None
        rows = data.get("data") if isinstance(data, dict) else data
        return rows if isinstance(rows, list) else None

    def _failed(
        *,
        reason: str,
        status_code: int | None = None,
        error_type: str | None = None,
        listing: MindsModelListing | None = None,
    ) -> MindsModelListing:
        """Log a fetch that listed no chat model, then cache it as a failure.

        Only a fetch that went out reaches here; a cached failure returns above
        without one. WARNING for MindsHub, whose failure sends a signed-in
        user's picker to the stored catalog (``recommended_models``), or to an
        empty list when nothing is stored. DEBUG for a custom endpoint, where a
        server that lists no models is expected and the picker takes a typed
        model id instead. The host alone: ``minds_url`` can carry credentials,
        and the token is never logged.

        ``listing`` is what a readable answer with no chat model still carries,
        such as its image models and role defaults, and this caller gets it
        back. Every other failure answers the empty listing.
        """
        logger.log(
            logging.WARNING if mindshub else logging.DEBUG,
            "Model listing fetch failed",
            extra={
                "event": "model_listing_fetch_failed",
                "operation": "fetch_minds_models",
                "reason": reason,
                "status_code": status_code,
                "error_type": error_type,
                "duration_ms": round((time.monotonic() - started) * 1000),
                "host": _url_host(base),
            },
        )
        return _remember(listing if listing is not None else _empty_listing())

    # Why the router fetch failed, logged only once the listing itself succeeded,
    # so a failed listing still logs one line.
    router_failure: dict | None = None

    def _router_failed(*, reason: str, status_code: int | None = None, error_type: str | None = None) -> None:
        nonlocal router_failure
        router_failure = {"reason": reason, "status_code": status_code, "error_type": error_type}

    async def _router_rows() -> list | None:
        # Optional: a failure leaves routers unknown (None) rather than failing the listing.
        try:
            r = await asyncio.wait_for(_fetch(f"?kind={ROUTER_KIND}"), _ROUTER_MODELS_TIMEOUT_S)
        except Exception as exc:
            _router_failed(reason="request_error", error_type=type(exc).__name__)
            return None
        if r.status_code >= 400:
            _router_failed(reason="http_error", status_code=r.status_code)
            return None
        rows = _rows(r)
        if rows is None:
            _router_failed(reason="unexpected_body")
        return rows

    async def _optional_rows(kind: str) -> list | None:
        # Optional, like the routers: a MindsHub without the video (ENG-6075)
        # or audio (ENG-6108) API leaves those models unknown rather than
        # failing the listing.
        try:
            r = await _fetch(f"?kind={kind}")
        except Exception:
            return None
        return _rows(r) if r.status_code < 400 else None

    # MindsHub lists image models only when asked for with `?kind=image`, so a
    # chat picker that predates `kind` never offers one. One listing: either half failing fails it.
    started = time.monotonic()
    fetches = [_fetch()] + ([_fetch(f"?kind={_IMAGE_KIND}")] if mindshub else [])
    router_fetch = asyncio.ensure_future(_router_rows()) if mindshub else None
    video_fetch = asyncio.ensure_future(_optional_rows(_VIDEO_KIND)) if mindshub else None
    audio_fetch = asyncio.ensure_future(_optional_rows(_AUDIO_KIND)) if mindshub else None
    router_rows: list | None = None
    video_rows: list | None = None
    audio_rows: list | None = None
    try:
        # Hard TOTAL budget: httpx.Timeout is per-operation, so it alone does
        # not bound a redirect chain or a trickled response. asyncio.wait_for
        # cancels the whole fetch at the ceiling and the TimeoutError falls
        # through to the negative-cache path below.
        # return_exceptions: one request failing must not leave the other's error unretrieved.
        responses = await asyncio.wait_for(asyncio.gather(*fetches, return_exceptions=True), _MINDS_MODELS_TIMEOUT_S)
        for response in responses:
            if isinstance(response, BaseException):
                raise response
        # An error status is checked before any body is read, so its log names
        # the status rather than the unreadable body of a non-JSON error page.
        rejected = next((r.status_code for r in responses if r.status_code >= 400), None)
        parsed = [] if rejected is not None else [_rows(r) for r in responses]
        if router_fetch is not None and rejected is None and all(part is not None for part in parsed):
            # Wait as long again as the chat fetch took (at least the grace), within
            # the router fetch's own budget, so a router endpoint slower than chat still lands.
            elapsed = time.monotonic() - started
            grace = min(max(_ROUTER_MODELS_GRACE_S, elapsed), max(0.0, _ROUTER_MODELS_TIMEOUT_S - elapsed))
            await asyncio.wait({router_fetch}, timeout=grace)
            if router_fetch.done():
                router_rows = router_fetch.result()
            else:
                _router_failed(reason="timeout", error_type="TimeoutError")
        if video_fetch is not None and audio_fetch is not None and rejected is None and all(
            part is not None for part in parsed
        ):
            # Ran beside the others, with the routers' grace: one not answered by
            # then leaves its models unknown (the stored map stands).
            elapsed = time.monotonic() - started
            grace = min(max(_ROUTER_MODELS_GRACE_S, elapsed), max(0.0, _ROUTER_MODELS_TIMEOUT_S - elapsed))
            await asyncio.wait({video_fetch, audio_fetch}, timeout=grace)
            if video_fetch.done():
                video_rows = video_fetch.result()
            if audio_fetch.done():
                audio_rows = audio_fetch.result()
    except Exception as exc:
        return _failed(reason="request_error", error_type=type(exc).__name__)
    finally:
        # Also on CancelledError, so the router and video fetches never outlive the request.
        for optional in (router_fetch, video_fetch, audio_fetch):
            if optional is not None and not optional.done():
                optional.cancel()
    if rejected is not None:
        return _failed(reason="http_error", status_code=rejected)
    if any(part is None for part in parsed):
        return _failed(reason="unexpected_body")
    rows = parsed[0]
    if mindshub:
        # Only the image rows: a gateway that ignores `kind` answers with its whole listing.
        listed = {str(row.get("id")).strip() for row in rows if isinstance(row, dict)}
        rows = rows + [
            row for row in parsed[1]
            if isinstance(row, dict) and row.get("kind") == _IMAGE_KIND and str(row.get("id")).strip() not in listed
        ]
        listed |= {str(row.get("id")).strip() for row in rows if isinstance(row, dict)}
        rows = rows + [
            row for row in router_rows or ()
            if isinstance(row, dict) and row.get("kind") == ROUTER_KIND and str(row.get("id")).strip() not in listed
        ]
        listed |= {str(row.get("id")).strip() for row in rows if isinstance(row, dict)}
        for kind, kind_rows in ((_VIDEO_KIND, video_rows), (_AUDIO_KIND, audio_rows)):
            kept = [
                row for row in kind_rows or ()
                if isinstance(row, dict) and row.get("kind") == kind and str(row.get("id")).strip() not in listed
            ]
            listed |= {str(row.get("id")).strip() for row in kept}
            rows = rows + kept
    ids: list[str] = []
    efforts: dict[str, dict] = {}
    enabled: dict[str, bool] = {}
    labels: dict[str, str] = {}
    providers: dict[str, str] = {}
    families: dict[str, str] = {}
    role_defaults: dict[str, str] = {}
    disabled_reasons: dict[str, str] = {}
    image_models: dict[str, bool] = {}
    video_models: dict[str, bool] = {}
    audio_models: dict[str, bool] = {}
    audio_roles: dict[str, tuple[str, ...]] = {}
    decision_models: dict[str, bool] = {}
    covered_by_tier: dict[str, str] = {}
    router_models: list[str] = []

    def _text(row: dict, key: str) -> Optional[str]:
        """A non-empty string field, or None. Anything else is treated as absent.

        The picker degrades cleanly on a missing field (no grouping) but not on a
        present-but-junk one, so a null / number / blank from an unexpected
        gateway is read as "didn't publish it" rather than becoming a section
        heading called "42".
        """
        value = row.get(key)
        if not isinstance(value, str):
            return None
        return value.strip() or None

    for row in rows:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        model_id = str(row.get("id")).strip()
        if not model_id:
            continue
        # Embedding, decision and voice models share this listing but aren't
        # chat/completion models — chosen for planning/coding roles they'd error
        # every turn. Only chat rows are kept (a row with no kind, from an older
        # gateway, counts as chat). Filtered here, the single place every row is
        # parsed, so neither the picker nor default-resolution ever sees them.
        # Image models stay out of the chat ids too, but are recorded in
        # `image_models`: the image picker lists them and the image role resolves
        # against them.
        kind = row.get("kind")
        if kind == DECISION_KIND:
            # Decisions models are recorded apart (`decision_models`), with their
            # label for the picker, and never reach a chat role.
            decision_models[model_id] = bool(row.get("enabled")) if "enabled" in row else True
            if label := _text(row, "label"):
                labels[model_id] = label
            continue
        is_image = kind == _IMAGE_KIND
        is_video = kind == _VIDEO_KIND
        is_audio = kind == _AUDIO_KIND
        # A locked router is parsed like any locked row; the picker hides it (recommended_models).
        is_router = kind == ROUTER_KIND
        if is_router and model_id in ids:
            continue
        if (kind and kind not in ("chat", _IMAGE_KIND, _VIDEO_KIND, _AUDIO_KIND, ROUTER_KIND)) or _is_embedding_row(row, model_id):
            continue
        if is_router:
            router_models.append(model_id)
        # A model the org's wallet can't currently pay for (or whose free
        # allowance is spent, or that an admin restricted) is listed with
        # enabled=false so the picker can show it as locked. Missing → available.
        if is_image:
            image_models[model_id] = bool(row.get("enabled")) if "enabled" in row else True
        elif is_video:
            video_models[model_id] = bool(row.get("enabled")) if "enabled" in row else True
        elif is_audio:
            audio_models[model_id] = bool(row.get("enabled")) if "enabled" in row else True
            claimed = [*(row.get("roles") or ()), *(row.get("default_for") or ())]
            audio_roles[model_id] = tuple(dict.fromkeys(
                role for role in claimed if isinstance(role, str) and role in _KIND_ROLES[_AUDIO_KIND]
            ))
        else:
            ids.append(model_id)
            if "enabled" in row:
                enabled[model_id] = bool(row.get("enabled"))
        # Why it is locked, when the gateway says: an admin rule is not
        # something credits can lift, so the picker must not offer them for it.
        # Read only for a row the map marks false, so no reason outlives the
        # lock it explains.
        locked = (
            image_models if is_image else video_models if is_video else audio_models if is_audio else enabled
        ).get(model_id) is False
        if locked and (reason := _text(row, "disabled_reason")):
            disabled_reasons[model_id] = reason
        # The tier whose allowance covers the model, whether or not
        # it is locked: the picker shows it on covered rows and offers it as
        # the upgrade on locked ones. `is_one_of` checks the type first: a custom
        # endpoint's row may send a list or an object here, and `in` raises on
        # an unhashable value.
        if is_one_of(tier := row.get("covered_by_tier"), PLAN_TIERS):
            covered_by_tier[model_id] = tier
        levels = row.get("reasoning_efforts")
        # A router picks the model per request, so it takes no effort level.
        if isinstance(levels, list) and levels and not is_router:
            entry: dict = {"efforts": [str(x) for x in levels]}
            default = row.get("default_reasoning_effort")
            if default:
                entry["default"] = str(default)
            efforts[model_id] = entry
        # Display-only — the id (model_id) stays the value used for
        # selection/storage/resolution everywhere else.
        if label := _text(row, "label"):
            labels[model_id] = label
        family = _text(row, "family")
        if provider := _text(row, "provider"):
            providers[model_id] = provider
            # Defaulted to the id so the map is dense for every model this gateway
            # describes: "this alias moves" then reads as families[id] == id, with
            # no missing-key branch at the render site.
            families[model_id] = family or model_id
        elif family:
            # A family with no provider: unplaceable in a section, but it must
            # still be recorded. Leaving it out makes it ABSENT from the map, and
            # a consumer reading absent as "is its own head" would tag a frozen
            # version "latest" — the one claim it must never make. Recorded, the
            # app sees a pin whose head it cannot find and lists it plainly.
            families[model_id] = family
        # Which agent roles this model is the catalog's default for. Inverted
        # here, at the single place every row is parsed, so resolution can ask
        # "what starts the planning role" without walking the catalog.
        #
        # A role we do not serve is dropped rather than recorded. The catalog is
        # editable in a console, so an unknown role is a typo far more often than
        # a role a newer client understands, and carrying it would mean a stored
        # map whose keys nothing reads. The gateway-side gate rejects that typo
        # before it ships; this is what keeps a live one out of the settings row.
        # First declaration wins, which cannot arise against a validated catalog
        # and keeps the parse total when it does.
        #
        # Only an image model may claim the image role, and an image model may
        # claim no other: the policy gate enforces both, and a claim that slipped
        # past it would hand a chat role a model that cannot chat, or the
        # reverse. The video role and video models, and the audio roles and
        # audio models, likewise.
        # A router is never a role's default: defaults must name a specific model.
        own_roles = _KIND_ROLES.get(kind) if isinstance(kind, str) else None
        for role in () if is_router else (row.get("default_for") or ()):
            if (
                isinstance(role, str) and role in CATALOG_ROLE_NAMES
                and (role in _GENERATING_ROLES) == (own_roles is not None)
                and (own_roles is None or role in own_roles)
            ):
                role_defaults.setdefault(role, model_id)
    # A router alone is no chat model: it routes to chat models the listing must name.
    has_chat = bool(set(ids) - set(router_models))
    listing = MindsModelListing(
        (ids if has_chat else None), efforts, enabled, labels, providers, families, role_defaults,
        disabled_reasons, image_models, covered_by_tier, tuple(router_models),
        routers_known=router_fetch is None or router_rows is not None,
        decision_models=decision_models,
        video_models=video_models,
        videos_known=video_fetch is None or video_rows is not None or bool(video_models),
        audio_models=audio_models,
        audios_known=audio_fetch is None or audio_rows is not None or bool(audio_models),
        audio_roles=audio_roles,
    )
    if mindshub and not has_chat:
        # A readable MindsHub answer with no chat model (`{"data": []}`, or only
        # embedding rows) is cached as a failure like the ones above, and the
        # picker falls back the same way, so it is logged as one.
        return _failed(reason="no_chat_models", listing=listing)
    if router_rows is not None:
        for mid in router_models:
            shown = {"label": labels.get(mid), "provider": providers.get(mid)}
            _router_display[mid] = {k: v for k, v in shown.items() if v}
    if router_failure is not None:
        # Routers become unknown, not absent: the stored ones are carried forward.
        logger.warning(
            "Router model listing fetch failed",
            extra={
                "event": "router_listing_fetch_failed",
                "operation": "fetch_minds_models",
                **router_failure,
                "duration_ms": round((time.monotonic() - started) * 1000),
                "host": _url_host(base),
            },
        )
    return _remember(listing)


def _org_catalog_url() -> str:
    """The operator endpoint the org catalog is fetched from and cached under."""
    from cowork.common.settings.app_settings import (
        TurnQueueSettings,
        default_turn_minds_api_host,
    )
    return TurnQueueSettings().minds_base_url or f"{default_turn_minds_api_host()}/v1"


def cached_org_model_catalog(*, org_id: str, user_id: str) -> MindsModelListing | None:
    """The org catalog ``fetch_org_model_catalog`` last cached for this member, or None."""
    return cached_minds_models(_org_catalog_url(), tenant_key=org_id, user_id=user_id)


def router_model_ids(settings: UserSettings, *, org_id: str | None = None, user_id: str | None = None) -> frozenset[str]:
    """The router ids (``auto``): the stored list plus the cached listing's ``kind: "router"`` rows.

    The cached listing is the org member's with ``org_id`` and ``user_id``, else the
    desktop's, fetched with the key turns bill with. Never raises.
    """
    try:
        routers = settings._minds_router_ids()
    except Exception:
        logger.debug("router ids: stored list unreadable", exc_info=True)
        routers = frozenset()
    try:
        if org_id and user_id:
            listing = cached_org_model_catalog(org_id=org_id, user_id=user_id)
        else:
            from cowork.common.settings.user_settings import Provider, inference_api_key_str

            key = inference_api_key_str(settings, Provider.MINDS_CLOUD)
            listing = cached_minds_models(settings.minds_url, api_key=key) if key else None
    except Exception:
        logger.debug("router ids: cached listing unreadable", exc_info=True)
        listing = None
    return routers | frozenset(listing.router_models) if listing is not None else routers


async def fetch_org_model_catalog(
    *, org_id: str, user_id: str, bearer_token: str, refresh: bool = False
) -> MindsModelListing:
    """MindsHub catalog for an org member, cached per org and caller.

    Uses the OPERATOR endpoint (env/namespace-derived), never a tenant-settable
    URL, and the caller's own bearer — so a member's JWT can't be forwarded to an
    admin-chosen host. `org_id` is required; the `enabled` map is wallet-specific.
    `user_id` is required too: auth resolves each row's `enabled` and
    `disabled_reason` for the caller, so an entry keyed by the org alone would
    serve one member's listing to every member of the org for the TTL.
    """
    if not org_id:
        raise ValueError("org catalog requires an organization id")
    if not user_id:
        raise ValueError("org catalog requires the caller's user id")
    return await fetch_minds_models(
        _org_catalog_url(), bearer_token, force_refresh=refresh, mindshub=True,
        tenant_key=org_id, user_id=user_id,
    )


# ── Model-value validation on write (ENG-1358) ───────────────────────
#
# WRITER INVENTORY — every path that can put a model id into the settings DB.
# Recorded here because the ENG-597 lesson is that a check added to one writer is
# defeated by the writer nobody enumerated; if you add a writer, it belongs on
# this list and behind this gate.
#
#   GATED (both call `_reject_unservable_models` in api/v1/endpoints/settings.py):
#     1. PUT /api/v1/settings/{key}   → SettingService.upsert_setting
#     2. PUT /api/v1/settings/        → SettingService.save_all
#   Every product surface that writes a model does so OVER HTTP, so it travels
#   one of those two (see the scope limit on _reject_unservable_models — the
#   in-process service methods are not gated):
#     - the Settings model picker (cowork SettingsView.jsx) — values already come
#       from the live catalog, so it was never the leak. Note it saves provider +
#       credential + model in ONE bulk PUT, which is why the gate must resolve
#       against pending state;
#     - desktop onboarding's `syncModelsToDb` (cowork syncSettings.ts), which
#       replays `ANTON_*_MODEL` lines from .env VERBATIM — unvalidated until now,
#       and the most plausible origin of the ENG-1358 report;
#     - mindsdb/cowork-enterprise `scripts/docker-entrypoint.py`
#       (`sync_settings_when_healthy`) — the container's own Python writer, NOT
#       the Electron `syncSettings.ts`, which ships unused there. It PUTs both
#       models from `ANTON_*_MODEL` on first boot and swallows failures;
#     - cowork_evals `src/eval_service/provisioning/cowork_admin.py`
#       (`apply_runtime_settings`),
#       which raises on any >=400 — every shipped run spec pins a `latest:` alias,
#       hence the legacy-prefix allowance in model_value_rejection;
#     - a branded preview build's divergent inline `syncOnboardingModels`;
#     - anything hand-rolled (curl, scripts, a console surface).
#
#   GATED FOR SHAPE ONLY: `minds_role_defaults`, the cached role -> model id map
#     this endpoint's own writer fills from the catalog. `PUT /settings/{key}`
#     accepts it like any declared field, and its values become the model an
#     unset role starts on, so `_reject_malformed_role_defaults` 400s a body that
#     is not role -> non-empty id. Catalog membership is NOT checked: the value
#     comes from the catalog to begin with, and `_enabled_aware_default` discards
#     a model the availability map does not affirm, so an id that no longer
#     resolves costs a role its declared default rather than a turn.
#
#   NOT GATED, because they cannot carry a model key at all — the ENG-739
#   carve-out keeps planning/coding/router models out of `SETTING_ENV_ALIASES`,
#   so a bulk .env sync can never re-pin a picker choice:
#     3. POST /api/v1/settings/raw    → SettingService.bulk_upsert
#     4. cowork/migrations.py (first-boot .env→DB seed)
#     5. cowork/main/minds-auth.ts (login / token refresh) — excludes models
#   Two more write settings but only their own fixed keys: channels.py
#   (`channels_harness`) and the `minds_model_enabled` / `minds_image_model_enabled`
#   / `minds_model_restricted` refresh in settings.py.
#
#   OUT OF REACH of this gate: the standalone `anton` CLI reads models from
#   ~/.anton/.env directly and never touches this DB (ENG-1140 covers its
#   equivalent bug).

#: The settings whose VALUE names a model id. `UserSettings` types these as bare
#: `str | None`, so the settings API validates the key and the type and nothing
#: else — an id no provider can serve saves cleanly and only fails much later, at
#: turn time. Router model is included: same field shape, same failure. So is the
#: image model, checked against the catalog's image models instead of its chat ones.
MODEL_VALUE_SETTINGS = frozenset(
    {"planning_model", "coding_model", "router_model", "image_model", "video_model", "music_model"}
)


#: Deprecated-but-live alias namespace. MindsHub aliases are bare (``sonnet``),
#: but the gateway still RESOLVES a ``latest:`` prefix (app_settings.py:23), and
#: minds-auth.ts deliberately preserves such a pin as a user choice. `/v1/models`
#: is a listing, not the servable set, so a strict membership test would 400 an
#: id prod serves today — including every shipped cowork_evals run spec.
#: Stripping the prefix and re-testing keeps `latest:nonsense` rejected, which a
#: bare "starts with latest:" allowance would not.
_LEGACY_MODEL_PREFIX = "latest:"


async def model_value_rejection(
    settings: UserSettings,
    key: str,
    value: str,
    *,
    org_id: str | None = None,
    user_id: str | None = None,
    bearer_token: str = "",
) -> str | None:
    """Why ``value`` is not a servable model for ``key``, or None to allow it.

    ENG-1358: a model id that MindsHub cannot serve could be written into
    `planning_model` / `coding_model` and nothing caught it — not on write, not
    by the (deliberately model-blind) connection test, and at turn time only as
    a 404. This is the write-time check.

    ``settings`` must be the state the write PRODUCES (``load_pending``), not the
    stored one — see that method.

    In org (hosted) tenancy no MindsHub key is stored at all (a per-turn key is
    minted, ``user_settings._has_key``), so the catalog comes from the operator
    endpoint keyed by ``org_id`` + ``user_id`` + the caller's own bearer,
    exactly as ``recommended_models`` does. Without those the org path has no
    evidence and allows the write.

    **Soft-fail is the whole contract.** This returns None — allow the write —
    for every case except "we hold a real catalog and this id is definitively
    not in it":

    - not a model-valued setting, or an empty value (clearing the pin);
    - the target provider isn't MindsHub (a BYOK/custom endpoint has its own
      catalog, and Anthropic publishes no `/v1/models` at all);
    - no credentials to fetch a catalog with — onboarding writes a model before
      they exist, and blocking that would deadlock a fresh install;
    - the catalog fetch failed, timed out, or came back empty.

    The image model is stricter: a good catalog listing no image models refuses it.

    An offline or degraded MindsHub must never stop someone changing settings,
    so every failure mode above resolves to "allow". The fetch is the cached one
    the picker already uses (TTL + negative TTL), so the common case costs no
    network call, and a MindsHub outage costs one timeout, once.

    Never put the API key — or the raw catalog — in the returned string: it is
    surfaced to the client as a 400 body.
    """
    if key not in MODEL_VALUE_SETTINGS or not value or not value.strip():
        return None

    # Which provider will actually serve this model. Only MindsHub has a catalog
    # we can check; anything else is the user's own endpoint. The image role has
    # no provider setting: MindsHub is the only gateway serving image models, so
    # its catalog is checked whenever there is one to fetch.
    image = key == "image_model"
    # The video role (ENG-6075) is checked as the image role is, against its own models.
    video = key == "video_model"
    provider_attr = {
        "planning_model": "resolved_planning_provider",
        "coding_model": "resolved_coding_provider",
        "router_model": "resolved_router_provider",
        "image_model": None,
        "video_model": None,
        "music_model": None,
    }[key]
    try:
        from cowork.common.settings.user_settings import Provider

        if provider_attr is not None and getattr(settings, provider_attr, None) != Provider.MINDS_CLOUD:
            return None
        from cowork.common.settings.user_settings import inference_api_key_str, mindshub_url_configured

        # The key turns bill with, so validation answers for the billed organization.
        api_key = inference_api_key_str(settings, Provider.MINDS_CLOUD)
    except Exception:
        # Settings shapes vary across versions/scopes; a resolution failure is
        # not grounds to block a write.
        logger.debug("model validation: could not resolve provider for %s", key, exc_info=True)
        return None

    bare = value[len(_LEGACY_MODEL_PREFIX):] if value.startswith(_LEGACY_MODEL_PREFIX) else value

    try:
        if org_id and user_id and bearer_token:
            listing = await fetch_org_model_catalog(
                org_id=org_id, user_id=user_id, bearer_token=bearer_token
            )
        elif api_key and settings.minds_url and mindshub_url_configured(settings):
            listing = await fetch_minds_models(settings.minds_url, api_key, mindshub=True)
        else:
            return None
    except Exception:
        # The fetchers swallow their own errors, but never let an unexpected one
        # turn into a failed settings save.
        logger.warning("model validation: catalog fetch failed for %s — allowing write", key)
        return None

    # ids is None on any failure and the list is empty for a gateway that serves
    # no chat models; in both cases we hold no evidence, so we allow. An image
    # model is refused by any good catalog that lacks it, even one listing none.
    if video:
        return _generating_model_rejection(value, listing, "video")
    if key == "music_model":
        return _generating_model_rejection(value, listing, "audio")
    served = list(listing.image_models) if image else listing.ids
    if (
        not image
        and not listing.routers_known
        and bare in settings._minds_router_ids()
        and settings._minds_enabled_map().get(bare)
    ):
        # The router fetch failed, so the live ids lack a router the picker still
        # offers from the stored list; a pick of it is allowed for any role.
        return None
    if image and not served and (listing.ids or listing.enabled):
        return (
            f"'{value}' is not an image model this provider offers. "
            "MindsHub lists no image models yet, so leave the image model unset."
        )
    if not served:
        return None
    if value in served:
        return None
    if value.startswith(_LEGACY_MODEL_PREFIX) and (
        value[len(_LEGACY_MODEL_PREFIX):] in served
    ):
        return None

    # Definitive: a real catalog that does not contain this id.
    known = ", ".join(sorted(served)[:5])
    kind = "an image model" if image else "a model"
    listed = "image model list" if image else "model list"
    return (
        f"'{value}' is not {kind} this provider offers. "
        f"Pick one from the {listed} in Settings (for example: {known})."
    )


def _generating_model_rejection(value: str, listing: MindsModelListing, kind: str) -> str | None:
    """``model_value_rejection`` for the video role or the music role (*kind*
    ``video`` or ``audio``): a good catalog that lists such models and not
    this one refuses it, as does one that lists chat models but none of that
    kind; a listing whose fetch of that kind failed holds no evidence and
    allows it."""
    known_kind, models = (
        (listing.videos_known, listing.video_models) if kind == "video" else (listing.audios_known, listing.audio_models)
    )
    if not known_kind or not (listing.ids or listing.enabled or models):
        return None
    served = list(models)
    if value in served:
        return None
    if not served:
        return (
            f"'{value}' is not a {kind} model this provider offers. "
            f"MindsHub lists no {kind} models yet, so leave the model unset."
        )
    known = ", ".join(sorted(served)[:5])
    return (
        f"'{value}' is not a {kind} model this provider offers. "
        f"Pick one from the {kind} model list in Settings (for example: {known})."
    )


def persist_enabled_model_map(
    session,
    scope,
    prior_json: str | None,
    live_enabled: dict,
    live_ids: list[str] | None = None,
    *,
    member_restricted: Collection[str] = (),
    key: str = "minds_model_enabled",
    carried: Collection[str] = (),
) -> bool:
    """Guarded write of an availability map, `minds_model_enabled` unless ``key``
    names the image models' `minds_image_model_enabled` (persist_image_model_map).

    Shared by every writer (the recommended-models endpoint and the startup /
    credential-sync warm below) so the invariants can't drift between them:

    - Only ever write with real evidence. A fetch failure yields neither a
      catalogue nor flags (``live_ids`` None and ``live_enabled`` ``{}``); with
      nothing to go on we hold the known-good map rather than clobber it with an
      empty one — silently re-locking the canonical default is the ENG-597 bug.
      But a real catalogue is evidence on its own: a gateway that returns ids
      WITHOUT ``enabled`` flags (version skew / a plain OpenAI-compatible
      endpoint) still tells us which ids are served, so we prune the ids it
      dropped — preserving the flags already stored for the survivors, since we
      can't re-derive which paid aliases are locked from a flag-less response.
      Otherwise a retired id (a ``mindshub_air`` MindsHub stopped serving)
      lingers as "still served" and resolution keeps selecting a model that
      404s.
    - Persist the FULL served catalogue, not just the flagged rows.
      ``fetch_minds_models`` only records rows that publish the optional
      ``enabled`` field, so ``live_enabled`` alone is sparse: a served model
      that omits the flag (``missing = available``) is absent from it. The
      resolution logic (``_enabled_aware_default`` / ``_resolved_model``) reads
      key ABSENCE from a non-empty stored map as "retired from the catalogue"
      and steers off it — so a sparse map would misread a working free model as
      retired and resolve a ``mindshub_air`` default/pin to a locked paid model.
      Once we actually have availability metadata (``live_enabled`` non-empty),
      fold every served id in with the flag it published, defaulting the
      unflagged ones to ``True``, so key absence means genuinely-not-served.
    - Persist ORDER-PRESERVING JSON — never ``sort_keys``. The first-enabled
      fallback (``_enabled_aware_default``) iterates the map in insertion order
      and returns the first *enabled* model, which must stay the gateway's own
      /v1/models ranking (a remote order we don't control or pin, and which
      changes per deployment — a paid alias often ranks ahead of the free
      ``mindshub_air``, which is then reached only because those aliases are
      marked disabled). Densifying over
      ``live_ids`` (already in that ranking) preserves it; alphabetizing would
      substitute our ordering for the gateway's and could promote a different
      enabled model.
    - Write only on a real change (the compare is order-sensitive too, so a
      gateway re-ranking also refreshes): ``upsert_setting`` commits a row and
      invalidates the settings cache, so an unconditional write churns every
      ``UserSettings`` reader.
    - Never record ``member_restricted`` as a lock. Those are the ids the
      caller's own model rules restrict (``persist_org_model_availability``),
      and the org-mode map is read by every member, so each keeps the flag the
      map already held for it, or ``True`` when it held none.
    - Keep the stored entry of each ``carried`` id the listing left out: the
      routers, when the router fetch failed (``carried_router_ids``).

    Returns True iff the stored map was updated.
    """
    from cowork.services.settings import SettingService

    try:
        prior = json.loads(prior_json or "{}")
        if not isinstance(prior, dict):
            prior = {}
    except (ValueError, TypeError):
        prior = {}

    if live_enabled:
        # Gateway published availability: densify over the served catalogue so
        # key ABSENCE means genuinely not-served — every served id folded in
        # with the flag it published, unflagged rows defaulting to available
        # (missing = available), in the gateway's own /v1/models order.
        live_enabled = {mid: live_enabled.get(mid, True) for mid in (live_ids or live_enabled)}
        for mid in member_restricted:
            if mid in live_enabled:
                live_enabled[mid] = prior.get(mid, True)
    elif live_ids:
        # A real catalogue that published NO enabled flags (gateway version
        # skew / a plain OpenAI-compatible endpoint). We can't re-derive which
        # paid aliases are locked, so PRESERVE the flags already stored for the
        # ids that survive — but still PRUNE the ids the catalogue dropped.
        # Otherwise a retired id (a ``mindshub_air`` MindsHub stopped serving)
        # lingers as "still served" and resolution keeps selecting a model that
        # 404s. A never-before-seen served id defaults to available.
        live_enabled = {mid: prior.get(mid, True) for mid in live_ids}
    else:
        # No flags AND no catalogue — no evidence at all (a fetch failure), so
        # hold the known-good map rather than clobber it with an empty one.
        return False
    for mid in carried:
        if mid not in live_enabled and mid in prior:
            live_enabled[mid] = prior[mid]

    desired = json.dumps(live_enabled)
    if desired == json.dumps(prior):
        return False
    SettingService(session, scope).upsert_setting(key, desired)
    return True


def persist_org_model_availability(
    session, scope, *, prior: UserSettings, listing: MindsModelListing
) -> bool:
    """Write one org member's listing: shared facts to the org, rule locks to the member.

    Auth resolves each row's ``enabled`` and ``disabled_reason`` from the model
    rules for the caller's org, workspace and team, so a ``model_restricted`` row
    is true for this member and may be false for the next one. The availability
    map is an org row that every member's model resolution reads, so a
    restriction written there swaps every member off the model, and the next
    unrestricted member's load lifts it for the member it applies to. So the
    restricted ids go to the map with the flag it already held for them
    (``persist_enabled_model_map``'s ``member_restricted``), and to this member's
    own ``minds_model_restricted`` row, which ``UserSettings._minds_enabled_map``
    lays over the map as ``False``. The image models' map is an org row too and
    is written the same way, and the one restriction list covers both.

    ``scope`` must name the caller: ``minds_model_restricted`` is a personal
    setting. ``prior`` is the caller's loaded settings. The restriction list is
    written by ``persist_member_restrictions``, here because the map writes
    above leave the caller's restricted ids out and rely on that list to lock
    them for the caller.

    Returns True iff any row was updated.
    """
    restricted = _restricted_ids(listing)
    changed = persist_enabled_model_map(
        session, scope, prior.minds_model_enabled, listing.enabled, listing.ids,
        member_restricted=restricted, carried=carried_router_ids(prior, listing),
    )
    changed = persist_image_model_map(
        session, scope, prior.minds_image_model_enabled, listing, member_restricted=restricted,
    ) or changed
    changed = persist_video_model_map(
        session, scope, prior.minds_video_model_enabled, listing, member_restricted=restricted,
    ) or changed
    changed = persist_audio_model_map(
        session, scope, prior.minds_audio_model_enabled, listing, member_restricted=restricted,
    ) or changed
    changed = persist_decision_model_map(session, scope, prior.minds_decision_model_enabled, listing) or changed
    # No member in scope (a channel turn's refresh): only the org rows are written.
    if not scope.user_id:
        return changed
    return persist_member_restrictions(session, scope, prior=prior, listing=listing) or changed


def carried_router_ids(prior: UserSettings, listing: MindsModelListing) -> frozenset[str]:
    """The stored router ids to keep when the listing's router fetch failed, else none.

    Carrying assumes the router endpoint is as reliable as the chat one: both are
    the same inference ``/models`` route, so a router fetch fails only briefly.
    """
    return frozenset() if listing.routers_known else prior._minds_router_ids()


def _restricted_ids(listing: MindsModelListing) -> list[str]:
    """The ids the listing marks ``model_restricted`` for its caller, sorted."""
    return sorted(mid for mid, reason in listing.disabled_reasons.items() if reason == MODEL_RESTRICTED_REASON)


def persist_member_restrictions(session, scope, *, prior: UserSettings, listing: MindsModelListing) -> bool:
    """Store the ids the listing marks ``model_restricted`` in ``minds_model_restricted``.

    Org mode reads it to lock those ids for this member alone (see
    ``persist_org_model_availability``). The desktop keeps them as ``False``
    in its own map as well. In both modes a failed listing
    (``recommended_models``) reads this list to keep their ``model_restricted``
    reason, since credits cannot lift an admin's rule.

    The list follows the map's evidence rule: a listing that publishes no
    ``enabled`` flags says nothing about locks, so it leaves the stored list
    alone. One that does is the whole answer, and an empty restriction set
    clears the list. Stored sorted and written only on a change, like
    ``persist_role_defaults_map``.

    Returns True iff the list was updated.
    """
    from cowork.services.settings import SettingService

    if not listing.enabled:
        return False
    # A failed router fetch keeps the stored routers' restrictions.
    kept = prior._minds_restricted_ids() & carried_router_ids(prior, listing)
    restricted = sorted(set(_restricted_ids(listing)) | kept)
    if restricted == sorted(prior._minds_restricted_ids()):
        return False
    SettingService(session, scope).upsert_setting("minds_model_restricted", json.dumps(restricted))
    return True


def zdr_blocked_ids(listing: MindsModelListing) -> frozenset[str]:
    """The listing's ids MindsHub refuses under zero data retention."""
    return frozenset(mid for mid, reason in listing.disabled_reasons.items() if reason == ZDR_RESTRICTED_REASON)


def persist_zdr_blocked(
    session, scope, prior_json: str | None, listing: MindsModelListing, *, carried: Collection[str] = (),
) -> bool:
    """Cache the ids MindsHub refuses under zero data retention (``minds_model_zdr_blocked``).

    Same evidence rule as the restriction list: a listing with no ``enabled`` flags
    says nothing, so the stored list stays. Written sorted, only on a change.
    A ``carried`` id (a router the listing could not fetch) keeps its stored entry.
    """
    from cowork.common.settings.user_settings import _id_set
    from cowork.services.settings import SettingService

    if not (listing.enabled or listing.image_models):
        return False
    try:
        prior = json.loads(prior_json or "[]")
    except (ValueError, TypeError):
        prior = None
    blocked = sorted(set(zdr_blocked_ids(listing)) | (_id_set(prior_json) & set(carried)))
    if prior == blocked:
        return False
    SettingService(session, scope).upsert_setting("minds_model_zdr_blocked", json.dumps(blocked))
    return True


def _parsed_map(stored: str | None) -> dict:
    try:
        parsed = json.loads(stored or "{}")
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def persist_image_model_map(
    session, scope, prior_json: str | None, listing: MindsModelListing, *, member_restricted: Collection[str] = (),
) -> bool:
    """``persist_enabled_model_map`` for the image models' own availability map.

    A failed fetch leaves the stored map alone. A good one that lists no image
    models (including every gateway predating `kind`) empties it, so a retired
    image model is never handed to Anton.
    """
    if not listing.image_models:
        if not (listing.ids or listing.enabled) or _parsed_map(prior_json) == {}:
            return False
        from cowork.services.settings import SettingService

        SettingService(session, scope).upsert_setting("minds_image_model_enabled", "{}")
        return True
    return persist_enabled_model_map(
        session, scope, prior_json, listing.image_models, list(listing.image_models),
        member_restricted=member_restricted, key="minds_image_model_enabled",
    )


def persist_video_model_map(
    session, scope, prior_json: str | None, listing: MindsModelListing, *, member_restricted: Collection[str] = (),
) -> bool:
    """``persist_image_model_map`` for the video models' map (``minds_video_model_enabled``,
    ENG-6075). A listing whose video fetch failed leaves the stored map alone."""
    return _persist_generating_map(
        session, scope, prior_json, listing, known=listing.videos_known, models=listing.video_models,
        key="minds_video_model_enabled", member_restricted=member_restricted,
    )


def persist_audio_model_map(
    session, scope, prior_json: str | None, listing: MindsModelListing, *, member_restricted: Collection[str] = (),
) -> bool:
    """``persist_video_model_map`` for the audio models' map (``minds_audio_model_enabled``, ENG-6108)."""
    return _persist_generating_map(
        session, scope, prior_json, listing, known=listing.audios_known, models=listing.audio_models,
        key="minds_audio_model_enabled", member_restricted=member_restricted,
    )


def _persist_generating_map(
    session, scope, prior_json: str | None, listing: MindsModelListing, *, known: bool, models: Mapping[str, bool],
    key: str, member_restricted: Collection[str],
) -> bool:
    if not known:
        return False
    if not models:
        if not (listing.ids or listing.enabled) or _parsed_map(prior_json) == {}:
            return False
        from cowork.services.settings import SettingService

        SettingService(session, scope).upsert_setting(key, "{}")
        return True
    return persist_enabled_model_map(
        session, scope, prior_json, dict(models), list(models), member_restricted=member_restricted, key=key,
    )


def persist_decision_model_map(session, scope, prior_json: str | None, listing: MindsModelListing) -> bool:
    """``persist_image_model_map`` for the decisions models' own map
    (``minds_decision_model_enabled``), which ``jev_route.decision_model_for``
    checks the chosen ``decision_model`` against without a network call.

    A failed fetch leaves the stored map alone. A good one that lists no
    decisions model empties it, so the choice is then trusted as stored.
    """
    if not listing.decision_models:
        if not (listing.ids or listing.enabled) or _parsed_map(prior_json) == {}:
            return False
        from cowork.services.settings import SettingService

        SettingService(session, scope).upsert_setting("minds_decision_model_enabled", "{}")
        return True
    return persist_enabled_model_map(
        session, scope, prior_json, dict(listing.decision_models), list(listing.decision_models),
        key="minds_decision_model_enabled",
    )


def persist_router_models(session, scope, prior_json: str | None, listing: MindsModelListing) -> bool:
    """Cache the listing's router ids (``minds_router_models``), so fallbacks skip them offline.

    A listing whose router fetch answered replaces the list; one whose router fetch
    failed adds to it, keeping the stored routers. Either way an id the chat listing
    names as a chat model leaves it. Written only from a listing that named chat
    models, sorted, and only on a change.
    """
    from cowork.common.settings.user_settings import _id_set
    from cowork.services.settings import SettingService

    if not listing.ids:
        return False
    stored = _id_set(prior_json)
    live = set(listing.router_models)
    chat = set(listing.ids) - live
    routers = sorted((live if listing.routers_known else stored | live) - chat)
    if routers == sorted(stored):
        return False
    SettingService(session, scope).upsert_setting("minds_router_models", json.dumps(routers))
    return True


def persist_role_defaults_map(session, scope, prior_json: str | None, live_role_defaults: dict) -> bool:
    """Guarded write of the `minds_role_defaults` map the catalogue declares.

    The sibling of ``persist_enabled_model_map``, and deliberately NOT the same
    function. That one carries rules this map has no use for: it densifies over
    the served catalogue and prunes retired ids, because resolution reads key
    ABSENCE from the availability map as "not served". This map is keyed by agent
    role, every key is a role we serve, and absence just means the catalogue
    declared no default for that role.

    Two rules it does share, for its own reasons:

    - Never clobber a known-good map with an empty one. A gateway that predates
      ``default_for`` publishes nothing, and writing ``{}`` would drop every role
      back to a constant only a client release can change. So an empty
      declaration leaves the stored map alone, and resolution keeps using it.
    - Write only on a real change: ``upsert_setting`` commits a row and
      invalidates the settings cache, so an unconditional write churns every
      ``UserSettings`` reader, and this endpoint is hit on every boot and every
      settings open.

    Stored SORTED, unlike the availability map. Nothing reads this map's order,
    so sorting means a gateway that re-ranks the same declarations does not count
    as a change and does not trigger a write.

    Returns True iff the stored map was updated.
    """
    from cowork.services.settings import SettingService

    if not live_role_defaults:
        return False
    desired = json.dumps(live_role_defaults, sort_keys=True)
    try:
        prior = json.loads(prior_json or "{}")
        if not isinstance(prior, dict):
            prior = {}
    except (ValueError, TypeError):
        prior = {}
    if desired == json.dumps(prior, sort_keys=True):
        return False
    SettingService(session, scope).upsert_setting("minds_role_defaults", desired)
    return True


async def warm_enabled_model_map(session, scope=None) -> bool:
    """Desktop: populate `minds_model_enabled` from /v1/models so the FIRST turn
    resolves an affordable model for a free-tier user with a stored paid pin
    (ENG-748).

    Since ENG-1652 the minds-cloud role defaults are the free model in both
    modes, so the UNSET default is already affordable (floored by
    ``role_defaults``). A stored PAID pin is the case left: it is steered off an
    unaffordable model only by the availability map, via the wallet-aware
    fallback in ``_resolved_model``. That map is refreshed lazily on GET
    /recommended-models, so a brand-new sign-in that sends before the picker ever
    loads resolves the pin against an EMPTY map — an empty map is no evidence, so
    the pin is kept and MindsHub denies the empty free-tier wallet
    (``wallet_empty`` 402) on message one. Warming the map at the two
    guaranteed-pre-first-turn seams (server startup with a stored key, and
    immediately after a credential sync) closes that race without touching the
    turn path.

    Fail-open: ``fetch_minds_models`` never raises and returns an empty listing
    on any error, bounded by a hard total budget (``_MINDS_MODELS_TIMEOUT_S``)
    so a degraded gateway can't stall the caller, and ``persist_enabled_model_map``
    never writes an empty map — so an unreachable MindsHub leaves the stored map
    untouched and is never worse than today. The image models' map is warmed
    alongside, under the same rules, for a stored image pin, and so is the
    restriction list (``persist_member_restrictions``), which
    ``UserSettings._minds_enabled_map`` lays over both maps: a rule lifted since
    the last listing must not stay locked by the old list. Returns True iff any
    of them was updated.
    """
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.settings import SettingService

    scope = scope if scope is not None else LOCAL_SCOPE
    s = SettingService(session, scope).load()
    from cowork.common.settings.user_settings import Provider, inference_api_key_str, mindshub_url_configured

    # The key turns bill with, so the stored map is the billed organization's.
    minds_key = inference_api_key_str(s, Provider.MINDS_CLOUD)
    if not minds_key or not s.minds_url or not mindshub_url_configured(s):
        return False
    listing = await fetch_minds_models(s.minds_url, minds_key, mindshub=True)
    if not listing.routers_known:
        # Carry the routers' current entries, not ones read before the fetch.
        s = SettingService(session, scope).load()
    changed = persist_enabled_model_map(
        session, scope, s.minds_model_enabled, listing.enabled, listing.ids,
        carried=carried_router_ids(s, listing),
    )
    changed = persist_image_model_map(session, scope, s.minds_image_model_enabled, listing) or changed
    changed = persist_decision_model_map(session, scope, s.minds_decision_model_enabled, listing) or changed
    changed = persist_zdr_blocked(
        session, scope, s.minds_model_zdr_blocked, listing, carried=carried_router_ids(s, listing)
    ) or changed
    changed = persist_router_models(session, scope, s.minds_router_models, listing) or changed
    return persist_member_restrictions(session, scope, prior=s, listing=listing) or changed


# ── Config readiness ─────────────────────────────────────────────────


def check_config_status(settings: UserSettings) -> dict[str, Any]:
    """Derive configReady / configError from the loaded settings."""
    status = settings.config_status
    return {
        "configReady": status["config_ready"],
        "configError": status["config_error"] or "",
        "providerLabel": status["provider_label"],
    }


# ── Provider pinging ─────────────────────────────────────────────────

#: A probe that reached no host.
CANNOT_CONNECT = "Cannot connect"
#: A probe the hosted server refused to send. One answer for a URL that is not
#: https, a name that resolves to a private address and a name that does not
#: resolve: separate answers would tell a caller which names exist inside the
#: cluster.
PROBE_ADDRESS_REFUSED = "Can't check this address: use a public https address"
_ADDRESS_REFUSALS = (EgressRefused, EgressHostNotPublic, EgressHostUnresolved)


class ProbeFailed(Exception):
    """A vetted probe that got no response, carrying the fixed text it answers."""

    def __init__(self, answer: str) -> None:
        super().__init__(answer)
        self.answer = answer


def _url_origin(url: str) -> str:
    """``scheme://host[:port]`` as httpx, which sends the probe, reads ``url``; "" when it names no host."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        return ""
    # A trailing dot names the same host as no dot.
    host = parsed.host.rstrip(".")
    if not host:
        return ""
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme}://{host}{port}"


def _own_minds_origins() -> frozenset[str]:
    """The origins of this deployment's own MindsHub, all from its operator's configuration.

    The turn's endpoint (``_org_catalog_url``: ``COWORK_TURN_MINDS_BASE_URL``,
    else the turn host, which a per-PR environment derives from its
    namespace) and the environment's MindsHub host, where a minds-cloud probe
    with no URL goes. Never a URL an organization stored: an organization
    owner can store any URL.
    """
    from cowork.common.settings.app_settings import default_turn_minds_api_host

    urls = (_org_catalog_url(), default_turn_minds_api_host(), default_minds_api_host())
    return frozenset(origin for origin in map(_url_origin, urls) if origin)


def _org_tenancy() -> bool:
    """Whether this server is the hosted one, serving organizations."""
    from cowork.common.settings.app_settings import get_app_settings

    return get_app_settings().tenancy_mode == "org"


def _vets_probe_target(url: str) -> bool:
    """Whether a probe to ``url`` goes only to a public address over https, with a fixed answer.

    True on the hosted server (org tenancy) for every host but this
    deployment's own MindsHub. Most probe URLs come from the member, and the
    pod reaches addresses the member can't, the cluster's services and the
    cloud's metadata address among them. One rule for every URL, a fixed
    provider host's included, leaves no probe that skips it. On the desktop
    and a self-hosted stack (local tenancy), the server runs on the person's
    machine or inside the operator's own network, where a private model host
    is a normal setup.
    """
    if not _org_tenancy():
        return False
    return _url_origin(url) not in _own_minds_origins()


async def _probe_send(
    *,
    method: Literal["GET", "POST"],
    url: str,
    headers: dict[str, str],
    timeout: httpx.Timeout,
    vetted: bool,
    json: dict[str, Any] | None = None,
    follow_redirects: bool = True,
) -> httpx.Response:
    """Send one probe request and return its response, body read.

    An unvetted probe is sent as it always was, except that on the hosted
    server it follows no redirect. A vetted one
    (``_vets_probe_target``) goes through ``PublicAddressTransport``, which
    vets every redirect hop too. A vetted request that gets no response
    raises ``ProbeFailed`` with a fixed answer instead of the error's own
    text.
    """
    if not vetted:
        if _org_tenancy():
            # This deployment's own MindsHub never redirects a probe, and a hop
            # it named would reach an address nothing vetted.
            follow_redirects = False
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=follow_redirects) as client:
            if method == "GET":
                return await client.get(url, headers=headers)
            return await client.post(url, headers=headers, json=json)
    try:
        async with httpx.AsyncClient(
            timeout=timeout, follow_redirects=follow_redirects, transport=PublicAddressTransport()
        ) as client:
            if method == "GET":
                return await client.get(url, headers=headers)
            return await client.post(url, headers=headers, json=json)
    except _ADDRESS_REFUSALS as exc:
        # The host only: a URL can carry a key in its query. The refused hop
        # may be a redirect from this host, which error_type tells apart.
        logger.warning(
            "Refused a provider probe",
            extra={
                "event": "provider_probe_refused",
                "operation": "_probe_send",
                "host": _url_host(url),
                "error_type": type(exc).__name__,
            },
        )
        raise ProbeFailed(PROBE_ADDRESS_REFUSED) from exc
    except Exception as exc:
        raise ProbeFailed(CANNOT_CONNECT) from exc


def _provider_error_message(resp: httpx.Response) -> Optional[str]:
    """Best-effort human message from a provider error response, or None.

    Handles OpenAI's object body (``{"error": {"message": ...}}``) AND Google's
    Gemini OpenAI-compat *chat* errors, which arrive as a single-element ARRAY
    (``[{"error": {"message": ...}}]``) — the shape that made ENG-1145 surface as
    a contentless "HTTP 404" everywhere the message was read as ``.error.message``
    on the top-level object. Also tolerates a bare ``{"message": ...}``."""
    try:
        data = resp.json()
    except Exception:
        return None
    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else {}
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if isinstance(err, dict):
        msg = err.get("message")
        return msg.strip() if isinstance(msg, str) and msg.strip() else None
    if isinstance(err, str) and err.strip():
        return err.strip()
    msg = data.get("message")
    return msg.strip() if isinstance(msg, str) and msg.strip() else None


_ZDR_RESTRICTED = "zdr_restricted"


# MindsHub's deny detail for a key whose owner may only view the key's workspace.
WORKSPACE_READ_ONLY_DETAIL = "workspace_read_only"
_WORKSPACE_READ_ONLY_FALLBACK = WORKSPACE_READ_ONLY_USER_MESSAGE


def _deny_detail(resp: httpx.Response) -> Optional[str]:
    """MindsHub's deny detail on a 403, from the header or the body's ``error.deny_detail``."""
    if resp.status_code != 403:
        return None
    header = resp.headers.get("X-MindsHub-Deny-Detail")
    if header:
        return header
    try:
        data = resp.json()
    except Exception:
        return None
    err = data.get("error") if isinstance(data, dict) else None
    detail = err.get("deny_detail") if isinstance(err, dict) else None
    return detail if isinstance(detail, str) else None


def _zdr_restricted(resp: httpx.Response) -> bool:
    """Whether MindsHub refused the model only because the org's ZDR rules out its provider.

    The key itself was accepted. Read from the deny-detail header or the body's ``deny_detail``."""
    return _deny_detail(resp) == _ZDR_RESTRICTED


# Auth-SHAPED provider messages: only the genuinely "your key is bad" phrasings.
# A bare "api key" substring also appears in permission ("The API key does not
# have permission to use this model") and quota ("Quota exceeded for this API
# key") errors — neither of which a new key fixes — so matching that substring
# sends a user with a perfectly good key off to regenerate it. Must stay in step
# with cowork's src/main/provider-error.ts AUTH_SHAPED (ENG-1145 review).
_AUTH_SHAPED_RE = re.compile(
    r"api[_ ]?key (is )?(not valid|invalid)|invalid api[_ ]?key|pass a valid api[_ ]?key",
    re.IGNORECASE,
)


def _is_auth_error(status_code: int, msg: Optional[str]) -> bool:
    """Whether a provider error is a bad-key failure (fix the key), vs something
    the message should be surfaced for verbatim. 401/403 are auth by status;
    Gemini answers a bad key with 400, so fall back to an auth-shaped message —
    but only the tight forms above, letting permission/quota messages pass
    through (ENG-1145 review)."""
    if status_code in (401, 403):
        return True
    return bool(msg and _AUTH_SHAPED_RE.search(msg))


def _vetted_failure_detail(response: httpx.Response) -> str:
    """A vetted probe's fail detail: the status, and whether the key was refused.

    The upstream's message still decides whether the key was refused, as
    ``_is_auth_error`` reads it, but its own text is never shown.
    """
    if _is_auth_error(response.status_code, _provider_error_message(response)):
        return f"HTTP {response.status_code}: Invalid API key"
    return f"HTTP {response.status_code}"


class ProviderPing(NamedTuple):
    """One provider's health-probe result."""

    # "ok" or "fail".
    status: str
    # Shown in the Settings dot's tooltip, e.g. "HTTP 429: <gateway message>".
    detail: str
    # The denial the MindsHub gateway named when it refused the probe. Only a
    # minds-cloud probe answered by the configured gateway carries one.
    denial: GatewayDenial | None = None


class ProviderPingResults(NamedTuple):
    """Every probed provider's result, each map keyed by provider type."""

    statuses: dict[str, str]
    details: dict[str, str]
    # Only the types whose probe carries a denial.
    denials: dict[str, GatewayDenial]


class _ProbeStatusError(httpx.HTTPStatusError):
    """A failed probe response, carried the way the SDKs' status errors carry one.

    The OpenAI and Anthropic SDK errors hold ``status_code`` and the parsed JSON
    ``body`` beside ``response``, and turn_errors reads all three. httpx's own
    error holds only ``response``. The body rung of ``gateway_denial`` reads the
    ``code`` from ``body`` and its host from the ``response`` beside it, so
    without ``body`` that rung never fires. The status-keyed rules read
    ``status_code``.
    """

    def __init__(self, *, response: httpx.Response) -> None:
        super().__init__(
            f"HTTP {response.status_code}", request=response.request, response=response
        )
        self.status_code = response.status_code
        # None for a body that is not JSON (an HTML error page from a proxy),
        # so the header rung still classifies it.
        self.body: object = None
        try:
            self.body = response.json()
        except ValueError:
            pass


def _probe_denial(*, response: httpx.Response) -> GatewayDenial | None:
    """The denial the gateway named on a failed MindsHub probe, or None.

    Wraps the response in an ``httpx.HTTPStatusError`` shaped like the SDK
    errors (``_ProbeStatusError``), so turn_errors' origin-checked readers apply
    unchanged: a reason header from a host other than the configured
    ``minds_url`` host counts for nothing, and a body ``code`` counts only from
    that host. The wrap is guarded because a response with no request attached
    (or a test double) has no host to check, and a probe result must never
    raise.
    """
    try:
        return gateway_denial(exc=_ProbeStatusError(response=response))
    except Exception:
        return None


async def ping_provider(p: dict[str, Any], *, minds_fallback_url: str | None = None) -> ProviderPing:
    """Ping a single provider and return its :class:`ProviderPing`.

    A minds-cloud card with no ``mindsUrl`` goes to ``minds_fallback_url``, the
    default MindsHub host when it is None, and fails when it is ""."""
    ptype = p.get("type")
    key = (p.get("apiKey") or "").strip()
    timeout = httpx.Timeout(12.0)

    async def _check(url: str, headers: dict[str, str]) -> ProviderPing:
        vetted = _vets_probe_target(url)
        r = await _probe_send(method="GET", url=url, headers=headers, timeout=timeout, vetted=vetted)
        if r.status_code < 400:
            return ProviderPing(status="ok", detail=f"HTTP {r.status_code}")
        # Include the provider's own message in the fail detail so the Settings
        # dot tooltip distinguishes a bad key from a real outage — Gemini returns
        # 400 "Please pass a valid API key", not 401 (ENG-1145). A vetted probe
        # (_vets_probe_target) names a refused key without the message.
        if vetted:
            return ProviderPing(status="fail", detail=_vetted_failure_detail(r))
        msg = _provider_error_message(r)
        return ProviderPing(
            status="fail",
            detail=f"HTTP {r.status_code}: {msg}" if msg else f"HTTP {r.status_code}",
        )

    async def _chat_probe(url: str, headers: dict[str, str], model: str) -> ProviderPing:
        """Exercise the actual inference path with a tiny completion.

        This is the only route guaranteed to behave the same as a real
        task: `/models` and other listing endpoints are not deployed on
        every MindsHub host (they 404/401 even for valid keys), which
        produced false negatives even though chat completions worked.
        A 401/403 still means a rejected key; any other non-2xx is a
        genuine failure surfaced with its HTTP code.

        `max_tokens` is kept at a small-but-safe 20 rather than 1 — some
        models reject a 1-token budget (or can't emit even a stop token),
        which would fail the probe for a perfectly valid key."""
        from cowork.db.units import run_on_unit_threads

        payload = {"model": model, "max_tokens": 20, "messages": [{"role": "user", "content": "ping"}]}
        vetted = _vets_probe_target(url)
        r = await _probe_send(method="POST", url=url, headers=headers, timeout=timeout, vetted=vetted, json=payload)
        if r.status_code < 400:
            return ProviderPing(status="ok", detail=f"HTTP {r.status_code}")
        # Under ZDR the free probe model is refused, but the key was accepted.
        if _zdr_restricted(r):
            return ProviderPing(status="ok", detail="HTTP 403: key accepted; the probe model is not available under ZDR")
        # Same as _check: surface the gateway's own message so minds-cloud's
        # Settings dot carries the actionable reason (wallet/allowance/model)
        # instead of a bare "HTTP 502"/"HTTP 429". _chat_probe exercises real
        # chat completions, so its failures carry exactly that (ENG-1145 review,
        # ENG-576). Body read after close is safe — non-streaming POST. A
        # vetted probe's host is not this deployment's MindsHub, so it names no
        # gateway reason and shows no message.
        if vetted:
            return ProviderPing(status="fail", detail=_vetted_failure_detail(r))
        msg = _provider_error_message(r)
        # The message is prose. The denial is the gateway's reason word, so the
        # Settings notice can tell a velocity limit or the free-Air fuse from
        # an empty wallet without matching on "HTTP 429".
        return ProviderPing(
            status="fail",
            detail=f"HTTP {r.status_code}: {msg}" if msg else f"HTTP {r.status_code}",
            # Off the loop: the gateway check reads settings.
            denial=await run_on_unit_threads(lambda: _probe_denial(response=r)),
        )

    try:
        if ptype == "anthropic":
            if not key:
                return ProviderPing(status="fail", detail="missing API key")
            return await _check("https://api.anthropic.com/v1/models",
                                {"x-api-key": key, "anthropic-version": "2023-06-01"})
        if ptype == "openai":
            if not key:
                return ProviderPing(status="fail", detail="missing API key")
            return await _check("https://api.openai.com/v1/models",
                                {"Authorization": f"Bearer {key}"})
        if ptype == "gemini":
            if not key:
                return ProviderPing(status="fail", detail="missing API key")
            return await _check("https://generativelanguage.googleapis.com/v1beta/openai/models",
                                {"Authorization": f"Bearer {key}"})
        if ptype == "openai-compatible":
            base = (p.get("baseUrl") or "").rstrip("/")
            if not base:
                return ProviderPing(status="fail", detail="missing base URL")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            return await _check(f"{base}/models", headers)
        if ptype == "minds-cloud":
            if not key:
                return ProviderPing(status="fail", detail="missing API key")
            fallback = default_minds_api_host() if minds_fallback_url is None else minds_fallback_url
            if not p.get("mindsUrl") and not fallback:
                return ProviderPing(status="fail", detail="missing MindsHub URL: set MINDS_URL")
            base = (p.get("mindsUrl") or fallback).rstrip("/")
            chat_url = minds_chat_base_url(base)
            # Probe with a UNIVERSALLY-CALLABLE model, never the configured/
            # default one. This is a connectivity + auth check for the provider,
            # not a billing-availability check — and MindsHub bills per model (a
            # model the wallet can't pay for is denied). The old default was
            # CODING_MODEL_DEFAULTS["minds_cloud"] = "haiku" (paid), so every
            # out-of-credits account saw "MindsHub failed its last test" even
            # though chat worked on mindshub_air (ENG-576). mindshub_air is the
            # free included model (drawn from the included allowance), so it
            # resolves without depending on wallet balance — the dot then
            # reflects reachability/key validity only. (Testing the user's role
            # model was also rejected in the ENG-577 review for adding
            # false-negatives + token cost.)
            return await _chat_probe(
                f"{chat_url}/chat/completions",
                {
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    **_minds_probe_headers(),
                },
                MINDS_PROBE_MODEL,
            )
    except ProbeFailed as e:
        return ProviderPing(status="fail", detail=e.answer)
    except httpx.HTTPError as e:
        return ProviderPing(status="fail", detail=f"{type(e).__name__}: {e}")
    except Exception as e:
        logger.warning("Provider %s ping error: %s", ptype, e)
        return ProviderPing(status="fail", detail=f"{type(e).__name__}: {e}")
    return ProviderPing(status="fail", detail="unknown provider type")


async def ping_providers(
    providers: list[dict[str, Any]], *, minds_fallback_url: str | None = None
) -> ProviderPingResults:
    """Ping multiple providers in parallel. Returns their results keyed by type."""
    results = await asyncio.gather(
        *[ping_provider(p, minds_fallback_url=minds_fallback_url) for p in providers],
        return_exceptions=True,
    )
    statuses: dict[str, str] = {}
    details: dict[str, str] = {}
    denials: dict[str, GatewayDenial] = {}
    for p, r in zip(providers, results):
        ptype = p["type"]
        if isinstance(r, Exception):
            statuses[ptype] = "fail"
            details[ptype] = f"{type(r).__name__}: {r}"
            denial = None
        else:
            statuses[ptype], details[ptype] = r.status, r.detail
            denial = r.denial
        # Two cards of one type share one slot, and the last card's status
        # wins it. Its denial has to win too, or an earlier card's reason would
        # sit beside a later card's status.
        if denial is None:
            denials.pop(ptype, None)
        else:
            denials[ptype] = denial
    return ProviderPingResults(statuses=statuses, details=details, denials=denials)


# ── Provider credential validation ───────────────────────────────────


async def validate_anthropic(api_key: str, model: str = "claude-sonnet-4-6") -> dict[str, Any]:
    url = "https://api.anthropic.com/v1/messages"
    try:
        vetted = _vets_probe_target(url)
        r = await _probe_send(
            method="POST",
            url=url,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": model, "max_tokens": 20, "messages": [{"role": "user", "content": "ping"}]},
            timeout=httpx.Timeout(15.0),
            vetted=vetted,
            follow_redirects=False,
        )
        if r.status_code in (200, 201):
            return {"ok": True}
        if vetted:
            refused_key = _is_auth_error(r.status_code, _provider_error_message(r))
            return {"ok": False, "error": "Invalid API key" if refused_key else f"HTTP {r.status_code}"}
        return {"ok": False, "error": _provider_error_message(r) or f"HTTP {r.status_code}"}
    except ProbeFailed as exc:
        return {"ok": False, "error": exc.answer}
    except Exception:
        return {"ok": False, "error": CANNOT_CONNECT}


async def validate_minds(api_key: str, base_url: str = "") -> dict[str, Any]:
    base_url = base_url or default_minds_api_host()
    # Probe the real inference path rather than `/models`: listing routes
    # are not deployed on every MindsHub host and 404/401 even for valid
    # keys, which blocked onboarding with a working key. A 1-token chat
    # completion is the same surface a real task exercises.
    try:
        chat_url = f"{minds_chat_base_url(base_url.rstrip('/'))}/chat/completions"
        vetted = _vets_probe_target(chat_url)
        r = await _probe_send(
            method="POST",
            url=chat_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                **_minds_probe_headers(),
            },
            json={"model": MINDS_PROBE_MODEL, "max_tokens": 20,
                  "messages": [{"role": "user", "content": "ping"}]},
            timeout=httpx.Timeout(15.0),
            vetted=vetted,
        )
        # Under ZDR the free probe model is refused, but the key was accepted.
        if _zdr_restricted(r):
            return {"ok": True}
        # A real key whose owner may only view its workspace: say so rather than "invalid".
        if _deny_detail(r) == WORKSPACE_READ_ONLY_DETAIL:
            shown = None if vetted else _provider_error_message(r)
            return {"ok": False, "error": shown or _WORKSPACE_READ_ONLY_FALLBACK}
        if r.status_code in (401, 403):
            return {"ok": False, "error": "Invalid API key"}
        if 200 <= r.status_code < 300:
            return {"ok": True}
        shown = None if vetted else _provider_error_message(r)
        return {"ok": False, "error": shown or f"HTTP {r.status_code}"}
    except ProbeFailed as exc:
        return {"ok": False, "error": exc.answer}
    except Exception:
        return {"ok": False, "error": CANNOT_CONNECT}


async def validate_openai_compatible(api_key: str, base_url: str = "https://api.openai.com/v1",
                                     model: str | None = None,
                                     max_tokens: int | None = None,
                                     probe: bool = False) -> dict[str, Any]:
    """Probe an openai-compatible chat endpoint.

    `probe`: `model` is MindsHub's free probe model rather than one the person
    picked, so a ZDR refusal of it still passes the key.

    `max_tokens` is opt-in, and deliberately not sent by default. It belongs on a
    probe we know the shape of: MindsHub bills per model, so an uncapped probe
    draws a full-length completion from the included allowance every time
    onboarding runs. It does not belong on an arbitrary endpoint, because
    `max_tokens` is not universal — OpenAI's reasoning models reject it and want
    `max_completion_tokens`, and `o3`/`o4-mini` are both in RECOMMENDED_MODELS, so
    sending it unconditionally would report a working key as invalid for exactly
    the models this ticket is about. `validate_provider` passes it on the MindsHub
    fallback only.

    `follow_redirects` matches validate_minds and _chat_probe. Safe on a
    user-supplied base URL because httpx strips `Authorization` on a redirect that
    leaves the origin (`_redirect_headers`), so the key cannot follow a bounce to
    another host.
    """
    try:
        normalized = base_url.rstrip("/")
        chat_url = f"{normalized}/chat/completions" if re.search(r"/v\d", normalized) else f"{normalized}/v1/chat/completions"
        timeout = httpx.Timeout(15.0)
        payload: dict[str, Any] = {"model": model or "gpt-5.5",
                                   "messages": [{"role": "user", "content": "ping"}]}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        # Stamp the connectivity-probe marker on the MindsHub fallback only — the
        # same host-gated reasoning as the token cap above. It is our own header,
        # meaningless to an arbitrary endpoint, and only MindsHub reads it to hide
        # the probe from the Traces list.
        if is_minds_host(normalized):
            headers.update(_minds_probe_headers())
        vetted = _vets_probe_target(chat_url)
        r = await _probe_send(
            method="POST", url=chat_url, headers=headers, json=payload, timeout=timeout, vetted=vetted
        )
        if r.status_code in (200, 201):
            return {"ok": True}
        msg = _provider_error_message(r)
        # The message decides the failure's class either way, but a vetted
        # probe (_vets_probe_target) never shows the upstream's own text.
        shown = None if vetted else msg
        # A ZDR refusal accepted the key: a pass for the probe model, else the model's own failure.
        if is_minds_host(normalized) and _zdr_restricted(r):
            return {"ok": True} if probe else {"ok": False, "error": shown or "Not available under zero data retention"}
        # A real key whose owner may only view its workspace: not an invalid key.
        if is_minds_host(normalized) and _deny_detail(r) == WORKSPACE_READ_ONLY_DETAIL:
            return {"ok": False, "error": shown or _WORKSPACE_READ_ONLY_FALLBACK}
        # Gemini (and some others) return 400 — not 401/403 — for a bad key,
        # so key on an auth-shaped message too, or a bad key reads as an
        # opaque "HTTP 400" the user can't act on. Tight match: a permission
        # or quota message also contains "api key" but is not a bad key
        # (ENG-1145 review).
        if _is_auth_error(r.status_code, msg):
            return {"ok": False, "error": "Invalid API key"}
        return {"ok": False, "error": shown or f"HTTP {r.status_code}"}
    except ProbeFailed as exc:
        return {"ok": False, "error": exc.answer}
    except Exception:
        return {"ok": False, "error": CANNOT_CONNECT}


async def validate_provider(provider: str, api_key: str,
                            base_url: str | None = None,
                            model: str | None = None,
                            *, minds_fallback_url: str | None = None) -> dict[str, Any]:
    """Validate credentials for a given provider type.

    ``minds`` with no ``base_url`` goes to ``minds_fallback_url``, the default
    MindsHub host when it is None, and is refused when it is ""."""
    if provider == "anthropic":
        return await validate_anthropic(api_key, model or "claude-sonnet-4-6")
    if provider == "minds":
        fallback = default_minds_api_host() if minds_fallback_url is None else minds_fallback_url
        if not base_url and not fallback:
            return {"ok": False, "error": "missing MindsHub URL: set MINDS_URL"}
        return await validate_minds(api_key, base_url or fallback)
    if provider == "openai-compatible":
        resolved_base = base_url or "https://api.openai.com/v1"
        # A caller that omits the model against a MindsHub host gets the free
        # probe model. Neither alternative works there: validate_openai_compatible's
        # generic default is not a MindsHub alias so it 404s, and the recommended
        # MindsHub model is paid so a wallet with no balance 402s. Both read back
        # as an invalid key and send a new user to bring-your-own-key with a
        # working key already saved. The connectivity probe above was fixed for
        # this same reason; the validation path never got the same treatment.
        #
        # Only when the model is omitted. An explicit model is always validated
        # as asked, or picking one model in the provider card would silently
        # validate a different one and report a pass the user cannot trust.
        if not model and is_minds_host(resolved_base):
            model = MINDS_PROBE_MODEL
            # Cap it the way validate_minds and _chat_probe do: this probe is
            # MindsHub-bound and otherwise draws a full-length completion from the
            # included allowance on every onboarding attempt. 20 rather than 1 for
            # the reason _chat_probe documents. Only here, because max_tokens is
            # not safe to send to an arbitrary endpoint (see
            # validate_openai_compatible).
            return await validate_openai_compatible(api_key, resolved_base, model, max_tokens=20, probe=True)
        return await validate_openai_compatible(api_key, resolved_base, model)
    return {"ok": False, "error": "Unknown provider"}


# True once openai_compatible_agent_api has logged its warning. Every client
# build asks, and only a restart onto another anton changes the answer.
_warned_responses_transport_missing = False


def openai_compatible_agent_api() -> OpenAICompatibleAPI:
    """The API all agent roles call on an openai_compatible provider.

    COWORK_OPENAI_COMPATIBLE_API asks for it. The Responses API is used only
    when the installed anton reports its Responses path ready, because before
    RESPONSES_TRANSPORT_READY that path dropped truncation recovery,
    tool_result images and trace headers; a cowork-server deployed ahead of
    its anton stays on chat completions, and logs that once. ``is True``: a
    stand-in class must not opt in by accident.
    """
    global _warned_responses_transport_missing
    from anton.core.llm.openai import OpenAIProvider

    from cowork.common.settings.app_settings import get_app_settings

    asked = get_app_settings().openai_compatible_api
    if getattr(OpenAIProvider, "RESPONSES_TRANSPORT_READY", False) is True:
        return asked
    if asked == "responses" and not _warned_responses_transport_missing:
        _warned_responses_transport_missing = True
        logger.warning(
            "Installed anton does not report RESPONSES_TRANSPORT_READY; "
            "openai_compatible planning, coding and router stay on chat completions "
            "although COWORK_OPENAI_COMPATIBLE_API=responses"
        )
    return "chat_completions"


class WebToolKwargs(TypedDict, total=False):
    """The ChatSessionConfig web-tool fields a session sets. A field left out
    keeps anton's default."""

    web_search_enabled: bool
    web_fetch_enabled: bool
    # False: the agent answers from the connected data only (no web tools, no
    # scratchpad web_search(), no internet guidance in its prompt).
    internet_research_enabled: bool


# anton's own setting names, so the CLI and a cowork-server read the same variables.
_WEB_TOOL_ENV = {
    "web_search_enabled": "ANTON_WEB_SEARCH_ENABLED",
    "web_fetch_enabled": "ANTON_WEB_FETCH_ENABLED",
    "internet_research_enabled": "ANTON_INTERNET_RESEARCH_ENABLED",
}
_OFF_VALUES = frozenset({"0", "false", "no", "off"})


def web_tool_kwargs_for(planning_provider: Provider, *, zdr_on: bool = False) -> WebToolKwargs:
    """ChatSessionConfig web-tool kwargs for a session that plans on ``planning_provider``.

    On anton's Responses flavor either web flag becomes OpenAI's hosted
    web_search tool, which reads the web from the provider's side, past the
    deployment's egress gateway (on Azure it runs on Bing). So an
    openai_compatible planning provider that COWORK_OPENAI_COMPATIBLE_API moves
    onto that flavor runs with both off. Every other session keeps anton's
    defaults: MindsHub keeps its native web tools, and direct OpenAI keeps
    what its flavor provides.

    ``ANTON_WEB_SEARCH_ENABLED`` / ``ANTON_WEB_FETCH_ENABLED`` set to a false
    value in the server's env turn that tool off for every session this server
    runs, and ``ANTON_INTERNET_RESEARCH_ENABLED`` turns internet research off;
    they never turn anything on. Under ZDR (*zdr_on*) MindsHub drops native web
    tools, so a session planning there runs with both off. Org turns run in a pod through
    ``anton.cloud_turn``, which doesn't read this env. A field the installed
    anton's ChatSessionConfig lacks is dropped (``supported_kwargs``): passing
    it would fail every turn.
    """
    from anton.core.session import ChatSessionConfig

    return WebToolKwargs(**supported_kwargs(ChatSessionConfig, **web_tool_switches(planning_provider, zdr_on=zdr_on)))


def web_tool_switches(planning_provider: Provider, *, zdr_on: bool = False) -> WebToolKwargs:
    """The web tools this server turns off for a session on `planning_provider`,
    before `web_tool_kwargs_for` drops the fields the installed anton lacks.
    For callers that apply them themselves, such as the direct answer."""
    from cowork.common.settings.user_settings import Provider

    if (
        planning_provider is Provider.OPENAI_COMPATIBLE
        and openai_compatible_agent_api() == "responses"
    ) or (zdr_on and planning_provider is Provider.MINDS_CLOUD):
        # Under ZDR MindsHub drops native web tools, so they would answer from memory.
        kwargs = WebToolKwargs(web_search_enabled=False, web_fetch_enabled=False)
    else:
        kwargs = WebToolKwargs()
    for field, env_name in _WEB_TOOL_ENV.items():
        if os.environ.get(env_name, "").strip().lower() in _OFF_VALUES:
            kwargs[field] = False
    return kwargs


def build_llm_client(
    effort_override: str | None = None, *, model_override: str | None = None,
    settings: UserSettings | None = None,
):
    """Build an Anton LLMClient from the current user settings.

    Shared by the main responses handler and the credential probe handler
    so provider construction logic stays in one place.

    Callers that also derive session policy from settings pass their snapshot
    here, so a concurrent settings update cannot separate that policy from
    the providers it governs. Otherwise settings are loaded at call time.

    ``model_override`` is a per-turn composer selection from the planning
    provider's catalogue. Apply it to roles using that provider only; a role
    configured on a different provider must keep its own compatible model.
    Persisted settings are never modified.

    Reasoning effort is a persisted per-role setting
    (``planning_reasoning_effort`` / ``coding_reasoning_effort``) — chosen in the
    Settings UI beside each model dropdown, just like the model itself. Each
    level is forwarded in the provider's native shape (Anthropic
    ``output_config``, OpenAI ``reasoning`` / ``reasoning_effort``); None leaves
    the model's own default. The router role has its own,
    ``router_reasoning_effort`` (``ROUTER_REASONING_EFFORT`` in local
    tenancy). It reaches history summaries and the route gate, which share
    the router's provider, so it is sent only while the gate runs the router
    model too: always on openai_compatible, elsewhere only at the provider's
    default router model.

    `effort_override`, when set, is the composer's per-task Effort pick — it
    takes precedence over the persisted per-role setting for BOTH planning and
    coding roles for this call, bypassing the stored-vs-resolved staleness
    guard below (an explicit per-task pick is inherently valid for the model
    actually in use this turn, unlike a stale persisted choice that may have
    been made for a different model). With a model override, a coding role
    on a different provider retains its own model and effort.
    """
    from anton.core.llm.anthropic import AnthropicProvider
    from anton.core.llm.client import LLMClient
    from anton.core.llm.openai import OpenAIProvider

    from cowork.common.settings.user_settings import (
        Provider,
        get_user_settings,
        inference_api_key_str,
        provider_api_key,
    )

    if settings is None:
        settings = get_user_settings()
    same_coding_provider = settings.resolved_coding_provider == settings.resolved_planning_provider
    routers = router_model_ids(settings)
    planning_model = model_override or settings.resolved_planning_model
    coding_model = (
        model_override
        if model_override and same_coding_provider
        else settings.resolved_coding_model
    )
    router_model = (
        model_override
        if model_override and settings.resolved_router_provider == settings.resolved_planning_provider
        else settings.resolved_router_model
    )

    # Inspect OpenAIProvider's constructor once per client build for
    # api_key_provider (ENG-2116). Every anton this server can start with has
    # it: it predates the anton.core.artifacts.internal_files constants the
    # server imports at startup. So the check serves only an anton too old to
    # start this server. A signature we cannot inspect is treated as
    # unsupported: omitting a new kwarg is safer than raising TypeError on
    # every MindsHub turn.
    try:
        openai_provider_params = inspect.signature(OpenAIProvider).parameters
    except (TypeError, ValueError):
        openai_provider_params = {}
    supports_api_key_provider = "api_key_provider" in openai_provider_params
    warned_about_static_runtime_credential = False

    # The router shares this transport with planning and coding: its delegate
    # function needs Responses on models that reject tools on chat completions.
    # Its effort remains the operator's choice and its gate budgets still apply.
    agent_api = openai_compatible_agent_api()

    def _transport(
        role: Provider,
        effort: str | None = None,
        *,
        api: OpenAICompatibleAPI = "chat_completions",
    ):
        nonlocal warned_about_static_runtime_credential
        # Only pass reasoning_effort when it's actually set. This keeps
        # build_llm_client compatible with anton builds whose provider __init__
        # predates the kwarg (passing reasoning_effort=None unconditionally would
        # TypeError on every call, taking the whole agent down — not just effort
        # users) and avoids handing an unset effort to a provider that can't take it.
        effort_kw = {"reasoning_effort": effort} if effort else {}
        # Base URL is derived per-provider via provider_base_url() — never by
        # blindly reading the shared openai_base_url slot — so one provider's
        # stale base can't misroute another provider's key (see that helper).
        base = provider_base_url(
            role.value,
            openai_base_url=settings.openai_base_url or "",
            minds_url=settings.minds_url,
        )
        # Key is resolved per-provider via provider_api_key() — each provider
        # reads its own slot (gemini/openai-compatible fall back to the shared
        # openai slot when unset), so configuring one provider can't overwrite
        # or misroute another's key.
        key = provider_api_key(settings, role)
        if role == Provider.MINDS_CLOUD:
            # The construction-time key: an anton without a live supplier keeps it, so it must be the pinned one.
            if key is None:
                raise ValueError(f"{role.label} API key is not configured")
            key = SecretStr(inference_api_key_str(settings, role))
            if not key.get_secret_value():
                # Pinned with no live key: the same Reconnect card a mid-turn loss shows.
                raise _provider_auth_error("The MindsHub credential for this organization is not available.")
            # The runtime credential is local-only by contract. A static
            # settings/env key and every org-mode per-turn credential leave
            # this callback unset and keep their existing lifetime.
            #
            # The live supplier is available only when Anton advertises the
            # constructor kwarg. An anton without it (none can start this
            # server; see supports_api_key_provider above) keeps the
            # construction-time credential and logs that it cannot adopt
            # desktop refreshes; passing the unsupported kwarg would TypeError
            # on every signed-in MindsHub turn.
            #
            # anton passes the same supplier to the scratchpad as its
            # coding_api_key_supplier, so pad-side calls follow it too.
            credential_kw: dict = {}
            if runtime_credential.get_minds_credential() is not None:
                if supports_api_key_provider:
                    credential_kw["api_key_provider"] = (
                        _current_runtime_minds_credential
                    )
                elif not warned_about_static_runtime_credential:
                    logger.warning(
                        "Installed anton does not support a per-request API-key "
                        "supplier; active MindsHub providers will keep their "
                        "construction-time credential until anton is upgraded"
                    )
                    warned_about_static_runtime_credential = True
            # The MindsHub gateway executes web_search / web_fetch server-side
            # over its chat.completions passthrough:
            # - the flavor must be set, or OpenAIProvider defaults to generic,
            #   reports no native web tools, and anton falls back to a
            #   web_search that needs an Exa/Brave key Cowork never asks for;
            # - state it outright rather than deriving it from the base URL —
            #   this branch already knows the endpoint is MindsHub, and a
            #   self-hosted gateway not spelling "mindshub.ai" would otherwise
            #   fall through to generic and lose search entirely.
            return OpenAIProvider(
                api_key=key.get_secret_value(),
                base_url=base,
                flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH,
                **credential_kw,
                **effort_kw,
            )
        if role in (Provider.OPENAI_COMPATIBLE, Provider.GEMINI):
            # anton's openai flavor sends complete() and stream() to the
            # Responses API, where OpenAI and Azure accept function tools with
            # a reasoning effort. Gemini shares this branch and stays on chat
            # completions.
            flavor_kw = (
                {"flavor": OpenAIProvider.FLAVOR_OPENAI}
                if api == "responses" and role == Provider.OPENAI_COMPATIBLE
                else {}
            )
            # A local endpoint authenticates by being reachable, so an
            # openai-compatible provider with a base URL and no key is a valid
            # config, not a broken one.
            #
            # Passing a non-empty string matters: anton drops a falsy api_key,
            # and the SDK then falls back to an ambient OPENAI_API_KEY — which
            # must never be sent to whatever machine the user pointed us at.
            # Derived from the role rather than written as a literal, so it is
            # what it looks like — a marker for an endpoint that authenticates
            # nobody — rather than something a reader or a scanner has to take
            # on trust as "not really a credential".
            if key is None and role == Provider.OPENAI_COMPATIBLE and base:
                return OpenAIProvider(
                    api_key=f"{role.value}-no-auth", base_url=base, **flavor_kw, **effort_kw
                )
            if key is None:
                raise ValueError(f"{role.label} API key is not configured")
            # No base for openai-compatible → OpenAIProvider would silently
            # default to api.openai.com and leak the BYO key to OpenAI. Fail
            # loudly instead (config_status surfaces this as "Set a base URL",
            # but callers don't all gate on config_ready, so enforce it here at
            # the build site too). gemini always has a base (Google), so this
            # only guards openai-compatible.
            if role == Provider.OPENAI_COMPATIBLE and not base:
                raise ValueError("OpenAI-compatible base URL is not configured")
            return OpenAIProvider(
                api_key=key.get_secret_value(), base_url=base, **flavor_kw, **effort_kw
            )
        provider_map = {"anthropic": AnthropicProvider, "openai": OpenAIProvider}
        cls = provider_map.get(role.value)
        if cls is None:
            raise ValueError(f"Unknown provider: {role.value}")
        if key is None:
            raise ValueError(f"{role.label} API key is not configured")
        # base is None for anthropic/openai → SDK default host (OpenAIProvider
        # accepts base_url=None; AnthropicProvider takes no base_url kwarg).
        #
        # Direct OpenAI uses its own transport, the Responses API
        # (FLAVOR_OPENAI), which also enables OpenAI's native web tools and is
        # the only transport on which some models (gpt-6.1-sol) accept tools
        # with a reasoning effort. Gated on the installed anton (pinned to a
        # branch): before RESPONSES_TRANSPORT_READY its Responses path did not
        # report truncation, forward tool_result images or attach Langfuse
        # trace headers, so an older anton keeps the generic chat.completions
        # flavor. `is True`: a stand-in class must not opt in by accident.
        if cls is OpenAIProvider:
            flavor_kw = (
                {"flavor": cls.FLAVOR_OPENAI}
                if getattr(cls, "RESPONSES_TRANSPORT_READY", False) is True
                else {}
            )
            return cls(
                api_key=key.get_secret_value(), base_url=base, **flavor_kw, **effort_kw
            )
        return cls(api_key=key.get_secret_value(), **effort_kw)

    def _make_provider(role: Provider, effort: str | None, *, api: OpenAICompatibleAPI):
        transport = _transport(role, effort, api=api)
        # The same OpenAI transport serves MindsHub, OpenAI, Gemini and arbitrary endpoints.
        # Older Anton versions have no Factory recorder and need no payer label.
        if hasattr(transport, "usage_provider"):
            transport.usage_provider = {
                Provider.MINDS_CLOUD: "mindshub", Provider.OPENAI_COMPATIBLE: "openai-compatible",
            }.get(role, role.value)
        return transport

    # A reasoning-effort level is chosen in the Settings UI for a specific
    # model. When resolution swaps the model out from under the stored choice
    # (provider switch, or a wallet-locked aux model falling back to an
    # affordable one — ENG-1632), the stored effort must not travel with it:
    # the substitute may not advertise that level and the gateway 400s the
    # call. Same-model resolution keeps the effort.
    def _effort_for(stored: str | None, resolved: str | None, effort: str | None):
        return effort if effort and stored == resolved else None

    # Routing & summarization role: the cheap front-model that runs history
    # summarization (and later gates turns). Only pass it when the installed
    # anton's LLMClient accepts the kwargs — older builds predate ENG-648 and
    # would TypeError, taking the whole agent down. When absent, anton falls
    # back to the coding role internally, so behavior is preserved.
    #
    # Its effort is its own: the composer's per-task pick is chosen for the
    # chat model and never reaches the router. The router provider serves two
    # models, though. Summaries run router_model, and the route gate runs
    # resolved_gate_model on the same provider (response_routing's
    # _settings_binding). Off openai_compatible the gate takes the provider's
    # default router model, so the effort, chosen for router_model, rides on
    # the provider only while the gate runs that model too. Anthropic's
    # default, Haiku 4.5, takes no effort at all.
    router_effort = (
        _effort_for(settings.router_model, router_model, settings.router_reasoning_effort)
        if settings.resolved_gate_model == router_model and router_model not in routers
        else None
    )
    router_kw: dict = {}
    try:
        _params = inspect.signature(LLMClient.__init__).parameters
        if "router_provider" in _params:
            router_kw = {
                "router_provider": _make_provider(
                    settings.resolved_router_provider, router_effort, api=agent_api
                ),
                "router_model": router_model,
            }
    except (ValueError, TypeError):
        router_kw = {}

    planning_effort = effort_override or _effort_for(
        settings.planning_model,
        planning_model,
        settings.planning_reasoning_effort,
    )
    if planning_model in routers:
        # A router advertises no effort levels, so none is sent for it.
        planning_effort = None
    coding_effort = (
        effort_override if not model_override or same_coding_provider else None
    ) or _effort_for(
        settings.coding_model,
        coding_model,
        settings.coding_reasoning_effort,
    )
    if coding_model in routers:
        coding_effort = None

    # Use the *resolved* provider/model (not the raw stored fields) so a
    # configured key takes effect even when planning_provider still points at
    # a keyless provider — the same resolution config_status reports, so the
    # readiness gate never claims "ready" for a client that would then throw.
    return LLMClient(
        planning_provider=_make_provider(
            settings.resolved_planning_provider,
            planning_effort,
            api=agent_api,
        ),
        planning_model=planning_model,
        coding_provider=_make_provider(
            settings.resolved_coding_provider,
            coding_effort,
            api=agent_api,
        ),
        coding_model=coding_model,
        **router_kw,
    )


def resolve_stored_key(settings: UserSettings, ptype: str) -> str:
    """Get the stored (unmasked) API key for a UI provider type, as the Test button pings with."""
    from cowork.common.settings.user_settings import (
        UI_TYPE_TO_PROVIDER,
        inference_api_key_str,
    )
    provider = UI_TYPE_TO_PROVIDER.get(ptype)
    if provider is None:
        return ""
    # The key turns bill with: a desktop's ping spends its pinned organization and fails with
    # its turns. Applies the gemini/openai-compatible → openai fallback for single-key configs.
    return inference_api_key_str(settings, provider)
