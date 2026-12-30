import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import re
from collections.abc import Collection
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Callable, NamedTuple, get_args

if TYPE_CHECKING:
    from cowork.db.scoped import TenantScope

from pydantic import Field, PrivateAttr, SecretStr, ValidationInfo, field_validator, model_validator

from cowork.common.settings.app_settings import (
    CATALOG_ROLE_NAMES,
    CODING_MODEL_DEFAULTS,
    IMAGE_MODEL_DEFAULT,
    IMAGE_ROLE,
    MINDS_FREE_MODEL,
    PLANNING_MODEL_DEFAULTS,
    ROLE_MODEL_DEFAULTS,
    ROUTER_MODEL_DEFAULTS,
    VIDEO_DURATION_DEFAULT_S,
    VIDEO_DURATION_MAX_S,
    VIDEO_DURATION_MIN_S,
    VIDEO_MODERATIONS,
    VIDEO_RATIOS,
    VIDEO_RESOLUTIONS,
    VIDEO_ROLE,
    AUDIO_ROLES,
    MUSIC_ROLE,
    SOUND_EFFECTS_ROLE,
    VOICEOVER_ROLE,
    LaunchEnvironmentSource,
    Settings,
    default_minds_url,
    get_app_settings,
)
from cowork.common.settings.runtime_credential import get_minds_credential
from cowork.common.settings.secret_files import SecretFileSettingsSource


class WebSearchProvider(str, Enum):
    """Where the turn's web search runs (ENG-6076): MindsHub's (the early
    search beside the route decision), none (no early search: turns run as
    before it existed, the model keeps its own web search), or the
    organization's own Exa (or Exa-compatible endpoint) or Brave key, which
    the server's early search uses, and anton's fallback ``web_search`` tool
    on in-process turns."""

    MINDSHUB = "mindshub"
    NONE = "none"
    EXA = "exa"
    BRAVE = "brave"


def search_base_url_supported() -> bool:
    """Whether the installed anton takes a search endpoint of the
    organization's own (``exa_base_url``); until it does, saving one is refused."""
    try:
        from anton.config.settings import AntonSettings
    except ImportError:
        return False
    return "exa_base_url" in AntonSettings.model_fields


class Provider(str, Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    OPENAI_COMPATIBLE = "openai_compatible"
    MINDS_CLOUD = "minds_cloud"

    @property
    def label(self) -> str:
        return PROVIDER_LABELS[self]

    @property
    def ui_value(self) -> str:
        """Provider id as exposed to the UI / anton (dashes, not underscores).

        Single source for the ``value.replace("_", "-")`` normalization that was
        otherwise reinvented at every provider boundary (provider_base_url,
        _resolve_coding, the AntonSettings bridge). A future
        provider name can't normalize correctly in one place and wrong in
        another — the latter silently routes to AnthropicProvider."""
        return self.value.replace("_", "-")


PROVIDER_LABELS: dict["Provider", str] = {
    Provider.ANTHROPIC: "Anthropic",
    Provider.OPENAI: "OpenAI",
    Provider.GEMINI: "Gemini",
    Provider.OPENAI_COMPATIBLE: "OpenAI-compatible",
    Provider.MINDS_CLOUD: "MindsHub",
}

_PROVIDER_KEY_FIELDS: dict["Provider", str] = {
    Provider.ANTHROPIC: "anthropic_api_key",
    Provider.OPENAI: "openai_api_key",
    Provider.GEMINI: "gemini_api_key",
    Provider.OPENAI_COMPATIBLE: "openai_compatible_api_key",
    Provider.MINDS_CLOUD: "minds_api_key",
}

# gemini and openai-compatible historically shared the single openai_api_key
# slot (alongside openai), which meant configuring one could overwrite/misroute
# another provider's key. They now have dedicated slots, but we fall back to the
# shared openai_api_key when a dedicated slot is empty so existing single-key
# configs keep working with no migration; isolation kicks in once a distinct key
# is set in the new field.
_SHARED_KEY_FALLBACK_FIELDS = frozenset({"gemini_api_key", "openai_compatible_api_key"})


def _default_provider() -> "Provider":
    """The provider a fresh install starts on.

    Org mode runs MindsHub exclusively (BYOK in cloud is deferred, and the turn
    producer hands the pod a minted minds-cloud credential), so a tenant with
    nothing stored must not default to a BYOK provider it has no key for — that
    reads as "unconfigured" forever and sends every new org into onboarding.
    Desktop keeps its anthropic default.
    """
    return (
        Provider.MINDS_CLOUD
        if get_app_settings().tenancy_mode == "org"
        else Provider.ANTHROPIC
    )


def provider_api_key(settings: "UserSettings", provider: "Provider"):
    """Resolve a provider's API key from its dedicated slot.

    Returns the SecretStr in the provider's own key field; for gemini /
    openai-compatible, falls back to the shared ``openai_api_key`` when their
    dedicated slot is unset (backward compatibility — see above). Returns None
    when nothing is configured.
    """
    field = _PROVIDER_KEY_FIELDS[provider]
    val = getattr(settings, field, None)
    if val is None and field in _SHARED_KEY_FALLBACK_FIELDS:
        return settings.openai_api_key
    return val


def provider_api_key_str(settings: "UserSettings", provider: "Provider") -> str:
    """``provider_api_key`` as a plain unmasked string ('' when unset).

    Most call sites (key reveal, the Test button, the OC model
    overlay) just need the raw value to hand to a client. Folding the
    ``SecretStr → str`` unwrap into one helper removes the per-site inline
    imports and the subtly different empty-handling variants that had drifted
    across reveal_key / resolve_stored_key / recommended_models."""
    val = provider_api_key(settings, provider)
    return val.get_secret_value() if isinstance(val, SecretStr) else ""


def mindshub_url_configured(settings: "UserSettings") -> bool:
    """Whether ``minds_url`` may be used as a MindsHub fallback. A self-hosted
    server uses it only when the operator set it (``MINDS_URL`` or a stored row),
    never the default MindsHub host."""
    if get_app_settings().deployment_kind != "self-hosted":
        return True
    return "minds_url" in settings.model_fields_set and bool(settings.minds_url.strip())


def inference_api_key_str(settings: "UserSettings", provider: "Provider") -> str:
    """The key an LLM call or model listing sends: on a desktop, the turn key pinned to its organization.

    Publishing and comments keep ``provider_api_key_str`` (the session token).
    """
    from cowork.common.settings import runtime_credential

    if provider == Provider.MINDS_CLOUD:
        if runtime_credential.get_minds_credential() is not None:
            return runtime_credential.get_inference_credential() or ""
        if getattr(settings, "_runtime_minds_credential", False):
            # Signed out since these settings loaded: never the login token they copied, only a stored key.
            stored = getattr(settings, "_stored_minds_api_key", None)
            return stored.get_secret_value() if stored else ""
    return provider_api_key_str(settings, provider)


def _defaults_with_declared(
    role: str, compiled: dict[str, str], declared: dict[str, str]
) -> dict[str, str]:
    """``compiled``, with the catalog's declared default over the minds-cloud slot.

    Only that slot moves. The direct providers are BYOK models that are not in
    MindsHub's catalog, so it has nothing to say about them and their defaults stay
    compiled in.

    The compiled value is not dead code underneath: it is what resolves before any
    ``/v1/models`` fetch has been persisted, which is every fresh install on its
    first message, and what resolves when the catalog is unreachable. Demoted, not
    retired.
    """
    if role not in declared:
        return compiled
    return {**compiled, Provider.MINDS_CLOUD.value: declared[role]}


def minds_role_start_models(
    *, declared: dict[str, str], enabled_map: dict[str, bool], blocked: Collection[str] = frozenset()
) -> list[str]:
    """The model each minds-cloud role starts on, in ``AGENT_ROLE_ORDER``.

    Ordered by ``ROLE_MODEL_DEFAULTS``, which is built in that order, so the list
    lines up with the ``recommendedPair`` slots without anyone counting them.

    What the picker is served as ``recommendedPair``, and it goes through the same
    two steps resolution does: the declared default replaces the compiled one, then
    availability adjusts it. Both steps matter to the picker, because the desktop
    writes these values back as explicit model pins when a save repoints a role
    onto MindsHub. Served unadjusted, it would show, and then pin, a model the
    wallet cannot pay for while turns ran something else.

    Calls ``_enabled_aware_default`` directly rather than going through
    ``_resolved_model(..., wallet_aware=True)`` the way the three
    ``resolved_*_model`` properties do. The two agree here because a default is
    only ever read where nothing is stored, and ``wallet_aware`` decides what
    happens to a STORED id the availability map does not affirm. There is no
    stored id on this path, so the extra step has nothing to act on.
    """
    return [
        _enabled_aware_default(
            Provider.MINDS_CLOUD.value,
            _defaults_with_declared(role, compiled, declared),
            enabled_map,
            blocked,
        )
        or ""
        for role, compiled in ROLE_MODEL_DEFAULTS.items()
    ]

def _id_set(stored: str | None) -> frozenset[str]:
    """A stored JSON list of model ids; anything unreadable reads as empty."""
    try:
        raw = json.loads(stored or "[]")
    except (ValueError, TypeError):
        return frozenset()
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(v for v in raw if isinstance(v, str) and v)


def _first_available_model(
    enabled_map: dict[str, bool], blocked: Collection[str] = frozenset()
) -> str | None:
    """First enabled model in map order, else the first served one not blocked, else None.

    The map lists the full ``/v1/models`` catalogue in the gateway's ranking, so
    its first enabled entry is the affordable baseline; when nothing is enabled the
    first key is still a served (locked) model — recoverable via top-up, unlike a
    retired id that 404s every turn. Empty map → None. A ``blocked`` id (zero
    data retention) is never unlocked by a top-up, so a locked pick skips it,
    and a map where every served id is blocked → None.
    """
    return next(
        (m for m, en in enabled_map.items() if en),
        next((m for m in enabled_map if m not in blocked), None),
    )


def _enabled_aware_default(
    provider_value: str,
    defaults: dict[str, str],
    enabled_map: dict[str, bool],
    blocked: Collection[str] = frozenset(),
) -> str | None:
    """The provider's canonical default model, adjusted for availability.

    MindsHub marks a model the org's wallet can't currently pay for (or whose
    free allowance is exhausted) as ``enabled: false`` from ``/v1/models``, so
    blindly handing out the canonical default could be denied every turn. When
    the cached availability map (``minds_model_enabled``) marks the default as
    disabled — OR simply doesn't list it, meaning gone (renamed/retired), not
    degraded data — fall back to the first enabled model in the map. That map
    preserves the gateway's ``/v1/models`` ordering (a remote order we neither
    control nor pin), so this is the first model MindsHub itself ranks that the
    wallet can actually pay for: a free-tier wallet, with the paid aliases ahead
    of it marked disabled, lands on the free/baseline model. An empty/absent map
    (no tier data at all) leaves the default untouched. Applies only to
    minds-cloud: direct (BYOK) providers have no such availability map.

    Org mode requires the same positive evidence, but falls back to
    MINDS_FREE_MODEL instead, so a credit-less org isn't charged. When zero data
    retention blocks the free model, org mode takes the first allowed model, or
    None when every served model is blocked.
    """
    default = defaults.get(provider_value)
    if provider_value != Provider.MINDS_CLOUD.value:
        return default
    if get_app_settings().tenancy_mode == "org":
        if default is not None and enabled_map.get(default) is True:
            return default
        # Free model, unless a known catalogue no longer serves it (retired, 404s
        # every turn) or zero data retention refuses it: then hand out a served model.
        if enabled_map and (MINDS_FREE_MODEL not in enabled_map or MINDS_FREE_MODEL in blocked):
            served = _first_available_model(enabled_map, blocked)
            if served is not None:
                return served
            if MINDS_FREE_MODEL in blocked:
                return None  # Every served model is blocked: the "select a model" gate.
        return MINDS_FREE_MODEL
    return _availability_adjusted(default, enabled_map, blocked)


def _availability_adjusted(
    default: str | None, enabled_map: dict[str, bool], blocked: Collection[str] = frozenset()
) -> str | None:
    """``default``, moved off a model the availability map says cannot be used.

    The desktop half of ``_enabled_aware_default``, and the whole rule for the
    image role, which has no free model for org mode to fall back to: every
    image alias bills the wallet, so a locked image default is kept (it is
    refused with a top-up path) rather than swapped for a chat model.
    """
    if not enabled_map:
        return default
    if default is None or enabled_map.get(default) is True:
        return default
    for model_id, enabled in enabled_map.items():
        if enabled:
            return model_id
    # Nothing affordable. A still-served (locked) default is kept — it 402s with a
    # top-up path. A default absent from this non-empty catalogue is retired and
    # would 404 every turn, and a blocked one is refused for good, so fall back
    # to a served model instead.
    if default is not None and (default not in enabled_map or default in blocked):
        served = _first_available_model(enabled_map, blocked)
        if served is not None:
            return served
    return default


def _resolved_model(
    resolved_provider: "Provider",
    preferred_provider: "Provider",
    user_model: str | None,
    defaults: dict[str, str],
    enabled_map: dict[str, bool] | None = None,
    *,
    wallet_aware: bool = False,
    blocked: Collection[str] = frozenset(),
    routers: Collection[str] = frozenset(),
) -> str | None:
    """Resolve a role's model given the readiness resolver's provider switch.

    ``routers`` may be kept as a stored pin but are never a fallback or default.

    The single load-bearing rule, shared by every resolved_*_model property so
    it can't drift between the roles:

      - provider NOT switched → keep the user's chosen model (but see
        ``wallet_aware`` below).
      - provider switched → use the resolved provider's canonical default
        (availability-adjusted via _enabled_aware_default, so switching an
        account onto minds-cloud never lands on a locked model).
        NEVER fall back to the original provider's model — that would hand e.g.
        a Claude id to an openai-compatible / MindsHub endpoint (misrouting).
      - resolved provider has no canonical default (openai-compatible) → None,
        so config_status's model gate reports "select a model" rather than
        silently running a wrong model.

    ``wallet_aware`` (ENG-1632, now all three roles). A stored minds-cloud
    model the availability map marks ``enabled: false`` is guaranteed to be
    denied on every call — either because the wallet can't pay / allowance is
    spent, OR because the id isn't a MindsHub model at all (absent from a
    non-empty map counts as unavailable; see the probe note below). When a
    strictly-enabled model exists in the map, resolve to it instead of the
    doomed stored value; when nothing is enabled (fully drained account) or
    the map is absent/degraded, keep the stored value — degraded metadata
    must never change behavior. The stored row is never rewritten, so a
    topped-up wallet (``enabled: true`` on the next settings load) restores
    the stored model automatically.

    Originally auxiliary-roles-only (coding, router): they're invisible in
    default mode, so a stuck pin 402s every turn with no way for the user to
    see or fix it, surfacing as a spurious "internal error". Planning was
    deliberately exempted at the time — "an explicit choice is never
    rewritten" holds because planning is visible in the picker and has the
    pick-it-and-see-"Needs credits" lane (ENG-1248) — but that reasoning
    assumed the stored id was chosen for the CURRENT provider. MindsHub SSO
    sign-in breaks that assumption: it rewrites planning_provider to
    minds_cloud without touching the paired planning_model, so a pre-sign-in
    BYOK pick (e.g. an Anthropic id) survives untouched and 404s the gateway
    on every turn — never reaching the picker's "Needs credits" lane at all,
    since that lane is for a real MindsHub model the wallet can't currently
    afford, not a foreign id. Planning now gets the same fallback; the
    "Needs credits" lane is unaffected — it's a separate, still-visible
    per-model tag (``modelEnabled``) on the picker, not this resolution path.
    """
    walk = {k: v for k, v in (enabled_map or {}).items() if k not in routers}
    if resolved_provider == preferred_provider and user_model:
        enabled = enabled_map or {}
        if wallet_aware and resolved_provider == Provider.MINDS_CLOUD and enabled:
            # Map keys are bare ids (/v1/models never emits the retired
            # "latest:" prefix), but login-era pins still carry it — strip it
            # for the probe or those pins silently escape the fallback.
            #
            # ABSENT from a non-empty map counts as unavailable, unlike
            # _enabled_aware_default's absent-means-available rule. The two
            # look inconsistent but probe different things: that rule probes
            # OUR canonical default (a guaranteed-served id — absence there
            # means an older gateway), this one probes a USER-STORED id that
            # can be anything (the drpconcepcion cohort stored a Gemini id
            # against minds-cloud and 404'd every aux call — an id the map
            # can never mark false because the gateway doesn't serve it).
            # The map is written from the full /v1/models catalogue, so
            # absence genuinely means "not served"; the non-empty guard keeps
            # the degraded-metadata rule intact.
            bare = user_model.removeprefix("latest:")
            if not enabled.get(bare, False):
                # First enabled entry in map order. The real guarantee here is
                # NOT "the gateway lists the free model first" (it doesn't, and
                # the ranking changes per deployment): it is that enablement
                # tracks affordability, so on a locked wallet only free-bucket
                # models are enabled and the first enabled entry is affordable
                # by construction. Embedding rows never
                # reach this map — filtered at construction in
                # fetch_minds_models (_is_embedding_row).
                fallback = next((mid for mid, en in walk.items() if en), None)
                if fallback:
                    return fallback
                # Nothing affordable. A still-served (locked) pin is kept below. But
                # an id absent from this non-empty catalogue is retired/foreign and
                # 404s every turn with no recovery, so hand out a served model
                # instead of a dead id. A blocked pin is refused for good too.
                if bare not in enabled or bare in blocked:
                    return _first_available_model(walk, blocked) or user_model
        return user_model
    # No explicit choice (or provider switched): the resolved provider's default,
    # availability-adjusted. openai-compatible has no default -> None, so the
    # "select a model" gate still fires for it.
    return _enabled_aware_default(resolved_provider.value, defaults, walk, blocked)

# Provider types as exposed to the UI (uses dashes, not underscores)
UI_PROVIDER_TYPES = ("minds-cloud", "anthropic", "openai", "gemini", "openai-compatible")

UI_PROVIDER_TYPE_LABELS: dict[str, str] = {
    "minds-cloud": "MindsHub",
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "gemini": "Gemini",
    "openai-compatible": "OpenAI-compatible",
}

UI_TYPE_TO_PROVIDER: dict[str, "Provider"] = {
    "anthropic": Provider.ANTHROPIC,
    "openai": Provider.OPENAI,
    "gemini": Provider.GEMINI,
    "openai-compatible": Provider.OPENAI_COMPATIBLE,
    "minds-cloud": Provider.MINDS_CLOUD,
}


logger = logging.getLogger(__name__)

#: A voice id as ElevenLabs spells one (``21m00Tcm4TlvDq8ikWAM``).
_VOICE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: The variable each audio role's model reaches Anton in (ENG-6108).
AUDIO_ENV_NAMES = {
    MUSIC_ROLE: "ANTON_AUDIO_MUSIC_MODEL",
    SOUND_EFFECTS_ROLE: "ANTON_AUDIO_SFX_MODEL",
    VOICEOVER_ROLE: "ANTON_AUDIO_VOICEOVER_MODEL",
}


class _DynamicOptions:
    """Annotated metadata marker for fields whose valid options are resolved lazily from a callable."""

    def __init__(self, fn: Callable[[], list[str]]) -> None:
        self._fn = fn

    def get(self) -> list[str]:
        return self._fn()


class _OrgScoped:
    """Annotated marker: this setting is org-level config (admin-owned) rather
    than a personal preference. Untagged fields are per-user; SecretStr
    credentials are org regardless. Read by setting_is_org_scoped."""


ORG = _OrgScoped()


class _OperatorPinned:
    """Annotated marker: the operator sets this for the whole deployment (the
    model, its endpoint, memory and cost, and how the agent acts: act_first,
    proactive_dashboards, inline_visuals, proactive_mode), so a personal partition reads and
    writes it on the global row and never keeps a row of its own. SecretStr
    credentials are pinned regardless. Read by setting_is_operator_pinned."""


PINNED = _OperatorPinned()


def _harness_options() -> list[str]:
    from cowork.harnesses.base import available_harness_ids
    return available_harness_ids()


_warned_unknown_harness: set[tuple[str, str]] = set()
# Set by SettingService while validating an incoming write, so a bad PUT is
# rejected while a stale stored value still loads. pydantic-settings drops
# model_validate's `context`, hence a contextvar rather than ValidationInfo.
_reject_unknown_harness: ContextVar[bool] = ContextVar("_reject_unknown_harness", default=False)


@contextmanager
def reject_unknown_harness():
    token = _reject_unknown_harness.set(True)
    try:
        yield
    finally:
        _reject_unknown_harness.reset(token)


def _known_harness_or_anton(value: str, field: str) -> str:
    # "anton" is always registered, so the common case skips the harness import.
    if value == "anton" or value in _harness_options():
        return value
    if (field, value) not in _warned_unknown_harness:
        _warned_unknown_harness.add((field, value))
        logger.warning("Unknown harness %r for %s; using 'anton'", value, field)
    return "anton"


def _channels_harness_default() -> str:
    value = get_app_settings().channels_harness or "anton"
    return _known_harness_or_anton(value, "channels_harness")


def _coding_engine_options() -> list[str]:
    # Imported lazily so normal Cowork settings startup does not import or
    # launch a coding runtime. The registry only reports functional adapters;
    # future engines become additive here without UI conditionals.
    from cowork.coding.engines.registry import engine_registry

    return engine_registry.ids()


# ── .env ↔ DB setting aliases ────────────────────────────────────────
#
# One canonical map of DB setting key → its ANTON_* .env variable name, for
# every field that overlaps between AntonSettings (.env, read by the standalone
# ``anton`` CLI) and UserSettings (DB). This is the single source the .env→DB
# seed (``migrations``), the ``POST /settings/raw`` merge sync, and the client
# all derive from. The same map was previously hand-maintained in both
# ``migrations._ENV_TO_SETTING`` and the client's ``syncSettings.ts`` — the two
# had already drifted (the client copy silently omitted gemini, the OpenAI-
# compatible key, router_provider, memory_enabled, act_first, proactive_
# dashboards and publish_url), which is exactly the class of bug ENG-941/ENG-1125
# retires.
#
# planning_model / coding_model / image_model are DELIBERATELY absent (ENG-739):
# a model in .env is CLI-only and must never ride a bulk .env→DB sync, or a
# login / token-refresh would re-pin a picker choice from a stale line.
#
# max_tool_rounds / max_continuations / max_turn_tokens are DELIBERATELY absent
# too, for the
# ENG-739 reason plus a harder failure mode: anton's own CoreSettings accepts
# any int, so a stale anton-CLI line like ANTON_MAX_TOOL_ROUNDS=1000 in the
# shared ~/.cowork/.env is valid for the CLI but fails UserSettings' bounds —
# and because sync_env_vars_to_db validates every mapped key and raises on the
# first failure, one such line would 400 every credential push / token
# refresh. Budgets enter the DB only via explicit writes (Settings UI / API).
#
# General inclusion rule: a key belongs here only if (a) every value anton's
# own settings accept for it is also valid for UserSettings, and (b)
# re-syncing a stale .env line can never override a choice the user made in
# the product. When in doubt, leave it out — .env lines still work for the
# standalone anton CLI.
#: Lowest non-zero per-turn spend ceiling a user may set (ENG-1286). Mirrored by
#: `BUDGET_FIELDS.maxTurnTokens.min` in cowork's `settingsTransform.js`; the two
#: are asserted equal in `tests/test_agent_budget_settings.py`.
TURN_CEILING_FLOOR = 750_000

SETTING_ENV_ALIASES: dict[str, str] = {
    "anthropic_api_key": "ANTON_ANTHROPIC_API_KEY",
    "openai_api_key": "ANTON_OPENAI_API_KEY",
    "openai_compatible_api_key": "ANTON_OPENAI_API_KEY_CUSTOM",
    "gemini_api_key": "ANTON_GEMINI_API_KEY",
    "minds_api_key": "ANTON_MINDS_API_KEY",
    "planning_provider": "ANTON_PLANNING_PROVIDER",
    "coding_provider": "ANTON_CODING_PROVIDER",
    "router_provider": "ANTON_ROUTER_PROVIDER",
    "minds_url": "ANTON_MINDS_URL",
    "openai_base_url": "ANTON_OPENAI_BASE_URL",
    "memory_enabled": "ANTON_MEMORY_ENABLED",
    "memory_mode": "ANTON_MEMORY_MODE",
    "episodic_memory": "ANTON_EPISODIC_MEMORY",
    "proactive_dashboards": "ANTON_PROACTIVE_DASHBOARDS",
    "act_first": "ANTON_ACT_FIRST",
    "publish_url": "ANTON_PUBLISH_URL",
    "artifact_autopublish_enabled": "ANTON_ARTIFACT_AUTOPUBLISH",
}

# Inverse view (ANTON_* .env var → DB setting key) for .env-first callers, i.e.
# the first-boot migration seed and the ``POST /settings/raw`` merge sync.
ENV_ALIAS_TO_SETTING: dict[str, str] = {v: k for k, v in SETTING_ENV_ALIASES.items()}


def normalize_provider_value(val: str, *, minds_key_present: bool, minds_endpoint: bool = True) -> str:
    """Translate a .env / UI provider string to the DB ``Provider`` enum value.

    The single home for the hyphen→underscore canonicalization plus the
    legacy ``openai-compatible`` spelling of ``minds_cloud``. Desktop imports
    also check which endpoint the role uses. This was reimplemented in
    ``migrations._normalize_provider_value``, the client's ``syncSettings.ts``,
    and ``settingsTransform.js`` — three copies that could disagree, silently
    routing a provider to the wrong client (the inverse direction, DB→UI, is
    ``Provider.ui_value``).
    """
    canonical = val.replace("-", "_")
    if canonical == Provider.OPENAI_COMPATIBLE.value and minds_key_present and minds_endpoint:
        return Provider.MINDS_CLOUD.value
    return canonical


class UserSettings(Settings):
    # A runtime token must disappear from a turn snapshot when the desktop
    # clears it. Stored keys keep their normal snapshot semantics.
    _runtime_minds_credential: bool = PrivateAttr(default=False)
    _stored_minds_api_key: SecretStr | None = PrivateAttr(default=None)
    # The recommended-model catalog and per-provider model defaults are
    # global, application-level config and live in app_settings
    # (RECOMMENDED_MODELS / RECOMMENDED_PAIR / *_MODEL_DEFAULTS).

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        # Only local reads process env (live, then as captured at launch); a
        # shared server's injected provider secrets would otherwise leak into
        # every tenant's settings. Fail closed: anything not local is DB-only.
        # A credential whose file the process environment names wins over the
        # environment and every .env (cowork.common.settings.secret_files).
        if get_app_settings().tenancy_mode == "local":
            return (
                init_settings,
                SecretFileSettingsSource(settings_cls),
                env_settings,
                LaunchEnvironmentSource(settings_cls),
                dotenv_settings,
                file_secret_settings,
            )
        return (init_settings,)

    # ── Provider / model settings ──

    anthropic_api_key: SecretStr | None = Field(
        default=None,
        title="Anthropic API Key",
        description="API key for Anthropic Claude models. Required if not using OpenAI.",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        title="OpenAI API Key",
        description="API key for OpenAI models. Required if not using Anthropic.",
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        title="Gemini API Key",
        description="API key for Google Gemini (via its OpenAI-compatible endpoint). "
        "Falls back to the OpenAI key slot when unset.",
    )
    openai_compatible_api_key: SecretStr | None = Field(
        default=None,
        title="OpenAI-compatible API Key",
        description="API key for a custom OpenAI-compatible endpoint. "
        "Falls back to the OpenAI key slot when unset.",
    )
    minds_api_key: SecretStr | None = Field(
        default=None,
        title="MindsHub API Key",
        description="API key for MindsHub. Required if using MindsHub as a provider.",
    )
    minds_url: Annotated[str, ORG, PINNED] = Field(
        default_factory=default_minds_url,
        title="MindsHub URL",
        description="Base URL for the MindsHub API.",
    )
    planning_provider: Annotated[Provider, ORG, PINNED] = Field(
        default_factory=_default_provider,
        title="Planning Provider",
        description="The provider to use for the reasoning/planning model.",
    )
    planning_model: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Planning Model",
        description="The reasoning model used for planning. Defaults to the recommended model for the selected provider.",
    )
    coding_provider: Annotated[Provider, ORG, PINNED] = Field(
        default_factory=_default_provider,
        title="Coding Provider",
        description="The provider to use for the coding model.",
    )
    coding_model: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Coding Model",
        description="The coding model. Defaults to the recommended model for the selected provider.",
    )
    coding_agent_engine: Annotated[str, _DynamicOptions(_coding_engine_options)] = Field(
        default="codex",
        title="Coding Agent",
        description="The agent engine used by the separate Code workspace.",
    )
    coding_agent_model: Annotated[str, PINNED] = Field(
        default="gpt",
        min_length=1,
        max_length=256,
        title="Coding Agent Model",
        description="The MindsHub Inference model used by the selected coding agent.",
    )
    planning_reasoning_effort: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Planning Reasoning Effort",
        description=(
            "Opaque reasoning-effort level for the planning model (e.g. 'low' | "
            "'medium' | 'high'). None uses the model's default. Only meaningful for "
            "models that advertise effort levels."
        ),
    )
    coding_reasoning_effort: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Coding Reasoning Effort",
        description=(
            "Opaque reasoning-effort level for the coding model. None uses the "
            "model's default. Only meaningful for models that advertise effort levels."
        ),
    )
    router_reasoning_effort: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Routing & Summarization Reasoning Effort",
        description=(
            "Opaque reasoning-effort level for the router model, which runs "
            "history summarization. The composer's per-task pick never applies "
            "to it. None or empty sends no effort, which a model that doesn't "
            "reason needs: it refuses any reasoning_effort. The route gate "
            "shares the router's provider but runs resolved_gate_model, so the "
            "effort is sent only while that is the router model: always on "
            "openai-compatible, elsewhere only at the provider's default router "
            "model. Choose an effort supported by the model and the deployment's "
            "API. Some models require Responses for the gate's function tool, "
            "and some reject 'none'. Cowork sends the configured effort unchanged."
        ),
    )
    # Router role: the cheap front-model that runs history summarization (and
    # later gates each turn, respond-vs-delegate). Selectable so a user can
    # point routing + summarization at a cheap model independently of the
    # coding (scratchpad) model. Falls back to the coding role in anton when
    # unset, so leaving these at defaults is behavior-preserving.
    router_provider: Annotated[Provider, ORG, PINNED] = Field(
        default_factory=_default_provider,
        title="Routing & Summarization Provider",
        description="The provider for the routing/summarization model.",
    )
    router_model: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Routing & Summarization Model",
        description=(
            "The cheap model used for history summarization. The pre-Anton route "
            "gate does NOT run on it — it takes the role's fast default for the "
            "provider (see resolved_gate_model), except on openai-compatible, "
            "where this is the only model there is. Defaults to the recommended "
            "model for the selected provider (MindsHub → MindsHub Air; other "
            "providers → their smallest model). Outside MindsHub mode it can be "
            "set with the ROUTER_MODEL environment variable, meant for an own "
            "inference provider: Settings hides the choice once turns are "
            "routed by Jev or an own decision model."
        ),
    )
    # Image role: the model the agent's generate_image tool and the scratchpad's
    # image helper draw with. No provider of its own, because MindsHub is the
    # only gateway that serves image models; Anton calls it with the MindsHub key
    # and URL it already holds.
    image_model: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Image Model",
        description=(
            "The model used to generate and edit images. Defaults to the image model "
            "MindsHub recommends."
        ),
    )
    # Video role (ENG-6075): the model the scratchpad's video helper and the
    # generate-clip dialog render with. MindsHub only, like the image role, and
    # with no compiled default: unset follows the catalog's declared video
    # default, and with none there is no video model (video_model_for_agent).
    video_model: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Video Model",
        description=(
            "The model used to generate video clips. Video models bill per generated "
            "second and are not covered by zero data retention. Defaults to the video "
            "model MindsHub recommends, if any."
        ),
    )
    # The video profile: what a clip is made with when the request names nothing else.
    video_duration: Annotated[int, PINNED] = Field(
        default=VIDEO_DURATION_DEFAULT_S,
        ge=VIDEO_DURATION_MIN_S,
        le=VIDEO_DURATION_MAX_S,
        title="Video Duration",
        description=f"Seconds per generated clip, {VIDEO_DURATION_MIN_S} to {VIDEO_DURATION_MAX_S}.",
    )
    video_ratio: Annotated[str, PINNED] = Field(
        default=VIDEO_RATIOS[0],
        title="Video Aspect Ratio",
        description=f"The shape of a generated clip: {', '.join(VIDEO_RATIOS)}.",
    )
    video_resolution: Annotated[str, PINNED] = Field(
        default=VIDEO_RESOLUTIONS[0],
        title="Video Resolution",
        description=f"The resolution of a generated clip: {', '.join(VIDEO_RESOLUTIONS)}.",
    )
    video_moderation: Annotated[str, PINNED] = Field(
        default=VIDEO_MODERATIONS[0],
        title="Video Moderation",
        description=f"How strictly the video model moderates: {', '.join(VIDEO_MODERATIONS)}.",
    )
    # The organization's switch for video generation: off, neither the agent
    # nor anyone in the app generates video, whatever model is set.
    video_generation_enabled: Annotated[bool, ORG] = Field(
        default=True,
        title="Video Generation",
        description=(
            "Let people and the agent generate video clips with the video model. Clips "
            "bill per generated second and are not covered by zero data retention."
        ),
    )
    # Audio roles (ENG-6108): music, sound effects and voice-over, generated
    # through MindsHub (ElevenLabs). The music model may be picked; sound
    # effects and voice-over follow the catalog's declared default. Like video,
    # no compiled default: with none declared there is no such model.
    music_model: Annotated[str | None, PINNED] = Field(
        default=None,
        title="Music Model",
        description=(
            "The model used to generate music for videos. Audio models are not covered "
            "by zero data retention. Defaults to the music model MindsHub recommends, if any."
        ),
    )
    # The organization's switch for generated audio (music, sound effects and
    # voice-over), apart from video's: off, the agent uses its built-in synth.
    music_generation_enabled: Annotated[bool, ORG] = Field(
        default=True,
        title="Music Generation",
        description=(
            "Let people and the agent generate music, sound effects and voice-overs. "
            "Generated audio bills per use and is not covered by zero data retention."
        ),
    )
    # The person's remembered voice-over voice: the picker's last choice, the
    # agent's default (ANTON_VOICEOVER_VOICE). Per person.
    voiceover_voice_id: str = Field(
        default="",
        max_length=64,
        title="Voice-over Voice",
        description="The voice a voice-over is spoken in, unless the request names another.",
    )
    voiceover_voice_name: str = Field(
        default="",
        max_length=100,
        title="Voice-over Voice Name",
        description="The name of the voice-over voice, as the voice list shows it.",
    )
    harness: Annotated[str, _DynamicOptions(_harness_options), ORG] = Field(
        default="anton",
        title="Harness",
        description="The AI harness used to generate responses.",
    )
    channels_harness: Annotated[str, _DynamicOptions(_harness_options), ORG] = Field(
        default_factory=_channels_harness_default,
        title="Channel Agent",
        description="The AI harness that serves messaging-channel conversations.",
    )

    # ── UI preferences ──

    greeting: str = Field(
        default="Let's knock something off your list",
        title="Greeting",
        description="The greeting message shown on the home screen.",
    )
    tone: str = Field(
        default="balanced",
        title="Tone",
        description="The conversational tone for responses.",
    )
    auto_pin: bool = Field(
        default=True,
        title="Auto Pin",
        description="Automatically pin important items.",
    )
    show_dots: bool = Field(
        default=True,
        title="Show Dots",
        description="Show dot grid background.",
    )
    show_counters: bool = Field(
        default=True,
        title="Show Counters",
        description="Show counters in the UI.",
    )
    show_figure_sources: bool = Field(
        default=True,
        title="Show Figure Sources",
        description="Mark each figure in an answer with the steps it came from, and flag figures with no source.",
    )
    schedule_keep_awake: bool = Field(
        default=True,
        title="Keep Awake For Scheduled Tasks",
        description=(
            "Keep the desktop from idle-sleeping while a scheduled task is running "
            "or about to run."
        ),
    )
    schedule_notify_failed: bool = Field(
        default=True,
        title="Notify On Failed Scheduled Runs",
        description="Post a notice when one of your scheduled tasks fails or stops before finishing.",
    )
    schedule_notify_succeeded: bool = Field(
        default=False,
        title="Notify On Successful Scheduled Runs",
        description="Post a notice when one of your scheduled tasks finishes successfully.",
    )
    nav_title: str = Field(
        default="",
        title="Nav Title",
        description="Sidebar title text. Empty uses the default, MindsHub.",
    )
    nav_title_color: str = Field(
        default="",
        title="Nav Title Color",
        description="Sidebar title color (hex). Empty follows the theme's default text color.",
    )
    nav_logo: str = Field(
        default="",
        title="Nav Logo",
        description="Sidebar logo image as a data URI. Empty shows no logo.",
    )
    favicon: str = Field(
        default="",
        title="Browser Tab Icon",
        description="Browser tab icon as a data URI. Empty uses the page's original icon.",
    )
    show_theme_toggle: bool = Field(
        default=True,
        title="Show Theme Toggle",
        description="Show the floating light/dark theme toggle button.",
    )
    show_8bit_toggle: bool = Field(
        default=True,
        title="Show 8-Bit Toggle",
        description="Show the floating 8-bit style toggle button.",
    )
    show_coding_mode_toggle: bool = Field(
        default=True,
        title="Show Coding Mode Toggle",
        description="Show the floating coding-mode toggle button.",
    )
    accent_variant: str = Field(
        default="aqua",
        title="Accent Variant",
        description="UI accent color variant.",
    )
    memory_enabled: Annotated[bool, PINNED] = Field(
        default=True,
        title="Memory Enabled",
        description="Enable conversation memory.",
    )
    # The agent's browser. Untagged, so per-user in org mode and the single
    # global row on desktop, like `hub_workspace_id`: whether the agent may use
    # a browser is the person's own choice. Off by default while the browser
    # is in beta; once on, it only does something where a browser is
    # available, the browser router on the web or the desktop app's own
    # browser (cowork.services.browser).
    browser_enabled: bool = Field(
        # Beta: off until the person turns it on in Settings.
        default=False,
        title="Browser Enabled",
        description="Let the agent use a browser, shown beside the chat (beta).",
    )
    # Untagged like browser_enabled: the person's own choice. The app reads it
    # (as browserApproveSteps) to decide whether a browser step waits for the
    # person's approval. This server stores it, and a write of it as false
    # stamps browser_approve_steps_off_at below.
    browser_approve_steps: bool = Field(
        default=True,
        title="Approve Browser Steps",
        description="Ask before the agent's browser steps run.",
    )
    # Untagged (user scope) like browser_approve_steps. SettingService
    # (_stamp_approvals_off) stamps it, by this server's clock, on every write
    # of browser_approve_steps as false, and the settings routes refuse a
    # client's write of it. The app reads it as browserApproveStepsOffAt and
    # approves for the person only a step held after it, by the `at_ms` this
    # server puts on the step's event. "" until approvals first go off, and a
    # string, not 0, so an unset stamp approves nothing.
    browser_approve_steps_off_at: str = Field(
        default="",
        max_length=20,
        title="Browser Approvals Off Since",
        description="When the person last turned browser step approvals off, epoch milliseconds.",
    )
    # Untagged like browser_enabled. The app reads it (as
    # browserOnlyWhenNeeded): on, the browser pane opens by itself only when
    # it is the person's turn, and a turn's browser steps show as one row.
    browser_only_when_needed: bool = Field(
        default=True,
        title="Show The Browser Only When Needed",
        description="Show the agent's browser only when it needs the person.",
    )
    # Untagged like browser_enabled. On, a desktop turn with the app's own
    # browser shows the agent its lessons for each site and learns new ones
    # after the turn, into the person's own folder. Apart from memory settings.
    learn_from_sites: bool = Field(
        default=True,
        title="Learn From Sites",
        description="Let the agent keep short lessons about the sites it uses, to waste fewer steps next time.",
    )
    # Talk to your Mac or PC (ENG-5748, ENG-5822). Untagged like browser_enabled: whether the
    # agent may drive this computer is the person's own choice. Off by default; once
    # on, it only does something on the desktop, for a turn the floating widget
    # sends with `computer: true`, while the app's computer bridge is
    # registered (PUT /runtime-credential/computer; cowork.services.computer).
    computer_control_enabled: bool = Field(
        default=False,
        title="Computer Control Enabled",
        description="Let the agent see and control this computer from the floating voice widget (beta).",
    )
    # Which risky clicks the app's guard asks about, once, at the click (pill
    # or voice), while computer control runs. The person's own, like
    # computer_control_enabled; the server never asks itself.
    computer_ask_before_delete: bool = Field(
        default=True,
        title="Ask Before Deleting",
        description="Computer control asks before deleting anything.",
    )
    computer_ask_before_buy: bool = Field(
        default=False,
        title="Ask Before Buying",
        description="Computer control asks before buying or paying for anything.",
    )
    computer_ask_before_send: bool = Field(
        default=False,
        title="Ask Before Sending",
        description="Computer control asks before sending a message or email.",
    )
    # `hub_workspace_id`, not `workspace_id`: in this repo `workspace` already
    # means a filesystem location (the per-conversation private directory, the
    # project tree, the paths on AntonSettings), and that meaning is load-bearing
    # in dozens of places. This field holds a MindsHub Workspace uuid, an
    # org-internal container that owns hub resources and lives in the auth
    # service. The two concepts share nothing but a word.
    #
    # Untagged, so it writes per-user: `SettingService._new_row` files an
    # untagged key at (org, user) scope in org mode and in the single global row
    # on a desktop install, which is the right answer for both. It carries no
    # ORG marker deliberately: which workspace a person is looking at is their
    # own preference, not org configuration an admin sets for everyone.
    hub_workspace_id: str = Field(
        default="",
        title="Active MindsHub Workspace",
        description=(
            "Which MindsHub workspace this person is working in, as a uuid. "
            "Empty means no pick has been made, and readers fall back to the "
            "organization's default workspace. Interim storage: the shared "
            "per-user preference the console reads has no route in auth yet, and "
            "this field is what a follow-up migrates onto it."
        ),
    )
    coding_mode_enabled: bool = Field(
        default=False,
        title="Enable Coding Mode",
        description=(
            "Show a per-task harness/model picker and allow launching tasks in "
            "an external coding CLI (e.g. Claude Code) instead of the in-app chat."
        ),
    )
    # Whether Claude Code appears in the per-task harness picker (Coding
    # Mode's composer pill). Defaults true. Anton has no enable flag: it's the
    # default agent and always offered. `claude-code` isn't a
    # cowork.harnesses.base-registered harness (it runs the `claude` CLI
    # entirely client-side in the Electron app, never through this server),
    # so it has no `available_harness_ids()` entry to validate against — this
    # flag is the only server-side notion of it.
    harness_claude_code_enabled: bool = Field(
        default=True,
        title="Enable Claude Code in the Harness Picker",
        description="Offer Claude Code as a per-task harness choice in Coding Mode.",
    )
    memory_mode: Annotated[str, PINNED] = Field(
        default="autopilot",
        title="Memory Mode",
        description="How memory is managed (autopilot or manual).",
    )
    episodic_memory: Annotated[bool, PINNED] = Field(
        default=True,
        title="Episodic Memory",
        description="Enable episodic memory for conversations.",
    )
    history_compaction_enabled: bool = Field(
        default=True,
        title="History Compaction",
        description="Replay anton's compacted summary + recent tail instead of full history each turn.",
    )
    proactive_dashboards: Annotated[bool, PINNED] = Field(
        default=False,
        title="Proactive Dashboards",
        description="Enable proactive dashboard suggestions.",
    )
    act_first: Annotated[bool, PINNED] = Field(
        default=True,
        title="Act first, ask later",
        description=(
            "Act on reasonable defaults and state assumptions inline instead of "
            "stopping to ask. Turn off for a more cautious, ask-first agent."
        ),
    )
    # ENG-4904: anton teaches chart blocks, inline artifacts and widgets
    # (ENG-4684) only where the host declares `inline_visuals`. The Cowork chat
    # draws them, so on by default; off, none of it reaches the agent's loop.
    inline_visuals: Annotated[bool, PINNED] = Field(
        default=True,
        title="Inline charts and widgets",
        description=(
            "Let the agent draw charts, diagrams and small interactive pages inside its "
            "replies. Turn off to keep replies to text, tables and full artifacts."
        ),
    )
    # ENG-5349: "Suggest next steps". anton ends real work with one short offer
    # of the obvious next step and steers a new person toward making something.
    # Off in standalone anton; on here, where the Cowork chat is the product.
    proactive_mode: Annotated[bool, PINNED] = Field(
        default=True,
        title="Suggest next steps",
        description=(
            "After real work, the agent may end with one short idea for what to do "
            "next, such as sending a report or keeping a dashboard updated."
        ),
    )
    # One switch for every call to Jev on MindsHub: the route gate (jev_route)
    # and anton's completion check (verifier_jev, overlaid in anton_harness).
    # Off is the opt-out for organizations that cannot send conversation text
    # to it; with no decision model of their own configured below, every turn
    # on MindsHub then runs the full agent. Jev is billed like any MindsHub
    # model; when MindsHub refuses a call (allowance spent, a restriction on the
    # organization), the gate falls back to the LLM gate (jev_route.decide).
    jev_decisions_enabled: Annotated[bool, ORG] = Field(
        default=True,
        title="Use Jev on MindsHub",
        description=(
            "Send each message and the recent conversation to Jev, MindsHub's decision model, "
            "to decide whether your chosen model can answer it directly instead of running the "
            "full agent. Jev also checks whether the agent finished its work. Turn off to have "
            "every message run the full agent, unless you configure a decision model of your own."
        ),
    )
    # Lets the agent's scratchpad label many texts at once with Jev through
    # classify() and classify_yes_no(), instead of the chat model. Separate from
    # jev_decisions_enabled. anton offers them only when its coding model runs on
    # MindsHub, so on another provider this setting changes nothing.
    jev_classify_enabled: Annotated[bool, ORG] = Field(
        default=True,
        title="Use Jev for classification",
        description=(
            "Let the agent sort many texts into categories, or answer a yes/no question about "
            "each, with Jev, MindsHub's decision model, instead of your chosen model. Faster and "
            "cheaper for large batches. Only available when the coding model runs on MindsHub."
        ),
    )
    # A decision model of the organization's own, for teams that bring their
    # own inference keys or cannot use Jev on MindsHub. Any endpoint taking
    # TypeSafe's decision body works: TypeSafe's own (/v1/systemone), a
    # gateway serving Jev (MindsHub's or Portkey's /v1/decisions), or a
    # MindsHub account used only for decisions. Configured (URL and key both set), it
    # routes every turn whatever the provider, and jev_decisions_enabled does
    # not apply to it: setting it up is the opt-in.
    decision_model_url: Annotated[str, ORG, PINNED] = Field(
        default="",
        title="Decision Model Endpoint",
        description=(
            "Full URL of your decision model's endpoint, which must take TypeSafe's decision "
            "request (model, state, questions), for example https://api.typesafe.ai/v1/systemone."
        ),
    )
    decision_model_api_key: SecretStr | None = Field(
        default=None,
        title="Decision Model API Key",
        description="API key for your own decision model.",
    )
    decision_model: Annotated[str, ORG, PINNED] = Field(
        default="jev",
        title="Decision Model",
        description="The model name your decision endpoint expects.",
    )
    # Where the turn's web search runs (`WebSearchProvider`); unset reads as
    # `resolved_web_search_provider`. The server's early search uses it, and
    # on an in-process turn anton's fallback `web_search` tool runs on an own
    # provider (`harness._apply_user_credentials`). "none" leaves every turn as
    # it was before the early search existed.
    web_search_provider: Annotated[WebSearchProvider | None, ORG, PINNED] = Field(
        default=None,
        title="Web Search Provider",
        description=(
            "Where web searches run: MindsHub, none (the model's own web search only), or "
            "Exa (or an Exa-compatible endpoint) or Brave, with your own key. Unset: MindsHub "
            "when your models run on MindsHub, else none."
        ),
    )
    web_search_base_url: Annotated[str, ORG, PINNED] = Field(
        default="",
        title="Web Search Endpoint",
        description=(
            "Optional. The base URL of an Exa-compatible search endpoint, for example "
            "https://api.exa.ai. Blank uses the provider's own."
        ),
    )
    web_search_api_key: SecretStr | None = Field(
        default=None,
        title="Web Search API Key",
        description="API key for your web search provider.",
    )

    @property
    def resolved_web_search_provider(self) -> WebSearchProvider:
        """The stored choice, else MindsHub when the planning model runs on
        MindsHub, else none."""
        if self.web_search_provider is not None:
            return self.web_search_provider
        return WebSearchProvider.MINDSHUB if self.resolved_planning_provider is Provider.MINDS_CLOUD else WebSearchProvider.NONE
    first_take_enabled: bool = Field(
        default=True,
        title="Instant first take",
        description=(
            "While the agent works, show a quick reply on the fast model saying "
            "what it is about to do, until the agent starts writing."
        ),
    )
    # Off: turns run to the deployment defaults of the budgets below
    # (``effective_turn_limits``), whatever is stored for them. A stored budget
    # row is kept, so turning the switch back on restores it.
    # ``enable_limits_for_saved_budgets`` turns it on wherever a budget row was
    # saved before the switch existed.
    limits_enabled: Annotated[bool, ORG, PINNED] = Field(
        default=False,
        title="Limit how much a task can do",
        description=(
            "Off: a task runs until it's done, up to a high safety limit where "
            "it asks before going further. On: a task stops or asks at the "
            "steps, auto-continues and tokens you set below."
        ),
    )

    # ── Advanced agent budgets ──
    # Overlaid onto AntonSettings per conversation (anton_harness.harness).
    # The defaults are safety limits that a normal task never reaches, the
    # values anton's own defaults move to; they come from app settings so a
    # deployment can change them via env without touching per-user rows.
    max_tool_rounds: Annotated[int, ORG, PINNED] = Field(
        default_factory=lambda: get_app_settings().default_max_tool_rounds,
        ge=5,
        le=500,
        title="Max Steps per Task",
        description=(
            "How many actions (running code, reading files, searching) the agent "
            "may take on one request before it pauses and checks in with you. "
            "Raise it so big tasks can finish in one go; lower it to keep a "
            "tighter leash on time and cost. Applies to the Anton agent and, for "
            "Cowork sessions, replaces the ANTON_MAX_TOOL_ROUNDS environment "
            "variable."
        ),
    )
    max_continuations: Annotated[int, ORG, PINNED] = Field(
        default_factory=lambda: get_app_settings().default_max_continuations,
        ge=0,
        le=25,
        title="Max Auto-Continues",
        description=(
            "When the agent stops but its work looks unfinished, Cowork can send "
            "it back to complete the job — this caps how many times. Raise it "
            "for hands-off thoroughness; set 0 to stop after the first attempt "
            "(you'll still get a summary of what's missing). Applies to the "
            "Anton agent and, for Cowork sessions, replaces the "
            "ANTON_MAX_CONTINUATIONS environment variable."
        ),
    )
    max_turn_tokens: Annotated[int, ORG, PINNED] = Field(
        default_factory=lambda: get_app_settings().default_max_turn_tokens,
        # Plain contiguous range. "No limit" in the UI is the TOP of it
        # (50_000_000), not a sentinel.
        #
        # "No limit" is EFFECTIVELY, not literally, true. `max_tool_rounds`
        # counts across the whole turn, continuations included, so a turn makes
        # about `max_tool_rounds + max_continuations + 1` LLM calls: ~260 at
        # the defaults, so 50M is reached at ~190k per call, the context a long
        # conversation carries; ~530 at the maxima a user can set (500 + 26),
        # so there the ceiling lands first on a long conversation. The largest
        # turn in 30 days of production (2026-10-14) was 34.4M.
        # Do not restate this as "the ceiling can never fire at max" — an
        # earlier version of this comment did, using anton's own 25x3 defaults
        # rather than Cowork's, which made it look unreachable.
        #
        # A 0-means-unlimited sentinel was built
        # and then removed — it needed a hole in the range, a validator to guard
        # the hole, and a special case in the client clamp, all to solve
        # discoverability that the checkbox solves on its own. It also collided
        # with `max_continuations` next door, where 0 means literally zero.
        #
        # The floor is 750_000, not a rounder-looking 100_000. A turn's first
        # LLM call costs roughly the conversation's context — ~190k on a long
        # one — so a ceiling smaller than a couple of calls stops the turn
        # before it has done anything. Measured against anton: 100_000
        # dispatched ZERO tools and still spent 400_000. anton now guarantees at
        # least one tool round regardless, so this floor is a usability bound
        # rather than a safety one: it is the lowest value where a 190k-context
        # turn still gets several rounds, and it sits just above the p75
        # external turn (736k), so "the minimum" means "cut me off around the
        # 75th percentile".
        ge=TURN_CEILING_FLOOR,
        le=50_000_000,
        title="Max Tokens per Task",
        description=(
            "The most tokens the agent may spend on one request before it "
            "pauses and checks in with you. On MindsHub, every token the agent "
            "reads or writes counts against your credits or your "
            "allowance, including tokens re-read from cache, so a task that "
            "gets stuck can use up a large share of either without finishing. "
            "Raise it if you routinely give the agent "
            "big jobs; lower it to cap what any single request can cost. "
            "Applies to the Anton agent and, for Cowork sessions, replaces the "
            "ANTON_MAX_TURN_TOKENS environment variable."
        ),
    )
    publish_url: Annotated[str, ORG, PINNED] = Field(
        default="",
        title="Publish URL",
        description="Base URL for publishing artifacts. When empty, derived from the MindsHub endpoint (api[.env].mindshub.ai → view[.env].mindshub.ai, else prod); set explicitly to override.",
    )
    artifact_autopublish_enabled: Annotated[bool, ORG] = Field(
        # On by default, deliberately. It was drafted as off because publishing a
        # fullstack artifact resolved datasource secrets from a process-global
        # vault, so one org's artifact could ship another's credentials. That is
        # closed: the vault is scoped now (`vault_for_scope` -> `own_vault_root`,
        # per member in org mode), and a missing scope
        # RAISES on an org deployment rather than falling back to the shared root,
        # so the leak cannot reappear silently.
        #
        # Inert outside org mode: `autopublish_project_artifacts` returns on the
        # scope guard before it ever reads this, so a desktop install is
        # unaffected by the default either way.
        default=True,
        title="Auto-publish artifacts",
        description=(
            "In org deployments, publish every artifact the agent creates or changes "
            "to the viewer automatically, restricted to the author's organization. "
            "On by default. ORG-scoped, so an organization can still turn it off "
            "for itself. It uploads user content without an explicit user action, "
            "which is the reason to keep the per-org switch. The env override that "
            "actually "
            "bypasses that is ARTIFACT_AUTOPUBLISH_ENABLED, the field name itself: "
            "UserSettings is a pydantic-settings model, so any field with no DB row "
            "falls back to the environment, process-global, for every tenant of the "
            "deployment. (The ANTON_ARTIFACT_AUTOPUBLISH alias below is NOT that "
            "override — SETTING_ENV_ALIASES only drives the .env→DB seed, which org "
            "deployments skip entirely; see dev_setup._migrate_env_to_db_if_local.)"
        ),
    )
    openai_base_url: Annotated[str, ORG, PINNED] = Field(
        default="",
        title="OpenAI Base URL",
        description="Base URL for OpenAI-compatible providers.",
    )
    model_mode: Annotated[str, ORG, PINNED] = Field(
        default="default",
        title="Model Mode",
        description="Whether to use default or custom model assignments (default or custom).",
    )
    model_overrides: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="Model Overrides",
        description="JSON-encoded per-role provider/model overrides when model_mode is custom.",
    )
    providers_json: Annotated[str, ORG, PINNED] = Field(
        default="[]",
        title="Providers",
        description="JSON-encoded list of configured provider entries for the settings UI.",
    )
    provider_status: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="Provider Status",
        description="JSON-encoded map of provider type → last connectivity-test status (ok|fail). Persisted so the Settings dots survive a reload.",
    )
    provider_status_details: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="Provider Status Details",
        description="JSON-encoded map of provider type → last connectivity-test detail (e.g. an HTTP code).",
    )
    minds_model_enabled: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="MindsHub Model Availability",
        description=(
            "JSON-encoded map of MindsHub model id → enabled flag, cached from "
            "/v1/models whenever recommended-models fetches it live. Lets model "
            "defaults avoid locked models (wallet can't pay / free allowance "
            "spent) without a network call in the turn path. In org mode it "
            "holds only what is the same for every member; the models a "
            "member's model rules restrict are in minds_model_restricted."
        ),
    )
    # Untagged, so it writes per person: `SettingService._new_row` files it at
    # (org, user) scope in org mode. Auth resolves the org, workspace and team
    # model rules for each caller, so one member's restricted models are not
    # another's, and the org-wide `minds_model_enabled` above leaves them out.
    # A listing writes it in both modes (`persist_member_restrictions`). A
    # desktop install has one member and also keeps its restrictions as `False`
    # in `minds_model_enabled`; it stores the list so a failed listing can still
    # say a model is restricted.
    minds_model_restricted: Annotated[str, PINNED] = Field(
        default="[]",
        title="MindsHub Models Restricted For You",
        description=(
            "JSON-encoded list of the MindsHub model ids your organization's "
            "model rules restrict for you, cached from /v1/models whenever "
            "recommended-models fetches it live. Model resolution treats them "
            "as unavailable for you alone."
        ),
    )

    # Org-wide, as zero data retention is: the ids MindsHub refuses under it.
    minds_model_zdr_blocked: Annotated[str, ORG, PINNED] = Field(
        default="[]",
        title="MindsHub Models Blocked By Zero Data Retention",
        description=(
            "JSON-encoded list of the MindsHub model ids zero data retention "
            "rules out for your organization, cached from /v1/models whenever "
            "recommended-models fetches it live. Credits cannot unlock them, so "
            "a fallback never lands on one while another model is served."
        ),
    )

    # Org-wide, like the availability map that also lists them.
    minds_router_models: Annotated[str, ORG, PINNED] = Field(
        default="[]",
        title="MindsHub Router Models",
        description=(
            "JSON-encoded list of the MindsHub router model ids (such as auto), "
            "which pick a model per request, cached from /v1/models whenever "
            "recommended-models fetches it live. Any chat role may use one, but "
            "defaults and fallbacks skip them."
        ),
    )

    minds_role_defaults: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="MindsHub Role Defaults",
        description=(
            "JSON-encoded map of agent role -> the model id MindsHub's catalog "
            "declares as that role's default, cached from /v1/models whenever "
            "recommended-models fetches it live. Lets the default a new user "
            "starts on move by config, without a client release and without a "
            "network call in the turn path."
        ),
    )

    # The image models' own availability map, apart from `minds_model_enabled`:
    # the chat roles fall back to the first enabled entry of theirs, which must
    # never be an image model, and the image role must never fall back to a chat
    # model. Org-wide like that map, with the member's restricted ids laid over
    # it the same way.
    minds_image_model_enabled: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="MindsHub Image Model Availability",
        description=(
            "JSON-encoded map of MindsHub image model id → enabled flag, cached "
            "from /v1/models whenever recommended-models fetches it live. Lets the "
            "image model resolve off a locked or retired model without a network "
            "call in the turn path."
        ),
    )

    # The video models' map (ENG-6075), kept like the image models' one.
    minds_video_model_enabled: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="MindsHub Video Model Availability",
        description=(
            "JSON-encoded map of MindsHub video model id → enabled flag, cached "
            "from /v1/models whenever recommended-models fetches it live. Lets the "
            "video model resolve off a locked or retired model without a network "
            "call in the turn path."
        ),
    )

    # The audio models' map (ENG-6108), kept like the video models' one.
    minds_audio_model_enabled: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="MindsHub Audio Model Availability",
        description=(
            "JSON-encoded map of MindsHub audio model id → enabled flag (music, sound "
            "effects and voice-over), cached from /v1/models like the video models' map."
        ),
    )

    # The decisions models' availability map (`kind: "decision"` rows: Jev, d1),
    # apart from the chat and image maps: the chosen `decision_model` is checked
    # against it (``jev_route.decision_model_for``). Org-wide like them.
    minds_decision_model_enabled: Annotated[str, ORG, PINNED] = Field(
        default="{}",
        title="MindsHub Decision Model Availability",
        description=(
            "JSON-encoded map of MindsHub decisions model id → enabled flag, cached "
            "from /v1/models whenever recommended-models fetches it live. Lets the "
            "chosen decision model fall back to the default when MindsHub no longer "
            "lists it, without a network call in the turn path."
        ),
    )

    # Memoized parse of `minds_model_enabled` (see `_minds_enabled_map`). Not a
    # settings field — never validated or serialized.
    _enabled_map_cache: dict[str, bool] | None = PrivateAttr(default=None)
    # Same, for `minds_image_model_enabled` (see `_minds_image_enabled_map`).
    _image_enabled_map_cache: dict[str, bool] | None = PrivateAttr(default=None)
    # Same, for `minds_video_model_enabled` (see `_minds_video_enabled_map`).
    _video_enabled_map_cache: dict[str, bool] | None = PrivateAttr(default=None)
    # Same, for `minds_audio_model_enabled` (see `_minds_audio_enabled_map`).
    _audio_enabled_map_cache: dict[str, bool] | None = PrivateAttr(default=None)
    # Same, for `minds_role_defaults` (see `_minds_role_default_map`).
    _role_default_cache: dict[str, str] | None = PrivateAttr(default=None)
    # The role models apply_model_defaults filled in, which the operator never chose.
    _prefilled_role_models: frozenset[str] = PrivateAttr(default=frozenset())

    @field_validator("video_ratio", "video_resolution", "video_moderation")
    @classmethod
    def _video_choice(cls, value: str, info: ValidationInfo) -> str:
        choices = {
            "video_ratio": VIDEO_RATIOS,
            "video_resolution": VIDEO_RESOLUTIONS,
            "video_moderation": VIDEO_MODERATIONS,
        }[info.field_name]
        if value not in choices:
            raise ValueError(f"must be one of {', '.join(choices)}")
        return value

    @field_validator("voiceover_voice_id")
    @classmethod
    def _voice_id(cls, value: str) -> str:
        if value and not _VOICE_ID.fullmatch(value):
            raise ValueError("must be a voice id from the voice list")
        return value

    @field_validator("voiceover_voice_name")
    @classmethod
    def _voice_name(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("harness", "channels_harness")
    @classmethod
    def validate_harness(cls, v: str, info: ValidationInfo) -> str:
        # Reads tolerate an unknown id: a stored row at any scope, ~/.cowork/.env
        # or process env can still name a harness we no longer ship, and a
        # raise here would fail every settings load. Writers validate inside
        # reject_unknown_harness() and keep the rejection.
        if _reject_unknown_harness.get():
            options = _harness_options()
            if v not in options:
                raise ValueError(f"Unknown harness '{v}'. Available: {', '.join(options) or 'none'}")
            return v
        return _known_harness_or_anton(v, info.field_name)

    @field_validator("coding_agent_model")
    @classmethod
    def _canonical_coding_agent_model(cls, value: str) -> str:
        # Installations that saved the retired "gpt-5.6-sol" id keep working:
        # the stored row is read back as the catalogue id the model list uses.
        from cowork.coding.project_models import canonical_model_id

        return canonical_model_id(value)

    @field_validator("coding_agent_engine")
    @classmethod
    def validate_coding_agent_engine(cls, value: str) -> str:
        options = _coding_engine_options()
        if value not in options:
            available = ", ".join(options) or "none"
            raise ValueError(f"Unknown coding agent '{value}'. Available: {available}")
        return value

    def _minds_enabled_map(self) -> dict[str, bool]:
        """The cached MindsHub model-availability map (id → enabled), or {}.

        Sourced from the ``minds_model_enabled`` setting, which the
        recommended-models endpoint refreshes from ``/v1/models`` on every
        settings load — so it tracks availability changes (e.g. adding credits
        re-enables a locked model on the next fetch) without any network call
        here. The models this member's model rules restrict
        (``_minds_restricted_ids``) read as ``False`` on top of it, which is how
        an org-wide map that leaves them out still locks them for this member.

        Parsed once per instance and memoized: this is called from
        ``apply_model_defaults`` and both ``resolved_*_model`` properties.
        """
        if self._enabled_map_cache is None:
            self._enabled_map_cache = self._parse_enabled_map(self.minds_model_enabled)
        return self._enabled_map_cache

    def _minds_image_enabled_map(self) -> dict[str, bool]:
        """``_minds_enabled_map`` for the image models: id → enabled, or {}.

        Sourced from ``minds_image_model_enabled``, refreshed the same way, with
        this member's restricted ids laid over it the same way.
        """
        if self._image_enabled_map_cache is None:
            self._image_enabled_map_cache = self._parse_enabled_map(self.minds_image_model_enabled)
        return self._image_enabled_map_cache

    def _minds_video_enabled_map(self) -> dict[str, bool]:
        """``_minds_image_enabled_map`` for the video models (``minds_video_model_enabled``)."""
        if self._video_enabled_map_cache is None:
            self._video_enabled_map_cache = self._parse_enabled_map(self.minds_video_model_enabled)
        return self._video_enabled_map_cache

    def _minds_audio_enabled_map(self) -> dict[str, bool]:
        """``_minds_image_enabled_map`` for the audio models (``minds_audio_model_enabled``)."""
        if self._audio_enabled_map_cache is None:
            self._audio_enabled_map_cache = self._parse_enabled_map(self.minds_audio_model_enabled)
        return self._audio_enabled_map_cache

    def _minds_decision_enabled_map(self) -> dict[str, bool]:
        """The decisions models MindsHub last listed: id → enabled, or {} when
        none was stored (a gateway that never listed one, or no listing yet)."""
        try:
            parsed = json.loads(self.minds_decision_model_enabled or "{}")
        except (TypeError, ValueError):
            return {}
        return {str(k): v is True for k, v in parsed.items()} if isinstance(parsed, dict) else {}

    def _parse_enabled_map(self, stored: str) -> dict[str, bool]:
        """A stored availability map, with this member's restricted ids as ``False``."""
        try:
            raw = json.loads(stored or "{}")
        except (ValueError, TypeError):
            raw = {}
        # Accept only real booleans. The map is written from real bools, but a
        # stringy value (corruption / a future writer) must not be misread —
        # ``bool("false")`` is True. A dropped entry is simply absent, which the
        # consumers already treat as "available", so this can't over-lock.
        result = (
            {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, bool)}
            if isinstance(raw, dict)
            else {}
        )
        # Only ids the map lists are overridden, in place, so map order is kept
        # and a restriction on an id the catalogue no longer serves cannot make
        # it read as served.
        restricted = self._minds_restricted_ids()
        if restricted:
            result = {k: (False if k in restricted else v) for k, v in result.items()}
        return result

    def _minds_restricted_ids(self) -> frozenset[str]:
        """The model ids this member's model rules restrict, or an empty set.

        Sourced from ``minds_model_restricted``, which a listing writes
        (``persist_member_restrictions``). A value that is not a JSON list of
        non-empty strings reads as empty: an unreadable restriction list must
        not lock models it never named.
        """
        return _id_set(self.minds_model_restricted)

    def _minds_zdr_blocked_ids(self) -> frozenset[str]:
        """The model ids zero data retention rules out, or an empty set."""
        return _id_set(self.minds_model_zdr_blocked)

    def _minds_router_ids(self) -> frozenset[str]:
        """The router model ids (``auto``) the last listing named, or an empty set."""
        return _id_set(self.minds_router_models)

    def _minds_fallback_map(self) -> dict[str, bool]:
        """``_minds_enabled_map`` without routers: what defaults and fallbacks use."""
        routers = self._minds_router_ids()
        enabled = self._minds_enabled_map()
        return {k: v for k, v in enabled.items() if k not in routers} if routers else enabled

    def _minds_role_default_map(self) -> dict[str, str]:
        """The cached agent-role -> model-id map MindsHub's catalog declares, or {}.

        Sourced from the ``minds_role_defaults`` setting, which the
        recommended-models endpoint refreshes from ``/v1/models`` on every
        settings load, so moving a default in the catalog reaches this install on
        its next settings load with no client release.

        Parsed once per instance and memoized, for the same reason
        ``_minds_enabled_map`` is: this is read once per role by
        ``apply_model_defaults`` and again by each ``resolved_*_model``.
        """
        if self._role_default_cache is not None:
            return self._role_default_cache
        try:
            raw = json.loads(self.minds_role_defaults or "{}")
        except (ValueError, TypeError):
            raw = {}
        # Both halves must be real non-empty strings. A role is looked up by name
        # and its value is handed to the gateway as a model id, so a stringified
        # null or a number here would resolve a role onto a model that cannot
        # exist, and the compiled fallback below is strictly better than that.
        result = (
            {
                k: v
                for k, v in raw.items()
                if isinstance(k, str) and isinstance(v, str) and k in CATALOG_ROLE_NAMES and v
            }
            if isinstance(raw, dict)
            else {}
        )
        self._role_default_cache = result
        return result

    def _defaults_for_role(self, role: str, compiled: dict[str, str]) -> dict[str, str]:
        """``compiled``, with the catalog's declared default over the minds-cloud slot.

        The one place the remote declaration is preferred over the compiled table,
        so the six resolution sites cannot drift on which wins.
        """
        return _defaults_with_declared(role, compiled, self._minds_role_default_map())

    @model_validator(mode='after')
    def apply_model_defaults(self) -> 'UserSettings':
        # Defaults are availability-aware for minds-cloud: when the canonical
        # default is locked (wallet can't pay / free allowance spent) it falls
        # back to the first enabled model instead of a guaranteed-denied
        # default. Only applies while the user hasn't picked a model (None) — an
        # explicit choice is never rewritten, and since nothing persists the
        # value assigned here, adding credits flips the default back to the
        # canonical model on the next settings load.
        #
        # NOT collapsed into the wallet-aware branch of _resolved_model
        # (ENG-1632), although the two apply the same helper: this validator
        # MUTATES the stored fields at construction time, and downstream
        # consumers depend on that pre-fill — e.g. build_llm_client's effort
        # guard compares the stored model to the resolved one, and a user with
        # no coding_model row only keeps their reasoning effort because this
        # fill makes the two equal. Removing the fill here would silently
        # strip effort for every no-row user (pinned by
        # test_effort_survives_when_no_model_row_is_stored).
        #
        # Known wart, deliberately preserved as-is: the ROUTER default below
        # derives from coding_provider while resolved_router_model resolves
        # against router_provider — split-provider configs disagree between
        # the two. Tracked on ENG-1632 as a follow-up; changing it here would
        # alter resolution for existing split configs.
        # Routers never start a role: a default names a specific model.
        enabled_map = self._minds_fallback_map()
        blocked = self._minds_zdr_blocked_ids()
        if self.planning_model is None:
            self.planning_model = _enabled_aware_default(
                self.planning_provider.value,
                self._defaults_for_role("planning", PLANNING_MODEL_DEFAULTS),
                enabled_map,
                blocked,
            )
        prefilled = {name for name in ("coding_model", "router_model") if getattr(self, name) is None}
        if self.coding_model is None:
            self.coding_model = _enabled_aware_default(
                self.coding_provider.value,
                self._defaults_for_role("coding", CODING_MODEL_DEFAULTS),
                enabled_map,
                blocked,
            )
        if self.router_model is None:
            self.router_model = _enabled_aware_default(
                self.coding_provider.value,
                self._defaults_for_role("router", ROUTER_MODEL_DEFAULTS),
                enabled_map,
                blocked,
            )
        if self.image_model is None:
            self.image_model = self._image_model_default()
        self._prefilled_role_models = frozenset(prefilled)
        return self

    def _image_model_default(self) -> str:
        """The model the image role starts on: the catalog's declared default, else
        the compiled one, adjusted for the image models' availability.

        Never a chat model, in either tenancy mode. The chat roles' org-mode
        fallback is the free chat model, and no image model is free, so the image
        role keeps the desktop rule (``_availability_adjusted``): a locked default
        stays and is refused with a top-up path.
        """
        declared = self._minds_role_default_map().get(IMAGE_ROLE) or IMAGE_MODEL_DEFAULT
        return (
            _availability_adjusted(declared, self._minds_image_enabled_map(), self._minds_zdr_blocked_ids())
            or declared
        )

    def _has_key(self, p: Provider) -> bool:
        # Org mode mints a per-turn key, so minds-cloud is usable with nothing
        # stored; else a fresh org resolves to the pod's ambient ANTHROPIC key.
        if p is Provider.MINDS_CLOUD and get_app_settings().tenancy_mode == "org":
            return True
        # A self-hosted server always holds a MindsHub key, so the key alone is no opt-in.
        if p is Provider.MINDS_CLOUD and not mindshub_url_configured(self):
            return False
        # An openai-compatible endpoint's credential is its base URL — a local
        # model server usually wants no key at all, and the Settings UI lets one
        # be saved that way. Judged keyless, the resolver below walks straight
        # past it to the hosted gateway, which is the one place these prompts
        # must not go.
        if p is Provider.OPENAI_COMPATIBLE and (self.openai_base_url or "").strip():
            return True
        # provider_api_key applies the gemini/openai-compatible → shared-openai
        # fallback, so a provider configured via EITHER its dedicated slot or the
        # legacy shared slot is correctly seen as keyed. (Raw getattr on the
        # dedicated slot would miss a gemini/oc user on the shared key.)
        return provider_api_key(self, p) is not None

    def _resolve_provider(self, preferred: Provider) -> Provider:
        """The provider actually usable for `preferred`: itself if its key is
        set, otherwise the first configured provider (managed MindsHub first).

        Mirrors the client's ``defaultModeProviderType`` so the readiness gate
        (``config_status``, surfaced at ``/health`` as ``config_ready`` — the
        signal the frontend's chat gate AND onboarding-vs-app routing read) and
        the agent's LLM client (``build_llm_client``) agree on what "configured"
        means — adding any key takes effect even if the stored
        ``planning_provider`` still points at a keyless provider. Returns
        ``preferred`` unchanged when nothing is configured.

        Org mode runs every turn on MindsHub, so it resolves to MindsHub
        whatever is stored: a provider row written before the settings API
        refused one there must not turn off what only MindsHub offers (the
        browser, Jev decisions, minted quick-edit keys)."""
        if get_app_settings().tenancy_mode == "org":
            return Provider.MINDS_CLOUD
        if self._has_key(preferred):
            return preferred
        # Probe ALL providers (incl. gemini / openai-compatible, which have
        # dedicated key slots since the isolation change) — not just the legacy
        # minds/anthropic/openai trio — so a user who configured only a gemini
        # or openai-compatible key still resolves to a usable provider.
        for p in (
            Provider.MINDS_CLOUD,
            Provider.ANTHROPIC,
            Provider.OPENAI,
            Provider.GEMINI,
            Provider.OPENAI_COMPATIBLE,
        ):
            if self._has_key(p):
                return p
        # Unkeyed, MindsHub would still run on the default host; the local default fails closed instead.
        if preferred is Provider.MINDS_CLOUD and not mindshub_url_configured(self):
            return _default_provider()
        return preferred

    @property
    def resolved_planning_provider(self) -> Provider:
        return self._resolve_provider(self.planning_provider)

    def _follows_planning(self, role_provider: Provider) -> bool:
        """A self-hosted server runs a role with no key of its own on the planning role's
        provider, so it never lands on another keyed provider, such as OpenAI with no base URL."""
        return get_app_settings().deployment_kind == "self-hosted" and not self._has_key(role_provider)

    def _role_provider(self, role_provider: Provider) -> Provider:
        if self._follows_planning(role_provider):
            return self.resolved_planning_provider
        return self._resolve_provider(role_provider)

    def _followed_role_model(self, role: str, provider_default: str | None) -> str | None:
        """The model of a role that follows planning: the operator's own pick when they set none of
        its provider, else the provider's default, else the planning model (an endpoint with no default)."""
        own = getattr(self, f"{role}_model")
        if own and f"{role}_provider" not in self.model_fields_set and f"{role}_model" not in self._prefilled_role_models:
            return own
        return provider_default or self.resolved_planning_model

    @property
    def resolved_coding_provider(self) -> Provider:
        return self._role_provider(self.coding_provider)

    @property
    def resolved_planning_model(self) -> str | None:
        # wallet_aware (ENG-1632 follow-up): the docstring on _resolved_model
        # originally kept planning exempt from this because a bad pick is
        # "visible in the picker" — the user can see it and fix it. That
        # holds for a genuinely unaffordable MindsHub model (the ENG-1248
        # "Needs credits" lane still surfaces those separately, unaffected by
        # this flag). It does NOT hold for a model that isn't a MindsHub
        # model at all: MindsHub SSO sign-in rewrites planning_provider to
        # minds_cloud without touching the paired planning_model, so a BYOK
        # pick from before sign-in (e.g. an Anthropic id) survives untouched
        # and gets sent straight to the gateway on the next turn, which
        # 404s ("That model isn't available") on every single message
        # instead of surfacing anywhere the user would see it first. Falling
        # back to an actually-available MindsHub model — same self-healing
        # coding/router already get — beats a hard failure on every turn.
        return _resolved_model(
            self.resolved_planning_provider,
            self.planning_provider,
            self.planning_model,
            self._defaults_for_role("planning", PLANNING_MODEL_DEFAULTS),
            self._minds_enabled_map(),
            wallet_aware=True,
            blocked=self._minds_zdr_blocked_ids(),
            routers=self._minds_router_ids(),
        )

    @property
    def resolved_coding_model(self) -> str | None:
        # wallet_aware: the coding role (completion verifier, scratchpad) is
        # invisible in default mode — a wallet-locked pin here 402s every turn
        # with no way for the user to see or fix it (ENG-1632).
        model = _resolved_model(
            self.resolved_coding_provider,
            self.coding_provider,
            self.coding_model,
            self._defaults_for_role("coding", CODING_MODEL_DEFAULTS),
            self._minds_enabled_map(),
            wallet_aware=True,
            blocked=self._minds_zdr_blocked_ids(),
            routers=self._minds_router_ids(),
        )
        if self._follows_planning(self.coding_provider):
            return self._followed_role_model("coding", model)
        return model

    @property
    def resolved_router_provider(self) -> Provider:
        return self._role_provider(self.router_provider)

    @property
    def resolved_router_model(self) -> str | None:
        # wallet_aware: same rationale as resolved_coding_model — the router
        # role (history summarization; the route gate resolves its own model,
        # see resolved_gate_model) is invisible in default mode (ENG-1632).
        model = _resolved_model(
            self.resolved_router_provider,
            self.router_provider,
            self.router_model,
            self._defaults_for_role("router", ROUTER_MODEL_DEFAULTS),
            self._minds_enabled_map(),
            wallet_aware=True,
            blocked=self._minds_zdr_blocked_ids(),
            routers=self._minds_router_ids(),
        )
        if self._follows_planning(self.router_provider):
            return self._followed_role_model("router", model)
        return model

    @property
    def resolved_image_model(self) -> str:
        """The image model Anton is handed (``ANTON_IMAGE_MODEL``).

        wallet_aware for the coding role's reason (ENG-1632): the image model runs
        inside a tool call, where a pin the wallet cannot pay for, an admin
        restricted, or MindsHub no longer serves fails every image with nothing
        in Settings to explain it. Checked against the image models' own map, so
        the fallback is always another image model. There is no provider switch
        to honour, and the pick is never empty (``apply_model_defaults`` fills
        it), so resolution never reaches the chat roles' default path.
        """
        default = self._image_model_default()
        return _resolved_model(
            Provider.MINDS_CLOUD,
            Provider.MINDS_CLOUD,
            self.image_model or default,
            {Provider.MINDS_CLOUD.value: default},
            self._minds_image_enabled_map(),
            wallet_aware=True,
            blocked=self._minds_zdr_blocked_ids(),
        ) or default

    @property
    def image_model_for_agent(self) -> str | None:
        """The image model to hand Anton and its scratchpads, or None to hand none.

        Every image model here is a MindsHub alias, so one goes over only when
        Anton's images go to MindsHub (``_images_go_to_mindshub``) and the cached
        catalog lists an image model this member is not restricted from. A pick
        follows the same rule: on another provider it would fail every image
        call. A wallet-locked model is still handed over, since a top-up lifts it;
        one zero data retention blocks is not, since nothing lifts it.
        """
        if not self._images_go_to_mindshub():
            return None
        available = self._minds_image_enabled_map()
        if not available:
            return None
        model = self.resolved_image_model
        restricted = self._minds_restricted_ids() | self._minds_zdr_blocked_ids()
        if model in restricted:
            # Only reached with nothing enabled: prefer a wallet-locked model, else none.
            return next((m for m in available if m not in restricted), None)
        return model

    def _video_model_default(self) -> str | None:
        """What an unset video role resolves to: the catalog's declared video
        default, moved off one that is locked, retired or blocked; None when the
        catalog declares none. Never a compiled model (ENG-6075)."""
        declared = self._minds_role_default_map().get(VIDEO_ROLE)
        available = self._minds_video_enabled_map()
        if declared is None:
            return None
        return _availability_adjusted(declared, available, self._minds_zdr_blocked_ids()) or declared

    @property
    def resolved_video_model(self) -> str | None:
        """The video model a clip renders with, or None: the pick while MindsHub
        lists it and this member may use it, else the declared default."""
        available = self._minds_video_enabled_map()
        default = self._video_model_default()
        pick = self.video_model or default
        if pick is None:
            return None
        if available and pick not in available:
            # Retired: the default takes over, as for the image role.
            pick = default
        return pick

    @property
    def video_model_for_agent(self) -> str | None:
        """The video model to hand Anton, its scratchpads and the generate-clip
        routes, or None for no video generation.

        None while the organization's switch is off, where video calls would
        not go to MindsHub (``_images_go_to_mindshub``: the same gateway rule),
        while MindsHub lists no video model, and for a model this member is
        restricted from or that zero data retention blocks. Zero data
        retention itself is checked live where video is made (it needs a
        MindsHub read): ``services.video_generation.video_reason``.
        """
        if not self.video_generation_enabled or not self._images_go_to_mindshub():
            return None
        available = self._minds_video_enabled_map()
        model = self.resolved_video_model
        if model is None or available.get(model) is not True:
            return None
        if model in self._minds_restricted_ids() | self._minds_zdr_blocked_ids():
            return None
        return model

    def video_agent_env(self) -> dict[str, str]:
        """The variables Anton's video helper reads: the model and the profile,
        or nothing when there is no video model (``video_model_for_agent``)."""
        model = self.video_model_for_agent
        if model is None:
            return {}
        return {
            "ANTON_VIDEO_MODEL": model,
            "ANTON_SCRATCHPAD_VIDEO_MODEL": model,
            "ANTON_VIDEO_DURATION": str(self.video_duration),
            "ANTON_VIDEO_RATIO": self.video_ratio,
            "ANTON_VIDEO_RESOLUTION": self.video_resolution,
            "ANTON_VIDEO_MODERATION": self.video_moderation,
        }

    def video_profile(self) -> dict[str, Any]:
        """The video profile's defaults, as a clip request names them."""
        return {
            "duration": self.video_duration,
            "ratio": self.video_ratio,
            "resolution": self.video_resolution,
            "moderation": self.video_moderation,
        }

    def _audio_model_default(self, role: str) -> str | None:
        """What an unset audio role resolves to: the catalog's declared default
        for it, or None (ENG-6108). Never moved to another listed audio model,
        as the video role's is: the audio map holds every role's models, and a
        music model can't speak a voice-over."""
        return self._minds_role_default_map().get(role)

    def resolved_audio_model(self, role: str) -> str | None:
        """``resolved_video_model`` for an audio role: the music pick, else the
        role's declared default."""
        available = self._minds_audio_enabled_map()
        default = self._audio_model_default(role)
        pick = (self.music_model if role == MUSIC_ROLE else None) or default
        if pick is not None and available and pick not in available:
            pick = default
        return pick

    def audio_model_for(self, role: str) -> str | None:
        """``video_model_for_agent`` for an audio role: None while the
        organization's music switch is off, off MindsHub, while MindsHub lists
        no such model, and for one this member is restricted from or zero data
        retention blocks. ZDR itself is checked live where audio is made
        (``services.audio_generation.audio_reason``)."""
        if not self.music_generation_enabled or not self._images_go_to_mindshub():
            return None
        model = self.resolved_audio_model(role)
        if model is None or self._minds_audio_enabled_map().get(model) is not True:
            return None
        if model in self._minds_restricted_ids() | self._minds_zdr_blocked_ids():
            return None
        return model

    @property
    def audio_models_for_agent(self) -> dict[str, str]:
        """Each audio role's model to hand Anton, its scratchpads and the voice
        routes; a role with none is left out."""
        return {role: model for role in AUDIO_ROLES if (model := self.audio_model_for(role)) is not None}

    @property
    def voiceover_voice(self) -> dict[str, str] | None:
        """The remembered voice ``{id, name}``, or None."""
        if not self.voiceover_voice_id:
            return None
        return {"id": self.voiceover_voice_id, "name": self.voiceover_voice_name or self.voiceover_voice_id}

    def audio_agent_env(self) -> dict[str, str]:
        """The variables Anton's audio helpers read (``generate_music``,
        ``generate_sfx``, ``speak``): each role's model and the remembered
        voice, or nothing when no audio model is available."""
        models = self.audio_models_for_agent
        if not models:
            return {}
        env = {name: models[role] for role, name in AUDIO_ENV_NAMES.items() if role in models}
        if VOICEOVER_ROLE in models and self.voiceover_voice_id:
            env["ANTON_VOICEOVER_VOICE"] = self.voiceover_voice_id
            env["ANTON_VOICEOVER_VOICE_NAME"] = self.voiceover_voice_name or self.voiceover_voice_id
        return env

    def _images_go_to_mindshub(self) -> bool:
        """Whether Anton sends image calls to MindsHub.

        Mirrors anton's ``LLMClient.image_provider``: a role on MindsHub wins,
        else the first role on an OpenAI-API endpoint, so with no MindsHub role
        the images go elsewhere. Org mode turns always run on MindsHub.
        """
        if get_app_settings().tenancy_mode == "org":
            return True
        from cowork.services.providers import is_minds_host

        for p in (self.resolved_planning_provider, self.resolved_coding_provider, self.resolved_router_provider):
            if p is Provider.MINDS_CLOUD:
                return True
            if p is Provider.OPENAI_COMPATIBLE and is_minds_host(self.openai_base_url):
                return True
        return False

    @property
    def resolved_gate_model(self) -> str | None:
        """The model the pre-Anton route gate runs on (ENG-1851).

        Deliberately NOT the user's ``router_model``. The gate sits ahead of
        every turn with a budget measured in seconds, so it has one requirement
        the router role's other consumer (history summarization) does not:
        speed. A user who picks a large model for "routing and summarization"
        is choosing it for the summaries; applied to the gate it times out on
        every turn and bills for the attempt. So the gate takes the role's
        *default* for the resolved provider — the catalog's declared default
        for minds-cloud, the compiled one for the direct providers — which are
        all chosen to be fast, availability-adjusted like every other default.

        openai-compatible is the exception: it has no canonical model (it is a
        BYO endpoint), so the user's own pick is the only model that exists
        there and the gate uses it. The Settings UI carries the speed note.
        """
        provider = self.resolved_router_provider
        if provider is Provider.OPENAI_COMPATIBLE:
            return self.resolved_router_model
        return _enabled_aware_default(
            provider.value,
            self._defaults_for_role("router", ROUTER_MODEL_DEFAULTS),
            self._minds_fallback_map(),
            self._minds_zdr_blocked_ids(),
        )

    @property
    def config_status(self) -> dict[str, Any]:
        """Whether a usable provider is configured.

        Resolves the active planning provider to the first one that actually
        has a key (see ``_resolve_provider``) so this readiness signal matches
        what ``build_llm_client`` will actually run with — and reads the key via
        ``provider_api_key`` so gemini/openai-compatible still count when relying
        on the shared openai_api_key fallback."""
        p = self.resolved_planning_provider
        # _has_key treats minds-cloud as keyed in org mode (per-turn mint).
        has_key = self._has_key(p)
        # Also require resolvable models. build_llm_client builds BOTH roles and
        # hands resolved_planning_model AND resolved_coding_model to the
        # providers; openai-compatible has no canonical default, so either role
        # can resolve to None and throw at runtime despite reading as "ready".
        # Gate on both so config_ready ⟹ the client can actually run.
        planning_model = self.resolved_planning_model
        coding_model = self.resolved_coding_model
        # openai-compatible needs a base URL. provider_base_url returns None for
        # an empty one (it must NOT silently fall back to api.openai.com — that
        # would leak the BYO key to OpenAI), so build_llm_client would hand the
        # key to the SDK's default host. Surface the misconfig instead. Checked
        # for whichever role actually resolves to openai-compatible.
        oc = Provider.OPENAI_COMPATIBLE
        needs_base = oc in (p, self.resolved_coding_provider)
        has_base = bool(self.openai_base_url) if needs_base else True
        label = p.label
        if not has_key and self.planning_provider is Provider.MINDS_CLOUD and not mindshub_url_configured(self):
            error = "Set MINDS_URL to use MindsHub, or configure another provider."
        elif not has_key:
            error = f"Configure an API key for {label}."
        elif not planning_model:
            error = f"Select a model for {label}."
        elif not coding_model:
            error = f"Select a coding model for {self.resolved_coding_provider.label}."
        elif not has_base:
            error = f"Set a base URL for {oc.label}."
        else:
            error = None
        return {
            "config_ready": (
                has_key and has_base and bool(planning_model) and bool(coding_model)
            ),
            "config_error": error,
            "provider": p.value,
            "provider_label": label,
            "model": planning_model or "",
        }

    @staticmethod
    def field_is_sensitive(field_name: str) -> bool:
        annotation = UserSettings.model_fields[field_name].annotation
        # A bare `SecretStr` has no type args; `SecretStr | None` carries it in
        # the union args. Handle both so a future non-optional credential is
        # still encrypted + classified as org, not stored as plaintext.
        return annotation is SecretStr or SecretStr in get_args(annotation)

    @staticmethod
    def field_options(field_name: str) -> list[str] | None:
        field_info = UserSettings.model_fields[field_name]
        for meta in field_info.metadata:
            if isinstance(meta, _DynamicOptions):
                return meta.get()
        annotation = field_info.annotation
        if isinstance(annotation, type) and issubclass(annotation, Enum):
            return [e.value for e in annotation]
        for arg in get_args(annotation):
            if isinstance(arg, type) and issubclass(arg, Enum):
                return [e.value for e in arg]
        return None


def setting_is_org_scoped(key: str) -> bool:
    """True for org-level config, False for a personal preference. channel.*
    keys and SecretStr credentials are org structurally; other fields are org
    iff tagged with the ORG marker. Only decides where a write lands, not read
    fallback."""
    if key.startswith("channel."):
        return True
    field = UserSettings.model_fields.get(key)
    if field is None:
        return False
    if UserSettings.field_is_sensitive(key):
        return True
    return any(isinstance(m, _OrgScoped) for m in field.metadata)


def setting_is_operator_pinned(key: str) -> bool:
    """True for a key the operator sets for the whole deployment: the model and
    provider choices, their endpoints and credentials, memory, the per-turn
    budgets and the switch that applies them, and how the agent acts
    (act_first, proactive_dashboards, inline_visuals, proactive_mode).
    SecretStr credentials are pinned structurally; other fields iff
    tagged with the PINNED marker. A personal partition resolves these from the
    global row, then the environment, and ignores a row of its own
    (SettingService). Org mode routes them as setting_is_org_scoped says."""
    field = UserSettings.model_fields.get(key)
    if field is None:
        return False
    if UserSettings.field_is_sensitive(key):
        return True
    return any(isinstance(m, _OperatorPinned) for m in field.metadata)


#: The per-turn budgets the ``limits_enabled`` switch governs.
BUDGET_SETTING_KEYS: tuple[str, ...] = ("max_turn_tokens", "max_tool_rounds", "max_continuations")

#: What a renderer that predates the switch stores when a budget field is
#: cleared, its way to reset it: the old defaults.
_PRE_SWITCH_RESET_VALUES: dict[str, int] = {
    "max_turn_tokens": 1_250_000, "max_tool_rounds": 50, "max_continuations": 5,
}


def is_chosen_budget(key: str, value: str) -> bool:
    """Whether a stored budget is a limit the user chose, so it turns the
    limits switch on. A value equal to the old default is most likely a
    pre-switch reset, which meant "use the default", so it doesn't."""
    try:
        return int(value) != _PRE_SWITCH_RESET_VALUES[key]
    except (KeyError, ValueError):
        return True


class TurnLimits(NamedTuple):
    max_turn_tokens: int
    max_tool_rounds: int
    max_continuations: int


def default_turn_limits() -> TurnLimits:
    """The deployment defaults (``COWORK_DEFAULT_MAX_*``): the safety limits a
    turn runs to while ``limits_enabled`` is off."""
    app = get_app_settings()
    return TurnLimits(app.default_max_turn_tokens, app.default_max_tool_rounds, app.default_max_continuations)


def effective_turn_limits(settings: UserSettings) -> TurnLimits:
    """The budgets a turn runs with.

    With ``limits_enabled`` off these are ``default_turn_limits()``, and stored
    budget values are ignored, not deleted. With it on, they are the resolved
    settings.
    """
    if settings.limits_enabled:
        return TurnLimits(settings.max_turn_tokens, settings.max_tool_rounds, settings.max_continuations)
    return default_turn_limits()


_current_scope: ContextVar["TenantScope | None"] = ContextVar("settings_scope", default=None)


@contextmanager
def use_settings_scope(scope: "TenantScope"):
    """Bind the tenant scope get_user_settings() resolves against for the
    duration of the block — set at the turn boundary (the detached producer) and
    per request, so deep readers don't each need the scope threaded in."""
    token = _current_scope.set(scope)
    try:
        yield
    finally:
        _current_scope.reset(token)


def current_settings_scope() -> "TenantScope | None":
    """The ambient tenant scope bound by use_settings_scope (None outside a
    bound request/turn) — for org-keying non-settings resources on the same
    boundary, e.g. the in-process harness memory root."""
    return _current_scope.get()


@dataclass(frozen=True)
class _TurnSettings:
    """The settings a turn loaded once, and the scope they were loaded for."""

    scope: "TenantScope"
    settings: UserSettings


_turn_settings: ContextVar["_TurnSettings | None"] = ContextVar("turn_settings", default=None)


@contextmanager
def use_turn_settings(scope: "TenantScope", settings: UserSettings):
    """Serve ``settings`` to get_user_settings() calls for ``scope`` made in
    this context, instead of reading the database again.

    A turn loads its settings once, in its first database unit, and binds them
    on the event loop around its gate and its producer's creation.
    asyncio.create_task copies the context, so the producer task and the
    worker threads it starts read the same snapshot. Bind it on the loop: a
    worker thread runs in a copy of the context, so whatever it binds is gone
    when it returns.

    The one value not frozen is the MindsHub credential the desktop app hands
    over at runtime: it is a short-lived token the desktop refreshes while a
    turn runs, so each read overlays the current one, as a load does
    (SettingService._with_runtime_key).
    """
    token = _turn_settings.set(_TurnSettings(scope=scope, settings=settings))
    try:
        yield
    finally:
        _turn_settings.reset(token)


def get_user_settings(scope: "TenantScope | None" = None) -> UserSettings:
    """Resolved settings for a scope: explicit arg, else ambient
    (use_settings_scope), else LOCAL_SCOPE. Unscoped resolves global rows only,
    never another org's data. Loads fresh every call, except inside
    use_turn_settings, which answers for its own scope with a copy of the
    turn's snapshot. There is no process-global cache."""
    from cowork.db.scoped import LOCAL_SCOPE

    scope = scope or _current_scope.get() or LOCAL_SCOPE
    turn = _turn_settings.get()
    if turn is not None and turn.scope == scope:
        # A copy, as a fresh load would be: a caller that changes the object
        # it gets must not change what the next caller reads.
        settings = turn.settings.model_copy()
        live_minds_key = get_minds_credential()
        if live_minds_key:
            if not settings._runtime_minds_credential:
                # Signed in since the turn loaded: mark the copy, so a sign-out falls back to the stored key.
                settings._stored_minds_api_key = settings.minds_api_key
                settings._runtime_minds_credential = True
            settings.minds_api_key = SecretStr(live_minds_key)
        elif turn.settings._runtime_minds_credential:
            settings.minds_api_key = turn.settings._stored_minds_api_key
        return settings
    return _load_from_db(scope)


def invalidate_user_settings_cache() -> None:
    # No cache anymore (get_user_settings loads fresh); kept as a no-op so
    # post-write callers don't need to change.
    pass


def _load_from_db(scope: "TenantScope") -> UserSettings:
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    session = get_open_session()
    try:
        return SettingService(session, scope).load()
    finally:
        session.close()
