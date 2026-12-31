from __future__ import annotations

import io
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import UUID

from dotenv import dotenv_values, load_dotenv
from pydantic import (
    AliasChoices,
    Field,
    PrivateAttr,
    SecretStr,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.sources import ENV_FILE_SENTINEL, DotenvType
from pydantic_settings.sources.utils import parse_env_vars
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from cowork.common import env_lines
from cowork.common.env_lines import AUTH_BASE_FOLDED_NAMES
from cowork.common.launch_environment import captured_environment, launch_value
from cowork.common.paths import cowork_home, dir_atomic_write, open_fd, pinned_dir, uses_default_production_home
from cowork.common.private_project import (
    PrivateFolderRefused,
    StartGate,
    env_file_may_be_read,
    read_checked_file,
    read_settings_file,
    read_the_start_gate,
    refuse_writing_on_others_fuse,
    shown_from_home,
)
from cowork.common.settings.secret_files import SecretFileSettingsSource, require_process_secrets
from cowork.db.data_store_refusal import UPGRADE_UNSTAMPED_STORE_ENV
from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES, PersonalResource
from cowork.schemas.artifact_export import ExportPdfSettings

if TYPE_CHECKING:
    from anton.core.llm.identity import DeploymentIdentity


# ── Global model catalog ───────────────────────────────────────────────
# Recommended models and per-provider model defaults are global,
# application-level configuration — the same for every user — so they live
# here rather than as per-user fields on UserSettings.
#
# minds-cloud model names are owned by MindsHub, not this repo. The list is
# resolved at runtime from MindsHub's OpenAI-compatible `/v1/models` endpoint
# (see cowork.services.providers.fetch_minds_models) and supplied by the
# /settings/recommended-models endpoint. It is intentionally left empty here
# so no aliases are hand-maintained — the working default pair lives in
# RECOMMENDED_PAIR / *_MODEL_DEFAULTS below. MindsHub aliases are bare
# (``sonnet``); the older ``latest:`` prefix still resolves but is deprecated.
RECOMMENDED_MODELS: dict[str, list[str]] = {
    "minds-cloud": [],
    "anthropic": ["claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5-20251001"],
    "openai": ["gpt-5.5", "gpt-5.5-mini", "o3", "o4-mini"],
    # Live-overlaid from Google's OpenAI-compatible /models when a Gemini key is
    # configured (see recommended_models endpoint); this static list is only the
    # fallback for the pre-key onboarding pick and offline loads. The old
    # gemini-2.5-* ids and the never-real "gemini-3-flash-preview" all 404 for
    # new users, so the fallback lists only current ids (ENG-1145).
    "gemini": ["gemini-3.6-flash", "gemini-3.1-pro-preview", "gemini-3.1-flash-lite"],
    "openai-compatible": [],
}

# Keyed by the Provider enum *value* (the string) rather than the enum
# itself, so this module stays free of a circular import with user_settings,
# which owns the Provider enum.
# gemini has concrete recommended models (see RECOMMENDED_MODELS); openai-
# compatible is BYO-endpoint with no canonical model, so it deliberately has no
# entry here. Consequence in resolved_*_model: the user's own model is kept ONLY
# while openai-compatible is the explicitly selected provider; on a *switch* to
# it the lookup misses → None (not the prior provider's model), which trips
# config_status's model gate ("select a model") rather than misrouting.
#
# A model MindsHub's free allowance covers, so a turn on it charges no wallet
# while the allowance has room. It is also every minds-cloud role default below, so the
# name is declared here rather than beside the org-mode fallback that used to
# be its only reader.
MINDS_FREE_MODEL = "mindshub_air"

# Single source for the per-role defaults: PLANNING/CODING/ROUTER_MODEL_
# DEFAULTS and RECOMMENDED_PAIR below are all derived from this table.
MODEL_ROLE_DEFAULTS: dict[str, dict[str, str]] = {
    "anthropic": {
        "planning": "claude-sonnet-4-6",
        "coding": "claude-haiku-4-5-20251001",
        "router": "claude-haiku-4-5-20251001",
    },
    "openai": {
        "planning": "gpt-5.5",
        "coding": "gpt-5.5-mini",
        "router": "gpt-5.5-mini",
    },
    "gemini": {
        # All three roles use the one id confirmed to work on a fresh
        # free-tier Google key; other ids were zero-quota/404 for new keys
        # but stay reachable via the picker.
        "planning": "gemini-3.6-flash",
        "coding": "gemini-3.6-flash",
        "router": "gemini-3.6-flash",
    },
    # Every role defaults to the free model, so a user who has picked nothing
    # can complete a whole turn without the wallet being charged for any of it.
    # The two invisible roles are the reason this matters: a user sees and can
    # change the planning model, but the coding role (completion verifier,
    # scratchpad) and the router role (respond-vs-delegate, history
    # summarization) run unseen, so a paid default there is denied on an empty
    # wallet with nothing the user can look at to explain why. Wallet-aware
    # resolution downstream is the safety net for a stored pin; this is the
    # value a fresh account starts from, which is also the state where no
    # availability map has been fetched yet and there is nothing to be aware of.
    "minds_cloud": {
        "planning": MINDS_FREE_MODEL,
        "coding": MINDS_FREE_MODEL,
        # Not chosen on price: this role gates every turn, and a slow model here
        # is measurably worse than no router at all. Unmeasured on that axis.
        "router": MINDS_FREE_MODEL,
    },
}
# The agent roles a model is resolved for, in the order the picker's
# `recommendedPair` lists them. One declaration, because three places used to
# spell it out: this order, the derived dicts below, and the pair overlay in the
# recommended-models endpoint. With IMAGE_ROLE below, mirrors the role enum in
# the MindsHub model policy's JSON Schema; the two are a cross-repo contract and
# a role in one and not the other is silently dropped at the parse in
# fetch_minds_models.
# `test_role_default_dicts_match_the_source_table` holds it to the table above.
AGENT_ROLE_ORDER: tuple[str, ...] = ("planning", "coding", "router")
AGENT_ROLE_NAMES: frozenset[str] = frozenset(AGENT_ROLE_ORDER)

# The role the agent's `generate_image` tool and the scratchpad's image helper
# run on. Not one of the chat roles above: it has no slot in `recommendedPair`
# and no per-provider table, because only MindsHub serves image models, and only
# a `kind: "image"` catalog row may claim it (fetch_minds_models).
IMAGE_ROLE = "image"
# What the image role starts on until the catalog's `default_for: ["image"]`
# declaration has been cached, and whenever it cannot be reached. Demoted the
# same way the chat roles' compiled defaults are (_defaults_with_declared).
IMAGE_MODEL_DEFAULT = "gpt-image-2.6-flare"
# The role video generation runs on (ENG-6075): the scratchpad's video helper
# and the app's generate-clip dialog. Like the image role, only MindsHub serves
# video models, and only a `kind: "video"` catalog row may claim it. Unlike it,
# there is no compiled default: every video model bills per generated second,
# so the role starts on the catalog's `default_for: ["video"]` or on nothing.
VIDEO_ROLE = "video"
# What a clip may be made with, chosen per video (the request's own fields,
# never settings): Muse Video 2's choices, which the inference video API passes
# through. The duration in whole seconds. A request that names no ratio gets
# inference's default, the first.
VIDEO_DURATION_MIN_S = 4
VIDEO_DURATION_MAX_S = 30
VIDEO_RATIOS: tuple[str, ...] = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
VIDEO_RESOLUTIONS: tuple[str, ...] = ("720p",)
VIDEO_MODERATIONS: tuple[str, ...] = ("auto", "low")
# The roles audio generation runs on (ENG-6108): music, sound effects and
# voice-over, each claimed only by a `kind: "audio"` catalog row (ElevenLabs
# through MindsHub). Like video, no compiled default: a role starts on the
# catalog's `default_for` or on nothing.
MUSIC_ROLE = "music"
SOUND_EFFECTS_ROLE = "sound_effects"
VOICEOVER_ROLE = "voiceover"
AUDIO_ROLES: tuple[str, ...] = (MUSIC_ROLE, SOUND_EFFECTS_ROLE, VOICEOVER_ROLE)
# The streaming voice a call speaks in when the person picks an ElevenLabs
# voice (ENG-6109): an audio row too, but the call's, not Anton's.
LIVE_VOICE_ROLE = "live_voice"
# Every role a catalog row's `default_for` may name, which is what the parse
# keeps and the `minds_role_defaults` cache holds.
CATALOG_ROLE_NAMES: frozenset[str] = AGENT_ROLE_NAMES | {IMAGE_ROLE, VIDEO_ROLE, *AUDIO_ROLES, LIVE_VOICE_ROLE}

# The table above, pivoted: role -> provider -> model. Anything that resolves a
# role it was handed the name of reads this, so no caller has to line a role up
# against a positional list of the three dicts below.
ROLE_MODEL_DEFAULTS: dict[str, dict[str, str]] = {
    role: {p: r[role] for p, r in MODEL_ROLE_DEFAULTS.items()} for role in AGENT_ROLE_ORDER
}
PLANNING_MODEL_DEFAULTS: dict[str, str] = ROLE_MODEL_DEFAULTS["planning"]
CODING_MODEL_DEFAULTS: dict[str, str] = ROLE_MODEL_DEFAULTS["coding"]
ROUTER_MODEL_DEFAULTS: dict[str, str] = ROLE_MODEL_DEFAULTS["router"]

# Per-provider default model tuple served to the picker as `recommendedPair`.
# Order: AGENT_ROLE_ORDER; values derived from MODEL_ROLE_DEFAULTS above.
# openai-compatible has no canonical default, so it's a literal special case.
# The frontend falls back to the coding slot when the 3rd is absent, so an
# older client still works.
RECOMMENDED_PAIR: dict[str, tuple[str, ...]] = {
    **{
        provider.replace("_", "-"): tuple(roles[role] for role in AGENT_ROLE_ORDER)
        for provider, roles in MODEL_ROLE_DEFAULTS.items()
    },
    "openai-compatible": ("",) * len(AGENT_ROLE_ORDER),
}

# Reasoning-effort capability for direct (BYOK) provider models. minds-cloud
# advertises its levels live via MindsHub's `/v1/models`; direct Anthropic/OpenAI
# have no such endpoint, so the levels are hand-maintained here. Keyed by exact
# model id → {"efforts": [<display order>], "default": <one of efforts>}. A model
# absent from this map (e.g. claude-haiku) is treated as not supporting effort —
# the UI hides the picker for it. Levels mirror what each provider accepts:
# Anthropic via output_config={"effort": ...}; OpenAI via reasoning_effort /
# reasoning={"effort": ...}.
#
# Anthropic effort ladder (per the Claude API reference): default is "high";
# "max" is supported on Opus 4.6+ and Sonnet 4.6 (not Haiku/older Sonnets);
# "xhigh" was added in Opus 4.7, so only Opus 4.7/4.8 carry it. Haiku 4.5 has no
# effort support and is intentionally absent.
DIRECT_EFFORT_CATALOG: dict[str, dict] = {
    "claude-opus-4-8":   {"efforts": ["low", "medium", "high", "xhigh", "max"], "default": "high"},
    "claude-opus-4-7":   {"efforts": ["low", "medium", "high", "xhigh", "max"], "default": "high"},
    "claude-opus-4-6":   {"efforts": ["low", "medium", "high", "max"], "default": "high"},
    "claude-sonnet-4-6": {"efforts": ["low", "medium", "high", "max"], "default": "high"},
    "gpt-5.5":      {"efforts": ["minimal", "low", "medium", "high"], "default": "medium"},
    "gpt-5.5-mini": {"efforts": ["minimal", "low", "medium", "high"], "default": "medium"},
    "o3":      {"efforts": ["low", "medium", "high"], "default": "medium"},
    "o4-mini": {"efforts": ["low", "medium", "high"], "default": "medium"},
}


# ── Environment-aware MindsHub URLs ─────────────────────────────────
# The URL pattern is:
#   prod:    api.mindshub.ai    / view.mindshub.ai
#   staging: api.staging.mindshub.ai / view.staging.mindshub.ai
#   local:   same as dev (local dev typically targets the dev env)


# The only non-prod environments that have MindsHub sub-domains. Anything
# else (unset, 'local', 'prod', a typo like 'stagging', or an ambient ENV
# such as the POSIX shell's ENV=~/.kshrc) resolves to prod rather than being
# interpolated into a bogus hostname like api.<garbage>.mindshub.ai.
_KNOWN_ENV_SLUGS = ("staging", "dev")

# A draft-link token is readable by the artifact's own script and by anyone who
# can read an access log, so a short signing secret could be brute-forced offline.
_DRAFT_KEY_MIN_CHARS = 32

# scheme://host[:port] and one optional trailing slash, nothing else: no inner
# whitespace, userinfo, path, query, fragment, wildcard, or the `;` and `,` that
# would end or extend a CSP source list this value is written into.
_BARE_ORIGIN = re.compile(
    r"(?P<scheme>https?)://(?P<host>[a-z0-9][a-z0-9.-]*)(?P<port>:[0-9]{1,5})?/?",
    re.IGNORECASE,
)


def _bare_origin(value: str) -> tuple[str, str] | None:
    """``(origin, host)`` of a bare http(s) origin, lower-cased; None otherwise.

    Whitespace around the value (a newline from a mounted secret) is ignored.
    """
    match = _BARE_ORIGIN.fullmatch(value.strip())
    if match is None:
        return None
    host = match["host"].lower().rstrip(".")
    return f"{match['scheme'].lower()}://{host}{match['port'] or ''}", host


_ROUTER_URL = re.compile(
    r"https://(?P<host>[a-z0-9][a-z0-9.-]*)(?P<port>:[0-9]{1,5})?"
    r"(?P<path>(?:/[A-Za-z0-9._~-]+)*)/?",
    re.IGNORECASE,
)


def _router_url(value: str) -> str | None:
    """``value`` as a browser router base URL without its trailing slash, or
    None when it isn't one: https to any host with an optional plain path, and
    nothing else (no query, fragment or userinfo, which the pattern can't
    match). Only https, because anton's browser tool takes no other router
    address (anton.core.browser.config.BrowserConfig)."""
    match = _ROUTER_URL.fullmatch(value.strip())
    if match is None:
        return None
    host = match["host"].lower().rstrip(".")
    return f"https://{host}{match['port'] or ''}{match['path']}"


def _env_slug() -> str:
    """Return the env slug for URL construction, or '' for prod.

    Only the known non-prod slugs in ``_KNOWN_ENV_SLUGS`` produce a sub-domain;
    every other value (unset, 'local', 'prod', typos, or an ambient ENV from
    the shell) resolves to '' (production). Desktop installs never set ENV, so
    they correctly default to prod. Cloud deploys set ENV explicitly.
    """
    env = os.environ.get("ENV", "").lower()
    return env if env in _KNOWN_ENV_SLUGS else ""


def default_minds_api_host() -> str:
    """Environment-aware MindsHub API host (no path)."""
    slug = _env_slug()
    return f"https://api.{slug}.mindshub.ai" if slug else "https://api.mindshub.ai"


def default_minds_url() -> str:
    """Environment-aware MindsHub API URL (with /v1 path)."""
    return f"{default_minds_api_host()}/v1"


# A per-PR namespace: ``pr-`` and then lowercase letters, digits and hyphens,
# at most 63 characters in all. The pattern admits a trailing or doubled
# hyphen, which no namespace the PR environments create has, but no ``.``,
# so the host stays under ``dev.mindshub.ai``.
_PR_NAMESPACE = re.compile(r"pr-[a-z0-9-]{1,60}")


def _pr_namespace() -> str:
    """This pod's per-PR namespace (``pr-<slug>``) from the downward API, else ''.

    The namespace becomes part of a host name, and the caller's credential
    goes to that host (``default_minds_auth_host``). So only ``pr-`` and then
    lowercase letters, digits and hyphens count (``_PR_NAMESPACE``): a ``.``,
    ``/``, ``@``, ``#`` or ``:`` would move the host out of
    ``dev.mindshub.ai``.
    """
    ns = (os.environ.get("POD_NAMESPACE") or os.environ.get("NAMESPACE") or "").strip()
    return ns if _PR_NAMESPACE.fullmatch(ns) else ""


def default_turn_minds_api_host() -> str:
    """MindsHub API host for the POD's turn — this deployment's OWN inference.

    Per-PR envs are the one case ``default_minds_api_host`` gets wrong: they all
    run ENV=development, so it yields dev's host, but each has its own inference
    AND its own auth database — a key minted here is unknown to dev's auth (401).
    Their namespace carries the slug, so derive from that (downward API, not a
    Host header: a crafted Host would send the pod, and the minted key, to an
    attacker's endpoint).

    Everything else — dev, staging, prod, desktop — keeps the ENV-slug host,
    which is already correct (notably prod, which has no slug at all).
    """
    ns = _pr_namespace()
    if ns:
        return f"https://api-{ns}.dev.mindshub.ai"
    return default_minds_api_host()


def default_draft_env_label() -> str:
    """The environment a draft-preview token is issued for and accepted in.

    The same split as ``default_turn_minds_api_host``, as a label: a per-PR env
    by its namespace (they all run ENV=development and likely share dev's draft
    key, so the namespace is what tells them apart), otherwise the ENV slug,
    and ``prod`` for everything else. Read from the downward API, never from a
    request.
    """
    return _pr_namespace() or _env_slug() or "prod"


def caller_inference_origin() -> str:
    """Destination for a gateway request carrying the caller's MindsHub credential."""
    from cowork.app_secret import desktop_minds_api_origin

    return desktop_minds_api_origin() or default_turn_minds_api_host()


def default_minds_auth_host() -> str:
    """MindsHub auth-service host, derived from the API host rather than built.

    Auth is a sibling of the API host with the leading service token swapped, in
    both host shapes: ``api.staging.mindshub.ai`` -> ``auth.staging.mindshub.ai``
    and ``api-pr-42.dev.mindshub.ai`` -> ``auth-pr-42.dev.mindshub.ai``. Deriving
    from the already-resolved turn host instead of re-reading ENV is what keeps
    the two in lockstep: a per-PR env has its own auth database, so a host built
    from the ENV slug alone would send a PR env's reads to dev's auth, which
    answers 401 for a caller it has never seen. ``default_turn_minds_api_host``
    already solves that from the namespace, so this inherits the answer.

    This is the PUBLIC host. It is not ``TurnQueueSettings.auth_internal_base_url``,
    which is a ClusterIP address for the secret-authenticated mint routes and is
    unreachable from a desktop install. A desktop install, and any deployment
    that sets no internal auth base, reads MindsHub here. A hosted deployment
    reads it at ``OAuthSettings.auth_service_base_url``
    (cowork.services.mindshub_client.mindshub_v1) and keeps this host only for
    the URLs a browser loads, such as brand images (org_branding.absolute_auth_url).
    """
    origin = _desktop_auth_origin()
    if origin:
        return origin
    return re.sub(r"^(https?://)api([.-])", r"\1auth\2", default_turn_minds_api_host())


#: The auth origin the desktop app signed in against, which it sets in the
#: server's launch environment. ``cowork-server`` drops a value its startup
#: ``.env`` load added (``cowork.launch_switches.LAUNCH_ONLY_NAMES``).
DESKTOP_AUTH_ORIGIN_VAR = "COWORK_MINDS_AUTH_ORIGIN"


def _desktop_auth_origin() -> str:
    """The auth origin the desktop signed in against, from its spawn environment.

    A desktop pointed at a PR environment has ENV=dev and no namespace, so the
    derived host would be shared dev's. Only a MindsHub https origin counts, and
    only from the launch environment, never the account dotenv.
    """
    value = (launch_value(DESKTOP_AUTH_ORIGIN_VAR) or "").strip().rstrip("/")
    match = re.fullmatch(r"https://([a-z0-9-]+\.)*mindshub\.ai", value)
    return value if match else ""


def default_publish_url() -> str:
    """Environment-aware MindsHub publish/view URL."""
    slug = _env_slug()
    return f"https://view.{slug}.mindshub.ai" if slug else "https://view.mindshub.ai"


def _launched_by_pre_token_desktop() -> bool:
    # Desktop builds before 2026-07-05 never send the bearer token but still
    # auto-update this server, so defaulting auth on would 401 them. They set
    # host 127.0.0.1 and no COWORK_SERVER_OWNER; every token-aware build sets the
    # owner, and the Docker image binds 0.0.0.0.
    return (
        launch_value("COWORK_SERVER_HOST") == "127.0.0.1"
        and not launch_value("COWORK_SERVER_OWNER")
    )


def _env_file_chain() -> list[str]:
    """The ``.env`` search path (pydantic-settings is "last wins").

    ``<COWORK_HOME>/.env`` is the current global config, with a local ``.env``
    highest for dev overrides. The legacy ``~/.anton/.env`` is a fallback for
    un-migrated installs using the implicit production home. Explicit homes
    and the source checkout's dev fallback must skip it because a path var
    living there (``DATABASE_URI``, ``MASTER_KEY_PATH``, ``COWORK_PROJECTS_DIR``,
    …) would resolve every build back onto the same DB/paths and defeat the
    isolation (the exact ENG-324 shared-DB failure this exists to prevent).

    COWORK_HOME is read at import; the desktop app sets it before the server
    process starts, so an isolated build reads its own .env.

    Org tenancy reads no ``<COWORK_HOME>/.env``. There COWORK_HOME is the
    shared file store, an NFS mount, the pod's environment carries the whole
    configuration, and the file does not exist. pydantic-settings stats each
    file in the chain on every construction, before any source hook runs, so
    each ``Settings()`` and ``UserSettings(**data)`` would otherwise ask the
    file server about a missing file, and a slow file server would slow every
    one of them.

    On the desktop (_launcher_keeps_folders_private), the legacy file and
    ``<COWORK_HOME>/.env`` stay in the chain only when each is missing or
    counts as the user's (settings_file_may_be_read). An older build left
    both folders open to other accounts where the umask allowed it, and a
    ``.env`` another account planted there could point the database, the
    key file or a provider's URL somewhere it chose. On Linux, one on a FUSE
    mount another account made there, whose program reports whatever owner
    it likes, is left out too, by the mount table (check_the_users_file's
    OTHERS_FUSE), as a second line behind the start gate, which refused the
    start for such a mount at, above or inside either folder before this
    ran (_start_gate). Every settings object then reads each of the two
    that stay checked again, from the very file
    the check judged (dotenv_sources), so one another account renames over
    the name, or mounts its own filesystem on, after this check is left out
    there too. The local ``.env`` stays as it is, read by name.
    """
    if launch_value("COWORK_TENANCY_MODE") == "org":
        return [".env"]
    files = [str(cowork_home() / ".env"), ".env"]
    if uses_default_production_home():
        # Prod (default home) still consults the legacy file, ordered BEFORE
        # <COWORK_HOME>/.env so the migrated file wins (fresh over stale).
        files.insert(0, str(Path.home() / ".anton" / ".env"))
    return [name for name in files if name == ".env" or settings_file_may_be_read(Path(name))]


def settings_file_may_be_read(path: Path) -> bool:
    """Whether the server may read or change the settings file at ``path``, such as ``<COWORK_HOME>/.env``.

    A managed server keeps its operator's files as they are, so off the
    desktop (_launcher_keeps_folders_private) it is always True. On the
    desktop it is True only for a missing file or one that counts as the
    user's (env_file_may_be_read, which logs a file it leaves out), such as
    the user's own, or a ``~/.anton/.env`` root made that the user can read
    and that its group and others can't write, or that a link root or an
    administrator made there leads to through no folder another account can
    write (check_the_users_file). On Linux a file on a FUSE mount another
    account made doesn't count, by the mount table read before and after
    each check looks at the file.
    Every reader and writer of ``<COWORK_HOME>/.env`` and the legacy
    ``~/.anton/.env`` asks here, as the settings chain does
    (_env_file_chain), and on the desktop each reads the file checked again,
    from the very file the check judged (read_settings_text, the start's
    load_env_file, and the settings chain's SettingsFilesReadChecked): a
    file another account planted, even one renamed over the name after a
    check, is then never read, and never rewritten as the user's own file,
    which the chain would keep from the next start on. A write of root's
    readable ``~/.anton/.env`` replaces it with the user's own file
    (write_settings_file).
    """
    return not _launcher_keeps_folders_private() or env_file_may_be_read(path)


def read_settings_text(path: Path, *, for_update: bool = False) -> str | None:
    """The text of the settings file at ``path``, such as ``<COWORK_HOME>/.env``; None when it is missing or the server may not read it.

    On the desktop (_launcher_keeps_folders_private) the file is read
    checked, from the very file the check judged (read_settings_file), so a
    file another account renamed over the name after an earlier check is
    never read; one that doesn't count is named once with why. A managed
    server reads the name as it is, as before. The text is decoded as UTF-8
    with its line ends made ``\\n``, as ``Path.read_text`` reads it.
    A read before a partial update must distinguish an absent file from
    a refusal or an unstable name. Only absence permits creating a new file
    without merging any existing settings.
    """
    if not _launcher_keeps_folders_private():
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
    if for_update:
        checked = read_checked_file(path)
        if checked.found is not None or checked.changed:
            raise PrivateFolderRefused(
                f"Cowork could not verify {shown_from_home(path)}, so it left your settings unchanged. "
                "Check the file's ownership and try again.",
                reason=checked.found.value if checked.found is not None else "changed",
            )
        data = checked.data
    else:
        data = read_settings_file(path)
    if data is None:
        return None
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8") as text:
        return text.read()


#: The launch variables that decide whether the server keeps its folders
#: private (_launcher_keeps_folders_private, which
#: AppSettings.protect_desktop_project_dirs reads too). On the desktop the
#: ``.env`` file the start loads into the environment sets none of them
#: (load_env_file), so the launch alone decides.
LAUNCH_GATE_VARIABLES = (
    "COWORK_PRIVATE_PROJECT_DIRS",
    "COWORK_TENANCY_MODE",
    "COWORK_DEPLOYMENT_KIND",
    "COWORK_TRUST_IDENTITY_HEADERS",
)


def load_env_file(path: Path) -> str | None:
    """Load the ``.env`` file at ``path`` into the environment, under every name the launch set, as cowork.cli.main does at start.

    On desktop, return the checked text for the startup record. Return None
    if ownership checks refused the file or the launch is managed.
    cowork.cli.main finds that file as python-dotenv does, in the folder of
    the server's package or the nearest one above it, so for a desktop
    build that installs the server under the Cowork home it is
    ``<COWORK_HOME>/.env``. Off the desktop (_launcher_keeps_folders_private,
    decided before anything loads) the name is loaded as it is, as before.
    On the desktop the file is read checked (read_settings_text): one that
    doesn't count as the user's, such as one another account planted while
    an older build left the home open, is left out and named with why, and
    the user's own is loaded. Even the user's own never sets a name of
    LAUNCH_GATE_VARIABLES, in any spelling the settings fold to one, since
    agent code can write that file: only the launch decides that the
    server keeps its folders private.

    The file may be one outside the settings chain, such as ``~/.env``
    above a desktop build installed in the user's home folder, and a line
    there such as ``COWORK_HOME=`` or ``COWORK_VAULT_DIR=`` moves a data
    folder for the rest of the run, after the start gate judged it. So on
    the Linux desktop the gate then judges again, by the same reading of
    the mount table, the data folders the environment and a fresh settings
    object now name (_data_folders_read_afresh), and refuses the start
    (StartRefused) when another account's FUSE mount sits at, above or
    inside one of them.
    """
    if not _launcher_keeps_folders_private():
        load_dotenv(path, override=False)
        return None
    text = read_settings_text(path)
    if text is None:
        return None
    # Windows uppercases names on assignment, before settings fold them
    # to lower case. Only inspect the names in this file.
    gates = {name.lower() for name in LAUNCH_GATE_VARIABLES}
    names = dotenv_values(stream=io.StringIO(text))
    stored_names = (name.upper() if os.name == "nt" else name for name in names)
    left_out = [name for name in stored_names if name.lower() in gates and launch_value(name) is None]
    load_dotenv(stream=io.StringIO(text), override=False)
    for name in left_out:
        os.environ.pop(name, None)
    if _START_GATE is not None:
        _START_GATE.refuse(_data_folders_read_afresh())
    return text


def write_settings_file(path: Path, *, text: str) -> None:
    """Write ``text`` as the settings file at ``path``, such as ``<COWORK_HOME>/.env``, a 0600 file.

    On the desktop (_launcher_keeps_folders_private) a new 0600 file under a
    unique name is renamed over the name in the folder held open
    (dir_atomic_write), so a link or a second name another account planted
    there is replaced, never written through. On Linux the write first finds
    that folder's own mount, by the kernel's mount ID, and raises
    PrivateFolderRefused, writing nothing, when it is a FUSE mount another
    account made or can't be checked (refuse_writing_on_others_fuse). That
    account's program could answer that no file is at the name, so the
    settings check finds nothing to refuse, and the auth token and provider
    keys this file holds would go to that program. A managed server keeps
    its operator's file as it was: it is written in place, through a link at
    the name, and set to 0600, as before. So a file an operator mounts at
    the name, which a rename can't replace, or links there from elsewhere,
    keeps working.
    """
    if _launcher_keeps_folders_private():
        with pinned_dir(path.parent) as folder:
            refuse_writing_on_others_fuse(folder, path=path)
            dir_atomic_write(folder, path.name, content=text.encode("utf-8"))
        return
    fd = open_fd(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)
    try:
        path.chmod(0o600)
    except OSError:
        # A filesystem that keeps no modes refuses it; the file is written.
        pass


def keeps_desktop_folders_private(
    *, private_project_dirs: bool, tenancy_mode: str, deployment_kind: str | None, trust_identity_headers: bool
) -> bool:
    """Whether a server keeps its folders private to the desktop's user: the one rule every desktop gate reads.

    Only the desktop asks for it (COWORK_PRIVATE_PROJECT_DIRS) and gets it:
    org mode, a self-hosted deployment and one that trusts identity headers
    keep the operator's files and modes as they are, whatever the flag says.
    The env-file chain's reader and writer, which run before any settings
    exist, and the settings, as AppSettings.protect_desktop_project_dirs,
    read it from the launch environment (_launcher_keeps_folders_private).
    """
    return private_project_dirs and tenancy_mode == "local" and deployment_kind is None and not trust_identity_headers


def _launch_flag(name: str) -> bool | None:
    """The launch environment's boolean ``name``: False when it is unset or empty, None when it isn't a boolean."""
    raw = launch_value(name)
    if not raw:
        return False
    try:
        return TypeAdapter(bool).validate_python(raw)
    except ValidationError:
        return None


def _launcher_keeps_folders_private() -> bool:
    """Whether the server keeps its folders private, by the launch environment (keeps_desktop_folders_private).

    It reads four values from the launch environment, where the desktop
    sets them, since the env-file chain is built before any settings exist:
    COWORK_PRIVATE_PROJECT_DIRS true, COWORK_TENANCY_MODE local or unset,
    no COWORK_DEPLOYMENT_KIND and COWORK_TRUST_IDENTITY_HEADERS off. A value
    that isn't a boolean reads as the operator's case: the flag as unset,
    the trust of identity headers as on. So an org pod, a self-hosted
    container or a server that trusts identity headers keeps its
    operator's files as they are, even with COWORK_PRIVATE_PROJECT_DIRS
    set. AppSettings.protect_desktop_project_dirs is this same answer. On
    the desktop a ``.env`` file never decides it, since the start's load of
    the ``.env`` above the package adds none of the four (load_env_file).
    Off the desktop that load adds the file's lines by name, as before, so a
    ``COWORK_PRIVATE_PROJECT_DIRS=true`` line there can turn the answer on
    for the rest of the run, though never off. The env-file chain, fixed at
    import, still reads its files by name then (_SETTINGS_FILES_READ_CHECKED).
    """
    return keeps_desktop_folders_private(
        private_project_dirs=_launch_flag("COWORK_PRIVATE_PROJECT_DIRS") is True,
        tenancy_mode=launch_value("COWORK_TENANCY_MODE") or "local",
        deployment_kind=launch_value("COWORK_DEPLOYMENT_KIND") or None,
        trust_identity_headers=_launch_flag("COWORK_TRUST_IDENTITY_HEADERS") is not False,
    )


def _dev_oauth_env_path() -> Path | None:
    """Resolve the one developer OAuth file the desktop may delegate.

    An unpackaged desktop checkout may point the sidecar at the one stable
    developer file, ``~/.cowork-dev/.env``. Packaged apps never set the
    pointer. Reject every other path rather than turning an environment
    variable into an arbitrary dotenv-file loader.
    """
    raw = (launch_value("COWORK_DEV_OAUTH_ENV_FILE") or "").strip()
    if not raw:
        return None

    requested = Path(raw).expanduser()
    expected = Path.home() / ".cowork-dev" / ".env"
    try:
        if requested.resolve(strict=False) != expected.resolve(strict=False):
            return None
    except OSError:
        return None
    return expected


_DEV_OAUTH_FIELDS = frozenset({
    "GITHUB_CLIENT_ID",
    "GITHUB_CLIENT_SECRET",
    "LINEAR_CLIENT_ID",
    "LINEAR_CLIENT_SECRET",
})


def _dev_oauth_settings_source() -> dict[str, str]:
    """Read only GitHub/Linear client fields from the delegated dev file."""
    path = _dev_oauth_env_path()
    if path is None or not path.is_file():
        return {}
    try:
        parsed = dotenv_values(path)
    except (OSError, ValueError):
        return {}
    return {
        env_name: value.strip()
        for env_name in _DEV_OAUTH_FIELDS
        if isinstance((value := parsed.get(env_name)), str) and value.strip()
    }


def dotenv_may_set_auth_base() -> bool:
    """Whether a settings ``.env`` file may set the auth base: on org tenancy
    alone (``without_auth_base_lines``).

    Only the environment names org tenancy here, as it does for the chain
    (``_env_file_chain``). Settings read the ``.env`` files on every
    construction, so agent code could otherwise write a line naming org
    tenancy and turn the filter off.
    """
    return launch_value("COWORK_TENANCY_MODE") == "org"


def without_auth_base_lines(dotenv_settings: DotEnvSettingsSource) -> dict[str, str | None]:
    """Read the local settings chain without its auth-base lines.

    On a desktop install every MindsHub read sends the account's credential to
    the auth base (``cowork.services.mindshub_client.mindshub_v1``). Agent code
    runs as the user and can write every file in the chain, and settings read
    those files on every construction, so a line there would send the next
    read to the agent's host. The launch environment still sets the base.
    Settings fold names with ``str.lower()``, so a lowercase spelling, or one
    with U+212A KELVIN SIGN for the K, is dropped too. Every settings class
    reads its ``.env`` files through this, so a field added later that reads
    an auth-base name gets no value from a file either.

    Org tenancy keeps the file when the environment names it
    (``dotenv_may_set_auth_base``): the hosted image ships none, and the pod
    environment outranks it. Each line dropped is recorded and logged once,
    with its file and a value that leaves the environment out
    (``cowork.common.env_lines``), and ``GET /api/v1/security/events`` lists
    it from then on, even after the file changes again.
    """
    files = dotenv_settings.env_file
    if files is None:
        return {}
    chain = [files] if isinstance(files, (str, os.PathLike)) else files
    merged: dict[str, str | None] = {}
    for values in env_lines.read_settings_files(chain=chain, encoding=dotenv_settings.env_file_encoding or "utf-8"):
        # As in DotEnvSettingsSource, normalize each file before merging it.
        merged.update(
            parse_env_vars(
                values, dotenv_settings.case_sensitive, dotenv_settings.env_ignore_empty, dotenv_settings.env_parse_none_str
            )
        )
    return {name: value for name, value in merged.items() if name.lower() not in AUTH_BASE_FOLDED_NAMES}


class LaunchEnvironmentSource(EnvSettingsSource):
    """The ``COWORK_*`` and ``MINDSHUB_*`` variables a local launch moved out of
    the environment (cowork.common.launch_environment), read as the
    environment is. Ranked just under the live environment, so a settings
    object built after the scrub reads what it read before."""

    def _load_env_vars(self) -> Mapping[str, str | None]:
        return parse_env_vars(
            captured_environment(), self.case_sensitive, self.env_ignore_empty, self.env_parse_none_str
        )


class SettingsFilesReadChecked(DotEnvSettingsSource):
    """A settings class's ``.env`` files, each read checked at every settings object it builds (read_settings_file).

    pydantic-settings' own source reads each name of its chain again at
    every settings object, following a link there, with no check. On the
    desktop the server gives this source the files of its chain in the
    Cowork home and ``~/.anton`` (dotenv_sources), and those of anton's
    chain outside the working folder
    (keep_anton_settings_to_the_users_files). Each read checks the file
    again and reads the very file it checked, so a file another account
    renamed over a name after the start's check is never read, and a change
    the user or the server makes later still is. Each file is parsed as
    pydantic-settings parses one, in order, the last one winning.
    """

    def _read_env_files(self) -> Mapping[str, str | None]:
        """The values of each of the source's ``.env`` files, in order, each read checked (_read_env_file), a later file's value winning.

        pydantic-settings' own first asks each name whether it is a file, by
        name and through a link there, which raises PermissionError for a
        name in a folder the user can't search, such as a ``~/.anton`` root
        owns, or for a link another account renamed over the name that
        leads into one. The checked read decides instead, and reads a
        missing file as no values (read_settings_file).
        """
        values: dict[str, str | None] = {}
        for name in self.env_file or ():
            values.update(self._read_env_file(Path(name)))
        return values

    def _read_env_file(self, file_path: Path) -> Mapping[str, str | None]:
        """The values of the ``.env`` file at ``file_path``, read checked (read_settings_file) and parsed as pydantic-settings parses one; none for a file that is missing or doesn't count."""
        data = read_settings_file(file_path)
        if data is None:
            return {}
        # Match the launch record's display path for an accepted link.
        # Keep the configured entry for the warning limit across rotations.
        display_path = env_lines.real_path(file_path) or file_path
        with io.TextIOWrapper(io.BytesIO(data), encoding=self.env_file_encoding or "utf8") as stream:
            text = stream.read()
        values = dotenv_values(stream=io.StringIO(text))
        # Anton also uses this source, but only the server's settings
        # implement the local auth-base policy. Never read the path again.
        if issubclass(self.settings_cls, Settings) and not dotenv_may_set_auth_base():
            if any(name.lower() in AUTH_BASE_FOLDED_NAMES for name in values):
                env_lines.note_auth_base_text(entry=file_path, path=display_path, text=text)
                values = {name: value for name, value in values.items() if name.lower() not in AUTH_BASE_FOLDED_NAMES}
        return parse_env_vars(values, self.case_sensitive, self.env_ignore_empty, self.env_parse_none_str)


def settings_files_read_checked(
    settings_cls: type[BaseSettings], dotenv_settings: PydanticBaseSettingsSource, *, files: Sequence[Path]
) -> SettingsFilesReadChecked | None:
    """The source that reads ``files`` checked for ``settings_cls``, beside its chain's ``dotenv_settings``; None when there is none.

    None, too, for a settings object built with ``.env`` files of its own
    (``_env_file=``), which reads those alone, by name, as before.
    """
    if not files or getattr(dotenv_settings, "env_file", None) is not settings_cls.model_config.get("env_file"):
        return None
    return SettingsFilesReadChecked(settings_cls, env_file=list(files))


def _start_gate() -> StartGate | None:
    """The desktop server's start gate (StartGate), run once, at import, before the ``.env`` chain below reads any file; None where it has nothing to refuse.

    Off the desktop (_launcher_keeps_folders_private), where the operator's
    files stay as they are, it reads nothing. On the Linux desktop it reads
    the mount table once (read_the_start_gate) and refuses the start
    (StartRefused) when another account's FUSE mount sits at, above or
    inside the Cowork home or ``~/.anton``, whose files every settings
    object reads and anton reads in this process, or when the table can't
    be read. The data folders the settings name, which they may move out of
    the home, are judged by the same reading once the settings are built
    and before they are returned (get_app_settings, _settings_data_paths),
    and those a line of the ``.env`` file the start loads can move are
    judged again after that load (load_env_file).
    Off Linux it is a no-op.
    """
    if not _launcher_keeps_folders_private():
        return None
    gate = read_the_start_gate()
    if gate is not None:
        gate.refuse([cowork_home(), Path.home() / ".anton"])
    return gate


#: The start gate's one reading of the mount table (_start_gate), kept for
#: the data folders the settings name (get_app_settings) and those the
#: start's load of a ``.env`` file moves (load_env_file).
_START_GATE = _start_gate()

#: The ``.env`` chain the settings read (_env_file_chain), fixed at import.
_ENV_FILE_CHAIN = _env_file_chain()

#: On the desktop (_launcher_keeps_folders_private), the chain's files in the
#: Cowork home and ``~/.anton``, which every settings object reads checked
#: (dotenv_sources), so pydantic-settings reads only the local ``.env`` by
#: name. Off the desktop none: it reads every name of the chain, as before.
_SETTINGS_FILES_READ_CHECKED = (
    [Path(name) for name in _ENV_FILE_CHAIN if os.path.isabs(name)] if _launcher_keeps_folders_private() else []
)


def dotenv_sources(
    settings_cls: type[BaseSettings], dotenv_settings: PydanticBaseSettingsSource
) -> tuple[PydanticBaseSettingsSource, ...]:
    """A server settings class's ``.env`` sources, highest first.

    The chain's names pydantic-settings reads by name come first: on the
    desktop only the local ``.env``, which outranks the others as it did in
    the chain. Then, on the desktop, the chain's files in the Cowork home
    and ``~/.anton``, read checked (SettingsFilesReadChecked). Every class
    that sets its own sources ranks them where it ranked the dotenv source.
    """
    checked = settings_files_read_checked(settings_cls, dotenv_settings, files=_SETTINGS_FILES_READ_CHECKED)
    return (dotenv_settings,) if checked is None else (dotenv_settings, checked)


def settings_env_files(settings_cls: type[BaseSettings]) -> list[str]:
    """Every ``.env`` file a server settings class that ranks dotenv_sources reads, by name, the lowest ranked first.

    ``model_config["env_file"]`` lists only those pydantic-settings reads by
    name: on the desktop that is the local ``.env`` alone, and the chain's
    files in the Cowork home and ``~/.anton``, which every settings object
    reads checked (_SETTINGS_FILES_READ_CHECKED), rank below it. A caller
    that names the files the settings read, such as the re-seal command's
    advice on where a key is still set, asks here, so those files stay in
    its list.
    """
    by_name = settings_cls.model_config.get("env_file") or ()
    if isinstance(by_name, (str, os.PathLike)):
        by_name = (by_name,)
    return [*(str(path) for path in _SETTINGS_FILES_READ_CHECKED), *(os.fspath(name) for name in by_name)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[name for name in _ENV_FILE_CHAIN if Path(name) not in _SETTINGS_FILES_READ_CHECKED],
        env_file_encoding="utf-8",
        env_nested_delimiter="_",
        extra="ignore",
    )

    @classmethod
    def _settings_init_sources(cls, *, _env_file: DotenvType | None = ENV_FILE_SENTINEL, **kwargs):
        # Pydantic reads the files before settings_customise_sources runs.
        # Defer that read locally, then populate the selected source in place
        # so every settings class keeps its own source order and parser options.
        if dotenv_may_set_auth_base():
            return super()._settings_init_sources(_env_file=_env_file, **kwargs)
        sources, init_kwargs = super()._settings_init_sources(_env_file=None, **kwargs)
        configured = []
        for source in sources:
            if not isinstance(source, DotEnvSettingsSource):
                configured.append(source)
                continue
            source.env_file = cls.model_config.get("env_file") if _env_file == ENV_FILE_SENTINEL else _env_file
            source.env_vars = without_auth_base_lines(source)
            # The empty chain above deferred construction of the checked
            # source too. Insert it below the local file only for the default
            # chain. Explicit paths and _env_file=None keep their own scope.
            if _env_file == ENV_FILE_SENTINEL:
                configured.extend(dotenv_sources(cls, source))
            else:
                configured.append(source)
        return tuple(configured), init_kwargs

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        return (
            init_settings,
            env_settings,
            LaunchEnvironmentSource(settings_cls),
            *dotenv_sources(settings_cls, dotenv_settings),
            file_secret_settings,
        )


class DatabaseSettings(Settings):
    uri: str = Field(
        default_factory=lambda: f"sqlite:///{cowork_home() / 'cowork.db'}",
        description="The database connection URI",
    )  # DATABASE_URI

    # Connection pool configurations. These read their bare names: a
    # DATABASE_ prefix is not honored for them. SQLite engines are built
    # without them and keep SQLAlchemy's own pool (5 plus 10, a 30 s wait),
    # but POOL_TIMEOUT still bounds every database unit (cowork.db.units).
    max_overflow: int = Field(
        default=20, description="The maximum overflow size of the database connection pool"
    )  # MAX_OVERFLOW
    pool_pre_ping: bool = Field(default=True, description="Whether to enable pool pre-ping")  # POOL_PRE_PING
    pool_recycle: int = Field(default=300, description="The pool recycle time in seconds")  # POOL_RECYCLE
    pool_size: int = Field(default=20, description="The size of the database connection pool")  # POOL_SIZE
    pool_timeout: int = Field(
        default=5,
        ge=1,
        description=(
            "Seconds a request waits for a pooled connection before it is refused "
            "with 503. Short, so a full pool answers within seconds."
        ),
    )  # POOL_TIMEOUT
    efs_unit_slots: int = Field(
        default=16,
        ge=1,
        description=(
            "Database unit slots the units that also work on the shared file store "
            "(cowork.db.units.run_efs_unit) may hold at once, of the POOL_SIZE plus "
            "MAX_OVERFLOW every unit shares, so units stuck on the file store leave "
            "the rest to database units. SQLite gives file units no unit slot, so "
            "it ignores this."
        ),
    )  # EFS_UNIT_SLOTS
    # PostgreSQL session settings for the app's own connections, set when each
    # connection opens. Migrations run with both off: the db-migrate init
    # container opens its own engine, and the server's startup migration turns
    # them off for its transaction (cowork.db.migrations.run_schema_migrations).
    # SQLite engines ignore all three.
    statement_timeout_ms: int = Field(
        default=0,
        ge=0,
        description="PostgreSQL statement_timeout, in milliseconds. 0 leaves it off.",
    )  # STATEMENT_TIMEOUT_MS
    idle_in_transaction_timeout_ms: int = Field(
        default=0,
        ge=0,
        description="PostgreSQL idle_in_transaction_session_timeout, in milliseconds. 0 leaves it off.",
    )  # IDLE_IN_TRANSACTION_TIMEOUT_MS
    slow_statement_log_ms: int = Field(
        default=0,
        ge=0,
        description=(
            "Log a db_statement_slow line for each PostgreSQL statement that takes at "
            "least this many milliseconds. 0 leaves it off."
        ),
    )  # SLOW_STATEMENT_LOG_MS


class ProjectSettings(Settings):
    root_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "projects"),
        validation_alias=AliasChoices("COWORK_PROJECTS_DIR", "PROJECTS_ROOT_DIR"),
        description=(
            "Root directory where project folders are stored. In org mode, only "
            "this path's final component is kept; the parent directory is always "
            "COWORK_HOME, so one organization stays one subtree there."
        ),
    )  # PROJECT_ROOT_DIR or COWORK_PROJECTS_DIR or PROJECTS_ROOT_DIR


class FileSettings(Settings):
    root_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "files"),
        validation_alias=AliasChoices("COWORK_FILES_DIR", "FILES_ROOT_DIR"),
        description="Root directory where uploaded files are stored",
    )  # FILE_ROOT_DIR or COWORK_FILES_DIR or FILES_ROOT_DIR


class CodingSettings(Settings):
    root_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "coding"),
        validation_alias=AliasChoices("COWORK_CODING_DIR"),
        description=(
            "Root directory for the coding store, its git workspaces and code "
            "projects. Org mode does not route this through scoped_storage_root, "
            "so it is not partitioned per organization there."
        ),
    )  # COWORK_CODING_DIR
    workspace_retention_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("COWORK_CODING_WORKSPACE_RETENTION"),
        description=(
            "Also release the workspaces of long-idle, unarchived coding tasks "
            "to reclaim disk, beyond the most recent few. Archiving a task "
            "releases its workspace either way. A released workspace is "
            "rebuilt with its changes when the task is next used."
        ),
    )  # COWORK_CODING_WORKSPACE_RETENTION
    workspace_keep_count: int = Field(
        default=10,
        ge=0,
        validation_alias=AliasChoices("COWORK_CODING_WORKSPACE_KEEP_COUNT"),
        description="Most recently active task workspaces that are never released automatically.",
    )  # COWORK_CODING_WORKSPACE_KEEP_COUNT
    workspace_min_idle_hours: float = Field(
        default=14 * 24,
        ge=0,
        validation_alias=AliasChoices("COWORK_CODING_WORKSPACE_MIN_IDLE_HOURS"),
        description="How long a task must be idle before its workspace can be released automatically.",
    )  # COWORK_CODING_WORKSPACE_MIN_IDLE_HOURS


class StorageSettings(Settings):
    # Org mode and personal partitions: stores live under
    # <shared_root>/<org_id>/<store>/ (one mountable subtree per org or
    # person). The desktop never reads this; in org mode the per-store *_DIR
    # overrides are inert.
    shared_root: str = Field(
        default_factory=lambda: str(cowork_home()),
        validation_alias=AliasChoices("COWORK_SHARED_DIR", "STORAGE_SHARED_ROOT"),
        description=(
            "Root of the org-keyed shared storage tree (org mode and personal "
            "partitions). Where skills are personal, it also holds "
            "shared/skills.json, the skills people share, which Cowork writes "
            "(cowork.shared_skills)."
        ),
    )
    # Threads for work on the shared file store (cowork.db.units.run_efs),
    # per event loop. These read their bare names, as the database pool
    # settings do, and POOL_TIMEOUT bounds the wait for one of them too.
    efs_slots: int = Field(
        default=100,
        ge=1,
        description=(
            "Threads file store work may hold at once. A call stuck on the hard "
            "mount keeps its thread until the file server answers, so this is also "
            "the most threads a stalled mount can take."
        ),
    )  # EFS_SLOTS
    # Per person, or per organization for its work with no person. Nothing
    # caps an organization: ten busy people fill the default EFS_SLOTS.
    efs_share: int = Field(
        default=10,
        ge=1,
        description=(
            "File store threads one person may hold at once, so one heavy client "
            "is refused before anyone else waits."
        ),
    )  # EFS_SHARE


class SkillSettings(Settings):
    root_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "skills"),
        validation_alias=AliasChoices("COWORK_SKILLS_DIR", "SKILLS_ROOT_DIR"),
        description=(
            "Root directory where agentskills.io-format skill folders are stored. "
            "In org mode, only this path's final component is kept; the parent "
            "directory is always COWORK_HOME, so one organization stays one "
            "subtree there."
        ),
    )  # COWORK_SKILLS_DIR or SKILLS_ROOT_DIR


class ConnectorSettings(Settings):
    vault_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "data-vault"),
        validation_alias=AliasChoices("COWORK_VAULT_DIR", "CONNECTOR_VAULT_DIR"),
        description="Root directory for the local data vault (saved connector credentials)",
    )


def _desktop_connector_secrets() -> dict[str, str]:
    from cowork.app_secret import held_handoff

    handoff = held_handoff()
    if handoff is None:
        return {}
    return {name: value.get_secret_value() for name, value in handoff.connector_secrets.items()}


class OAuthSettings(Settings):
    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        # Explicit values, the private desktop handoff, process env (live, then captured), and
        # the isolated COWORK_HOME dotenv all win. The fixed developer file is
        # a narrow fallback and returns only the validation aliases for the
        # two coding connectors. On local tenancy the dotenv sets no auth base
        # (without_auth_base_lines).
        return (
            init_settings,
            _desktop_connector_secrets,
            env_settings,
            LaunchEnvironmentSource(settings_cls),
            *dotenv_sources(settings_cls, dotenv_settings),
            _dev_oauth_settings_source,
            file_secret_settings,
        )

    google_drive_client_id: str = Field(default="", validation_alias=AliasChoices("GOOGLE_DRIVE_CLIENT_ID"))
    google_drive_client_secret: str = Field(default="", validation_alias=AliasChoices("GOOGLE_DRIVE_CLIENT_SECRET"))

    google_calendar_client_id: str = Field(default="", validation_alias=AliasChoices("GOOGLE_CALENDAR_CLIENT_ID"))
    google_calendar_client_secret: str = Field(default="", validation_alias=AliasChoices("GOOGLE_CALENDAR_CLIENT_SECRET"))

    gmail_client_id: str = Field(default="", validation_alias=AliasChoices("GMAIL_CLIENT_ID"))
    gmail_client_secret: str = Field(default="", validation_alias=AliasChoices("GMAIL_CLIENT_SECRET"))

    google_ads_client_id: str = Field(default="", validation_alias=AliasChoices("GOOGLE_ADS_CLIENT_ID"))
    google_ads_client_secret: str = Field(default="", validation_alias=AliasChoices("GOOGLE_ADS_CLIENT_SECRET"))

    google_analytics_client_id: str = Field(default="", validation_alias=AliasChoices("GOOGLE_ANALYTICS_CLIENT_ID"))
    google_analytics_client_secret: str = Field(default="", validation_alias=AliasChoices("GOOGLE_ANALYTICS_CLIENT_SECRET"))

    linear_client_id: str = Field(default="", validation_alias=AliasChoices("LINEAR_CLIENT_ID"))
    linear_client_secret: str = Field(default="", validation_alias=AliasChoices("LINEAR_CLIENT_SECRET"))

    github_client_id: str = Field(default="", validation_alias=AliasChoices("GITHUB_CLIENT_ID"))
    github_client_secret: str = Field(default="", validation_alias=AliasChoices("GITHUB_CLIENT_SECRET"))

    supabase_client_id: str = Field(default="", validation_alias=AliasChoices("SUPABASE_CLIENT_ID"))
    supabase_client_secret: str = Field(default="", validation_alias=AliasChoices("SUPABASE_CLIENT_SECRET"))

    posthog_client_id: str = Field(default="", validation_alias=AliasChoices("POSTHOG_CLIENT_ID"))

    # Notion MCP is a public client like PostHog: the id is our hosted Client
    # ID Metadata Document's URL, and there is no secret.
    notion_client_id: str = Field(default="", validation_alias=AliasChoices("NOTION_CLIENT_ID"))

    # HubSpot's MCP Auth App — a fixed client_id/secret pair, same shape as
    # Google/Linear/GitHub/Supabase, but the resulting token can only call
    # HubSpot's remote MCP server, never its REST API.
    hubspot_client_id: str = Field(default="", validation_alias=AliasChoices("HUBSPOT_CLIENT_ID"))
    hubspot_client_secret: str = Field(default="", validation_alias=AliasChoices("HUBSPOT_CLIENT_SECRET"))

    slack_client_id: str = Field(default="", validation_alias=AliasChoices("SLACK_CLIENT_ID"))
    slack_client_secret: str = Field(default="", validation_alias=AliasChoices("SLACK_CLIENT_SECRET"))
    # Offers Slack's `mcp` method for new connections. Off (the default, while
    # our Slack app is distributed outside the Marketplace) shows the REST
    # sign-in under the same label instead and refuses new MCP sign-ins.
    slack_connector_enabled: bool = Field(default=False, validation_alias=AliasChoices("SLACK_CONNECTOR_ENABLED"))

    # Browser-side key for the Google Picker widget (drive.file scope only
    # grants access to files the user explicitly picks via this UI).
    google_picker_api_key: str = Field(default="", validation_alias=AliasChoices("GOOGLE_PICKER_API_KEY"))

    server_origin: str = Field(
        default="http://127.0.0.1:26866",
        validation_alias=AliasChoices("COWORK_SERVER_ORIGIN"),
        description="Public base URL of this server, used to build OAuth redirect URIs",
    )
    state_path: str = Field(
        default_factory=lambda: str(cowork_home() / "oauth_state.json"),
        description="Path to the file used to persist pending OAuth state",
    )
    auth_service_base_url: str = Field(
        default="",
        validation_alias=AliasChoices("AUTH_SERVICE_BASE_URL", "COWORK_TURN_AUTH_INTERNAL_BASE_URL"),
        description=(
            "Base URL of the auth service's public API, used in org/cloud mode to proxy the "
            "OAuth Connector Lifecycle (start/status/catalogue), the Google Drive Picker token "
            "mint, the turn-key oauth-token base URL anton calls directly, and every MindsHub "
            "read made for a caller (mindshub_client.mindshub_v1, which falls back to the "
            "public default_minds_auth_host when this is unset). This is the same "
            "auth service TurnQueueSettings.auth_internal_base_url reaches (just different, "
            "public /v1/... routes instead of /internal/...) — accepts that env var as a "
            "fallback so a single k8s config value covers both. On local tenancy only the "
            "environment sets it, never a .env file (without_auth_base_lines)."
        ),
    )  # AUTH_SERVICE_BASE_URL


class MemorySettings(Settings):
    # populate_by_name: callers construct MemorySettings(root_dir=...) directly.
    model_config = SettingsConfigDict(populate_by_name=True)

    root_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "memory"),
        validation_alias=AliasChoices("COWORK_MEMORY_DIR", "MEMORY_ROOT_DIR"),
        description=(
            "Root directory for all memory files. In org mode, only this path's "
            "final component is kept; the parent directory is always COWORK_HOME, "
            "so one organization stays one subtree there."
        ),
    )


class StreamSettings(Settings):
    backend: str = Field(
        default="file",
        validation_alias=AliasChoices("COWORK_STREAM_BACKEND"),
        description="Turn-stream buffer backend: 'file' (desktop / single-instance cloud) or 'redis' (multi-instance cloud, WIP)",
    )
    dir: str = Field(
        default_factory=lambda: str(cowork_home() / "streams"),
        validation_alias=AliasChoices("COWORK_STREAMS_DIR"),
        description="Root directory for file-backed turn-stream buffers",
    )


class PushSettings(Settings):
    """Mobile push credentials (cowork.services.push). Every field is optional:
    a platform whose credentials are missing sends nothing, and push as a whole
    runs only in org mode. The two secrets take their contents as they are or
    base64-encoded, so a Kubernetes secret can hold either."""

    enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("COWORK_PUSH_ENABLED"),
        description="Kill switch for mobile push. On by default; sends only where credentials are set.",
    )
    apns_key_p8: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_PUSH_APNS_KEY_P8"),
        description="APNs auth key (.p8 PEM from Apple Developer > Keys), as PEM or base64 of it.",
    )
    apns_key_id: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_PUSH_APNS_KEY_ID"),
        description="Key ID of the APNs auth key.",
    )
    apns_team_id: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_PUSH_APNS_TEAM_ID"),
        description="Apple Developer team ID that owns the APNs key.",
    )
    apns_topic: str = Field(
        default="ai.mindshub.cowork",
        validation_alias=AliasChoices("COWORK_PUSH_APNS_TOPIC"),
        description="APNs topic: the iOS app's bundle id.",
    )
    fcm_service_account_json: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_PUSH_FCM_SERVICE_ACCOUNT_JSON"),
        description="Firebase service-account JSON for FCM HTTP v1, as JSON or base64 of it.",
    )


@lru_cache
def get_push_settings() -> PushSettings:
    """Cached push settings; tests clear the cache after changing the env."""
    return PushSettings()


#: auth's turn_key_max_ttl_seconds (API_KEYS__TURN_KEY_MAX_TTL_SECONDS in
#: mindsdb/auth): the longest a turn key may live from now, at mint and at each
#: extension. Mirrored here only to refuse a time limit whose key window auth
#: would refuse; change both together.
AUTH_TURN_KEY_MAX_TTL_SECONDS = 6600
#: Kept free under that cap for clock skew between cowork-server and auth.
AUTH_TURN_KEY_SKEW_SECONDS = 300


class TurnQueueSettings(Settings):
    model_config = SettingsConfigDict(env_prefix="COWORK_TURN_")

    backend: str = Field(
        default="inprocess",
        description="Turn-queue backend: 'inprocess' (single-instance, default) or 'remote' (Redis-backed, multi-instance).",
    )

    @property
    def is_remote(self) -> bool:
        return self.backend == "remote"

    @property
    def needs_turn_key_id(self) -> bool:
        """Whether a turn key's public prefix is minted, which auth binds turn grants to."""
        return self.datasource_enabled or self.custom_api_enabled or self.custom_mcp_enabled

    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL used when backend is 'remote'.",
    )
    jobs_stream: str = Field(
        default="scratchpad:requests",
        description=(
            "Key prefix for turn job streams when backend is 'remote'. Each conversation "
            "gets its own stream at '{prefix}:{conversation_id}', and '{prefix}:queues' is "
            "the set of conversations that have one. The controller locks a conversation "
            "before reading its stream, so a job for a busy pod is never delivered and "
            "never blocks another conversation."
        ),
    )
    reply_idle_timeout_seconds: float = Field(
        default=600.0,
        description=(
            "Fail a remote turn after this many seconds with no reply for it on the reply "
            "stream (worker down, crashed, or wedged). A scratchpad-controller that relays "
            "liveness sends a busy pod's heartbeat as a `worker_alive` progress reply once a "
            "minute (its SCRATCHPAD_CONTROLLER__LIVENESS_RELAY_SECONDS), which counts as a "
            "reply here, so a long tool run or an open ask_user question no longer goes "
            "quiet; the UI also shows it as a model_wait frame after a quiet stretch, but "
            "not over an open question. Keep this well above that interval. A controller too old to relay sends nothing during either, so until "
            "every controller does, keep this above the longest quiet step and above the "
            "pod's question timeout (ANTON_CLOUD_ASK_USER_TIMEOUT_SECONDS, 300 s). <= 0 "
            "disables the bound, which means an unresponsive worker leaves the turn "
            "spinning forever."
        ),
    )  # COWORK_TURN_REPLY_IDLE_TIMEOUT_SECONDS
    auth_internal_base_url: str = Field(
        default="",
        description="Base URL of the auth service's internal API, used to mint per-turn MindsHub keys.",
    )  # COWORK_TURN_AUTH_INTERNAL_BASE_URL
    auth_internal_secret: str = Field(
        default="",
        description="Shared secret sent as X-Internal-Auth when minting per-turn MindsHub keys.",
    )  # COWORK_TURN_AUTH_INTERNAL_SECRET
    turn_key_ttl_seconds: int = Field(
        default=1200,
        description=(
            "TTL, in seconds, of the minted per-turn MindsHub key for a turn without a "
            "time limit, and for a time-limited turn whose longer key auth refused "
            "(20 min; keep within auth's turn_key_max_ttl_seconds). "
            "scratchpad-controller's MAX_TURN_WALL_CLOCK_SECONDS (1080) is derived from "
            "it (TTL - 120); change both together."
        ),
    )  # COWORK_TURN_TURN_KEY_TTL_SECONDS
    time_limit_seconds: int = Field(
        default=0,
        ge=0,
        # Sized elsewhere for four 60-minute windows: scratchpad-controller's
        # time_limited_turn_ceiling_seconds (16 800) and auth's
        # turn_key_max_lifetime_seconds (17 100). A longer limit would end its
        # last window on one of them, with no summary; raise those first.
        le=3600,
        description=(
            "Per-turn time limit sent to the pod as params.limits.max_turn_seconds. "
            "anton asks \"Keep going / Stop here\" at it and ends with a summary. 0 sends "
            "none, and the turn keeps today's caps. Turn it on only where auth extends "
            "turn keys and scratchpad-controller raises its backstop for time-limited "
            "turns; a turn key then lives one time-limit window at a time "
            "(turn_key_lifetime_seconds) and is extended on each \"Keep going\". "
            "An auth whose turn-key cap is below that window refuses the key; the "
            "turn then runs untimed on a turn_key_ttl_seconds key."
        ),
    )  # COWORK_TURN_TIME_LIMIT_SECONDS
    time_limit_key_margin_seconds: int = Field(
        default=2400,
        ge=0,
        description=(
            "How far past the time limit a turn key window reaches: the pod starts "
            "after the key is minted, a cell that is already running finishes before "
            "anton asks (the pod caps one cell at 15 minutes), then the summary is "
            "written. The limit plus this must stay within auth's per-window cap "
            "(AUTH_TURN_KEY_MAX_TTL_SECONDS) less clock-skew headroom."
        ),
    )  # COWORK_TURN_TIME_LIMIT_KEY_MARGIN_SECONDS

    @model_validator(mode="after")
    def _time_limit_key_fits_auth(self) -> "TurnQueueSettings":
        if self.time_limit_seconds > 0 and self.turn_key_lifetime_seconds > (
            AUTH_TURN_KEY_MAX_TTL_SECONDS - AUTH_TURN_KEY_SKEW_SECONDS
        ):
            raise ValueError(
                f"COWORK_TURN_TIME_LIMIT_SECONDS + COWORK_TURN_TIME_LIMIT_KEY_MARGIN_SECONDS "
                f"({self.turn_key_lifetime_seconds}s) must leave {AUTH_TURN_KEY_SKEW_SECONDS}s "
                f"under auth's turn-key cap ({AUTH_TURN_KEY_MAX_TTL_SECONDS}s), or auth refuses "
                f"every time-limited key and each web turn runs untimed"
            )
        return self

    @property
    def turn_key_lifetime_seconds(self) -> int:
        """How long a turn key minted now, or extended now, must last."""
        if self.time_limit_seconds > 0:
            return self.time_limit_seconds + self.time_limit_key_margin_seconds
        return self.turn_key_ttl_seconds
    pod_shared_mount_root: str = Field(
        default="/mnt/cowork-shared",
        description=(
            "Where a cloud pod mounts its organization's shared tree, as "
            "scratchpad-controller's SHARED_MOUNT_ROOT sets it. With a persistent "
            "workspace the pod's scratchpad runs in "
            "<root>/<project path in the organization>/conversations/<conversation id>."
        ),
    )  # COWORK_TURN_POD_SHARED_MOUNT_ROOT
    project_files_max_file_bytes: int = Field(
        default=50 * 1024 * 1024,
        gt=0,
        description=(
            "Before each cloud turn the server copies the project's files into the "
            "conversation's project-files folder. A file larger than this many bytes is "
            "left out and named in the folder's list of files not copied."
        ),
    )  # COWORK_TURN_PROJECT_FILES_MAX_FILE_BYTES
    # At most 2,000: anton's scan of the copy (anton/cloud_turn/session.py)
    # stops at 2,000 entries, so a copy holding more reads to the agent as cut short.
    # 0 turns the copy off: each copy empties on its conversation's next turn.
    project_files_max_files: int = Field(
        default=200,
        ge=0,
        le=2000,
        description=(
            "The most project files one conversation's copy holds; the rest are named as not copied. "
            "0 copies nothing, and each conversation's copy empties on its next cloud turn."
        ),
    )  # COWORK_TURN_PROJECT_FILES_MAX_FILES
    project_files_max_total_bytes: int = Field(
        default=128 * 1024 * 1024,
        gt=0,
        description="The most bytes one conversation's copy of the project's files holds; the rest are named as not copied.",
    )  # COWORK_TURN_PROJECT_FILES_MAX_TOTAL_BYTES
    project_files_copy_seconds: float = Field(
        default=10.0,
        gt=0,
        le=60,
        allow_inf_nan=False,
        description=(
            "How long one turn may spend walking the project and copying its files. Once it "
            "passes, the walk stops, a file being copied is left out, and the folder's list says "
            "the walk stopped early; a later turn copies what was not reached. Removing stale "
            "copies and saving the copy's record run after it."
        ),
    )  # COWORK_TURN_PROJECT_FILES_COPY_SECONDS
    project_files_copy_slots: int = Field(
        default=8,
        gt=0,
        description=(
            "Copies of a project's files one event loop runs at once (cowork.db.units.run_efs_copy). "
            "A copy holds a file store slot for up to the copy's time, so without a cap of their own, "
            "copies could hold every file store slot and refuse every other organization's file work. "
            "Sized to a replica's one CPU, not to EFS_SLOTS. A copy that finds no free slot within "
            "POOL_TIMEOUT refuses its own turn."
        ),
    )  # COWORK_TURN_PROJECT_FILES_COPY_SLOTS
    minds_base_url: str = Field(
        default="",
        description=(
            "Explicit MindsHub inference base URL (OpenAI-compatible, incl. /v1) the pod's "
            "turn calls. Overrides the env-slug default (default_minds_api_host); required for "
            "per-PR / non-standard envs whose host the slug logic cannot derive. Empty = derive."
        ),
    )  # COWORK_TURN_MINDS_BASE_URL
    memory_compaction_enabled: bool = Field(
        default=False,
        description=(
            "Compact a person's or a project's memory on the server after a remote turn "
            "saved to it, once it holds more than 20 rules and lessons and grew by 10 since "
            "the last attempt (cowork.services.memory_compaction). One coding-model call per "
            "file (rules, lessons), on a turn key minted for that person. Off by default "
            "while it rolls out: a compaction deletes entries for good."
        ),
    )  # COWORK_TURN_MEMORY_COMPACTION_ENABLED
    jev_route_model: str = Field(
        default="jev",
        description="MindsHub catalog alias of the Jev model the route gate asks ('/v1/decisions').",
    )  # COWORK_TURN_JEV_ROUTE_MODEL
    jev_route_timeout_seconds: float = Field(
        default=3.0,
        gt=0,
        description=(
            "Hard wall-clock timeout for the route gate's Jev call (enforced via asyncio.timeout, "
            "not just httpx's own per-phase timeout). Past it the turn delegates. The call sits "
            "ahead of every MindsHub turn: the eval measured p95 about 1.4s, and single live "
            "calls reached 2.0s, so a 2s budget would quietly send direct turns to the agent."
        ),
    )  # COWORK_TURN_JEV_ROUTE_TIMEOUT_SECONDS
    jev_route_min_p_direct: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description=(
            "Jev's probability of a direct answer needed to answer directly. Low on purpose: the "
            "direct model can still delegate. See scripts/eval_jev_route before raising it."
        ),
    )  # COWORK_TURN_JEV_ROUTE_MIN_P_DIRECT
    fast_search_enabled: bool = Field(
        default=True,
        description=(
            "Search the web once for a turn a decision model routes with a web search, where the "
            "organization's web_search_provider says (MindsHub's '/v1/search', or its own Exa or "
            "Brave key), and write the direct answer from those results instead of the model's own "
            "web search tool round; an agent turn gets the ones Jev screened as context "
            "(cowork.handlers.fast_search). A kill switch, on by default: an inference without the "
            "endpoint, any failure, or no results in time leaves the turn as it was before. Off: no "
            "search is made."
        ),
    )  # COWORK_TURN_FAST_SEARCH_ENABLED
    speculative_search_enabled: bool = Field(
        default=False,
        description=(
            "Start that search at the same time as Jev's decision, for a short message, rather than "
            "after Jev says the reply needs the web. Results Jev says aren't needed are dropped, "
            "so a dropped search costs one search call, and the message reached the search provider "
            "though the turn needed no search. Off by default; the chart turns it on for dev and PR "
            "environments only (deployment.speculativeSearchEnabled). Needs fast_search_enabled."
        ),
    )  # COWORK_TURN_SPECULATIVE_SEARCH_ENABLED
    fast_search_timeout_seconds: float = Field(
        default=1.5,
        gt=0,
        le=10,
        description=(
            "How long a turn waits for the search, counted from its start. Past it the turn runs "
            "without the results, as it did before the search existed."
        ),
    )  # COWORK_TURN_FAST_SEARCH_TIMEOUT_SECONDS
    addon_routing_enabled: bool = Field(
        default=True,
        description=(
            "Let Jev add a message sent while a turn runs to that turn (POST /responses/addon) "
            "instead of queueing it as the next one. A kill switch, on by default: with no Jev "
            "to ask, or any doubt, the message is queued anyway. Off: every such message is queued."
        ),
    )  # COWORK_TURN_ADDON_ROUTING_ENABLED
    addon_min_p_add: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description=(
            "Jev's probability of adding needed to add a mid-turn message to the running turn; "
            "below it the message is queued, which is the behaviour without this feature."
        ),
    )  # COWORK_TURN_ADDON_MIN_P_ADD
    minds_coding_model: str = Field(
        default="",
        description=(
            "MindsHub model alias for the pod's coding calls (completion verifier + nested "
            "scratchpad calls). The pod always runs on minds-cloud, so this must be a minds "
            "alias the env serves. Empty = the minds-cloud coding default (CODING_MODEL_DEFAULTS)."
        ),
    )  # COWORK_TURN_MINDS_CODING_MODEL
    datasource_enabled: bool = Field(
        default=False,
        description=(
            "Enable version-bound datasource grants for cloud turns. Keep false "
            "until the controller and pod support the datasource block."
        ),
    )  # COWORK_TURN_DATASOURCE_ENABLED
    connector_drafts_enabled: bool = Field(
        default=False,
        description=(
            "Let cloud turns build custom connector templates a member saves "
            "from a card and connects. The code default is false; "
            "the Helm chart turns it on in every environment (connectorDraftsEnabled)."
        ),
    )  # COWORK_TURN_CONNECTOR_DRAFTS_ENABLED
    custom_api_enabled: bool = Field(
        default=False,
        description=(
            "Give a member's org-mode cloud turns the custom API connections they "
            "connected. Keep false until auth, the inference gateway and the pod's "
            "anton that serve those connections are deployed."
        ),
    )  # COWORK_TURN_CUSTOM_API_ENABLED
    custom_mcp_enabled: bool = Field(
        default=False,
        description=(
            "Give a member's org-mode cloud turns the switched-on tools of the custom MCP "
            "servers they added, and open the web routes that add and manage them. Keep "
            "false until auth, the inference gateway and the pod's anton serve them."
        ),
    )  # COWORK_TURN_CUSTOM_MCP_ENABLED
    custom_connect_refused_domains: list[str] = Field(
        default=[
            "mindshub.ai", "mindshub.co", "mindsdb.com", "mindsdb.cloud", "mindscloud.ai",
            "minds-db.com", "mdb.ai", "4nton.ai", "cluster.local",
        ],
        description=(
            "Domains a custom connector's address may not be, or be under: our own, "
            "so a member cannot point the check at our services."
        ),
    )  # COWORK_TURN_CUSTOM_CONNECT_REFUSED_DOMAINS
    datasource_labels_enabled: bool = Field(
        default=False,
        description=(
            "Send each datasource connection's name and connector id with its reference, "
            "so the agent can tell the connections apart. Keep false until every pod runs "
            "an anton that accepts them: an older one refuses the turn."
        ),
    )  # COWORK_TURN_DATASOURCE_LABELS_ENABLED
    datasource_producer_key_id: str = Field(
        default="",
        description="Key id for the dedicated datasource producer service role.",
    )  # COWORK_TURN_DATASOURCE_PRODUCER_KEY_ID
    datasource_producer_key: str = Field(
        default="",
        repr=False,
        description="Secret for the dedicated datasource producer service role.",
    )  # COWORK_TURN_DATASOURCE_PRODUCER_KEY
    datasource_gateway_base_url: str = Field(
        default="",
        description=(
            "In-cluster base URL of the datasource gateway, used to validate a captured "
            "connection. The Service name, as auth is addressed (http://mindshub-inference): "
            "the public datasource ingress admits execution alone. Empty means no validation "
            "runs and a captured connection stays pending."
        ),
    )  # COWORK_TURN_DATASOURCE_GATEWAY_BASE_URL


# The OpenAI API an openai_compatible provider's planning, coding and router roles call.
OpenAICompatibleAPI = Literal["chat_completions", "responses"]


class AppSettings(Settings):
    # Loaded by create_app before accepting turns. A private snapshot cannot
    # become a member-editable setting or change when a mounted pack changes.
    _deployment_identity: DeploymentIdentity | None = PrivateAttr(default=None)
    _deployment_identity_initialized: bool = PrivateAttr(default=False)

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        # A credential whose file the process environment names wins over the
        # environment and every .env (cowork.common.settings.secret_files).
        # The values a local launch moved out of the environment rank just
        # under it, as for every other settings class (Settings).
        return (
            init_settings,
            SecretFileSettingsSource(settings_cls),
            env_settings,
            LaunchEnvironmentSource(settings_cls),
            *dotenv_sources(settings_cls, dotenv_settings),
            file_secret_settings,
        )

    deployment_kind: Literal["self-hosted"] | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_DEPLOYMENT_KIND"),
        description="Explicit self-hosted agent identity. Unset keeps the desktop and hosted defaults.",
    )
    library_dir: Path | None = Field(
        default=None,
        validation_alias="COWORK_LIBRARY_DIR",
        description="Factory Library directory. Defaults to library/ beside the active SQLite database.",
    )
    factory_cloud_org_ids: Annotated[frozenset[UUID], NoDecode] = Field(
        default=frozenset(),
        validation_alias=AliasChoices("COWORK_FACTORY_CLOUD_ORG_IDS"),
        description=(
            "Comma-separated ids of the organizations org mode serves the "
            "Factory to (cowork.factory.cloud). Default and blank: none, so "
            "every Factory route answers 404. An id that isn't a UUID fails "
            "settings load, in local tenancy too, where the setting has no "
            "other effect."
        ),
    )

    @field_validator("factory_cloud_org_ids", mode="before")
    @classmethod
    def _split_factory_cloud_org_ids(cls, value: object) -> object:
        if isinstance(value, str):
            return frozenset(org_id.strip() for org_id in value.split(",") if org_id.strip())
        return value


    @property
    def protect_desktop_project_dirs(self) -> bool:
        """Whether the server keeps its folders, each project's .anton included, private to its user (_launcher_keeps_folders_private).

        Only the desktop asks for it (COWORK_PRIVATE_PROJECT_DIRS) and gets it:
        org mode, a self-hosted deployment and one that trusts identity
        headers keep the operator's modes on project folders. It is the very
        answer the env-file chain's reader and writer read, from the launch
        environment, so the two gates never differ. On the desktop a ``.env``
        file doesn't decide it, even where it sets COWORK_TENANCY_MODE,
        COWORK_DEPLOYMENT_KIND or COWORK_TRUST_IDENTITY_HEADERS for the rest
        of the settings: agent code can write ``<COWORK_HOME>/.env``, and a
        line there would otherwise turn the desktop's checks off for the run.
        Off the desktop the start loads the ``.env`` above the package by
        name, as before, so a ``COWORK_PRIVATE_PROJECT_DIRS=true`` line there
        can turn it on for the rest of the run, never off
        (_launcher_keeps_folders_private).
        """
        return _launcher_keeps_folders_private()

    deployment_brand_file: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_DEPLOYMENT_BRAND_FILE"),
        description=(
            "Absolute path to the operator's read-only branding pack.json. Its name is the "
            "agent's product name when COWORK_DEPLOYMENT_KIND=self-hosted. Read once at startup."
        ),
    )

    @model_validator(mode="after")
    def _self_hosted_credentials_come_from_the_process(self) -> "AppSettings":
        """A self-hosted process stops rather than fall back to SQLite, a generated
        token or a credential in cowork-home's .env (secret_files.require_process_secrets)."""
        if self.deployment_kind == "self-hosted":
            require_process_secrets()
        return self

    env: str = Field(default="local", description="The environment (local, dev, prod, etc.)")  # ENV

    port: int = Field(
        default=26866,
        # One name per context: the desktop app hands the sidecar its port as
        # COWORK_SERVER_PORT; k8s/cloud sets COWORK_LISTEN_PORT,
        # which wins because k8s auto-injects the former as a tcp:// URI.
        validation_alias=AliasChoices("COWORK_LISTEN_PORT", "COWORK_SERVER_PORT"),
        description="The port to run the server on",
    )

    @field_validator("port", mode="before")
    @classmethod
    def _discard_k8s_injected_port(cls, v: object) -> object:
        if isinstance(v, str) and v.startswith("tcp://"):
            return 26866
        return v
    host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("COWORK_SERVER_HOST"),
        description="The host to run the server on",
    )

    # Port the Vite renderer dev server listens on — included in the default
    # CORS allowed origins so `make dev` / `make watch` work out of the box.
    renderer_port: int = Field(
        default=5173,
        validation_alias=AliasChoices("COWORK_RENDERER_PORT", "VITE_RENDERER_PORT"),
        description="Vite dev server port (used to build default CORS allowed origins).",
    )

    # CORS allowed origins.  When empty the validator below fills in localhost
    # on both configured ports.  Packaged Electron loads from file:// with
    # webSecurity:false so no Origin header is sent — not needed here.
    # Override for cloud/VPC:  COWORK_ALLOWED_ORIGINS='["https://app.example.com"]'
    # Use ["*"] only when an ingress controller enforces origin filtering upstream.
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default=[],
        validation_alias=AliasChoices("COWORK_ALLOWED_ORIGINS"),
        description=(
            "CORS allowed origins (JSON array). "
            "Defaults to localhost on COWORK_LISTEN_PORT and COWORK_RENDERER_PORT."
        ),
    )

    # NoDecode leaves the JSON to this validator, which sees only the value
    # that won. pydantic-settings would otherwise decode the field in every
    # source, so a malformed .env line the launch environment overrides
    # (cowork.launch_switches) would still stop the start.
    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _decode_allowed_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return json.loads(value)
        return value

    @model_validator(mode="after")
    def _default_allowed_origins(self) -> "AppSettings":
        if not self.allowed_origins:
            self.allowed_origins = [
                f"http://localhost:{self.port}",
                f"http://127.0.0.1:{self.port}",
                f"http://localhost:{self.renderer_port}",
                f"http://127.0.0.1:{self.renderer_port}",
            ]
        return self

    # NoDecode: a bare name or a comma-separated list is the natural thing to
    # type here, and failing JSON decoding would stop the server from booting.
    allowed_hosts: Annotated[list[str], NoDecode] = Field(
        default=[],
        validation_alias=AliasChoices("COWORK_ALLOWED_HOSTS"),
        description=(
            "Extra Host names accepted whenever token auth is off in local "
            "tenancy (JSON array or comma-separated). localhost, IP addresses and "
            "the COWORK_PUBLIC_BASE_URL host are always accepted; any other name, "
            "e.g. a domain, a tunnel or a Docker service name, must be listed here."
        ),
    )

    @field_validator("allowed_hosts", mode="before")
    @classmethod
    def _split_allowed_hosts(cls, v: object) -> object:
        if not isinstance(v, str):
            return v
        # An IPv6 literal such as [::1] also starts with [ like a JSON array
        # does, so only a value that actually parses as one is treated as one.
        if v.strip().startswith("["):
            try:
                parsed = json.loads(v)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return parsed
        return [name.strip() for name in v.split(",") if name.strip()]

    @field_validator("allowed_hosts")
    @classmethod
    def _validate_allowed_hosts(cls, v: list[str]) -> list[str]:
        for entry in v:
            if "/" in entry or "*" in entry:
                raise ValueError(
                    f"COWORK_ALLOWED_HOSTS entry {entry!r} must be a bare host name, e.g. "
                    "cowork.example.com or tunnel.example:8443 — no scheme, path or wildcard."
                )
            if not entry.isascii():
                raise ValueError(
                    f"COWORK_ALLOWED_HOSTS entry {entry!r} must use its ASCII (xn--) spelling, "
                    "the form browsers send as Host."
                )
        return v

    # Which connector methods this deployment may run as a cloud datasource:
    # `{"manifest_version": 1, "enabled": ["postgres:host-port"]}`. A string,
    # not a dict: pydantic-settings parses a dict field from the environment
    # while the settings object is built, so malformed JSON would raise before
    # any policy code runs and crash the process at import. Parsed, and failed
    # closed, in services/connectors/datasource_capabilities.py instead.
    # One spelling only: a second alias would also become an unprefixed
    # environment name for a policy that decides what this deployment stores.
    datasource_capabilities: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_DATASOURCE_CAPABILITIES"),
        description="Versioned datasource capability manifest as JSON; empty means nothing is enabled.",
    )

    upgrade_unstamped_store: bool = Field(
        default=False,
        validation_alias=AliasChoices(UPGRADE_UNSTAMPED_STORE_ENV),
        description=(
            "Update, in place, a database that has tables past the first schema and no "
            "migration version, which the server otherwise refuses to start on. The "
            "desktop app sets it for the one start a person asks for."
        ),
    )

    require_auth: bool = Field(
        default=False,
        validation_alias=AliasChoices("COWORK_REQUIRE_AUTH"),
        description=(
            "Require a bearer token on all API requests (except /health). "
            "Defaults on in local/desktop tenancy unless explicitly set. Set "
            "COWORK_AUTH_TOKEN to a fixed token, or leave it empty to "
            "auto-generate one on first startup (written back to ~/.cowork/.env)."
        ),
    )

    @model_validator(mode="after")
    def _default_require_auth_in_local_mode(self) -> "AppSettings":
        """Only when nothing set it explicitly, and never in org mode:
        create_app() refuses to boot with require_auth=True there (the token
        would be mirrored into shared storage every org can read), so
        defaulting it on would turn "nobody configured this" into a boot
        failure instead of leaving org's own ingress auth as the boundary.
        """
        if self.tenancy_mode != "org" and "require_auth" not in self.model_fields_set:
            self.require_auth = not _launched_by_pre_token_desktop()
        return self

    auth_token: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_AUTH_TOKEN"),
        description=(
            "Bearer token clients must send as 'Authorization: Bearer <token>'. "
            "Only checked when COWORK_REQUIRE_AUTH=true. Auto-generated if empty."
        ),
    )
    factory_statsig_client_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_FACTORY_STATSIG_CLIENT_KEY"),
        description="Dedicated client key for the desktop factory's model price catalog.",
    )
    publish_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_PUBLISH_TOKEN"),
        description=(
            "Bearer sent to the publish service (ANTON_PUBLISH_URL) in place of the "
            "provider's key, on every provider. Blank means unset."
        ),
    )
    tenancy_mode: Literal["local", "org"] = Field(
        default="local",
        validation_alias=AliasChoices("COWORK_TENANCY_MODE"),
        description=(
            "Deployment tenancy mode. 'local' (default): single-user desktop "
            "sidecar — request auth is the shared bearer token above. 'org': "
            "multi-tenant cloud deployment behind the auth gateway — requests "
            "carry trusted identity headers (X-User-Id / X-Organization-Id) "
            "from which a per-request principal is built."
        ),
    )
    pod_scratch_dir: str = Field(
        default_factory=lambda: str(Path(tempfile.gettempdir()) / "cowork"),
        validation_alias=AliasChoices("COWORK_POD_SCRATCH_DIR"),
        description=(
            "Org mode only (see cowork.common.paths.pod_local_only): root for "
            "scratch and deployment-local state that carries no org_id segment "
            "and so must never sit on the shared COWORK_HOME tree. Covers the "
            "connector probe's plaintext credential env files, publish's "
            "state.json, and the anton harness's temporary data-vault "
            "directory. Local mode never reads this field; those stores keep "
            "resolving under COWORK_HOME exactly as before. Defaults to the "
            "container's own temp directory, which is never the shared EFS "
            "mount and is gone on pod restart."
        ),
    )
    ask_user_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("COWORK_ASK_USER_ENABLED"),
        description=(
            "Whether the agent may ask interactive multiple-choice questions "
            "(the `ask_user` tool). On by default now that the renderer "
            "support (the `response.ask_user` card) has shipped; kept as a "
            "kill switch because a renderer that does not know the event "
            "drops it silently, stalling the agent until the question times "
            "out. Set to false to degrade to plain-text questions (ENG-1984)."
        ),
    )
    remote_docs: bool = Field(
        default=False,
        validation_alias=AliasChoices("COWORK_REMOTE_DOCS"),
        description=(
            "Org mode: whether a remote (pod) turn's agent gets the doc tools, which "
            "this server runs for the pod (cowork/turnqueue/host_tools.py). Off by "
            "default. Turn it on only once the anton image and scratchpad-controller "
            "that relay host tools are deployed: before that the turn's input tells "
            "the agent to call doc tools its pod does not have."
        ),
    )
    doc_coedit: bool = Field(
        default=False,
        validation_alias=AliasChoices("COWORK_DOC_COEDIT"),
        description="Several people edit one doc at once: the server keeps a log of applied edits and "
        "carries a late edit over them. Off, a client's text edits are taken only on the newest doc.",
    )  # COWORK_DOC_COEDIT
    ws_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("COWORK_WS_ENABLED"),
        description="Serve the realtime WebSocket: POST /api/v1/ws/tickets, /api/v1/ws and the "
        "'websocket' health capability. Off is the rollback switch.",
    )  # COWORK_WS_ENABLED
    ws_max_lifetime_s: int = Field(
        default=3600,
        ge=60,
        le=86400,
        validation_alias=AliasChoices("COWORK_WS_MAX_LIFETIME_S"),
        description="Lease of one realtime connection. The server closes it with 4401 and the client "
        "mints a new ticket, which passes the HTTP auth again.",
    )  # COWORK_WS_MAX_LIFETIME_S
    ws_max_connections_per_user: int = Field(
        default=16,
        ge=1,
        le=256,
        validation_alias=AliasChoices("COWORK_WS_MAX_CONNECTIONS_PER_USER"),
        description="Realtime connections one user may hold on this process; one more closes with 4429.",
    )  # COWORK_WS_MAX_CONNECTIONS_PER_USER
    ws_ticket_ttl_s: int = Field(
        default=60,
        ge=5,
        le=300,
        validation_alias=AliasChoices("COWORK_WS_TICKET_TTL_S"),
        description="How long a realtime ticket can open a connection.",
    )  # COWORK_WS_TICKET_TTL_S
    multi_file_artifacts: bool = Field(
        default=False,
        validation_alias=AliasChoices("COWORK_MULTI_FILE_ARTIFACTS"),
        description=(
            "Multi-file HTML artifacts (ENG-5509): copied onto anton's "
            "`multi_file_artifacts` for every in-process turn and quick edit, so "
            "the agent may build a page as a folder (assets/, data/, styles/ "
            "files next to it) instead of one file. Off by default. What does "
            "not depend on it: the bundle listing, zip download, versions of "
            "the whole folder and the revision file route, which are inert for "
            "single-file pages. Pod (remote) turns read ANTON_MULTI_FILE_ARTIFACTS "
            "from the pod's own environment."
        ),
    )
    quick_edit_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("COWORK_QUICK_EDIT_ENABLED"),
        description=(
            "Whether the artifact viewer's chat bar may edit an artifact "
            "directly with anton's artifact editor, without a chat turn "
            "(POST .../quick-edits, ENG-4227). Exposed to the app as the "
            "artifact capability `canQuickEdit`, which is also false while "
            "the installed anton has no quick editor. A kill switch: off, "
            "the route answers 501 and the app sends every bar message to "
            "the artifact's chat instead."
        ),
    )
    surface_override: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_SURFACE"),
        description=(
            "Deployer-declared surface for trace attribution (ENG-1459), "
            "overriding the tenancy-based inference. Inference reads org "
            "tenancy as 'web' and anything else as 'desktop', which is right "
            "for the two surfaces that matter and wrong for deployments that "
            "are neither: the hub snapshot instances being deprecated run "
            "local tenancy but are not desktops, and the enterprise container "
            "is self-hosted. Those pass their own value here rather than "
            "inflating the desktop population they are measured against. "
            "Plain str, not a Literal, for the same reason as the channel "
            "above: an invalid value must never fail settings load over "
            "telemetry. It does NOT fall back to inference — an unrecognised "
            "value logs a warning and leaves the surface absent (#357 review). "
            "Inferring would be actively wrong for the deployments this "
            "override exists for: a typo from a hub snapshot or the enterprise "
            "container would relabel it 'desktop' and inflate the very "
            "baseline web is measured against, silently. Absent is honestly "
            "unknown; guessed is not. Empty (default) = infer."
        ),
    )
    install_channel_override: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_INSTALL_CHANNEL"),
        description=(
            "Deployer-declared install channel for trace attribution "
            "(ENG-1279), overriding inference from tenancy/pip metadata. "
            "Needed where inference is wrong from inside the process: hub "
            "snapshot instances run local tenancy with a PyPI-installed "
            "cowork-server inside their docker image, so they pass 'hosted' "
            "here. Plain str, not a Literal — an invalid value must degrade "
            "to inference (build_info validates and warns), never fail "
            "settings load over telemetry. Empty (default) = infer."
        ),
    )
    identity_enforce: Literal["audit", "enforce"] = Field(
        default="enforce",
        validation_alias=AliasChoices("COWORK_IDENTITY_ENFORCE"),
        description=(
            "Identity enforcement in org mode, and in local tenancy with "
            "COWORK_TRUST_IDENTITY_HEADERS on. 'enforce' (default): a request "
            "without identity headers is rejected with 401. 'audit': it is "
            "logged and allowed through, which is the rollout mode the org "
            "cutover needed and now has to be asked for; with trusted "
            "identity headers it is served as the operator view, and a pair "
            "that is present but broken is still rejected. Dropping the env "
            "var must not reopen the no-principal path, so the default is the "
            "closed one."
        ),
    )
    trust_identity_headers: bool = Field(
        default=False,
        validation_alias=AliasChoices("COWORK_TRUST_IDENTITY_HEADERS"),
        description=(
            "Local tenancy only. Read X-User-Id and X-Organization-Id on a "
            "request that passed the bearer token, and give each (organization, "
            "user) pair its own partition, keyed by "
            "cowork.principal.personal_partition_id. Only for a deployment "
            "behind a proxy that verifies each person and strips client copies "
            "of those headers. create_app refuses it in org tenancy, when "
            "COWORK_REQUIRE_AUTH is off, with COWORK_TURN_BACKEND=remote, with "
            "COWORK_CODE_SANDBOX off, and without COWORK_AUTH_TOKEN in the "
            "environment; with it on, the token is never copied into "
            "cowork-home's .env. "
            "COWORK_IDENTITY_ENFORCE applies: 'enforce' answers 401 without a "
            "valid pair, and 'audit' serves a request carrying no pair as the "
            "operator view, with no person; a pair that is present but broken "
            "answers 401 under either."
        ),
    )
    personal_resources: Annotated[frozenset[PersonalResource], NoDecode] = Field(
        default=ALL_PERSONAL_RESOURCES,
        validation_alias=AliasChoices("COWORK_PERSONAL_RESOURCES"),
        description=(
            "Comma-separated resources each person keeps in their own "
            "partition while COWORK_TRUST_IDENTITY_HEADERS is on: "
            "conversations, projects, files, skills, connections, schedules, "
            "pins, memory, settings. Default: all of them. Blank: none. A "
            "resource left off stays shared across the deployment, as with the "
            "setting off. An unknown name fails settings load. Memory left "
            "off is one store every person's turns read and learn into, "
            "profile included: its global tier is COWORK_MEMORY_DIR, and each "
            "project's tier sits under it at projects/<project id>/, never in "
            "the project's .anton/memory. Each turn reads only its current "
            "project's tier. The server logs a warning at start that memory is "
            "shared (MemoryPolicy.start_warning in "
            "cowork.harnesses.memory.policy). create_app refuses a list that "
            "breaks a dependency: projects requires conversations, and "
            "conversations requires files, pins and schedules. Ignored while "
            "COWORK_TRUST_IDENTITY_HEADERS is off."
        ),
    )

    @field_validator("personal_resources", mode="before")
    @classmethod
    def _split_personal_resources(cls, value: object) -> object:
        if isinstance(value, str):
            return frozenset(name.strip() for name in value.split(",") if name.strip())
        return value

    managed_dir: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("COWORK_MANAGED_DIR"),
        description=(
            "The operator's managed folder (cowork.managed.ManagedFolder): "
            "memory/ with rules and lessons every turn reads, skills/ with the "
            "operator's own skills every person sees as built-in, data-vault/ "
            "with the operator's own connections every turn can use, and an "
            "optional shared/connections.json listing the connections people "
            "share. Cowork never writes it. Blank or unset: none. create_app "
            "refuses it in org tenancy, with COWORK_TURN_BACKEND=remote, when "
            "the folder or any of memory/, skills/ and data-vault/ is missing, "
            "when the server's user can't read and search memory/, when "
            "shared/connections.json is malformed, and when the installed "
            "anton's Cortex takes no managed_hc."
        ),
    )

    @field_validator("managed_dir", "library_dir", mode="before")
    @classmethod
    def _blank_directory_is_none(cls, value: object) -> object:
        # Path("") is the working directory, while a blank override means unset.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    desktop_sandbox: Literal["off", "on"] = Field(
        default="off",
        validation_alias=AliasChoices("COWORK_DESKTOP_SANDBOX"),
        description=(
            "Whether the agent's code runs under macOS Seatbelt on a single-user "
            "desktop (cowork.desktop_sandbox). 'on' starts every cell, install, "
            "health check, app backend and verifier check through sandbox-exec, "
            "denied Cowork's data homes, Electron's user data, the login keychains "
            "and ~/.anton, and writing only the project and a private folder. It "
            "turns no feature off. Ignored off macOS, in org tenancy, and with "
            "COWORK_CODE_SANDBOX=landlock. The desktop app sets it; 'off' is the "
            "support switch."
        ),
    )
    code_sandbox: Literal["off", "landlock"] = Field(
        default="off",
        validation_alias=AliasChoices("COWORK_CODE_SANDBOX"),
        description=(
            "How the agent's code runs (cowork.code_sandbox). 'off' (default): "
            "every cell, install and check starts as today, with the server's "
            "environment and files. 'landlock': each one starts through anton's "
            "launcher, which locks it with Landlock to the conversation's "
            "project, the asker's own HOME and TMPDIR, the skills and "
            "attachments of the turn, the shared folder and the system's "
            "read-only files, with an allowlisted environment. create_app "
            "refuses COWORK_TRUST_IDENTITY_HEADERS with it off, and refuses "
            "'landlock' in org tenancy, with COWORK_TURN_BACKEND=remote, on an "
            "anton without the launcher, below Landlock ABI 3 (Linux 6.2), and "
            "when its startup self-test can't confirm a denied path is denied. "
            "Under 'landlock', app backends and Code mode are refused."
        ),
    )
    live_apps_viewer_login_url: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_LIVE_APPS_VIEWER_LOGIN_URL"),
        description=(
            "With live apps on (anton's ANTON_LIVE_APP_SLOTS), the viewer "
            "sign-in this server asks who opens an app, for example "
            "http://viewer-login:4180: its /oauth2/userinfo names the signed-in "
            "visitor (cowork.services.live_apps). create_app refuses live apps "
            "without it."
        ),
    )
    live_apps_viewer_public_url: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_LIVE_APPS_VIEWER_PUBLIC_URL"),
        description=(
            "The same viewer sign-in at the address a browser reaches, for "
            "example http://view.localhost:8080. A live app's preview in the "
            "web UI sends its sign-in window there; without it a preview is "
            "refused, and the pane offers only Open in browser."
        ),
    )
    live_apps_launch_token: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("COWORK_LIVE_APPS_LAUNCH_TOKEN"),
        description=(
            "With live apps on, the token anton sends each app slot with a "
            "launch; each slot holds only its SHA-256. Agent code never "
            "receives it: anton's launcher passes a cell no COWORK_ variable "
            "(anton.core.backends.sandbox._ENV_NEVER_PREFIXES). create_app "
            "refuses live apps with fewer than 32 characters."
        ),
    )

    browser_router_url: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_BROWSER_ROUTER_URL"),
        description=(
            "The browser router, for example https://cowork.mindshub.ai/browser. "
            "MindsHub mode only (COWORK_TENANCY_MODE=org): served on the cowork "
            "host under /browser, it starts one browser per person and routes "
            "each caller to their own by the credential they present. Status, "
            "warm-up, viewer links and each web turn's browser go through it "
            "(cowork.services.browser). https with an optional path; the "
            "trailing slash is dropped. Blank (default): the web app has no "
            "browser. Ignored outside MindsHub mode, where the desktop app "
            "runs its own browser."
        ),
    )

    @field_validator("browser_router_url", mode="before")
    @classmethod
    def _check_browser_router_url(cls, value: object) -> object:
        if not isinstance(value, str) or not value.strip():
            return "" if value is None else value
        normalized = _router_url(value)
        if normalized is None:
            raise ValueError(
                "COWORK_BROWSER_ROUTER_URL must be an https URL with an optional "
                "path (no query, fragment or credentials)"
            )
        return normalized

    browser_decisions_url: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_BROWSER_DECISIONS_URL"),
        description=(
            "The full URL at which a cloud pod reaches this server's decisions proxy "
            "(POST /api/v1/browse/decisions), for example "
            "https://cowork.mindshub.ai/api/v1/browse/decisions. A web turn's browser "
            "asks the organization's own decision model through it with the turn's "
            "key, so the organization's key never reaches the pod "
            "(cowork.services.decisions_proxy). https with an optional path; the "
            "trailing slash is dropped. Blank (default): the route under "
            "COWORK_PUBLIC_BASE_URL when that is https; without either, web turns "
            "pick browser steps with Jev on MindsHub."
        ),
    )

    @field_validator("browser_decisions_url", mode="before")
    @classmethod
    def _check_browser_decisions_url(cls, value: object) -> object:
        if not isinstance(value, str) or not value.strip():
            return "" if value is None else value
        normalized = _router_url(value)
        if normalized is None:
            raise ValueError(
                "COWORK_BROWSER_DECISIONS_URL must be an https URL with an optional "
                "path (no query, fragment or credentials)"
            )
        return normalized

    voice_operator_model: str = Field(
        default=MINDS_FREE_MODEL,
        validation_alias=AliasChoices("COWORK_VOICE_OPERATOR_MODEL"),
        description="The MindsHub model that turns a voice call's requests into app actions (cowork.services.voice_operator).",
    )
    browser_scope_key_file: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_BROWSER_SCOPE_KEY_FILE"),
        description=(
            "A file holding the browser router's scope key, sent beside each web "
            "turn's key on the router's _scope, so only this server can scope a "
            "turn key (cowork.services.browser.scope_turn). MindsHub mode only. "
            "The chart mounts the router's own Secret, browser-proxy, key "
            "scope_key, here, so the two never differ. Read on every scope, so a "
            "Secret that appears or rotates after start is picked up without a "
            "restart. Blank, missing or empty: the router refuses every scope and "
            "web turns run without a browser."
        ),
    )

    organization_switch_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("COWORK_ORGANIZATION_SWITCH_ENABLED"),
        description=(
            "Advertise canonical-web organization switching. The "
            "expected-organization boundary always refuses a mismatched tab, "
            "so this is the product enable rather than a safety switch, and "
            "it is the one lever that hides the picker without a rebuild. "
            "Defaults off so deploying protocol support cannot expose it."
        ),
    )
    artifact_websites: Literal["off", "on"] = Field(
        default="off",
        validation_alias=AliasChoices("COWORK_ARTIFACT_WEBSITES"),
        description=(
            "'on' lets an artifact's owner publish it as a public website from the "
            "Share panel. MindsHub mode only: publish_artifact refuses a website "
            "elsewhere whatever this says. Re-publishes of an existing website go on "
            "with 'off'. create_app refuses 'on' on an anton without the website mode."
        ),
    )  # COWORK_ARTIFACT_WEBSITES

    @field_validator("artifact_websites", mode="before")
    @classmethod
    def _blank_artifact_websites_is_off(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower() or "off"
        return v

    def artifact_websites_enabled(self) -> bool:
        """Whether the owner's save may turn an artifact into a public website."""
        return self.artifact_websites == "on"

    def artifact_websites_offered(self) -> bool:
        """Whether the Share panel offers "Public website": MindsHub mode with websites on."""
        return self.tenancy_mode == "org" and self.artifact_websites_enabled()

    # Draft-preview links. Org web only. All six values together turn the
    # signed draft links on; any one missing leaves previews on the srcdoc
    # path (see draft_links_enabled).
    draft_hosts: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_DRAFT_HOSTS"),
        description=(
            "Comma-separated host names of the draft-preview host (e.g. "
            "draft.mindshub.co). The draft listener answers 404 to any other "
            "Host. Empty (default) serves no draft host."
        ),
    )  # COWORK_DRAFT_HOSTS
    draft_origin: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_DRAFT_ORIGIN"),
        description="Origin draft links point at, e.g. https://draft.mindshub.co.",
    )  # COWORK_DRAFT_ORIGIN
    draft_link_keys: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_DRAFT_LINK_KEYS"),
        description=(
            "Draft-link signing keys as a JSON map {kid: secret}, from the "
            "mindsdb-secrets Secret. Two kids can be live during a rotation. "
            "A secret shorter than 32 characters is ignored."
        ),
    )  # COWORK_DRAFT_LINK_KEYS
    draft_link_kid: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_DRAFT_LINK_KID"),
        description="The kid in COWORK_DRAFT_LINK_KEYS that signs new draft links.",
    )  # COWORK_DRAFT_LINK_KID
    web_origin: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_WEB_ORIGIN"),
        description=(
            "Origin of the cowork web app, e.g. https://cowork.mindshub.ai: the "
            "only page allowed to frame a draft (CSP frame-ancestors)."
        ),
    )  # COWORK_WEB_ORIGIN
    draft_port: int = Field(
        default=0,
        ge=0,
        le=65535,
        validation_alias=AliasChoices("COWORK_DRAFT_PORT"),
        description=(
            "Port of the draft listener: a second server in this process that "
            "serves only the draft sub-app, so the draft Ingress, which routes "
            "to this port alone, can never reach the API app. 0 (default) "
            "starts no listener."
        ),
    )  # COWORK_DRAFT_PORT

    @field_validator("draft_port", mode="before")
    @classmethod
    def _empty_draft_port_is_off(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return 0
        return v

    preview_port: int = Field(
        default=0,
        ge=0,
        le=65535,
        validation_alias=AliasChoices("COWORK_PREVIEW_PORT"),
        description=(
            "Preferred port of the desktop preview listener; the desktop app "
            "passes one per app run so a restarted server keeps its previews' "
            "address. 0 (default) takes any free port."
        ),
    )  # COWORK_PREVIEW_PORT

    @field_validator("preview_port", mode="before")
    @classmethod
    def _unreadable_preview_port_is_any(cls, v: object) -> object:
        # Only a preference: a bad value must not keep the server from starting.
        try:
            port = int(str(v).strip()) if v not in (None, "") else 0
        except ValueError:
            return 0
        return port if 0 <= port <= 65535 else 0

    def draft_host_names(self) -> frozenset[str]:
        """COWORK_DRAFT_HOSTS as lower-case host names, without a trailing dot."""
        return frozenset(
            name.strip().lower().rstrip(".")
            for name in self.draft_hosts.split(",")
            if name.strip()
        )

    def draft_link_keyring(self) -> dict[str, str]:
        """COWORK_DRAFT_LINK_KEYS parsed; an unreadable value is no keys at all.

        A secret shorter than 32 characters is dropped like a non-string one.
        """
        try:
            parsed = json.loads(self.draft_link_keys)
        except ValueError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {
            kid: secret
            for kid, secret in parsed.items()
            if kid and isinstance(secret, str) and len(secret) >= _DRAFT_KEY_MIN_CHARS
        }

    def draft_link_origin(self) -> str:
        """COWORK_DRAFT_ORIGIN as a bare origin, or '' when it is not one."""
        parsed = _bare_origin(self.draft_origin)
        return parsed[0] if parsed else ""

    def draft_frame_origin(self) -> str:
        """COWORK_WEB_ORIGIN as a bare origin, or '' when it is not one.

        The only value written into the draft host's CSP frame-ancestors.
        """
        parsed = _bare_origin(self.web_origin)
        return parsed[0] if parsed else ""

    def remote_docs_available(self) -> bool:
        """Whether remote turns get the doc tools. Doc tools answer the pod on
        the stdin only an interactive turn keeps open, so ask_user must be on."""
        return bool(self.remote_docs and self.ask_user_enabled)

    def draft_links_enabled(self) -> bool:
        """Whether this server issues and serves signed draft links."""
        link_origin = _bare_origin(self.draft_origin)
        return (
            self.tenancy_mode == "org"
            and link_origin is not None
            and link_origin[1] in self.draft_host_names()
            and bool(self.draft_frame_origin())
            and self.draft_link_kid in self.draft_link_keyring()
            and self.draft_port > 0
        )

    owner: str = Field(
        default=os.environ.get("COWORK_SERVER_OWNER", ""),
        description=(
            "Opaque per-install owner token echoed at /health. The desktop app passes the "
            "token it generated and only adopts a server whose /health owner matches, so one "
            "OS user's app never adopts another user's sidecar on a shared loopback port "
            "(ENG-439). Empty means the server advertises no owner and is not adoptable."
        ),
    )  # COWORK_SERVER_OWNER

    health_proof_key: SecretStr = Field(
        default=SecretStr(os.environ.get("COWORK_SERVER_HEALTH_PROOF_KEY", "")),
        description=(
            "Per-install secret the desktop app passes at spawn and keeps in a file only its OS "
            "user can read. /health answers an HMAC of the app's nonce and the port it answered "
            "on, keyed by this, so the app can tell its own server from a listener another OS "
            "user put on its port, which can replay the owner token /health echoes but can't "
            "compute this. Empty means /health proves nothing."
        ),
    )  # COWORK_SERVER_HEALTH_PROOF_KEY

    log_level: str = Field(default="WARNING", description="The logging level")  # LOG_LEVEL
    # The same switch that turns on anton's per-call usage log. Set by evals only.
    usage_log: bool = Field(
        default=False,
        validation_alias=AliasChoices("ANTON_USAGE_LOG"),
        description="Read delegated gate streams to their end so the call's usage is recorded.",
    )

    @field_validator("usage_log", mode="before")
    @classmethod
    def _read_usage_log_as_anton_does(cls, v: object) -> object:
        # anton reads any other value as off; failing startup here would split the two.
        if isinstance(v, str):
            return v.strip().lower() in {"1", "true", "yes", "on"}
        return v

    master_key: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_MASTER_KEY"),
        description=(
            "Fernet master key material (urlsafe-base64) used to encrypt "
            "sensitive settings at rest. When set, it is used directly and "
            "master_key_path is ignored. Required for stateless/cloud deploys "
            "so the key survives pod restarts (a per-pod file key would orphan "
            "everything encrypted before the restart). Empty (desktop default) "
            "reads or generates the key at master_key_path."
        ),
    )  # COWORK_MASTER_KEY

    master_key_path: str = Field(
        default_factory=lambda: str(cowork_home() / ".master_key"),
        description="Path to the Fernet master key file used to encrypt sensitive settings",
    )  # MASTER_KEY_PATH

    site_lessons_dir: str = Field(
        default_factory=lambda: str(cowork_home() / "site_lessons"),
        validation_alias=AliasChoices("COWORK_SITE_LESSONS_DIR"),
        description="Desktop (local mode) folder for the browser agent's per-site lessons; org mode keeps them under storage.shared_root",
    )  # COWORK_SITE_LESSONS_DIR

    public_base_url: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_PUBLIC_BASE_URL", "COWORK_SERVER_ORIGIN"),
        description=(
            "Public HTTPS base URL of this server (e.g. https://cowork.example.com), "
            "used to build channel webhook URLs for setWebhook-style registration. "
            "Empty when the server is not publicly reachable."
        ),
    )  # COWORK_PUBLIC_BASE_URL

    conversation_link_template: str = Field(
        default="",
        validation_alias=AliasChoices("COWORK_CONVERSATION_LINK_TEMPLATE"),
        description=(
            "Link template appended to channel replies whose turn ran tools, "
            "with a {conversation_id} placeholder. Empty disables the link."
        ),
    )  # COWORK_CONVERSATION_LINK_TEMPLATE

    channels_harness: str = Field(
        default="anton",
        validation_alias=AliasChoices("COWORK_CHANNELS_HARNESS"),
        description=(
            "Harness that serves channel conversations (e.g. 'anton'). "
            "Applies to NEW channel conversations only — existing ones stay pinned "
            "to the harness that first served them. Independent of the UI harness "
            "selection, which never applies to channels."
        ),
    )  # COWORK_CHANNELS_HARNESS

    openai_compatible_api: OpenAICompatibleAPI = Field(
        default="chat_completions",
        validation_alias=AliasChoices("COWORK_OPENAI_COMPATIBLE_API"),
        description=(
            "The API the planning, coding and router roles call on an openai_compatible "
            "provider. 'chat_completions' (default) calls {base}/chat/completions. "
            "'responses' calls {base}/responses through anton's openai flavor, "
            "where OpenAI and Azure accept function tools together with a "
            "reasoning effort. It applies only when the installed anton reports "
            "RESPONSES_TRANSPORT_READY; with an older anton all three roles stay on "
            "chat completions and one warning says so. On the Responses path the "
            "agent loop runs without web tools, since OpenAI's hosted web_search "
            "reads the web from the provider's side, outside the deployment's "
            "egress controls. Gemini is unaffected. "
            "Deployment-wide; get_app_settings() is cached, so a change needs a "
            "restart."
        ),
    )  # COWORK_OPENAI_COMPATIBLE_API

    # Deployment-level defaults for the per-user agent tool budgets. Users who
    # set the corresponding UserSettings override these; users who don't get
    # these values. Hosted deployments (where inference cost lands on the
    # operator and the Settings UI is unreachable — sidebar entries are
    # desktop-only) can lower them without touching per-user rows; commented
    # entries live in deployment/cowork-server/values-{prod,staging}.yaml.
    # NOTE: get_app_settings() is @lru_cache'd, so changing the COWORK_DEFAULT_*
    # env requires a process restart — "I changed the env and nothing happened"
    # means the old value is cached for the life of the process.
    #
    # The defaults are safety limits for a turn that never finishes, the values
    # anton's own defaults move to: 30 days of production had no runaway turn,
    # and the largest legitimate one used 34.4M tokens, 171 tool rounds and 6
    # continuations.
    # Users who want a tighter limit set their own.
    default_max_tool_rounds: int = Field(
        default=250,
        ge=5,
        le=500,
        validation_alias=AliasChoices("COWORK_DEFAULT_MAX_TOOL_ROUNDS"),
        description="Default for the per-user 'Max Steps per Task' agent budget.",
    )  # COWORK_DEFAULT_MAX_TOOL_ROUNDS
    default_max_continuations: int = Field(
        default=10,
        ge=0,
        le=25,
        validation_alias=AliasChoices("COWORK_DEFAULT_MAX_CONTINUATIONS"),
        description="Default for the per-user 'Max Auto-Continues' agent budget.",
    )  # COWORK_DEFAULT_MAX_CONTINUATIONS
    default_max_turn_tokens: int = Field(
        default=25_000_000,
        # Deployment-level default. Kept at ge=750_000 rather than mirroring
        # UserSettings' "0 = unlimited": an operator turning the guard off for a
        # whole org silently is exactly the outcome the per-user sentinel exists
        # to make deliberate. An operator who really wants that sets a huge
        # number, which is at least visible in the value.
        ge=750_000,
        le=50_000_000,
        validation_alias=AliasChoices("COWORK_DEFAULT_MAX_TURN_TOKENS"),
        description="Default for the per-user 'Max Tokens per Task' agent budget.",
    )  # COWORK_DEFAULT_MAX_TURN_TOKENS
    # Wall-clock cap on one scheduled run, past which the scheduler stops its
    # turn. The step and token budgets above bound how much work a run does;
    # this only catches a run that keeps going without ever finishing, so it
    # sits well above how long real runs take.
    scheduled_run_max_seconds: int = Field(
        default=1800,
        ge=300,
        le=86_400,
        validation_alias=AliasChoices("COWORK_SCHEDULED_RUN_MAX_SECONDS"),
        description="Longest a scheduled run may take before it is stopped.",
    )  # COWORK_SCHEDULED_RUN_MAX_SECONDS
    # Scheduled runs one server process drives at once, across every
    # organization. Unset, it follows where turns run: 3 on the desktop, where
    # each run is an agent on the user's own machine, and 16 when turns run in
    # sandbox pods, where the process only streams them (scheduler).
    scheduled_runs_per_process: int | None = Field(
        default=None,
        ge=1,
        le=64,
        validation_alias=AliasChoices("COWORK_SCHEDULED_RUNS_PER_PROCESS"),
        description="Scheduled runs one server process drives at once; unset follows the backend.",
    )  # COWORK_SCHEDULED_RUNS_PER_PROCESS
    # Scheduled runs one organization may have going at once, counted across
    # every replica, only when explicitly configured. Hosted policy will come
    # from auth; no deployment-wide default is imposed. A
    # desktop schedule has no organization, so this doesn't apply there.
    scheduled_runs_per_org: int | None = Field(
        default=None,
        ge=1,
        le=256,
        validation_alias=AliasChoices("COWORK_SCHEDULED_RUNS_PER_ORG"),
        description="Scheduled runs one organization may have going at once, across all replicas.",
    )  # COWORK_SCHEDULED_RUNS_PER_ORG

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)  # DATABASE_URI; the other fields read their bare names
    project: ProjectSettings = Field(default_factory=ProjectSettings)  # PROJECT_*
    file: FileSettings = Field(default_factory=FileSettings)  # FILE_*
    storage: StorageSettings = Field(default_factory=StorageSettings)  # STORAGE_*
    skill: SkillSettings = Field(default_factory=SkillSettings)  # SKILL_*
    connector: ConnectorSettings = Field(default_factory=ConnectorSettings)  # CONNECTOR_*
    memory: MemorySettings = Field(default_factory=MemorySettings)  # MEMORY_*
    coding: CodingSettings = Field(default_factory=CodingSettings)  # CODING_*


@lru_cache
def get_app_settings() -> AppSettings:
    """Get cached application settings.

    On the Linux desktop the start gate judges the data folders the settings
    name, and the files at fixed names in them that the server opens
    through a link, before they are returned (_settings_data_paths), so
    before anything reads or writes there: the start is refused
    (StartRefused) when another account's FUSE mount sits at, above or
    inside one of them.
    """
    settings = AppSettings()
    if _START_GATE is not None:
        _START_GATE.refuse(_settings_data_paths(settings))
    return settings


#: The files SQLite keeps beside a database: its rollback journal, and in WAL
#: mode its log and the log's shared-memory index. Opening the database plays a
#: leftover journal or log back into it.
SQLITE_COMPANIONS = ("-journal", "-wal", "-shm")


def sqlite_database_file(*, db_uri: str) -> Path | None:
    """The file a SQLite ``db_uri`` names, or None for an in-memory SQLite
    database or another kind of database."""
    parsed = make_url(db_uri)
    if (
        parsed.drivername.startswith("sqlite")
        and parsed.database
        and parsed.database != ":memory:"
    ):
        return Path(parsed.database)
    return None


def _settings_data_paths(settings: AppSettings) -> list[Path]:
    """The data folders, and the files at fixed names in them, that the start gate judges once ``settings`` are built (get_app_settings).

    They are the database's folder, for a SQLite file, and the master key's
    folder, which the server reads from these cached settings alone, and
    the folders a read made now names (_data_folders_read_afresh). By
    default each is the Cowork home or a folder in it, which the gate judged
    before the settings read (_start_gate); a ``.env`` file or the launch
    can move every one of them elsewhere. Each folder comes before its
    files. The files are the database, its journal and its log
    (SQLITE_COMPANIONS), and the master key: the server opens each through
    the user's own link at its name, which can lead out of its folder, and
    the gate follows a link at a path's last name as the kernel does. A
    database URI that doesn't parse names no folder: creating the engine
    reports it, as it always has.
    """
    key = Path(settings.master_key_path)
    paths = [key.parent, key, *_data_folders_read_afresh()]
    try:
        database = sqlite_database_file(db_uri=settings.database.uri)
    except ArgumentError:
        database = None
    if database is None:
        return paths
    companions = [database.with_name(database.name + suffix) for suffix in SQLITE_COMPANIONS]
    return [database.parent, database, *companions, *paths]


def _data_folders_read_afresh() -> list[Path]:
    """The data folders the environment and a settings object built now name, which the start gate judges (get_app_settings, load_env_file).

    They are the Cowork home, its scratch folder ``<COWORK_HOME>/tmp`` and
    ``~/.anton``, which the server finds from the environment at each use;
    the data vault, which holds saved connections' credentials; and the
    OAuth state file's folder, which holds connectors' client secrets. Each
    turn stages its temporary folder in the scratch folder, with links to
    the skills it reads. Judging the home covers every folder whose real
    path is in it, but the user's own link at ``tmp`` leads out of the
    home, and the gate follows it, as the kernel does, only when it judges
    that folder by its own path. The server reads the vault and the OAuth
    state file from a fresh settings object at each use (ConnectorSettings,
    OAuthSettings), so a line the start's load of a ``.env`` file adds to
    the environment moves them for the rest of the run, as it can move the
    Cowork home.
    """
    home = cowork_home()
    return [
        home,
        home / "tmp",
        Path.home() / ".anton",
        Path(ConnectorSettings().vault_dir),
        Path(OAuthSettings().state_path).parent,
    ]


EXPORT_PDF_ENGINE_VAR = "COWORK_EXPORT_PDF_ENGINE"
EXPORT_RENDER_URL_VAR = "COWORK_EXPORT_RENDER_URL"


def load_export_pdf_settings(*, environ: Mapping[str, str]) -> ExportPdfSettings:
    """Read the PDF export settings from ``environ``, the process environment.

    They never come from the ``.env`` chain the settings above read. On the
    desktop, ``POST /settings/raw`` writes ``<COWORK_HOME>/.env``, so a render
    URL taken from there would send every exported document wherever that
    write pointed it.

    An unset or blank engine means no PDF. Any other engine than "render"
    raises ValueError, and so does "render" without an http(s) URL, which
    stops the server's start.
    """
    engine = environ.get(EXPORT_PDF_ENGINE_VAR, "").strip()
    if not engine:
        return ExportPdfSettings(engine=None, render_url=None)
    if engine != "render":
        raise ValueError(f"{EXPORT_PDF_ENGINE_VAR} must be 'render' or unset, not {engine!r}.")
    url = environ.get(EXPORT_RENDER_URL_VAR, "").strip()
    if not url:
        raise ValueError(
            f"{EXPORT_PDF_ENGINE_VAR}=render needs {EXPORT_RENDER_URL_VAR}, the http(s) base "
            "address of the render service. Set it, or unset the engine to turn PDF export off."
        )
    # The URL itself stays out of these messages: it may carry credentials.
    try:
        settings = ExportPdfSettings(engine="render", render_url=url)
    except ValidationError:
        raise ValueError(
            f"{EXPORT_RENDER_URL_VAR} must be an http:// or https:// address with a host."
        ) from None
    render_url = settings.render_url
    # A bare "?" or "#" parses as an empty query or fragment, not None, and
    # still moves /v1/pdf out of the path.
    if render_url is not None and (render_url.query is not None or render_url.fragment is not None):
        raise ValueError(
            f"{EXPORT_RENDER_URL_VAR} must be the render service's base address, with no "
            "query or fragment: the server adds /v1/pdf to it."
        )
    return settings


@lru_cache
def get_export_pdf_settings() -> ExportPdfSettings:
    """The process's PDF export settings, read once.

    ``cowork.cli.main`` reads them before it loads a ``.env`` file into the
    environment, so a value only in a ``.env`` file never reaches them, and
    ``create_app`` reads them so a bad value stops the start.
    """
    return load_export_pdf_settings(environ=os.environ)
