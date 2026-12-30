from typing import Literal

from pydantic import BaseModel, Field

from cowork.schemas.base import CamelRequest, CamelResponse


class SettingUpsertRequest(BaseModel):
    value: str


class SettingsBulkUpsertRequest(BaseModel):
    # `None` joins "***" as a skip sentinel — the client's write-diff sends it
    # for untouched fields, and the service already skips both.
    values: dict[str, str | None]


class SettingResponse(BaseModel):
    key: str
    label: str
    description: str
    is_sensitive: bool
    is_set: bool
    value: str | None
    options: list[str] | None = None
    # The value in force when nothing is stored; set for the turn budgets only,
    # so Settings can show the safety limits while the limits switch is off.
    default: str | None = None
    # False for a setting this deployment doesn't offer, which Settings hides:
    # the organization's own web search where turns run on cloud pods. Absent
    # (None) for every other setting.
    available: bool | None = None


class ProviderProbeCard(CamelRequest):
    """One provider card ``POST /settings/test-providers`` is asked to ping.

    The Settings UI sends its provider cards as it holds them (cowork
    ``settingsTransform.js``): ``type``, ``apiKey``, the ``baseUrl`` or
    ``mindsUrl`` the ping goes to, and display fields such as ``isDefault`` and
    ``name``. Only the four the ping reads are declared. Anything else is
    ignored rather than refused, so a renderer that adds a card field keeps
    getting its status dots.
    """

    model_config = {**CamelRequest.model_config, "extra": "ignore"}

    # The UI provider type ("minds-cloud", "openai-compatible", ...). A type
    # ``ping_provider`` does not know answers "unknown provider type".
    type: str
    # ``""`` or ``"***"`` asks for the stored key (see ``test_providers``).
    # Absent stays None, which pings as "missing API key".
    api_key: str | None = None
    base_url: str | None = None
    minds_url: str | None = None


# The gateway reasons a failed MindsHub health probe can report, verbatim. The
# classifier's allowlist is `PROBE_DENIAL_REASONS` in cowork/handlers/turn_errors.py.
ProbeDenialCode = Literal[
    "wallet_empty",
    "included_allowance_exhausted",
    "window_allowance_exhausted",
    "model_not_in_tier",
    "free_air_daily_spend_fuse_exceeded",
    "budget_exceeded",
    "rate_limited",
    "policy_unavailable",
]


class ProviderProbeDenial(CamelResponse):
    """Why the MindsHub gateway refused a Settings health probe."""

    code: ProbeDenialCode
    # The gate's X-MindsHub-Reset-At instant, as the opaque ISO string it sent.
    # Set on the allowance, plan-window and free-Air fuse denials; the renderer formats it.
    reset_at: str | None = None


class ProviderPingResponse(CamelResponse):
    """``POST /settings/test-providers``: each provider's probe, keyed by type."""

    # "ok" or "fail".
    provider_status: dict[str, str]
    # The dot tooltip's text, e.g. "HTTP 429: <gateway message>".
    provider_status_details: dict[str, str]
    # Only the types the MindsHub gateway refused with a named reason. Additive:
    # a renderer that predates it keeps reading the two maps above.
    provider_status_reasons: dict[str, ProviderProbeDenial] = Field(default_factory=dict)
