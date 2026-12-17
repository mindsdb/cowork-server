"""Talk to your Mac (ENG-5748): the server's half of the agent's `computer` tool.

The desktop app runs a loopback bridge that sees and drives the Mac
(tests/fixtures/computer_contract/README.md, section 1). Its main process
registers the bridge's address, bearer key and protocol version with this
server (``PUT /runtime-credential/computer``, held in memory by
``cowork.common.settings.runtime_credential``), the same way it registers its
browser. This module answers whether a turn may use it and builds the config
anton's `computer` tool takes, as ``cowork.services.browser`` does for the
browser. Nothing here calls the bridge: only anton does, in-process.

A turn gets the tool only when every one of these holds
(``computer_runs``): the request says ``computer: true``, the person turned
``computer_control_enabled`` on, the app registered a bridge, the turn is no
channel turn, and the account is not under zero data retention, since the
tool sends screenshots of the Mac to the model.

anton's config class, ``anton.core.computer.config.ComputerConfig``, is newer
than the anton this server may run with, so it is imported lazily and an anton
without it means no turn gets the tool (``computer_config_class``).

Every model the tool uses comes from the providers the person already set up;
nothing here names a model. The risk check before a step asks the same
decisions model the browser's steps ask (``computer_decisions``): the
organization's own, or Jev on MindsHub, which zero data retention refuses.
Without one the computer still runs, and anton asks the person before every
risky-looking step instead of scoring it. The fast planner is the session's
coding model, which the normal provider settings already give every turn.
Talking to the widget is GPT-Live through MindsHub, under the voice routes'
own rules (``voice_unavailable_reason``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.runtime_credential import LocalComputerBridge, get_computer_bridge
from cowork.services.mindshub_teams import ZdrState

if TYPE_CHECKING:
    from cowork.common.settings.user_settings import UserSettings

logger = logging.getLogger(__name__)

ComputerUnavailableReason = Literal[
    "not_desktop", "not_registered", "disabled", "zdr_restricted", "provider_unsupported",
]


VoiceUnavailableReason = Literal["zdr_restricted", "provider_unsupported", "unavailable"]


class ComputerStatus(BaseModel):
    """``GET /computer/status``: whether the widget's turns can use the
    computer tool, and if not, the first reason they can't; what scores its
    steps' risk; and whether the widget can listen, or falls back to typing."""

    available: bool
    enabled: bool
    reason: ComputerUnavailableReason | None = None
    permissions: dict[str, bool] = {}
    # What scores a step's risk, as /browse/status names the browser's:
    # "own", "mindshub", or None, when anton confirms every risky-looking step.
    decisions_model: Literal["mindshub", "own"] | None = None
    voice_available: bool = False
    voice_reason: VoiceUnavailableReason | None = None


def on_desktop() -> bool:
    """Whether this server is a desktop app's own: local tenancy, and one
    person behind it. Org tenancy is the web app, and a local deployment
    that trusts identity headers serves several people; neither ever holds
    a bridge (``runtime_credential.get_computer_bridge``)."""
    from cowork.db.scoped import tenant_scope_required

    return get_app_settings().tenancy_mode != "org" and not tenant_scope_required()


def zdr_blocks(user_settings: "UserSettings", zdr: ZdrState) -> bool:
    """Whether zero data retention keeps the computer off. Known ON always
    does. A read that couldn't tell (UNKNOWN) does too wherever the person
    has a MindsHub account to be under ZDR, so a failed read never sends a
    ZDR organization's screen anywhere; a desktop with no MindsHub
    credential at all has no such account."""
    if zdr is ZdrState.OFF:
        return False
    if zdr is ZdrState.ON:
        return True
    from cowork.common.settings.user_settings import Provider, provider_api_key_str

    return bool(provider_api_key_str(user_settings, Provider.MINDS_CLOUD))


def unavailable_reason(
    user_settings: "UserSettings", *, zdr: ZdrState | None,
) -> ComputerUnavailableReason | None:
    """The first reason the computer can't run, or None. *zdr* None skips the
    ZDR check, for a caller that reads ZDR only once the cheap checks pass."""
    if not on_desktop():
        return "not_desktop"
    if not user_settings.computer_control_enabled:
        return "disabled"
    if get_computer_bridge() is None:
        return "not_registered"
    if zdr is not None and zdr_blocks(user_settings, zdr):
        return "zdr_restricted"
    return None


def computer_status(
    user_settings: "UserSettings", *, zdr: ZdrState | None,
    voice_reason: VoiceUnavailableReason | None = "unavailable",
) -> ComputerStatus:
    """*zdr* None: not read, which ``decisions_model`` takes as on, so it
    never names Jev on MindsHub without a read that said ZDR is off."""
    from cowork.handlers.jev_route import decisions_model

    reason = unavailable_reason(user_settings, zdr=zdr)
    bridge = get_computer_bridge() if on_desktop() else None
    return ComputerStatus(
        available=reason is None,
        enabled=bool(user_settings.computer_control_enabled),
        reason=reason,
        permissions=dict(bridge.permissions) if bridge is not None else {},
        decisions_model=decisions_model(user_settings, zdr_on=zdr is not ZdrState.OFF),
        voice_available=voice_reason is None,
        voice_reason=voice_reason,
    )


def voice_unavailable_reason(user_settings: "UserSettings", *, zdr: ZdrState, live_voice: bool) -> VoiceUnavailableReason | None:
    """Why the widget can't listen, or None: the voice routes' own rules.
    Voice is GPT-Live through MindsHub, so it needs ZDR off (``zdr_restricted``,
    an unreadable answer included, as /voice refuses it), the person's LLM on
    MindsHub (``provider_unsupported``), and MindsHub serving live voice to
    them (*live_voice*, ``voice.available``). No other speech provider."""
    from cowork.common.settings.user_settings import Provider

    if zdr is not ZdrState.OFF:
        return "zdr_restricted"
    if user_settings.resolved_planning_provider is not Provider.MINDS_CLOUD:
        return "provider_unsupported"
    return None if live_voice else "unavailable"


def computer_decisions(user_settings: "UserSettings", *, zdr_on: bool) -> dict[str, str] | None:
    """The decisions model that scores the computer's steps, as
    ``{url, api_key, model}``, or None. Resolved as the browser's is
    (``jev_route.decisions_model``): the organization's own model, with its
    stored model name; else Jev on MindsHub, for an LLM on MindsHub that the
    organization didn't turn Jev off for, asked with the key turns bill with.
    Under ZDR (*zdr_on*, unknown included) MindsHub refuses Jev, so only the
    organization's own model counts. On the desktop only, like the tool, so
    there is no decisions proxy to name."""
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.common.settings.user_settings import Provider, inference_api_key_str
    from cowork.handlers.jev_route import JevTarget, decisions_model, own_decision_target

    kind = decisions_model(user_settings, zdr_on=zdr_on)
    default_model = TurnQueueSettings().jev_route_model
    if kind == "own":
        target = own_decision_target(user_settings)
        model = (getattr(user_settings, "decision_model", "") or "").strip() or default_model
    elif kind == "mindshub":
        from cowork.services.providers import minds_chat_base_url

        key = inference_api_key_str(user_settings, Provider.MINDS_CLOUD)
        if not key:
            return None
        target, model = JevTarget.mindshub(minds_chat_base_url(user_settings.minds_url), key), default_model
    else:
        return None
    if target is None:
        return None
    return {"url": target.url, "api_key": target.api_key, "model": model}


def _decisions_kwargs(config_cls: Any, decisions: dict[str, str] | None) -> dict[str, Any]:
    """``decisions`` for a ComputerConfig that declares it, as the type it
    declares; nothing for one that predates it or refuses the value (logged
    without the URL or the key), so the tool still runs and confirms every
    risky-looking step."""
    fields = getattr(config_cls, "model_fields", None) or {}
    if decisions is None or "decisions" not in fields:
        return {}
    from pydantic import TypeAdapter

    try:
        return {"decisions": TypeAdapter(fields["decisions"].annotation).validate_python(decisions)}
    except Exception:
        logger.warning(
            "the agent's computer config refused the decisions model; the computer runs without it",
            extra={"event": "desktop_computer_decisions_refused"},
        )
        return {}


_missing_logged = False


def computer_config_class() -> Any | None:
    """anton's ``ComputerConfig``, or None on an anton that predates it.
    Logged once, at debug: an older anton is expected until the release
    that adds the tool, and it only means no turn gets the tool."""
    global _missing_logged
    try:
        from anton.core.computer.config import ComputerConfig
    except Exception:
        if not _missing_logged:
            _missing_logged = True
            logger.debug("installed anton has no computer tool; turns run without it")
        return None
    return ComputerConfig


def desktop_computer_config(
    bridge: LocalComputerBridge | None = None, *, decisions: dict[str, str] | None = None,
) -> Any | None:
    """An in-process turn's computer: the bridge the desktop app registered,
    as anton's ``ComputerConfig(url, key, version)``, with the decisions
    model (``computer_decisions``) where the config takes one. None when the
    app registered none or anton has no computer tool. A config anton
    refuses is logged without the key and the turn runs without the tool."""
    bridge = bridge if bridge is not None else get_computer_bridge()
    if bridge is None:
        return None
    config_cls = computer_config_class()
    if config_cls is None:
        return None
    try:
        return config_cls(
            url=bridge.url, key=bridge.key.get_secret_value(), version=bridge.version,
            **_decisions_kwargs(config_cls, decisions),
        )
    except Exception as exc:
        logger.warning(
            "the desktop app's computer bridge was refused by the agent's computer config",
            extra={"event": "desktop_computer_refused", "error_type": type(exc).__name__},
        )
        return None
