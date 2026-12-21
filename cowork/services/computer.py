"""Talk to your Mac or PC (ENG-5748, ENG-5822): the server's half of the agent's `computer` tool.

The desktop app runs a loopback bridge that sees and drives the computer
(tests/fixtures/computer_contract/README.md, section 1). Its main process
registers the bridge's address, bearer key, protocol version and platform
(``darwin`` or ``win32``, ``cowork.services.computer_platform``) with this
server (``PUT /runtime-credential/computer``, held in memory by
``cowork.common.settings.runtime_credential``), the same way it registers its
browser. This module answers whether a turn may use it and builds the config
anton's `computer` tool takes, as ``cowork.services.browser`` does for the
browser. Nothing here calls the bridge: only anton does, in-process.

A turn gets the tool only when every one of these holds
(``computer_reason``): the request says ``computer: true``, anton has the
tool, the person turned ``computer_control_enabled`` on, the app registered a
bridge, the turn is no channel turn, the organization didn't turn the agent's
browser off (its switch stands for the computer's too, for now), and the
account is not under zero data retention, since the tool sends screenshots of
the computer to the model. Such a turn always goes to the agent: the route gate
never answers it directly.

anton's config class, ``anton.core.computer.ComputerConfig``, is newer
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
from collections.abc import Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.runtime_credential import LocalComputerBridge, get_computer_bridge
from cowork.services import computer_platform
from cowork.services.mindshub_teams import ZdrState

if TYPE_CHECKING:
    from cowork.common.settings.user_settings import UserSettings

logger = logging.getLogger(__name__)

ComputerUnavailableReason = Literal[
    "not_desktop", "agent_unsupported", "disabled", "not_registered", "unsupported_platform",
    "agent_unsupported_platform", "org_disabled", "zdr_restricted",
]

#: The voice routes' own reasons: ZDR (an unreadable answer included), or
#: MindsHub not serving live voice to the caller.
VoiceUnavailableReason = Literal["zdr_restricted", "unavailable"]


class ComputerStatus(BaseModel):
    """``GET /computer/status``: whether the widget's turns can use the
    computer tool, and if not, the first reason they can't; what scores its
    steps' risk; and whether the widget can listen, or falls back to typing."""

    available: bool
    enabled: bool
    reason: ComputerUnavailableReason | None = None
    permissions: dict[str, bool] = {}
    # What scores a step's risk, exactly as a turn would attach it
    # (``attached_decisions_model``): "own", "mindshub", or None, when anton
    # confirms every risky-looking step.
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


def unavailable_reason(user_settings: "UserSettings", *, agent: bool = True) -> ComputerUnavailableReason | None:
    """The first reason the computer can't run that needs no network read,
    or None: off the desktop, an anton without the tool (only with *agent*:
    voice steps don't go through anton), the person's switch off, or no
    bridge registered. ``computer_reason`` adds the organization's switch
    and ZDR."""
    if not on_desktop():
        return "not_desktop"
    if agent and computer_config_class() is None:
        return "agent_unsupported"
    if not user_settings.computer_control_enabled:
        return "disabled"
    bridge = get_computer_bridge()
    if bridge is None:
        return "not_registered"
    return platform_reason(bridge, computer_config_class() if agent else None, agent=agent)


def platform_reason(
    bridge: LocalComputerBridge, config_cls: Any | None, *, agent: bool = True,
) -> ComputerUnavailableReason | None:
    """Why the bridge's platform keeps the computer off, or None (ENG-5822).
    Fails closed: a platform this server doesn't know is
    ``unsupported_platform``; for the agent (*agent*), a PC's helper with an
    anton whose ComputerConfig has no ``platform`` field (it would drive the
    PC as a Mac) is ``agent_unsupported_platform``."""
    platform = computer_platform.known(bridge.platform)
    if platform is None:
        return "unsupported_platform"
    if agent and platform != computer_platform.DARWIN and not _takes_platform(config_cls):
        return "agent_unsupported_platform"
    return None


def _takes_platform(config_cls: Any | None) -> bool:
    return "platform" in (getattr(config_cls, "model_fields", None) or {})


async def organization_off() -> bool:
    """Whether the signed-in desktop's organization turned the computer off.
    Reuses the browser's organization switch until there is a dedicated one."""
    from cowork.services.browser import desktop_organization_off

    return await desktop_organization_off()


async def computer_reason(
    user_settings: "UserSettings", *, read_zdr: Callable[[], Awaitable[ZdrState]], agent: bool = True,
) -> tuple[ComputerUnavailableReason | None, ZdrState | None]:
    """The first reason the computer can't run, or None, and the ZDR answer
    when one was read. The one check behind both a turn's tool
    (harness._computer_config) and ``GET /computer/status``, so they never
    disagree. The organization's switch and ZDR (*read_zdr*) are read only
    once the local checks pass. *agent* False (voice, whose steps run on the
    helper, not in anton) skips the anton-tool check and nothing else."""
    reason = unavailable_reason(user_settings, agent=agent)
    if reason is not None:
        return reason, None
    if await organization_off():
        return "org_disabled", None
    zdr = await read_zdr()
    return ("zdr_restricted" if zdr_blocks(user_settings, zdr) else None), zdr


#: Whether the computer can be operated, per person, for a voice call's
#: instructions only (/voice/session): CALL_CACHE_S old at most, and
#: forgotten when the person's computer setting or the bridge changes.
#: /voice/operate and the screen reads always check afresh.
CALL_CACHE_S = 30.0
#: The settings whose change forgets the person's cached answer.
CALL_CACHE_SETTINGS = frozenset({"computer_control_enabled"})
_call_cache: dict[tuple[str, str], tuple[float, bool]] = {}


def _person(scope: Any) -> tuple[str, str]:
    return (str(getattr(scope, "org_id", "") or ""), str(getattr(scope, "user_id", "") or ""))


def cached_for_call(scope: Any, now: float) -> bool | None:
    hit = _call_cache.get(_person(scope))
    return hit[1] if hit is not None and now - hit[0] < CALL_CACHE_S else None


def cache_for_call(scope: Any, now: float, usable: bool) -> None:
    if len(_call_cache) > 1024:
        _call_cache.clear()
    _call_cache[_person(scope)] = (now, usable)


def forget_for_call(scope: Any = None) -> None:
    """Forget the person's cached answer (*scope*), or everyone's."""
    if scope is None:
        _call_cache.clear()
    else:
        _call_cache.pop(_person(scope), None)


async def screen_allowed(scope: Any) -> bool:
    """Whether this person's screen may be read for voice (the step loop's
    element tables and pictures, the frontmost window, look_at_screen): on
    the desktop, with ``computer_control_enabled``, a registered helper
    bridge and the organization's switch on. ZDR is the caller's own check.
    Never raises."""
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.units import run_on_unit_threads

    try:
        user = await run_on_unit_threads(partial(get_user_settings, scope))
        return unavailable_reason(user, agent=False) is None and not await organization_off()
    except Exception:
        logger.warning("computer: couldn't tell whether the screen may be read", exc_info=True)
        return False


async def voice_handoff_computer(scope: Any) -> bool:
    """Whether a voice call's hand-off to Anton (a turn with origin "voice")
    asks for the computer, as the floating widget's turns do with
    ``computer: true`` (``voice_anton_computer``, off by default: the voice
    call keeps the computer, and Anton gets the agent tier's work). Only on voice v2 (``voice_v2_enabled``): a v1 voice
    call's hand-off is unchanged. Only while the computer is usable by the local
    checks (``unavailable_reason``): on the desktop, with the person's
    computer control on and a bridge registered. The turn's own check
    (harness._computer_config) still adds the organization's switch and ZDR.
    With ``voice_anton_desktop_tool`` on (the default), the turn gets the
    desktop tool instead, which doesn't need anton's tool. Never raises."""
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.units import run_on_unit_threads

    settings = get_app_settings()
    if not settings.voice_anton_computer or not settings.voice_v2_enabled or not on_desktop() \
            or get_computer_bridge() is None:
        return False
    try:
        user = await run_on_unit_threads(partial(get_user_settings, scope))
    except Exception:
        logger.warning("computer: couldn't tell whether a voice hand-off gets the computer", exc_info=True)
        return False
    return unavailable_reason(user, agent=not settings.voice_anton_desktop_tool) is None


def attached_decisions_model(user_settings: "UserSettings", *, zdr: ZdrState | None) -> Literal["mindshub", "own"] | None:
    """What a turn would attach as ``ComputerConfig.decisions``, named as
    /browse/status names the browser's: from ``computer_decisions`` itself,
    so None exactly when nothing is attached (anton then confirms every
    risky-looking step). *zdr* None (not read) counts as on."""
    config_cls = computer_config_class()
    if config_cls is None or "decisions" not in (getattr(config_cls, "model_fields", None) or {}):
        return None
    decisions = computer_decisions(user_settings, zdr_on=zdr is not ZdrState.OFF)
    if decisions is None:
        return None
    target, _model = decisions
    return "mindshub" if target.mindshub_gateway else "own"


def computer_status(
    user_settings: "UserSettings", *, reason: ComputerUnavailableReason | None, zdr: ZdrState | None,
    voice_reason: VoiceUnavailableReason | None = "unavailable",
) -> ComputerStatus:
    """*reason* and *zdr*: ``computer_reason``'s answer."""
    bridge = get_computer_bridge() if on_desktop() else None
    return ComputerStatus(
        available=reason is None,
        enabled=bool(user_settings.computer_control_enabled),
        reason=reason,
        permissions=dict(bridge.permissions) if bridge is not None else {},
        decisions_model=attached_decisions_model(user_settings, zdr=zdr),
        voice_available=voice_reason is None,
        voice_reason=voice_reason,
    )


def voice_unavailable_reason(*, zdr: ZdrState, live_voice: bool) -> VoiceUnavailableReason | None:
    """Why the widget can't listen, or None: exactly what /voice/status and
    /voice/session decide. Voice is GPT-Live through MindsHub, so ZDR must be
    off (an unreadable answer refuses too) and MindsHub must serve live voice
    to the caller (*live_voice*, ``voice.available``). No other speech
    provider."""
    if zdr is not ZdrState.OFF:
        return "zdr_restricted"
    return None if live_voice else "unavailable"


def computer_decisions(user_settings: "UserSettings", *, zdr_on: bool) -> "tuple[Any, str] | None":
    """The decisions model that scores the computer's steps, as a
    ``jev_route.JevTarget`` and its model name, or None. Resolved as the
    browser's is (``jev_route.decisions_model``): the organization's own
    model, with its stored model name; else Jev on MindsHub, for an LLM on
    MindsHub that the organization didn't turn Jev off for, asked with the
    key turns bill with. Under ZDR (*zdr_on*, unknown included) MindsHub
    refuses Jev, so only the organization's own model counts. On the desktop
    only, like the tool, so there is no decisions proxy to name: anton takes
    the target itself, as the desktop browser does."""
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
    return (target, model) if target is not None else None


def _decisions_kwargs(config_cls: Any, decisions: "tuple[Any, str] | None") -> dict[str, Any]:
    """``decisions`` for a ComputerConfig that declares it: anton's
    ``DecisionsTarget``, built as the desktop browser's is
    (``browser._decisions_block``, which leaves out one anton refuses, logged
    without the URL or the key). Nothing for a config that predates the
    field; the tool then confirms every risky-looking step."""
    if decisions is None or "decisions" not in (getattr(config_cls, "model_fields", None) or {}):
        return {}
    from cowork.services.browser import _decisions_block

    return _decisions_block(decisions)


#: The person's "Ask before" switches, as anton's ComputerConfig names them.
ASK_BEFORE = {
    "ask_before_delete": "computer_ask_before_delete",
    "ask_before_buy": "computer_ask_before_buy",
    "ask_before_send": "computer_ask_before_send",
}


def _ask_before_kwargs(config_cls: Any, user_settings: "UserSettings | None") -> dict[str, bool]:
    """The switches a ComputerConfig declares (mindsdb/anton#989), from the
    person's settings; nothing for an older config, which keeps its own."""
    if user_settings is None:
        return {}
    fields = getattr(config_cls, "model_fields", None) or {}
    return {field: bool(getattr(user_settings, setting)) for field, setting in ASK_BEFORE.items() if field in fields}


_missing_logged = False


def computer_config_class() -> Any | None:
    """anton's ``ComputerConfig``, or None on an anton that predates it.
    Logged once, at debug: an older anton is expected until the release
    that adds the tool, and it only means no turn gets the tool."""
    global _missing_logged
    try:
        from anton.core.computer import ComputerConfig
    except Exception:
        if not _missing_logged:
            _missing_logged = True
            logger.debug("installed anton has no computer tool; turns run without it")
        return None
    return ComputerConfig


def desktop_computer_config(
    bridge: LocalComputerBridge | None = None, *, decisions: "tuple[Any, str] | None" = None,
    user_settings: "UserSettings | None" = None,
) -> Any | None:
    """An in-process turn's computer: the bridge the desktop app registered,
    as anton's ``ComputerConfig(url, key, version)``, with the decisions
    model (``computer_decisions``), the person's "Ask before" switches
    (*user_settings*' ``computer_ask_before_*``) and the helper's platform
    (``darwin`` or ``win32``, ENG-5822) where the config takes them. The key goes
    as the SecretStr anton's config holds it as, so its repr stays masked.
    ``confirmations`` stays anton's default (on). None when the
    app registered none, anton has no computer tool, or the bridge's
    platform is one it can't drive (``platform_reason``). A config anton
    refuses is logged without the key and the turn runs without the tool."""
    bridge = bridge if bridge is not None else get_computer_bridge()
    if bridge is None:
        return None
    config_cls = computer_config_class()
    if config_cls is None:
        return None
    if (reason := platform_reason(bridge, config_cls)) is not None:
        logger.warning(
            "the desktop app's computer bridge runs on a platform this agent can't drive",
            extra={"event": "desktop_computer_platform_unsupported", "reason": reason},
        )
        return None
    try:
        return config_cls(
            url=bridge.url, key=bridge.key, version=bridge.version,
            **_decisions_kwargs(config_cls, decisions), **_ask_before_kwargs(config_cls, user_settings),
            # The helper's computer (ENG-5822), for a config that declares it:
            # an older anton refuses a field it doesn't know (and drives only
            # a Mac: platform_reason refused any other above).
            **({"platform": computer_platform.normalize(bridge.platform)} if _takes_platform(config_cls) else {}),
        )
    except Exception as exc:
        logger.warning(
            "the desktop app's computer bridge was refused by the agent's computer config",
            extra={"event": "desktop_computer_refused", "error_type": type(exc).__name__},
        )
        return None
