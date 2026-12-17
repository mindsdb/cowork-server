"""Talk to your Mac (ENG-5748), the server's half: the setting, the desktop
app's computer bridge registration, /computer/status, the turn's computer
config, and the health capability.

The bridge shapes are the shared contract's
(tests/fixtures/computer_contract/, byte-identical in anton, cowork-server and
the desktop app); the registration test reads its runtime-credential.json.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from anton.core.browser.config import DecisionsProxy, DecisionsTarget
from pydantic import BaseModel, ConfigDict, SecretStr

from cowork.api.v1.router import api_router
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.runtime_credential import LocalComputerBridge
from cowork.principal import get_principal
from cowork.services import computer as svc
from cowork.services.mindshub_teams import ZdrState

FIXTURES = Path(__file__).parent / "fixtures" / "computer_contract"
REGISTRATION = json.loads((FIXTURES / "runtime-credential.json").read_text())
KEY = REGISTRATION["key"]
ROUTE = "/api/v1/runtime-credential/computer"
BRIDGE = LocalComputerBridge(
    url=REGISTRATION["url"], key=KEY, version=REGISTRATION["version"],
    platform=REGISTRATION["platform"], permissions=REGISTRATION["permissions"],
)


@pytest.fixture(autouse=True)
def no_bridge():
    runtime_credential.clear_computer_bridge()
    yield
    runtime_credential.clear_computer_bridge()


class _OlderComputerConfig(BaseModel):
    """A ComputerConfig without ``decisions``: the fields a config must have."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    key: SecretStr
    version: int = 1


class _AntonComputerConfig(BaseModel):
    """anton's ``ComputerConfig`` as mindsdb/anton#989 declares it (the
    released anton doesn't ship it yet): ``decisions`` and
    ``decisions_proxy`` are the browser's own types."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    url: str
    key: SecretStr
    version: int = 1
    decisions: DecisionsTarget | None = None
    decisions_proxy: DecisionsProxy | None = None
    confirmations: bool = True


def _install_anton_computer(monkeypatch, config_cls) -> None:
    """``from anton.core.computer import ComputerConfig`` answers *config_cls*."""
    package = types.ModuleType("anton.core.computer")
    package.ComputerConfig = config_cls
    monkeypatch.setitem(sys.modules, "anton.core.computer", package)


@pytest.fixture
def anton_has_computer(monkeypatch):
    _install_anton_computer(monkeypatch, _AntonComputerConfig)
    return _AntonComputerConfig


@pytest.fixture
def anton_without_decisions(monkeypatch):
    _install_anton_computer(monkeypatch, _OlderComputerConfig)
    return _OlderComputerConfig


@pytest.fixture
def anton_lacks_computer(monkeypatch):
    """An anton without the computer tool: importing its config fails."""
    monkeypatch.setitem(sys.modules, "anton.core.computer", None)
    monkeypatch.setattr(svc, "_missing_logged", False)


def _loopback_client(**kwargs) -> TestClient:
    from cowork.server import create_app

    return TestClient(create_app(), client=("127.0.0.1", 40000), **kwargs)


def _delete_computer_setting(scope) -> None:
    from sqlmodel import Session

    from cowork.db.session import get_engine
    from cowork.services.settings import SettingService

    with Session(get_engine(get_app_settings().database.uri)) as session:
        SettingService(session, scope).delete_setting("computer_control_enabled")


@pytest.fixture
def client():
    """The desktop: local tenancy, no principal."""
    from cowork.db.scoped import LOCAL_SCOPE

    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_principal] = lambda: None
    yield TestClient(app)
    _delete_computer_setting(LOCAL_SCOPE)


@pytest.fixture
def zdr(monkeypatch):
    """ZDR as the status route reads it: OFF unless a test sets ``state.value``."""
    from cowork.services import mindshub_zdr

    state = SimpleNamespace(value=ZdrState.OFF, asked=0)

    async def _zdr_state_for(**kwargs):
        state.asked += 1
        if isinstance(state.value, Exception):
            raise state.value
        return state.value

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", _zdr_state_for)
    return state


@pytest.fixture
def live_voice(monkeypatch):
    """Voice as the /voice routes read it: ZDR with the caller's credential
    (``state.zdr``), and whether MindsHub serves live voice (``state.live``)."""
    from cowork.api.v1.endpoints import voice as voice_endpoint
    from cowork.services import voice

    state = SimpleNamespace(zdr=ZdrState.OFF, live=True, asked=[])

    async def _zdr_state(request, scope):
        return state.zdr

    async def _available(bearer):
        state.asked.append(bearer)
        return state.live

    monkeypatch.setattr(voice_endpoint, "_zdr_state", _zdr_state)
    monkeypatch.setattr(voice, "available", _available)
    return state


@pytest.fixture
def on_mindshub(monkeypatch):
    """The person's LLM runs on MindsHub, which voice needs."""
    from cowork.common.settings.user_settings import Provider, UserSettings

    monkeypatch.setattr(UserSettings, "resolved_planning_provider", property(lambda self: Provider.MINDS_CLOUD))


def _settings(**values):
    from cowork.common.settings.user_settings import UserSettings

    return UserSettings(_env_file=None, **values)


# ── the setting ────────────────────────────────────────────────────────────


def test_computer_control_is_off_by_default_and_the_persons_own(client):
    from cowork.common.settings.user_settings import UserSettings, get_user_settings, setting_is_org_scoped
    from cowork.db.scoped import LOCAL_SCOPE

    assert UserSettings.model_fields["computer_control_enabled"].default is False
    assert UserSettings().computer_control_enabled is False
    assert setting_is_org_scoped("computer_control_enabled") is False
    assert client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"}).status_code == 200
    stored = {row["key"]: row["value"] for row in client.get("/api/v1/settings/").json()}
    assert stored["computer_control_enabled"].lower() == "true"
    assert get_user_settings(LOCAL_SCOPE).computer_control_enabled is True


# ── registering the bridge ─────────────────────────────────────────────────


def test_the_contract_fixture_registers_and_delete_clears():
    client = _loopback_client()

    response = client.put(ROUTE, json=REGISTRATION)
    assert response.status_code == 200 and response.json() == {"ok": True}
    assert KEY not in response.text
    held = runtime_credential.get_computer_bridge()
    assert (held.url, held.key.get_secret_value(), held.version) == (REGISTRATION["url"], KEY, 1)
    assert held.permissions == REGISTRATION["permissions"] and held.platform == "darwin"
    assert KEY not in repr(held)

    response = client.delete(ROUTE)
    assert response.status_code == 200 and response.json() == {"ok": True}
    assert runtime_credential.get_computer_bridge() is None


def test_the_key_is_never_logged(caplog):
    with caplog.at_level(logging.DEBUG):
        assert _loopback_client().put(ROUTE, json=REGISTRATION).status_code == 200
        svc.desktop_computer_config()
    assert KEY not in caplog.text


@pytest.mark.parametrize("change", [
    {"url": "http://localhost:53111"},
    {"url": "http://127.0.0.1"},
    {"url": "http://127.0.0.1:0"},
    {"url": "http://127.0.0.1:053111"},
    {"url": "http://127.0.0.1:70000"},
    {"url": "https://127.0.0.1:53111"},
    {"url": "http://127.0.0.1:53111/"},
    {"url": "http://127.0.0.1:53111/healthz"},
    {"url": "http://10.0.0.5:53111"},
    {"url": "http://[::1]:53111"},
    {"url": "http://user@127.0.0.1:53111"},
    {"url": ""},
    {"key": KEY[:42]},
    {"key": KEY + "="},
    {"key": KEY[:-1] + " "},
    {"key": ""},
    {"version": 2},
    {"version": 0},
    {"extra": "x"},
])
def test_a_malformed_registration_is_refused_without_echoing_the_key(change):
    body = {**REGISTRATION, **change}
    response = _loopback_client().put(ROUTE, json=body)

    assert response.status_code == 422
    assert KEY[:42] not in response.text
    assert runtime_credential.get_computer_bridge() is None


@pytest.mark.parametrize("missing", ["url", "key", "version"])
def test_url_key_and_version_are_required(missing):
    body = {k: v for k, v in REGISTRATION.items() if k != missing}
    response = _loopback_client().put(ROUTE, json=body)
    assert response.status_code == 422
    assert KEY not in response.text
    assert runtime_credential.get_computer_bridge() is None


def test_registering_and_clearing_need_the_window_proof(handoff_held):
    """Agent code holding the bearer token alone can't point the tool at a
    bridge of its own, or take the person's away."""
    from tests._launch_handoff import PROOF, TOKEN

    client = _loopback_client()
    bearer = {"Authorization": f"Bearer {TOKEN}"}
    for call in (lambda h: client.put(ROUTE, json=REGISTRATION, headers=h), lambda h: client.delete(ROUTE, headers=h)):
        refused = call(bearer)
        assert refused.status_code == 403 and refused.json()["detail"] == "window_proof_required"
        refused = call({**bearer, "X-Cowork-Window-Proof": "12" * 32})
        assert refused.status_code == 403
    assert runtime_credential.get_computer_bridge() is None

    with_proof = {**bearer, "X-Cowork-Window-Proof": PROOF}
    assert client.put(ROUTE, json=REGISTRATION, headers=with_proof).status_code == 200
    assert runtime_credential.get_computer_bridge() is not None
    assert client.delete(ROUTE, headers=bearer).status_code == 403
    assert runtime_credential.get_computer_bridge() is not None
    assert client.delete(ROUTE, headers=with_proof).status_code == 200
    assert runtime_credential.get_computer_bridge() is None


def test_registration_refuses_a_caller_that_is_not_loopback():
    from cowork.server import create_app

    client = TestClient(create_app(), client=("10.1.2.3", 40000))
    assert client.put(ROUTE, json=REGISTRATION).status_code == 403
    assert runtime_credential.get_computer_bridge() is None


def test_registration_is_refused_in_org_mode(org_deployment):
    response = _loopback_client().put(
        ROUTE, json=REGISTRATION,
        headers={
            "X-User-Id": "11111111-1111-4111-8111-111111111111",
            "X-Organization-Id": "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        },
    )
    assert response.status_code == 403
    assert runtime_credential.get_computer_bridge() is None


def test_the_holder_refuses_wherever_people_share_the_process(monkeypatch):
    for env in ({"COWORK_TENANCY_MODE": "org"}, {"COWORK_TRUST_IDENTITY_HEADERS": "true"}):
        with monkeypatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            get_app_settings.cache_clear()
            try:
                runtime_credential.set_computer_bridge(BRIDGE)
                assert runtime_credential.get_computer_bridge() is None, env
            finally:
                get_app_settings.cache_clear()
        assert runtime_credential.get_computer_bridge() is None, env
        runtime_credential.set_computer_bridge(BRIDGE)
        with monkeypatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            get_app_settings.cache_clear()
            try:
                assert runtime_credential.get_computer_bridge() is None, env
                assert svc.on_desktop() is False
            finally:
                get_app_settings.cache_clear()
        runtime_credential.clear_computer_bridge()


# ── /computer/status ───────────────────────────────────────────────────────


def _status(client) -> dict:
    response = client.get("/api/v1/computer/status")
    assert response.status_code == 200, response.text
    return response.json()


def test_status_says_disabled_then_not_registered_then_available(client, zdr, live_voice, on_mindshub):
    quiet = {"decisions_model": None, "voice_available": False, "voice_reason": "unavailable"}
    answer = _status(client)
    assert {k: answer[k] for k in ("available", "enabled", "reason", "permissions")} == {
        "available": False, "enabled": False, "reason": "disabled", "permissions": {},
    }
    assert {k: answer[k] for k in ("voice_available", "voice_reason")} == {
        "voice_available": False, "voice_reason": "unavailable",
    }
    assert zdr.asked == 0 and live_voice.asked == []

    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    answer = _status(client)
    assert (answer["available"], answer["enabled"], answer["reason"]) == (False, True, "not_registered")
    assert answer["voice_available"] is False and zdr.asked == 0

    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert (answer["available"], answer["enabled"], answer["reason"]) == (True, True, None)
    assert answer["permissions"] == REGISTRATION["permissions"]
    assert (answer["voice_available"], answer["voice_reason"]) == (True, None)
    assert set(answer) == {"available", "enabled", "reason", "permissions", *quiet}
    assert KEY not in json.dumps(answer)
    assert zdr.asked == 1 and len(live_voice.asked) == 1


@pytest.mark.parametrize(("voice_zdr", "live", "mindshub", "reason"), [
    (ZdrState.ON, True, True, "zdr_restricted"),
    (ZdrState.UNKNOWN, True, True, "zdr_restricted"),
    (ZdrState.OFF, True, False, "provider_unsupported"),
    (ZdrState.OFF, False, True, "unavailable"),
])
def test_status_says_when_the_widget_cant_listen(client, zdr, live_voice, monkeypatch, voice_zdr, live, mindshub, reason):
    """The widget then takes typed input; the computer itself stays available."""
    from cowork.common.settings.user_settings import Provider, UserSettings

    provider = Provider.MINDS_CLOUD if mindshub else Provider.ANTHROPIC
    monkeypatch.setattr(UserSettings, "resolved_planning_provider", property(lambda self: provider))
    live_voice.zdr, live_voice.live = voice_zdr, live
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert answer["available"] is True
    assert (answer["voice_available"], answer["voice_reason"]) == (False, reason)
    if reason != "unavailable":
        assert live_voice.asked == []


@pytest.mark.parametrize("value", [ZdrState.ON, RuntimeError("auth down")])
def test_status_under_zdr_is_zdr_restricted(client, zdr, live_voice, value, monkeypatch):
    # A read that fails counts as on wherever there is a MindsHub account.
    monkeypatch.setattr(svc, "zdr_blocks", lambda user, state: state is not ZdrState.OFF)
    zdr.value = value
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert (answer["available"], answer["reason"]) == (False, "zdr_restricted")


@pytest.mark.parametrize(("kind", "zdr_state", "named"), [
    ("own", ZdrState.OFF, "own"), ("own", ZdrState.ON, "own"),
    ("mindshub", ZdrState.OFF, "mindshub"), ("mindshub", ZdrState.ON, None),
    (None, ZdrState.OFF, None),
])
def test_status_names_what_scores_the_steps(client, zdr, live_voice, decisions, kind, zdr_state, named):
    """Like /browse/status. Under ZDR Jev on MindsHub is refused, but the
    organization's own model still counts; without one the computer stays
    available and anton confirms every risky-looking step."""
    decisions.kind = kind
    zdr.value = zdr_state
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert answer["decisions_model"] == named
    assert answer["available"] is (zdr_state is ZdrState.OFF)


def test_status_off_the_desktop_is_not_desktop(monkeypatch):
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
    get_app_settings.cache_clear()
    try:
        answer = svc.computer_status(_settings(computer_control_enabled=True), zdr=ZdrState.OFF)
    finally:
        get_app_settings.cache_clear()
    assert (answer.available, answer.reason, answer.permissions) == (False, "not_desktop", {})

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    try:
        assert svc.unavailable_reason(_settings(computer_control_enabled=True), zdr=None) == "not_desktop"
    finally:
        get_app_settings.cache_clear()


def test_zdr_blocks_on_and_an_unreadable_answer_only_with_a_mindshub_account(monkeypatch):
    from cowork.services import computer

    user = _settings()
    assert computer.zdr_blocks(user, ZdrState.OFF) is False
    assert computer.zdr_blocks(user, ZdrState.ON) is True
    monkeypatch.setattr("cowork.common.settings.user_settings.provider_api_key_str", lambda s, p: "mdb_key")
    assert computer.zdr_blocks(user, ZdrState.UNKNOWN) is True
    monkeypatch.setattr("cowork.common.settings.user_settings.provider_api_key_str", lambda s, p: "")
    assert computer.zdr_blocks(user, ZdrState.UNKNOWN) is False


# ── a turn's computer ──────────────────────────────────────────────────────


OWN_URL = "https://decide.example.test/v1/decisions"
OWN_KEY = "own-decision-key"
MINDS_KEY = "mdb_turn_key"


@pytest.fixture
def decisions(monkeypatch):
    """What the settings say picks the steps: ``state.kind`` "own" (an
    organization's own model at OWN_URL), "mindshub" (Jev, on the key turns
    bill with) or None. Resolved by the real jev_route.decisions_model."""
    from cowork.common.settings.user_settings import Provider, UserSettings
    from cowork.handlers import jev_route

    state = SimpleNamespace(kind=None)

    def own_target(settings):
        return jev_route.JevTarget(url=OWN_URL, api_key=OWN_KEY) if state.kind == "own" else None

    monkeypatch.setattr(jev_route, "own_decision_target", own_target)
    monkeypatch.setattr("cowork.services.browser.own_model_reaches_browser", lambda: True)
    monkeypatch.setattr(
        UserSettings, "resolved_planning_provider",
        property(lambda self: Provider.MINDS_CLOUD if state.kind == "mindshub" else Provider.ANTHROPIC),
    )
    monkeypatch.setattr(
        "cowork.common.settings.user_settings.inference_api_key_str",
        lambda settings, provider: MINDS_KEY if provider is Provider.MINDS_CLOUD else "",
    )
    return state


@pytest.mark.parametrize(("kind", "zdr_on", "expected"), [
    ("own", False, (OWN_URL, OWN_KEY)),
    ("own", True, (OWN_URL, OWN_KEY)),
    ("mindshub", False, ("/decisions", MINDS_KEY)),
    ("mindshub", True, None),
    (None, False, None),
])
def test_the_computer_asks_the_browsers_decisions_model(decisions, kind, zdr_on, expected):
    from cowork.common.settings.app_settings import TurnQueueSettings

    decisions.kind = kind
    user = _settings(decision_model="own-model" if kind == "own" else "")
    got = svc.computer_decisions(user, zdr_on=zdr_on)
    if expected is None:
        assert got is None
        return
    url, key = expected
    target, model = got
    assert target.url.endswith(url) and target.api_key == key
    assert model == ("own-model" if kind == "own" else TurnQueueSettings().jev_route_model)


@pytest.mark.parametrize(("kind", "zdr", "attached"), [
    ("own", ZdrState.OFF, OWN_URL),
    ("mindshub", ZdrState.OFF, "/decisions"),
    (None, ZdrState.OFF, None),
    # No MindsHub account to be under ZDR, an unreadable answer runs the
    # computer, but never with Jev on MindsHub.
    ("mindshub", ZdrState.UNKNOWN, None),
])
def test_a_turns_config_carries_the_decisions_model(anton_has_computer, decisions, monkeypatch, kind, zdr, attached):
    monkeypatch.setattr(svc, "zdr_blocks", lambda user, state: state is ZdrState.ON)
    decisions.kind = kind
    runtime_credential.set_computer_bridge(BRIDGE)
    config = _turn_config(_settings(computer_control_enabled=True), zdr=zdr)
    assert isinstance(config, anton_has_computer)
    if attached is None:
        assert config.decisions is None
    else:
        assert isinstance(config.decisions, DecisionsTarget)
        assert config.decisions.url.endswith(attached)
    # Only the desktop's own process holds the target; no proxy, and the
    # person's confirmations stay on, anton's default.
    assert config.decisions_proxy is None and config.confirmations is True
    assert KEY not in repr(config) and OWN_KEY not in repr(config) and MINDS_KEY not in repr(config)


def test_an_older_config_without_decisions_still_gets_the_bridge(anton_without_decisions, decisions):
    decisions.kind = "own"
    runtime_credential.set_computer_bridge(BRIDGE)
    config = _turn_config(_settings(computer_control_enabled=True))
    assert config == anton_without_decisions(url=REGISTRATION["url"], key=KEY, version=1)


def test_the_turn_keeps_the_persons_coding_model():
    """The fast planner is the session's coding model, from the provider
    settings every turn gets; the computer path names no model of its own."""
    from cowork.harnesses.anton_harness import harness

    source = inspect.getsource(harness._computer_config) + inspect.getsource(svc)
    assert "coding_model" not in re.sub(r"#.*|\"\"\"[\s\S]*?\"\"\"", "", source)


def _turn_config(user, *, channel_context=None, zdr=ZdrState.OFF):
    from cowork.harnesses.anton_harness.harness import _computer_config

    return asyncio.run(_computer_config(user, channel_context=channel_context, zdr=zdr))


def test_a_turn_gets_the_bridge_as_antons_computer_config(anton_has_computer):
    runtime_credential.set_computer_bridge(BRIDGE)
    config = _turn_config(_settings(computer_control_enabled=True))
    assert config == anton_has_computer(url=REGISTRATION["url"], key=KEY, version=1)
    assert config.key.get_secret_value() == KEY and KEY not in repr(config)


@pytest.mark.parametrize("missing", ["setting", "bridge", "zdr_on", "zdr_unknown", "channel"])
def test_a_turn_gets_no_computer_unless_every_condition_holds(anton_has_computer, monkeypatch, missing):
    from cowork.harnesses.base import ChannelContext

    monkeypatch.setattr(svc, "zdr_blocks", lambda user, state: state is not ZdrState.OFF)
    if missing != "bridge":
        runtime_credential.set_computer_bridge(BRIDGE)
    user = _settings(computer_control_enabled=missing != "setting")
    zdr = {"zdr_on": ZdrState.ON, "zdr_unknown": ZdrState.UNKNOWN}.get(missing, ZdrState.OFF)
    channel = ChannelContext("slack") if missing == "channel" else None
    assert _turn_config(user, channel_context=channel, zdr=zdr) is None


def test_without_the_turns_zdr_read_the_harness_reads_it(anton_has_computer, monkeypatch):
    from cowork.harnesses.anton_harness import harness

    runtime_credential.set_computer_bridge(BRIDGE)
    reads = []

    async def _turn_zdr_state(user):
        reads.append(user)
        return ZdrState.ON

    monkeypatch.setattr(harness, "_turn_zdr_state", _turn_zdr_state)
    assert _turn_config(_settings(computer_control_enabled=True), zdr=None) is None
    assert len(reads) == 1


def test_an_anton_without_the_computer_tool_gets_none_and_logs_once_at_debug(anton_lacks_computer, caplog):
    runtime_credential.set_computer_bridge(BRIDGE)
    with caplog.at_level(logging.DEBUG, logger=svc.logger.name):
        assert svc.computer_config_class() is None
        assert _turn_config(_settings(computer_control_enabled=True)) is None
        assert svc.desktop_computer_config() is None
    missing = [r for r in caplog.records if "no computer tool" in r.getMessage()]
    assert len(missing) == 1 and missing[0].levelno == logging.DEBUG


def test_a_config_anton_refuses_is_logged_without_the_key(monkeypatch, caplog):
    def refuse(**kwargs):
        raise ValueError(f"bad key {kwargs['key']}")

    monkeypatch.setattr(svc, "computer_config_class", lambda: refuse)
    with caplog.at_level(logging.DEBUG):
        assert svc.desktop_computer_config(BRIDGE) is None
    assert "refused" in caplog.text and KEY not in caplog.text


def test_the_session_builder_passes_the_config_guarded_with_its_prompt_note():
    """``computer`` goes through supported_kwargs, so an anton whose
    ChatSessionConfig lacks the field drops it rather than failing every
    turn, and the widget note joins only a turn that kept it."""
    from cowork.harnesses.anton_harness import harness

    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert re.search(r"turn_computer = await _computer_config\(user, channel_context=channel_context, zdr=zdr\)", source)
    assert "supported_kwargs(ChatSessionConfig, computer=turn_computer)" in source
    assert "**computer_kwargs," in source
    assert "(_COMPUTER_WIDGET_CONTEXT if computer_kwargs else \"\")" in source
    note = harness._COMPUTER_WIDGET_CONTEXT
    assert "floating" in note and "`computer` tool" in note and "one or two short sentences" in note


def test_supported_kwargs_drops_computer_on_an_anton_without_the_field():
    from anton.core.session import ChatSessionConfig

    from cowork.build_info import supported_kwargs

    declared = {f.name for f in dataclasses.fields(ChatSessionConfig)}
    expected = {"computer": "cfg"} if "computer" in declared else {}
    assert supported_kwargs(ChatSessionConfig, computer="cfg") == expected


# ── health ─────────────────────────────────────────────────────────────────


def test_health_lists_the_computer_control_capability():
    from cowork.api.v1.endpoints.health import health

    assert "computer_control" in health()["capabilities"]
