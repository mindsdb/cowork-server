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
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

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
    ask_before_delete: bool | None = True
    ask_before_buy: bool | None = None
    ask_before_send: bool | None = None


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
    """An anton without the computer tool, like the one this server pins
    until anton#989 ships: importing its config fails."""
    monkeypatch.setitem(sys.modules, "anton.core.computer", None)
    monkeypatch.setattr(svc, "_missing_logged", False)


@pytest.fixture(autouse=True)
def _anton_with_the_tool(monkeypatch):
    """Each test here runs on an anton with the computer tool unless it asks
    for another (anton_lacks_computer, anton_without_decisions)."""
    _install_anton_computer(monkeypatch, _AntonComputerConfig)


_REAL_ORGANIZATION_OFF = svc.organization_off


@pytest.fixture(autouse=True)
def org_switch(monkeypatch):
    """The organization's switch: on (``state.off`` False) unless a test turns
    it off; ``state.asked`` counts the reads."""
    state = SimpleNamespace(off=False, asked=0)

    async def organization_off():
        state.asked += 1
        return state.off

    monkeypatch.setattr(svc, "organization_off", organization_off)
    return state


def _proof_headers() -> dict[str, str]:
    """What the desktop's main process sends: its bearer token and the window proof."""
    from tests._launch_handoff import PROOF, TOKEN

    return {"Authorization": f"Bearer {TOKEN}", "X-Cowork-Window-Proof": PROOF}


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


@pytest.mark.parametrize(("key", "default"), [
    ("computer_ask_before_delete", True),
    ("computer_ask_before_buy", False),
    ("computer_ask_before_send", False),
])
def test_what_computer_control_asks_before_is_the_persons_own(client, key, default):
    """The app's guard asks once, at the click: before deleting by default, and
    before buying or sending only once the person turns it on."""
    from cowork.common.settings.user_settings import UserSettings, get_user_settings, setting_is_org_scoped
    from cowork.db.scoped import LOCAL_SCOPE

    assert UserSettings.model_fields[key].default is default
    assert getattr(UserSettings(), key) is default
    assert setting_is_org_scoped(key) is False
    flipped = not default
    assert client.put(f"/api/v1/settings/{key}", json={"value": str(flipped).lower()}).status_code == 200
    stored = {row["key"]: row["value"] for row in client.get("/api/v1/settings/").json()}
    assert stored[key].lower() == str(flipped).lower()
    assert getattr(get_user_settings(LOCAL_SCOPE), key) is flipped
    assert client.delete(f"/api/v1/settings/{key}").status_code in (200, 204)
    assert getattr(get_user_settings(LOCAL_SCOPE), key) is default


# ── registering the bridge ─────────────────────────────────────────────────


def test_the_contract_fixture_registers_and_delete_clears(handoff_held):
    client = _loopback_client(headers=_proof_headers())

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


def test_a_windows_helper_registers_as_win32(handoff_held):
    """ENG-5822: the Windows helper registers the same body with platform
    win32; it is held, and the voice agent's words and keys follow it."""
    from cowork.services import computer_platform

    response = _loopback_client(headers=_proof_headers()).put(ROUTE, json={**REGISTRATION, "platform": "win32"})
    assert response.status_code == 200, response.text
    assert runtime_credential.get_computer_bridge().platform == "win32"
    assert computer_platform.current() == "win32" and computer_platform.words().computer == "PC"


def test_a_bridge_says_it_serves_the_desktop_tool_in_a_body_every_server_takes(handoff_held):
    """An app that answers Anton's desktop tool sets permissions.voice_anton; the contract fixture (an older app's
    body) doesn't. No new field: an older server refuses unknown ones, and a newer app must still register there."""
    from cowork.services import voice_desktop

    client = _loopback_client(headers=_proof_headers())
    assert client.put(ROUTE, json=REGISTRATION).status_code == 200 and not voice_desktop.bridge_serves()
    serving = {**REGISTRATION, "permissions": {**REGISTRATION["permissions"], "voice_anton": True}}
    assert client.put(ROUTE, json=serving).status_code == 200 and voice_desktop.bridge_serves()
    assert client.put(ROUTE, json={**REGISTRATION, "features": ["voice_anton"]}).status_code == 422  # body is closed


def test_the_key_is_never_logged(handoff_held, caplog):
    with caplog.at_level(logging.DEBUG):
        assert _loopback_client(headers=_proof_headers()).put(ROUTE, json=REGISTRATION).status_code == 200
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


def test_registration_is_refused_without_a_launch_hand_off():
    """A server started from a terminal or by an older desktop app holds no
    hand-off, so WindowProof checks nothing there. Driving the Mac doesn't
    take the bearer token alone: 409 no_window_proof. Clearing still works."""
    from cowork import app_secret

    assert app_secret.held_handoff() is None
    client = _loopback_client()
    refused = client.put(ROUTE, json=REGISTRATION)
    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "no_window_proof"
    assert KEY not in refused.text
    assert runtime_credential.get_computer_bridge() is None

    runtime_credential.set_computer_bridge(BRIDGE)
    assert client.delete(ROUTE).status_code == 200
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


def test_status_says_disabled_then_not_registered_then_available(client, zdr, live_voice):
    answer = _status(client)
    assert answer == {
        "available": False, "enabled": False, "reason": "disabled", "permissions": {},
        "decisions_model": None, "voice_available": False, "voice_reason": "unavailable",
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
    assert KEY not in json.dumps(answer)
    assert zdr.asked == 1 and len(live_voice.asked) == 1


def test_status_on_an_anton_without_the_tool_is_agent_unsupported(client, zdr, live_voice, anton_lacks_computer):
    """The pinned anton has no ComputerConfig: no turn could get the tool,
    so status must not say available."""
    assert svc.computer_config_class() is None
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert (answer["available"], answer["reason"]) == (False, "agent_unsupported")
    assert answer["decisions_model"] is None and answer["voice_available"] is False
    assert svc.desktop_computer_config() is None
    assert zdr.asked == 0


def test_status_says_org_disabled_where_the_organization_turned_the_browser_off(client, zdr, live_voice, org_switch):
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    org_switch.off = True
    answer = _status(client)
    assert (answer["available"], answer["reason"]) == (False, "org_disabled")
    assert zdr.asked == 0


async def test_the_organizations_switch_is_the_browsers(monkeypatch):
    """Until a dedicated switch exists, the browser's organization switch
    (browser.desktop_organization_off) turns the computer off too."""
    from cowork.services import browser

    for off in (True, False):
        async def desktop_organization_off(off=off):
            return off

        monkeypatch.setattr(browser, "desktop_organization_off", desktop_organization_off)
        assert await _REAL_ORGANIZATION_OFF() is off


@pytest.mark.parametrize(("voice_zdr", "live", "reason"), [
    (ZdrState.ON, True, "zdr_restricted"),
    (ZdrState.UNKNOWN, True, "zdr_restricted"),
    (ZdrState.OFF, False, "unavailable"),
])
def test_status_says_when_the_widget_cant_listen(client, zdr, live_voice, voice_zdr, live, reason):
    """Exactly /voice/status's rules: ZDR, then MindsHub's live voice. The
    widget then takes typed input; the computer itself stays available."""
    live_voice.zdr, live_voice.live = voice_zdr, live
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert answer["available"] is True
    assert (answer["voice_available"], answer["voice_reason"]) == (False, reason)
    assert len(live_voice.asked) == (1 if voice_zdr is ZdrState.OFF else 0)


def test_voice_in_status_takes_no_provider_check(client, zdr, live_voice, monkeypatch):
    """/voice doesn't check the LLM's provider, so neither does status."""
    from cowork.common.settings.user_settings import Provider, UserSettings

    monkeypatch.setattr(UserSettings, "resolved_planning_provider", property(lambda self: Provider.ANTHROPIC))
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    assert _status(client)["voice_available"] is True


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


@pytest.mark.parametrize("why", ["no_key", "older_config"])
def test_status_names_no_decisions_model_a_turn_wouldnt_attach(client, zdr, live_voice, decisions, monkeypatch, why):
    """Jev on MindsHub with no key to ask it with, or a ComputerConfig
    without ``decisions``: a turn attaches nothing, so status names nothing."""
    decisions.kind = "mindshub"
    if why == "no_key":
        monkeypatch.setattr("cowork.common.settings.user_settings.inference_api_key_str", lambda s, p: "")
    else:
        _install_anton_computer(monkeypatch, _OlderComputerConfig)
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE)
    answer = _status(client)
    assert answer["available"] is True and answer["decisions_model"] is None


def test_status_off_the_desktop_is_not_desktop(monkeypatch):
    for env in ({"COWORK_TRUST_IDENTITY_HEADERS": "true"}, {"COWORK_TENANCY_MODE": "org"}):
        with monkeypatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            get_app_settings.cache_clear()
            try:
                user = _settings(computer_control_enabled=True)
                assert svc.unavailable_reason(user) == "not_desktop"
                answer = svc.computer_status(user, reason="not_desktop", zdr=None)
                assert (answer.available, answer.reason, answer.permissions) == (False, "not_desktop", {})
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


class _PlatformComputerConfig(_AntonComputerConfig):
    """anton's ``ComputerConfig`` with ``platform`` (mindsdb/anton#1000)."""

    platform: Literal["darwin", "win32"] | None = None


@pytest.mark.parametrize(("registered", "platform"), [
    ("win32", "win32"), ("Win32", "win32"), ("darwin", "darwin"), ("DARWIN", "darwin"), ("", "darwin"),
])
def test_the_helpers_platform_reaches_a_config_that_takes_it(monkeypatch, registered, platform):
    """ENG-5822: anton learns which computer it drives; normalize only ever says darwin or win32."""
    _install_anton_computer(monkeypatch, _PlatformComputerConfig)
    config = svc.desktop_computer_config(BRIDGE.model_copy(update={"platform": registered}))
    assert isinstance(config, _PlatformComputerConfig) and config.platform == platform


def test_a_mac_bridge_with_a_config_without_platform_is_given_none(anton_has_computer):
    """An older anton's config refuses unknown fields: a Mac's bridge gets its config, without platform."""
    assert "platform" not in anton_has_computer.model_fields
    for platform in ("darwin", "", "DARWIN"):
        config = svc.desktop_computer_config(BRIDGE.model_copy(update={"platform": platform}))
        assert config is not None and config.url == REGISTRATION["url"]


@pytest.mark.parametrize("platform", ["win32", "Win32", "linux", "darwin2"])
def test_a_pc_or_unknown_bridge_with_a_config_without_platform_fails_closed(anton_has_computer, platform):
    """ENG-5822: an anton that can't be told it drives a PC would drive it as a
    Mac: no computer at all, and the status says why."""
    bridge = BRIDGE.model_copy(update={"platform": platform})
    assert svc.desktop_computer_config(bridge) is None
    expected = "agent_unsupported_platform" if platform.lower() == "win32" else "unsupported_platform"
    assert svc.platform_reason(bridge, anton_has_computer) == expected


@pytest.mark.parametrize("platform", ["linux", "darwin2", "WINDOWS"])
def test_an_unknown_platform_fails_closed_even_for_a_platform_aware_anton(monkeypatch, platform):
    _install_anton_computer(monkeypatch, _PlatformComputerConfig)
    bridge = BRIDGE.model_copy(update={"platform": platform})
    assert svc.desktop_computer_config(bridge) is None
    # Voice steps run on the helper, not anton: an unknown platform keeps them off too.
    assert svc.platform_reason(bridge, None, agent=False) == "unsupported_platform"
    assert svc.platform_reason(BRIDGE.model_copy(update={"platform": "win32"}), None, agent=False) is None


def test_the_status_says_a_pc_needs_a_newer_agent(client, zdr, live_voice, anton_has_computer):
    client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
    runtime_credential.set_computer_bridge(BRIDGE.model_copy(update={"platform": "win32"}))
    answer = _status(client)
    assert (answer["available"], answer["reason"]) == (False, "agent_unsupported_platform")
    runtime_credential.set_computer_bridge(BRIDGE.model_copy(update={"platform": "linux"}))
    assert _status(client)["reason"] == "unsupported_platform"


def _turn_config(user, *, channel_context=None, zdr=ZdrState.OFF):
    from cowork.harnesses.anton_harness.harness import _computer_config

    return asyncio.run(_computer_config(user, channel_context=channel_context, zdr=zdr))


def test_a_turn_gets_the_bridge_as_antons_computer_config(anton_has_computer):
    runtime_credential.set_computer_bridge(BRIDGE)
    config = _turn_config(_settings(computer_control_enabled=True))
    assert config == anton_has_computer(
        url=REGISTRATION["url"], key=KEY, version=1, ask_before_delete=True, ask_before_buy=False, ask_before_send=False,
    )
    assert config.key.get_secret_value() == KEY and KEY not in repr(config)


@pytest.mark.parametrize("missing", ["setting", "bridge", "zdr_on", "zdr_unknown", "channel", "org"])
def test_a_turn_gets_no_computer_unless_every_condition_holds(anton_has_computer, monkeypatch, org_switch, missing):
    from cowork.harnesses.base import ChannelContext

    monkeypatch.setattr(svc, "zdr_blocks", lambda user, state: state is not ZdrState.OFF)
    org_switch.off = missing == "org"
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


# ── ZDR, end to end ─────────────────────────────────────────────────────────


@pytest.fixture
def mindshub_permissions(monkeypatch):
    """MindsHub's permissions read, the one network call under the real ZDR
    rules (mindshub_zdr.zdr_state): ``state.zdr`` it answers, an exception
    it raises. Records the bearer it was asked with."""
    from cowork.services import mindshub_zdr

    state = SimpleNamespace(zdr=ZdrState.OFF, bearers=[])

    async def fetch(*, bearer_token, org_id, user_id):
        state.bearers.append(bearer_token)
        if isinstance(state.zdr, Exception):
            raise state.zdr
        return SimpleNamespace(zdr_state=state.zdr)

    monkeypatch.setattr(mindshub_zdr, "fetch_mindshub_permissions", fetch)
    monkeypatch.setattr(mindshub_zdr, "recent_org_zdr_state", lambda org_id, max_age_s: ZdrState.UNKNOWN)
    return state


@pytest.mark.parametrize(("answer", "minds_key", "gets_it"), [
    (ZdrState.OFF, "mdb_person", True),
    (ZdrState.ON, "mdb_person", False),
    # MindsHub couldn't answer: a MindsHub account may be under ZDR.
    (ZdrState.UNKNOWN, "mdb_person", False),
    (RuntimeError("auth down"), "mdb_person", False),
    # No MindsHub account at all: nothing is asked, and there is no ZDR to be under.
    (ZdrState.ON, "", True),
])
def test_a_turn_without_its_own_zdr_read_follows_the_real_zdr_rules(mindshub_permissions, answer, minds_key, gets_it):
    """harness._computer_config with no ZDR read from the handler: it reads
    ZDR itself through mindshub_zdr with the stored MindsHub key, and only the
    MindsHub permissions call is faked."""
    from cowork.common.settings.user_settings import Provider

    mindshub_permissions.zdr = answer
    runtime_credential.set_computer_bridge(BRIDGE)
    user = _settings(
        computer_control_enabled=True, planning_provider=Provider.MINDS_CLOUD,
        **({"minds_api_key": SecretStr(minds_key)} if minds_key else {}),
    )
    config = _turn_config(user, zdr=None)
    assert (config is not None) is gets_it


# ── what the session gets ──────────────────────────────────────────────────


def _chat_session_config_with_computer(monkeypatch):
    """anton's ChatSessionConfig with anton#989's ``computer`` field, whether
    or not the pinned anton has it."""
    import anton.core.session as session_module

    if any(f.name == "computer" for f in dataclasses.fields(session_module.ChatSessionConfig)):
        return

    @dataclasses.dataclass
    class WithComputer(session_module.ChatSessionConfig):
        computer: object = None

    monkeypatch.setattr(session_module, "ChatSessionConfig", WithComputer)


def _chat_session_config_without_computer(monkeypatch):
    """anton's ChatSessionConfig as an anton before #989 has it: no
    ``computer`` field."""
    import anton.core.session as session_module

    original = session_module.ChatSessionConfig
    kept = [
        (f.name, f.type, f)
        for f in dataclasses.fields(original)
        if f.name != "computer"
    ]
    without = dataclasses.make_dataclass("ChatSessionConfig", kept)
    monkeypatch.setattr(session_module, "ChatSessionConfig", without)


@pytest.mark.parametrize("field", [True, False])
async def test_a_built_turn_hands_anton_the_computer_with_its_prompt_note(monkeypatch, tmp_path, field):
    """A real _build_chat_session: with the setting on and a bridge, anton's
    ChatSessionConfig gets ``computer`` and the widget note joins the prompt.
    An anton whose ChatSessionConfig lacks the field builds the turn as
    before: no keyword, no note. The person's coding model (the fast
    planner) is the one their settings name."""
    from tests._turns import built_turn

    if field:
        _chat_session_config_with_computer(monkeypatch)
    else:
        _chat_session_config_without_computer(monkeypatch)
    # anton's own computer tool: with the desktop tool (on by default, ENG-5836) the turn gets that one instead
    # (tests/test_voice_desktop.py).
    monkeypatch.setenv("COWORK_VOICE_ANTON_DESKTOP_TOOL", "false")
    get_app_settings.cache_clear()
    runtime_credential.set_computer_bridge(BRIDGE)
    async with built_turn(
        monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None, settings={"computer_control_enabled": True},
    ) as turn:
        config = turn.config
        suffix = config.system_prompt_context.suffix
        assert config.settings.coding_model == "c"
        if field:
            assert isinstance(config.computer, _AntonComputerConfig)
            assert config.computer.url == REGISTRATION["url"]
            assert config.computer.key.get_secret_value() == KEY
            assert "floating voice widget" in suffix and "`computer` tool" in suffix
            assert "one or two short sentences" in suffix
        else:
            assert not hasattr(config, "computer")
            assert "floating voice widget" not in suffix


async def test_a_built_turn_without_the_setting_gets_no_computer(monkeypatch, tmp_path):
    from tests._turns import built_turn

    _chat_session_config_with_computer(monkeypatch)
    runtime_credential.set_computer_bridge(BRIDGE)
    async with built_turn(monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None) as turn:
        assert turn.config.computer is None
        assert "floating voice widget" not in turn.config.system_prompt_context.suffix


# ── health ─────────────────────────────────────────────────────────────────


def test_health_lists_computer_control_only_with_an_anton_that_has_the_tool(monkeypatch):
    from cowork.api.v1.endpoints.health import health

    assert "computer_control" in health()["capabilities"]
    monkeypatch.setitem(sys.modules, "anton.core.computer", None)
    assert "computer_control" not in health()["capabilities"]


# ── voice's gate: the same checks, without anton's own tool ────────────────


@pytest.mark.parametrize(("enabled", "registered", "org_off", "usable"), [
    (True, True, False, True),
    (False, True, False, False),   # the setting off
    (True, False, False, False),   # no helper bridge registered
    (True, True, True, False),     # the organization turned it off
])
async def test_voice_operates_the_mac_only_through_the_whole_gate_on_an_anton_without_the_tool(
    monkeypatch, anton_lacks_computer, org_switch, enabled, registered, org_off, usable,
):
    """Voice steps run on the helper, not in anton, so an anton that predates
    the computer tool doesn't stop them; nothing else is skipped."""
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.db.scoped import LOCAL_SCOPE

    assert svc.computer_config_class() is None
    monkeypatch.setattr(voice_ep, "get_user_settings", lambda scope: _settings(computer_control_enabled=enabled))
    org_switch.off = org_off
    if registered:
        runtime_credential.set_computer_bridge(BRIDGE)
    try:
        assert await voice_ep._computer_usable(LOCAL_SCOPE, ZdrState.OFF) is usable
        assert await voice_ep._computer_usable(LOCAL_SCOPE, ZdrState.ON) is False
    finally:
        runtime_credential.clear_computer_bridge()


def test_the_ask_before_switches_reach_anton():
    """The person's switches go into anton's ComputerConfig, which its gate reads."""
    config = svc.desktop_computer_config(BRIDGE, user_settings=_settings(
        computer_ask_before_delete=False, computer_ask_before_buy=True, computer_ask_before_send=True,
    ))
    assert (config.ask_before_delete, config.ask_before_buy, config.ask_before_send) == (False, True, True)
    defaults = svc.desktop_computer_config(BRIDGE, user_settings=_settings())
    assert (defaults.ask_before_delete, defaults.ask_before_buy, defaults.ask_before_send) == (True, False, False)


def test_a_saved_ask_before_setting_reaches_antons_computer_config(client):
    """A switch saved in Settings is in the next turn's ComputerConfig: the
    turn reads the person's settings, and the config is built from them."""
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.scoped import LOCAL_SCOPE

    keys = ("computer_ask_before_delete", "computer_ask_before_buy", "computer_ask_before_send")
    try:
        for key, value in zip(keys, ("false", "true", "true")):
            assert client.put(f"/api/v1/settings/{key}", json={"value": value}).status_code == 200
        config = svc.desktop_computer_config(BRIDGE, user_settings=get_user_settings(LOCAL_SCOPE))
        assert (config.ask_before_delete, config.ask_before_buy, config.ask_before_send) == (False, True, True)
        assert client.put("/api/v1/settings/computer_ask_before_send", json={"value": "false"}).status_code == 200
        config = svc.desktop_computer_config(BRIDGE, user_settings=get_user_settings(LOCAL_SCOPE))
        assert config.ask_before_send is False
    finally:
        for key in keys:
            client.delete(f"/api/v1/settings/{key}")
    config = svc.desktop_computer_config(BRIDGE, user_settings=get_user_settings(LOCAL_SCOPE))
    assert (config.ask_before_delete, config.ask_before_buy, config.ask_before_send) == (True, False, False)


def test_an_anton_without_the_switches_gets_none(monkeypatch):
    class Older(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")
        url: str
        key: SecretStr
        version: int = 1

    _install_anton_computer(monkeypatch, Older)
    assert svc.desktop_computer_config(BRIDGE, user_settings=_settings(computer_ask_before_send=True)) is not None
