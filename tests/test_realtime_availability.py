from __future__ import annotations

import pytest

from cowork import app_secret
from cowork.api.v1.endpoints.health import health
from cowork.common.settings.app_settings import get_app_settings
from cowork.realtime.availability import websocket_available


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(app_secret, "_launch_protocol", None)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def test_the_websocket_is_on_by_default_and_advertised():
    assert websocket_available() is True
    assert "websocket" in health()["capabilities"]


def test_the_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv("COWORK_WS_ENABLED", "false")
    get_app_settings.cache_clear()
    assert websocket_available() is False
    assert "websocket" not in health()["capabilities"]


def test_a_desktop_shell_without_the_hand_off_gets_no_websocket():
    """Without the hand-off WindowProof checks nothing, so a preview frame could mint a ticket."""
    app_secret.record_launch_protocol("1")
    assert app_secret.launched_without_handoff() is True
    assert websocket_available() is False


@pytest.mark.parametrize("value", [None, "", "2"])
def test_other_launches_keep_it(value):
    app_secret.record_launch_protocol(value)
    assert websocket_available() is True


def test_the_settings_have_the_spec_defaults():
    settings = get_app_settings()
    assert (settings.ws_max_lifetime_s, settings.ws_max_connections_per_user, settings.ws_ticket_ttl_s) == (3600, 16, 60)
