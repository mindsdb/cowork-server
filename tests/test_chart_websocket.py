"""The realtime WebSocket's chart switch and its Ingress."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parents[1] / "deployment" / "cowork-server"
TEMPLATE = CHART / "templates" / "ingress-websocket.yaml"


def _deployment(name: str) -> dict:
    return yaml.safe_load((CHART / name).read_text())["deployment"]


def test_the_base_turns_the_websocket_on_and_renders_the_switch():
    base = _deployment("values.yaml")
    assert base["websocketEnabled"] == "true"
    env = {entry["name"]: entry.get("value") for entry in base["globalEnvs"]}
    assert env["COWORK_WS_ENABLED"] == "{{ $.Values.websocketEnabled }}"


def test_prod_keeps_it_off_until_staging_proves_it():
    assert _deployment("values-prod.yaml")["websocketEnabled"] == "false"
    for name in ("values-dev.yaml", "values-staging.yaml"):
        assert "websocketEnabled" not in _deployment(name)
