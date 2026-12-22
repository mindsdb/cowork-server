"""The realtime WebSocket's chart switch and its Ingress."""
from __future__ import annotations

from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parents[1] / "deployment" / "cowork-server"


def _deployment(name: str) -> dict:
    return yaml.safe_load((CHART / name).read_text())["deployment"]


def test_the_cloud_keeps_the_websocket_off_until_its_ingress_exists():
    env = {entry["name"]: entry.get("value") for entry in _deployment("values.yaml")["globalEnvs"]}
    assert env["COWORK_WS_ENABLED"] == "false"
