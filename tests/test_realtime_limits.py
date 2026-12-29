"""The WebSocket limits every way of starting cowork-server passes to uvicorn."""
from __future__ import annotations

import json
from pathlib import Path

import uvicorn
from uvicorn.config import WS_PROTOCOLS
from uvicorn.importer import import_from_string

from cowork.realtime import limits

ROOT = Path(__file__).resolve().parents[1]


def _image_command() -> list[str]:
    line = next(line for line in (ROOT / "Dockerfile").read_text().splitlines() if line.startswith("CMD ["))
    return json.loads(line.removeprefix("CMD "))


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_the_image_starts_uvicorn_with_the_same_websocket_limits_as_the_cli():
    command = _image_command()
    assert _flag(command, "--ws") == limits.WS_IMPLEMENTATION
    assert float(_flag(command, "--ws-ping-interval")) == limits.WS_PING_INTERVAL_S
    assert float(_flag(command, "--ws-ping-timeout")) == limits.WS_PING_TIMEOUT_S
    assert int(_flag(command, "--ws-max-size")) == limits.WS_MAX_MESSAGE_BYTES


def test_the_cli_options_build_a_uvicorn_config():
    config = uvicorn.Config("cowork.server:app", **limits.uvicorn_ws_options())
    assert (config.ws, config.ws_max_size) == (limits.WS_IMPLEMENTATION, 1024 * 1024)
    assert (config.ws_ping_interval, config.ws_ping_timeout) == (20.0, 20.0)


def test_the_websocket_implementation_is_installed():
    """uvicorn answers an upgrade as plain HTTP when its WebSocket library is missing."""
    assert issubclass(import_from_string(limits.WS_IMPLEMENTATION), import_from_string(WS_PROTOCOLS["websockets-sansio"]))
