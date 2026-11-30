from __future__ import annotations

from types import SimpleNamespace

import pytest

from cowork import cli

pytestmark = pytest.mark.usefixtures("launch_environment_restored")


def test_server_shutdown_is_bounded(monkeypatch: pytest.MonkeyPatch, uvicorn_stubbed) -> None:
    # An open event stream must not keep a terminated sidecar alive forever.
    monkeypatch.setattr(cli, "get_app_settings", lambda: SimpleNamespace(port=27966, host="127.0.0.1"))

    cli.main()

    [config] = uvicorn_stubbed
    assert config.timeout_graceful_shutdown == cli.SHUTDOWN_GRACE_SECONDS
    assert 0 < cli.SHUTDOWN_GRACE_SECONDS <= 10
    assert config.host == "127.0.0.1"
    assert config.port == 27966
    assert (config.app, config.reload, config.workers) == ("cowork.server:app", False, 1)


def test_a_server_that_never_started_exits_as_uvicorn_run_does(monkeypatch, uvicorn_stubbed) -> None:
    """A failed lifespan startup leaves Server.started False; uvicorn.run
    exits with STARTUP_FAILURE then, and so does cli.main."""
    monkeypatch.setattr(cli, "get_app_settings", lambda: SimpleNamespace(port=27966, host="127.0.0.1"))
    monkeypatch.setattr(cli.uvicorn.Server, "run", lambda self, sockets=None: None)

    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == 3
