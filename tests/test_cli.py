from __future__ import annotations

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork import app_secret, cli

pytestmark = pytest.mark.usefixtures("launch_environment_restored")

_ROOT = Path(__file__).resolve().parents[1]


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


def test_the_start_trusts_the_system_root_store_before_it_reads_anything(monkeypatch, uvicorn_stubbed) -> None:
    """A packaged desktop drops the CA names it inherited, so its server
    reaches a network that inspects TLS through the operating system's root
    store alone. Every TLS context the start builds, from the settings read
    on, is truststore's."""
    import ssl

    import truststore
    from anton.config.settings import AntonSettings

    seen: list[type] = []

    def settings():
        seen.append(ssl.SSLContext)
        return SimpleNamespace(port=27966, host="127.0.0.1")

    monkeypatch.setattr(cli, "get_export_pdf_settings", lambda: seen.append(ssl.SSLContext))
    monkeypatch.setattr(cli, "find_dotenv", lambda: "")
    for settings_class in (cli.AppSettings, AntonSettings):
        monkeypatch.setitem(settings_class.model_config, "env_file", ())
    monkeypatch.setattr(cli, "get_app_settings", settings)

    cli.main()

    assert seen == [truststore.SSLContext, truststore.SSLContext]
    assert isinstance(ssl.create_default_context(), truststore.SSLContext)


def test_help_leaves_the_ssl_module_alone(monkeypatch, nothing_may_start, capsys) -> None:
    import ssl

    before = ssl.SSLContext
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert ssl.SSLContext is before


def test_a_server_that_never_started_exits_as_uvicorn_run_does(monkeypatch, uvicorn_stubbed) -> None:
    """A failed lifespan startup leaves Server.started False; uvicorn.run
    exits with STARTUP_FAILURE then, and so does cli.main."""
    monkeypatch.setattr(cli, "get_app_settings", lambda: SimpleNamespace(port=27966, host="127.0.0.1"))
    monkeypatch.setattr(cli.uvicorn.Server, "run", lambda self, sockets=None: None)

    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == 3


@pytest.fixture
def nothing_may_start(monkeypatch, uvicorn_stubbed):
    """A desktop-style launch (COWORK_APP_SECRET_STDIN=2) in which reading the
    hand-off, the settings or the PDF settings fails the test. Returns the
    uvicorn Configs cli.main built."""

    def never(*args, **kwargs):
        raise AssertionError("cowork-server started past its arguments")

    monkeypatch.setenv(app_secret.STDIN_FLAG, str(app_secret.HANDOFF_PROTOCOL))
    monkeypatch.setattr(app_secret, "read_handoff_from_stdin", never)
    monkeypatch.setattr(cli, "get_export_pdf_settings", never)
    monkeypatch.setattr(cli, "get_app_settings", never)
    return uvicorn_stubbed


class TestArguments:
    """cowork-server takes no arguments. --help and --version answer and
    exit before anything starts, and any other argument is refused: a flag
    that started a full server once migrated a real Cowork home."""

    def test_version_prints_the_package_version(self, nothing_may_start, capsys):
        with pytest.raises(SystemExit) as exited:
            cli.main(["--version"])
        assert exited.value.code == 0
        assert capsys.readouterr().out == f"cowork-server {version('cowork-server')}\n"
        assert nothing_may_start == []

    @pytest.mark.parametrize("flag", ["--help", "-h"])
    def test_help_prints_the_usage(self, nothing_may_start, capsys, flag):
        with pytest.raises(SystemExit) as exited:
            cli.main([flag])
        assert exited.value.code == 0
        out = capsys.readouterr().out
        assert out.startswith("usage: cowork-server [-h] [--version]")
        assert "COWORK_HOME" in out
        assert nothing_may_start == []

    @pytest.mark.parametrize("argv", [["--port", "1234"], ["serve"], ["--verison"]], ids=["option", "word", "typo"])
    def test_any_other_argument_is_refused(self, nothing_may_start, capsys, argv):
        with pytest.raises(SystemExit) as exited:
            cli.main(argv)
        assert exited.value.code == 2
        assert "cowork-server: error:" in capsys.readouterr().err
        assert nothing_may_start == []

    def test_no_argument_reads_sys_argv_as_the_console_script_does(self, nothing_may_start, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["cowork-server", "--version"])
        with pytest.raises(SystemExit) as exited:
            cli.main()
        assert exited.value.code == 0
        assert capsys.readouterr().out == f"cowork-server {version('cowork-server')}\n"

    @pytest.mark.parametrize("flag", ["--help", "--version"])
    def test_a_real_process_answers_without_waiting_for_a_hand_off(self, tmp_path, flag):
        """In a fresh process, as `cowork-server --help` runs. The hand-off
        flag is set and no line ever arrives, so a process that started would
        refuse after 10 s with a nonzero exit instead of answering."""
        home = tmp_path / "home"
        home.mkdir()
        env = {
            **{name: value for name, value in os.environ.items() if not name.startswith(("COWORK_", "MINDSHUB_"))},
            "PYTHONPATH": str(_ROOT),
            "HOME": str(tmp_path),
            "COWORK_HOME": str(home),
            "COWORK_DEV_HOME": str(tmp_path / "dev-home"),
            app_secret.STDIN_FLAG: str(app_secret.HANDOFF_PROTOCOL),
        }
        process = subprocess.Popen(
            [sys.executable, "-m", "cowork", flag],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=env, cwd=tmp_path,
        )
        try:
            out, err = process.communicate(timeout=60)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        assert process.returncode == 0, err
        assert out.startswith("usage: cowork-server" if flag == "--help" else "cowork-server ")
        assert list(home.iterdir()) == []
