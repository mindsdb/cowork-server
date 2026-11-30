"""The security switches the desktop app sets in the server's launch
environment (cowork.launch_switches).

The environment outranks every .env file, so a .env line for one of these
switches has no effect on the server the app starts. cowork.cli.main finds
each such line, the lifespan logs a warning naming its file and switch, and
GET /api/v1/security/events returns them. The hand-off refusals run in a
child process with the rest of the launch in tests/test_launch_handoff.py.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import httpx
import pytest
from fastapi import FastAPI

# Imported at module scope: cowork.server builds an app at import time.
import cowork.server as cowork_server
from cowork import app_secret, cli, launch_switches
from cowork.common.settings.app_settings import AppSettings, get_app_settings
from cowork.launch_switches import EnvLineIgnored, find_ignored_lines

TOKEN = "launch-switches-test-token"


def _env_file(*, folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def _found(*, lines: list[EnvLineIgnored]) -> list[tuple[str, str, str]]:
    return [(line.file, line.name, line.value) for line in lines]


class TestContract:
    def test_the_switches_the_desktop_sets(self):
        """The desktop app sets these four names in the server's launch
        environment. A name changed on one side alone leaves that switch to
        whatever a .env file says."""
        assert launch_switches.SECURITY_SWITCHES == (
            "COWORK_REQUIRE_AUTH",
            "COWORK_TENANCY_MODE",
            "COWORK_TRUST_IDENTITY_HEADERS",
            "COWORK_ALLOWED_ORIGINS",
        )


class TestFindIgnoredLines:
    def test_a_line_in_each_file_is_named_with_its_file(self, tmp_path):
        home = _env_file(folder=tmp_path / "home", text="KEEP=1\nCOWORK_REQUIRE_AUTH=false\n")
        work = _env_file(folder=tmp_path / "work", text="COWORK_REQUIRE_AUTH=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[home, work])

        assert _found(lines=lines) == [
            (str(home.resolve()), "COWORK_REQUIRE_AUTH", "false"),
            (str(work.resolve()), "COWORK_REQUIRE_AUTH", "false"),
        ]
        assert {line.kind for line in lines} == {"env_line_ignored"}
        assert all(line.at.utcoffset().total_seconds() == 0 for line in lines)

    def test_every_switch_is_checked(self, tmp_path):
        origins = '["https://elsewhere.example"]'
        env = _env_file(
            folder=tmp_path,
            text="COWORK_REQUIRE_AUTH=false\nCOWORK_TENANCY_MODE=org\n"
            f"COWORK_TRUST_IDENTITY_HEADERS=true\nCOWORK_ALLOWED_ORIGINS='{origins}'\n",
        )
        environ = {
            "COWORK_REQUIRE_AUTH": "true",
            "COWORK_TENANCY_MODE": "local",
            "COWORK_TRUST_IDENTITY_HEADERS": "false",
            "COWORK_ALLOWED_ORIGINS": '["http://localhost:5173"]',
        }

        lines = find_ignored_lines(environ=environ, files=[env])

        assert [(line.name, line.value) for line in lines] == [
            ("COWORK_REQUIRE_AUTH", "false"),
            ("COWORK_TENANCY_MODE", "org"),
            ("COWORK_TRUST_IDENTITY_HEADERS", "true"),
            ("COWORK_ALLOWED_ORIGINS", origins),
        ]

    def test_the_same_value_is_no_line(self, tmp_path):
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH= true \n")
        assert find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[env]) == []

    def test_a_switch_the_environment_leaves_unset_is_no_line(self, tmp_path):
        """The .env file decides that switch, as before."""
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH=false\n")
        assert find_ignored_lines(environ={"COWORK_TENANCY_MODE": "local"}, files=[env]) == []

    def test_a_name_that_is_no_switch_is_no_line(self, tmp_path):
        env = _env_file(folder=tmp_path, text="COWORK_AUTH_TOKEN=from-the-file\n")
        assert find_ignored_lines(environ={"COWORK_AUTH_TOKEN": "from-the-launch"}, files=[env]) == []

    def test_a_missing_file_or_a_folder_is_skipped(self, tmp_path):
        (tmp_path / "folder" / ".env").mkdir(parents=True)
        env = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=false\n")

        lines = find_ignored_lines(
            environ={"COWORK_REQUIRE_AUTH": "true"},
            files=[tmp_path / "missing" / ".env", tmp_path / "folder" / ".env", env],
        )

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    @pytest.mark.skipif(sys.platform == "win32", reason="makes a symbolic link, which Windows restricts")
    def test_a_link_loop_is_skipped(self, tmp_path):
        """Agent code can put a link loop where a .env file goes. Settings
        skip it, so the start must not stop over it here either."""
        (tmp_path / ".env").symlink_to(".env")
        env = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[tmp_path / ".env", env])

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    def test_a_file_named_twice_counts_once(self, tmp_path, monkeypatch):
        """The settings chain names the working folder's file as ".env", and
        load_dotenv's search can find the same file by its full path."""
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH=false\n")
        monkeypatch.chdir(tmp_path)

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[".env", str(env)])

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    def test_a_name_spelled_in_another_case_counts(self, tmp_path):
        """Settings match names in any case, so this line names the same switch."""
        env = _env_file(folder=tmp_path, text="cowork_require_auth=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[env])

        assert _found(lines=lines) == [(str(env.resolve()), "cowork_require_auth", "false")]


@dataclass
class Launch:
    home: Path
    work: Path
    run: mock.Mock


@pytest.fixture
def launch(monkeypatch, tmp_path, launch_environment_restored, nothing_held):
    """cowork.cli.main in this process, with uvicorn.run stubbed, COWORK_HOME
    and the working folder in tmp_path, and no hand-off.

    Settings fix their .env chain when cowork is imported, so the chain is set
    to the one an import under this COWORK_HOME builds. load_dotenv's search
    walks up from the cowork package here, so it finds the working folder's
    file instead, as it does for a server started with ``python -c``.
    """
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.delenv(app_secret.STDIN_FLAG, raising=False)
    monkeypatch.setitem(AppSettings.model_config, "env_file", [str(home / ".env"), ".env"])
    monkeypatch.setattr(cli, "find_dotenv", lambda: str(work / ".env") if (work / ".env").is_file() else "")
    run = mock.Mock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    get_app_settings.cache_clear()
    yield Launch(home=home, work=work, run=run)
    get_app_settings.cache_clear()


class _StoppedAfterTheStartWarnings(Exception):
    """Raised by the start step after the start's warnings, so the lifespan
    goes no further than that."""


async def _start_until_the_warnings(*, monkeypatch: pytest.MonkeyPatch, app: FastAPI) -> None:
    """Run the real lifespan up to the step after its start warnings."""

    def stop() -> None:
        raise _StoppedAfterTheStartWarnings

    monkeypatch.setattr(cowork_server, "run_dev_setup", lambda: None)
    monkeypatch.setattr(cowork_server, "consume_pending_credential_clear", lambda *args: None)
    monkeypatch.setattr(cowork_server, "_warm_agent_runtime", stop)
    with pytest.raises(_StoppedAfterTheStartWarnings):
        async with cowork_server.lifespan(app):
            pass


async def test_env_lines_for_a_launch_switch_are_ignored_logged_and_listed(
    launch, monkeypatch, caplog, owned_logger
):
    """COWORK_REQUIRE_AUTH=false in cowork-home's .env and in the working
    folder's, and true in the launch environment: the check stays on, the
    start logs one warning per line naming its file and switch, and the
    desktop's route lists both lines."""
    home_env = _env_file(folder=launch.home, text="COWORK_REQUIRE_AUTH=false\n")
    work_env = _env_file(folder=launch.work, text="COWORK_REQUIRE_AUTH=false\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_FORMAT", "json")
    owned = owned_logger("cowork.common.logger", level=logging.WARNING)
    expected = [
        (str(home_env.resolve()), "COWORK_REQUIRE_AUTH", "false"),
        (str(work_env.resolve()), "COWORK_REQUIRE_AUTH", "false"),
    ]

    cli.main()

    launch.run.assert_called_once()
    app = cowork_server.create_app()
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=app)

    warnings = [
        record for record in caplog.records
        if record.name == "cowork.common.logger"
        and record.levelno == logging.WARNING
        and getattr(record, "event", None) == "env_line_ignored"
    ]
    assert [(record.env_file, record.env_name, record.env_value) for record in warnings] == expected
    assert {record.getMessage() for record in warnings} == {
        "A .env line is ignored because the launch environment sets this security switch"
    }
    # The console line keeps only the fields structured_logging.EVENT_FIELDS
    # lists, so a field left out of them fails here.
    printed = [json.loads(line) for line in owned.output().splitlines()]
    assert [
        (line["log_level"], line["env_file"], line["env_name"], line["env_value"])
        for line in printed
        if line.get("event") == "env_line_ignored"
    ] == [("WARNING", *line) for line in expected]

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        assert (await client.get("/api/v1/conversations/")).status_code == 401
        authed = {"Authorization": f"Bearer {TOKEN}"}
        assert (await client.get("/api/v1/conversations/", headers=authed)).status_code == 200
        events = await client.get("/api/v1/security/events", headers=authed)

    assert events.status_code == 200, events.text
    body = events.json()
    assert [(event["kind"], event["file"], event["name"], event["value"]) for event in body["events"]] == [
        ("env_line_ignored", *line) for line in expected
    ]
    assert all(set(event) == {"kind", "file", "name", "value", "at"} for event in body["events"])


def test_a_lowercase_env_line_does_not_turn_a_launch_switch_off(launch, monkeypatch):
    """Settings match names in any case and keep the last spelling, which
    would be the one load_dotenv adds. The launch drops it, so the switch
    keeps the launch environment's value, and the line is named. A name the
    launch environment leaves unset still loads."""
    kept = "LAUNCH_SWITCHES_TEST_KEPT"
    work_env = _env_file(folder=launch.work, text=f"cowork_require_auth=false\n{kept}=1\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    try:
        cli.main()

        assert get_app_settings().require_auth is True
        assert "cowork_require_auth" not in os.environ
        assert os.environ.get(kept) == "1"
    finally:
        os.environ.pop(kept, None)
        os.environ.pop("cowork_require_auth", None)
    assert _found(lines=list(launch_switches.ignored_env_lines())) == [
        (str(work_env.resolve()), "cowork_require_auth", "false")
    ]


def test_a_terminal_start_reads_the_switch_from_env_as_before(launch, monkeypatch):
    """No hand-off and no switch in the environment: the .env file decides
    COWORK_REQUIRE_AUTH, the server starts, and nothing is ignored."""
    _env_file(folder=launch.home, text="COWORK_REQUIRE_AUTH=false\n")
    for name in launch_switches.SECURITY_SWITCHES:
        monkeypatch.delenv(name, raising=False)

    cli.main()

    launch.run.assert_called_once()
    assert get_app_settings().require_auth is False
    assert launch_switches.ignored_env_lines() == ()
