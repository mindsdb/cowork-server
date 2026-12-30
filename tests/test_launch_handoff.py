"""The desktop app's launch hand-off (cowork.app_secret, COWORK_APP_SECRET_STDIN=2).

The app writes one stdin line carrying the app secret, the window's bearer
token and the window proof. A server started with value 2 reads it whatever
its settings say about tenancy, takes its bearer token from it alone, and
refuses to start when the line is missing, late, malformed or incomplete.
Value 1 and no value behave as before (tests/test_app_held_mcp_secrets.py).

Every secret here is a fixed fake hex value.
"""
from __future__ import annotations

import io
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.api.v1.router import api_router
from cowork.auth_middleware import _read_token
from cowork.common import launch_environment
from cowork.common.settings.app_settings import get_app_settings
from tests._launch_handoff import GOOD, PROOF, SECRET, TOKEN

OLD_ENV_TOKEN = "0123456789abcdef" * 2
PROCESS_ENV_TOKEN = "89" * 32


def _line(payload) -> str:
    return json.dumps(payload) + "\n"


def test_private_connector_handoff_is_used_only_by_settings(nothing_held, monkeypatch):
    from cowork.common.settings.app_settings import OAuthSettings

    monkeypatch.delenv("GITHUB_CLIENT_SECRET", raising=False)
    value = "synthetic-oauth-credential"
    payload = {**GOOD, "connector_secrets": {"GITHUB_CLIENT_SECRET": value}}
    handoff = app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(payload)))
    assert OAuthSettings(_env_file=None).github_client_secret == value
    assert "GITHUB_CLIENT_SECRET" not in os.environ
    assert value not in repr(handoff)
    assert value not in handoff.model_dump_json()
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "lower-priority")
    assert OAuthSettings(_env_file=None).github_client_secret == value


def test_unknown_connector_names_are_dropped_so_a_newer_desktop_still_starts(nothing_held):
    payload = {**GOOD, "connector_secrets": {
        "NEWER_CONNECTOR_CLIENT_SECRET": "synthetic-newer", "GITHUB_CLIENT_SECRET": "synthetic-known",
    }}
    handoff = app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(payload)))
    assert {name: value.get_secret_value() for name, value in handoff.connector_secrets.items()} == {
        "GITHUB_CLIENT_SECRET": "synthetic-known",
    }


def test_malformed_connector_secrets_are_refused_without_echoing_input(nothing_held):
    payload = {**GOOD, "connector_secrets": {"GITHUB_CLIENT_SECRET": ["synthetic-private-value"]}}
    with pytest.raises(app_secret.LaunchHandoffError) as refused:
        app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(payload)))
    assert "synthetic-private" not in str(refused.value)


class TestContract:
    def test_the_names_the_desktop_mirrors(self):
        assert app_secret.STDIN_FLAG == "COWORK_APP_SECRET_STDIN"
        assert app_secret.WINDOW_PROOF_HEADER == "X-Cowork-Window-Proof"
        assert app_secret.SECRET_PROTOCOL == 1
        assert app_secret.HANDOFF_PROTOCOL == 2
        # The desktop finds the server's refusal line in its output by this
        # prefix, and shows the line.
        assert app_secret.SERVER_REFUSAL_PREFIX == "cowork-server: "

    def test_the_hand_off_keys_the_desktop_writes(self):
        """The desktop builds the hand-off line with these keys, in
        launchStdinLine (src/shared/server-launch.ts) and in
        scripts/start-server.mjs. A key renamed on one side stops every
        desktop launch with "has no <key>", or, for stdin_held_open, leaves
        the server running after the desktop is gone."""
        assert set(app_secret.LaunchHandoff.model_fields) == {
            "app_secret", "auth_token", "window_proof", "stdin_held_open", "minds_api_origin", "connector_secrets",
        }


class TestRead:
    @pytest.mark.parametrize(("supplied", "expected"), [
        ("https://API.Example:443/", "https://api.example"),
        ("http://[::1]:8047", "http://[::1]:8047"),
        ("https://api-pr-42.dev.mindshub.ai", "https://api-pr-42.dev.mindshub.ai"),
    ])
    def test_launch_holds_the_normalized_minds_origin(self, nothing_held, supplied, expected):
        line = _line({**GOOD, "minds_api_origin": supplied})
        app_secret.read_handoff_from_stdin(stream=io.StringIO(line))
        assert app_secret.desktop_minds_api_origin() == expected

    @pytest.mark.parametrize("value", [
        None, "", "api.example", "ftp://api.example", "https://me@api.example",
        "https://api.example/v1", "https://api.example?", "https://api.example/#",
        "https://api.example:65536", "https://api.example\\bad", "https://[::",
    ])
    def test_malformed_supplied_origin_refuses_the_handoff(self, nothing_held, value):
        line = _line({**GOOD, "minds_api_origin": value})
        with pytest.raises(app_secret.LaunchHandoffError, match="has an invalid minds_api_origin$"):
            app_secret.read_handoff_from_stdin(stream=io.StringIO(line))
        assert app_secret.held_handoff() is None

    def test_old_handoff_remembers_the_channel_at_launch(self, nothing_held, monkeypatch):
        assert app_secret.desktop_minds_api_origin() is None
        monkeypatch.setenv("ENV", "staging")
        app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(GOOD)))
        monkeypatch.setenv("ENV", "dev")
        assert app_secret.desktop_minds_api_origin() == "https://api.staging.mindshub.ai"

    def test_a_good_line_is_held(self, nothing_held):
        handoff = app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(GOOD)))

        assert app_secret.held_handoff() == handoff
        assert (handoff.app_secret, handoff.auth_token, handoff.window_proof) == (SECRET, TOKEN, PROOF)
        # The hand-off's app secret is the one every app-secret route checks.
        assert app_secret.get_app_secret() == SECRET
        assert app_secret.held_protocol() == app_secret.HANDOFF_PROTOCOL
        assert not {SECRET, TOKEN, PROOF} & set(os.environ.values())

    def test_its_repr_names_no_secret(self, nothing_held):
        handoff = app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(GOOD)))
        assert not any(value in repr(handoff) for value in (SECRET, TOKEN, PROOF))

    def test_stdin_held_open_is_read(self, nothing_held):
        line = _line({**GOOD, "stdin_held_open": True})
        assert app_secret.read_handoff_from_stdin(stream=io.StringIO(line)).stdin_held_open is True

    def test_stdin_held_open_defaults_to_false(self, nothing_held):
        """A desktop that writes the line and closes stdin leaves the key out."""
        assert app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(GOOD))).stdin_held_open is False

    @pytest.mark.parametrize("value", ["true", 1, 0, None, [True]], ids=["string", "one", "zero", "null", "list"])
    def test_a_stdin_held_open_that_is_not_a_boolean_is_refused(self, nothing_held, value):
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(stream=io.StringIO(_line({**GOOD, "stdin_held_open": value})))
        assert str(refused.value) == "the launch hand-off on stdin has an invalid stdin_held_open"
        assert app_secret.held_handoff() is None

    def test_an_extra_key_is_ignored(self, nothing_held):
        line = _line({**GOOD, "hooks_token": "12" * 32, "future": {"nested": [1, 2]}})
        assert app_secret.read_handoff_from_stdin(stream=io.StringIO(line)).auth_token == TOKEN

    @pytest.mark.parametrize("key", ["app_secret", "auth_token", "window_proof"])
    def test_a_missing_key_is_named(self, nothing_held, key):
        payload = {name: value for name, value in GOOD.items() if name != key}
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(stream=io.StringIO(_line(payload)))
        assert str(refused.value) == f"the launch hand-off on stdin has no {key}"
        assert app_secret.held_handoff() is None
        assert app_secret.get_app_secret() is None

    @pytest.mark.parametrize(
        "value",
        ["", "ab" * 15, "ab" * 65, "AB" * 32, "zz" * 32, 1234, None, ["ab" * 32]],
        ids=["empty", "short", "long", "uppercase", "not-hex", "number", "null", "list"],
    )
    @pytest.mark.parametrize("key", ["app_secret", "auth_token", "window_proof"])
    def test_an_invalid_value_is_named_without_its_value(self, nothing_held, key, value):
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(stream=io.StringIO(_line({**GOOD, key: value})))
        assert str(refused.value) == f"the launch hand-off on stdin has an invalid {key}"
        assert app_secret.held_handoff() is None
        assert app_secret.get_app_secret() is None

    @pytest.mark.parametrize(
        ("line", "message"),
        [
            ("{not json\n", "the launch hand-off on stdin is not valid JSON"),
            ('{"app_secret": "' + SECRET + '"\n', "the launch hand-off on stdin is not valid JSON"),
            ("[1]\n", "the launch hand-off on stdin is not a JSON object"),
            ("null\n", "the launch hand-off on stdin is not a JSON object"),
            ("", "the launch hand-off on stdin is empty"),
            ("\n", "the launch hand-off on stdin is empty"),
        ],
        ids=["malformed", "truncated", "array", "null", "eof", "blank"],
    )
    def test_a_malformed_or_empty_line_is_refused(self, nothing_held, line, message):
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(stream=io.StringIO(line))
        assert str(refused.value) == message
        assert SECRET not in str(refused.value)
        assert app_secret.held_handoff() is None

    @pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
    def test_bytes_that_are_not_utf8_are_named(self, nothing_held, errors):
        """stdin decodes strictly under a UTF-8 locale and with surrogateescape
        under the C locale; either way the refusal names the encoding."""
        raw = ('{"app_secret": "' + SECRET + '", "note": "').encode() + b"\xff\xfe" + b'"}\n'
        stream = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors=errors)
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(stream=stream)
        assert str(refused.value) == "the launch hand-off on stdin is not valid UTF-8"
        assert app_secret.held_handoff() is None

    def test_no_stdin_is_named_at_once(self, nothing_held, monkeypatch):
        """A parent that starts the server with fd 0 closed leaves sys.stdin
        None: the refusal says so without waiting out the timeout."""
        monkeypatch.setattr(sys, "stdin", None)
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(timeout=30)
        assert str(refused.value) == "no launch hand-off can arrive: the server has no stdin"
        assert app_secret.held_handoff() is None
        # The app secret alone is optional: without stdin the server runs in legacy mode.
        assert app_secret.read_from_stdin(timeout=30) is False
        assert app_secret.get_app_secret() is None

    @pytest.mark.parametrize(
        "line",
        [
            "a" * app_secret._MAX_LINE,
            _line({**GOOD, "padding": "b" * app_secret._MAX_LINE}),
        ],
        ids=["bound-without-newline", "past-the-bound"],
    )
    def test_a_line_at_the_bound_is_named_too_long(self, nothing_held, line):
        with pytest.raises(app_secret.LaunchHandoffError) as refused:
            app_secret.read_handoff_from_stdin(stream=io.StringIO(line))
        assert str(refused.value) == f"the launch hand-off on stdin is {app_secret._MAX_LINE} characters or longer"
        assert app_secret.held_handoff() is None

    def test_a_line_just_under_the_bound_is_read(self, nothing_held):
        padded = _line({**GOOD, "padding": ""})
        line = _line({**GOOD, "padding": "b" * (app_secret._MAX_LINE - len(padded))})
        assert len(line) == app_secret._MAX_LINE
        assert app_secret.read_handoff_from_stdin(stream=io.StringIO(line)).auth_token == TOKEN

    def test_a_parent_that_never_writes_is_refused_after_the_timeout(self, nothing_held):
        read_end, write_end = os.pipe()
        never_written = os.fdopen(read_end)
        try:
            with pytest.raises(app_secret.LaunchHandoffError) as refused:
                app_secret.read_handoff_from_stdin(stream=never_written, timeout=0.2)
        finally:
            # EOF ends the reader thread still blocked on the pipe.
            os.close(write_end)
            never_written.close()
        assert str(refused.value) == "no launch hand-off arrived on stdin within 0.2 s"
        assert app_secret.held_handoff() is None


class _FailingAfterTheLine(io.StringIO):
    """A pipe whose read fails after it delivered the hand-off line."""

    def readline(self, size=-1):
        line = super().readline(size)
        if not line:
            raise OSError("read failed")
        return line


def _closed_records(caplog) -> list[logging.LogRecord]:
    return [
        record for record in caplog.records
        if record.name == "cowork.app_secret" and record.levelno == logging.WARNING
        and getattr(record, "event", None) == "desktop_stdin_closed"
    ]


class TestWatch:
    """watch_pipe: with "stdin_held_open": true the end of the desktop's
    pipe stops the server; without it nothing watches the pipe."""

    def _read_from_pipe(self, payload) -> tuple[int, object]:
        read_end, write_end = os.pipe()
        reader = os.fdopen(read_end, "r", encoding="utf-8")
        # The hand-off and a later line in one write: the watcher reads the
        # second line through the reader the hand-off was read with.
        os.write(write_end, (_line(payload) + "a later line\n").encode())
        app_secret.read_handoff_from_stdin(stream=reader, timeout=5)
        return write_end, reader

    def test_the_end_of_the_pipe_calls_on_closed(self, nothing_held, monkeypatch, caplog):
        monkeypatch.setattr(app_secret, "_pipe", None)
        write_end, reader = self._read_from_pipe({**GOOD, "stdin_held_open": True})
        closed = threading.Event()
        watcher = None
        try:
            with caplog.at_level(logging.WARNING, logger="cowork.app_secret"):
                watcher = app_secret.watch_pipe(on_closed=closed.set)
                assert watcher is not None and watcher.daemon
                # A line on the open pipe is no reason to stop.
                assert not closed.wait(0.3)
                os.close(write_end)
                write_end = None
                assert closed.wait(5)
                watcher.join(5)
        finally:
            if write_end is not None:
                os.close(write_end)
            if watcher is not None:
                watcher.join(5)
            reader.close()
        [record] = _closed_records(caplog)
        assert record.getMessage() == "The desktop app closed the server's stdin; shutting down"
        assert record.reason == "eof"

    def test_a_failed_read_counts_as_closed(self, nothing_held, monkeypatch, caplog):
        monkeypatch.setattr(app_secret, "_pipe", None)
        app_secret.read_handoff_from_stdin(stream=_FailingAfterTheLine(_line({**GOOD, "stdin_held_open": True})))
        closed = threading.Event()
        with caplog.at_level(logging.WARNING, logger="cowork.app_secret"):
            watcher = app_secret.watch_pipe(on_closed=closed.set)
            assert closed.wait(5)
            watcher.join(5)
        [record] = _closed_records(caplog)
        assert record.reason == "read_error"

    @pytest.mark.parametrize("payload", [GOOD, {**GOOD, "stdin_held_open": False}], ids=["no-key", "false"])
    def test_without_the_key_nothing_watches(self, nothing_held, monkeypatch, payload):
        """A desktop that closes stdin after the line must not stop the server."""
        monkeypatch.setattr(app_secret, "_pipe", None)
        write_end, reader = self._read_from_pipe(payload)
        closed = threading.Event()
        watcher = app_secret.watch_pipe(on_closed=closed.set)
        # Closed before any assertion, so a watcher that did start reaches
        # the end of the pipe and lets go of the reader.
        os.close(write_end)
        try:
            assert watcher is None
            assert not closed.wait(0.3)
        finally:
            if watcher is not None:
                watcher.join(5)
            reader.close()

    def test_without_a_hand_off_nothing_watches(self, nothing_held):
        closed = threading.Event()
        assert app_secret.watch_pipe(on_closed=closed.set) is None
        assert not closed.is_set()


class TestWindowProof:
    def test_only_the_held_proof_matches(self, handoff_held):
        assert app_secret.window_proof_matches(given=PROOF)
        assert not app_secret.window_proof_matches(given="12" * 32)
        assert not app_secret.window_proof_matches(given=PROOF[:-2])
        assert not app_secret.window_proof_matches(given="")
        assert not app_secret.window_proof_matches(given=None)
        # Neither of the hand-off's other secrets stands in for the proof.
        assert not app_secret.window_proof_matches(given=SECRET)
        assert not app_secret.window_proof_matches(given=TOKEN)

    def test_nothing_matches_without_a_hand_off(self, monkeypatch):
        monkeypatch.setattr(app_secret, "_handoff", None)
        monkeypatch.setattr(app_secret, "_secret", SECRET)
        assert not app_secret.window_proof_matches(given=PROOF)


def _health_client() -> TestClient:
    app = FastAPI()
    app.include_router(api_router)
    return TestClient(app, base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))


class TestHealth:
    def test_reports_protocol_2_while_the_hand_off_is_held(self, sharepoint_stores, handoff_held):
        body = _health_client().get("/api/v1/health/").json()
        assert body["app_secret_protocol"] == app_secret.HANDOFF_PROTOCOL
        assert not any(value in json.dumps(body) for value in (SECRET, TOKEN, PROOF))

    def test_reports_protocol_1_for_the_app_secret_alone(self, sharepoint_stores, monkeypatch):
        monkeypatch.setattr(app_secret, "_handoff", None)
        monkeypatch.setattr(app_secret, "_secret", SECRET)
        assert _health_client().get("/api/v1/health/").json()["app_secret_protocol"] == 1

    def test_omits_the_field_without_either(self, sharepoint_stores, nothing_held):
        assert "app_secret_protocol" not in _health_client().get("/api/v1/health/").json()


@pytest.fixture
def local_home(monkeypatch, tmp_path):
    """A desktop-like local start whose cowork-home .env still holds the token
    an earlier launch mirrored there."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(f"KEEP_ME=1\nCOWORK_AUTH_TOKEN={OLD_ENV_TOKEN}\n", encoding="utf-8")
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    monkeypatch.delenv("COWORK_AUTH_TOKEN", raising=False)
    # Settings fixes its .env chain at import, to the worker's home. Read no
    # .env, or a token another test left there outranks this home's.
    from cowork.common.settings.app_settings import AppSettings

    monkeypatch.setitem(AppSettings.model_config, "env_file", ())
    get_app_settings.cache_clear()
    yield home
    get_app_settings.cache_clear()


class TestCreateApp:
    @pytest.mark.parametrize("require_auth", ["true", "false"])
    def test_a_held_hand_off_is_the_only_token(self, local_home, handoff_held, monkeypatch, require_auth):
        """With the hand-off the bearer check is on whatever the settings say,
        and nothing generates, mirrors or reads the .env token. A
        COWORK_AUTH_TOKEN in the process environment, live or captured at
        launch, is no token either."""
        from cowork import server

        monkeypatch.setenv("COWORK_REQUIRE_AUTH", require_auth)
        monkeypatch.setenv("COWORK_AUTH_TOKEN", PROCESS_ENV_TOKEN)
        monkeypatch.setattr(
            launch_environment, "_captured", MappingProxyType({"COWORK_AUTH_TOKEN": PROCESS_ENV_TOKEN})
        )
        get_app_settings.cache_clear()
        removed: list[Path] = []
        real_remove = server.remove_auth_token

        def remove(env_path):
            removed.append(env_path)
            return real_remove(env_path)

        def never(*args, **kwargs):
            raise AssertionError("a held hand-off must not generate or mirror a token")

        monkeypatch.setattr(server, "remove_auth_token", remove)
        monkeypatch.setattr(server, "ensure_auth_token", never)
        monkeypatch.setattr(server, "sync_auth_token", never)

        # No `with`: skipping the lifespan skips boot migrations, which would
        # collide with the schema conftest already created.
        client = TestClient(server.create_app())
        try:
            assert client.get("/api/v1/conversations/").status_code == 401
            old = client.get("/api/v1/conversations/", headers={"Authorization": f"Bearer {OLD_ENV_TOKEN}"})
            assert old.status_code == 401
            from_process = client.get(
                "/api/v1/conversations/", headers={"Authorization": f"Bearer {PROCESS_ENV_TOKEN}"}
            )
            assert from_process.status_code == 401
            authed = client.get("/api/v1/conversations/", headers={"Authorization": f"Bearer {TOKEN}"})
            assert authed.status_code == 200
            # The token is the boundary, so a DNS alias for this machine gets no Host check.
            alias = client.get(
                "/api/v1/conversations/",
                headers={"Authorization": f"Bearer {TOKEN}", "host": "my-desktop.lan.example:26866"},
            )
            assert alias.status_code == 200
        finally:
            client.close()

        assert removed == [local_home / ".env"]
        text = (local_home / ".env").read_text(encoding="utf-8")
        assert "COWORK_AUTH_TOKEN" not in text
        assert "KEEP_ME=1" in text
        assert TOKEN not in text

    def test_without_a_hand_off_the_env_token_is_mirrored_as_before(self, local_home, nothing_held, monkeypatch):
        from cowork import server

        monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
        get_app_settings.cache_clear()
        calls: list[str] = []
        real_ensure, real_sync = server.ensure_auth_token, server.sync_auth_token
        monkeypatch.setattr(server, "ensure_auth_token", lambda path: calls.append("ensure") or real_ensure(path))
        monkeypatch.setattr(
            server, "sync_auth_token", lambda path, token: calls.append("sync") or real_sync(path, token)
        )

        client = TestClient(server.create_app())
        try:
            authed = client.get("/api/v1/conversations/", headers={"Authorization": f"Bearer {OLD_ENV_TOKEN}"})
            assert authed.status_code == 200
        finally:
            client.close()
        # ensure_auth_token finds the earlier copy, so nothing new is generated.
        assert calls == ["ensure", "sync"]
        assert _read_token(local_home / ".env") == OLD_ENV_TOKEN

    def test_org_tenancy_with_a_hand_off_refuses_to_start(self, local_home, handoff_held, monkeypatch):
        from cowork import server

        monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
        monkeypatch.setenv("COWORK_REQUIRE_AUTH", "false")
        get_app_settings.cache_clear()
        with pytest.raises(RuntimeError, match="nor is the desktop app's launch hand-off"):
            server.create_app()


_CLI = """
import functools, json, os, sys
import uvicorn
def run(self, sockets=None):
    self.started = True
    print("UVICORN_STARTED")
uvicorn.Server.run = run
from cowork import app_secret, cli, launch_switches
app_secret.read_handoff_from_stdin = functools.partial(app_secret.read_handoff_from_stdin, timeout=1.0)
cli.main()
handoff = app_secret.held_handoff()
print("HELD" + json.dumps({
    "protocol": app_secret.held_protocol(),
    "auth_token": handoff.auth_token if handoff else None,
    "app_secret": app_secret.get_app_secret(),
}))
print("IGNORED" + json.dumps([[line.file, line.name, line.value] for line in launch_switches.ignored_env_lines()]))
"""


_ROOT = Path(__file__).resolve().parents[1]


def _cli_env(tmp_path: Path, flag: str | None) -> dict[str, str]:
    # Without COWORK_REQUIRE_AUTH, which conftest turns off for the tests in
    # this process: a hand-off start whose environment turns it off refuses
    # to start, and the desktop app never does.
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in (app_secret.STDIN_FLAG, "COWORK_REQUIRE_AUTH")
    }
    # The child runs in tmp_path, so without this it imports whatever cowork
    # the interpreter finds, which in a shared virtualenv is another checkout.
    env["PYTHONPATH"] = str(_ROOT)
    env["COWORK_HOME"] = str(tmp_path / "home")
    if flag is not None:
        env[app_secret.STDIN_FLAG] = flag
    return env


def _printed(*, stdout: str, prefix: str) -> Any:
    line = next(line for line in stdout.splitlines() if line.startswith(prefix))
    return json.loads(line[len(prefix):])


def _held(stdout: str) -> dict:
    return _printed(stdout=stdout, prefix="HELD")


class TestCli:
    """cowork.cli.main in a child process with uvicorn stubbed out, so the
    real startup order (flag, hand-off, .env, settings, scrub) is what runs."""

    def _run(
        self, tmp_path: Path, flag: str | None, stdin: str, *, launched_with: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        (tmp_path / "home").mkdir(exist_ok=True)
        return subprocess.run(
            [sys.executable, "-c", _CLI],
            input=stdin, capture_output=True, text=True,
            env={**_cli_env(tmp_path, flag), **(launched_with or {})}, cwd=tmp_path, timeout=60, check=False,
        )

    def test_value_2_holds_the_hand_off(self, tmp_path):
        result = self._run(tmp_path, "2", _line(GOOD))
        assert result.returncode == 0, result.stderr
        assert "UVICORN_STARTED" in result.stdout
        assert _held(result.stdout) == {"protocol": 2, "auth_token": TOKEN, "app_secret": SECRET}

    def test_value_2_under_org_tenancy_exits_with_one_line_the_desktop_shows(self, tmp_path):
        """The .env file can name org tenancy, so the hand-off is read first
        and the start then stops with one line that carries the refusal
        prefix, which the desktop shows in place of its generic exit message."""
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / ".env").write_text("COWORK_TENANCY_MODE=org\n", encoding="utf-8")
        result = self._run(tmp_path, "2", _line(GOOD))
        assert result.returncode != 0
        assert "UVICORN_STARTED" not in result.stdout
        assert result.stderr.strip().splitlines() == [
            f"{app_secret.SERVER_REFUSAL_PREFIX}the desktop app's launch hand-off needs local tenancy, "
            "and the settings name org tenancy (COWORK_TENANCY_MODE)"
        ]

    @pytest.mark.parametrize("name", ["COWORK_REQUIRE_AUTH", "cowork_require_auth"])
    def test_value_2_with_auth_off_in_the_launch_environment_exits_with_one_line(self, tmp_path, name):
        """The desktop app sets COWORK_REQUIRE_AUTH=true in the launch
        environment, so a hand-off start whose environment turns it off
        stops with one line the desktop shows. Settings fold names with
        str.lower(), so another spelling of the name counts too."""
        result = self._run(tmp_path, "2", _line(GOOD), launched_with={name: "false"})
        assert result.returncode != 0
        assert "UVICORN_STARTED" not in result.stdout
        assert result.stderr.strip().splitlines() == [
            f"{app_secret.SERVER_REFUSAL_PREFIX}the desktop app's launch hand-off needs bearer auth on, "
            "and the launch environment turns it off (COWORK_REQUIRE_AUTH)"
        ]

    def test_value_2_with_auth_off_only_in_the_env_file_starts(self, tmp_path):
        """Agent code can write cowork-home's .env, so a line there does not
        stop the start: with the hand-off the bearer check is on whatever the
        settings say (TestCreateApp)."""
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / ".env").write_text("COWORK_REQUIRE_AUTH=false\n", encoding="utf-8")
        result = self._run(tmp_path, "2", _line(GOOD))
        assert result.returncode == 0, result.stderr
        assert "UVICORN_STARTED" in result.stdout
        assert _held(result.stdout)["protocol"] == 2
        assert _printed(stdout=result.stdout, prefix="IGNORED") == []

    def test_value_2_names_each_env_line_the_launch_environment_overrides(self, tmp_path):
        """COWORK_REQUIRE_AUTH=false in cowork-home's .env and in the working
        folder's, which settings and load_dotenv both read, and true in the
        launch environment: the server starts and holds one line per file."""
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / ".env").write_text("COWORK_REQUIRE_AUTH=false\n", encoding="utf-8")
        (tmp_path / ".env").write_text("COWORK_REQUIRE_AUTH=false\n", encoding="utf-8")
        result = self._run(tmp_path, "2", _line(GOOD), launched_with={"COWORK_REQUIRE_AUTH": "true"})
        assert result.returncode == 0, result.stderr
        assert "UVICORN_STARTED" in result.stdout
        assert _printed(stdout=result.stdout, prefix="IGNORED") == [
            [str((tmp_path / "home" / ".env").resolve()), "COWORK_REQUIRE_AUTH", "false"],
            [str((tmp_path / ".env").resolve()), "COWORK_REQUIRE_AUTH", "false"],
        ]

    @pytest.mark.parametrize(
        ("stdin", "message"),
        [
            (_line({"app_secret": SECRET, "auth_token": TOKEN}), "the launch hand-off on stdin has no window_proof"),
            (_line({**GOOD, "auth_token": "XYZ"}), "the launch hand-off on stdin has an invalid auth_token"),
            ("{not json\n", "the launch hand-off on stdin is not valid JSON"),
            ("", "the launch hand-off on stdin is empty"),
        ],
        ids=["missing-key", "invalid-value", "malformed", "empty"],
    )
    def test_value_2_exits_with_one_line_naming_the_problem(self, tmp_path, stdin, message):
        # A token an earlier launch mirrored into .env is no fallback.
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / ".env").write_text(f"COWORK_AUTH_TOKEN={OLD_ENV_TOKEN}\n", encoding="utf-8")
        result = self._run(tmp_path, "2", stdin)
        assert result.returncode != 0
        assert "UVICORN_STARTED" not in result.stdout
        assert result.stderr.strip().splitlines() == [f"{app_secret.SERVER_REFUSAL_PREFIX}{message}"]

    def test_value_2_exits_when_the_line_never_arrives(self, tmp_path):
        (tmp_path / "home").mkdir()
        process = subprocess.Popen(
            [sys.executable, "-c", _CLI],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=_cli_env(tmp_path, "2"), cwd=tmp_path,
        )
        try:
            returncode = process.wait(timeout=60)
        finally:
            process.stdin.close()
        stdout, stderr = process.stdout.read(), process.stderr.read()
        process.stdout.close()
        process.stderr.close()
        assert returncode != 0
        assert "UVICORN_STARTED" not in stdout
        assert stderr.strip().splitlines() == [
            f"{app_secret.SERVER_REFUSAL_PREFIX}no launch hand-off arrived on stdin within 1 s"
        ]

    @pytest.mark.skipif(sys.platform == "win32", reason="closes fd 0 in the child, which Windows can't do")
    def test_value_2_exits_with_one_line_when_stdin_is_closed(self, tmp_path):
        (tmp_path / "home").mkdir()
        result = subprocess.run(
            [sys.executable, "-c", _CLI],
            capture_output=True, text=True, env=_cli_env(tmp_path, "2"), cwd=tmp_path, timeout=60,
            check=False, preexec_fn=lambda: os.close(0),
        )
        assert result.returncode != 0
        assert "UVICORN_STARTED" not in result.stdout
        assert result.stderr.strip().splitlines() == [
            f"{app_secret.SERVER_REFUSAL_PREFIX}no launch hand-off can arrive: the server has no stdin"
        ]

    def test_value_1_holds_the_app_secret_alone(self, tmp_path):
        result = self._run(tmp_path, "1", _line(GOOD))
        assert result.returncode == 0, result.stderr
        assert _held(result.stdout) == {"protocol": 1, "auth_token": None, "app_secret": SECRET}

    def test_no_value_reads_nothing(self, tmp_path):
        result = self._run(tmp_path, None, _line(GOOD))
        assert result.returncode == 0, result.stderr
        assert _held(result.stdout) == {"protocol": None, "auth_token": None, "app_secret": None}


def _stdout_lines(stream) -> queue.Queue[str]:
    """The lines a child prints, as they arrive; "" once its output ends."""
    lines: queue.Queue[str] = queue.Queue()

    def pump() -> None:
        for line in stream:
            lines.put(line)
        lines.put("")

    threading.Thread(target=pump, daemon=True).start()
    return lines


def _wait_for(lines: queue.Queue[str], prefix: str, *, timeout: float = 60.0) -> str:
    deadline = time.monotonic() + timeout
    while True:
        line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
        if not line:
            raise AssertionError(f"the child's output ended before a line starting {prefix!r}")
        if line.startswith(prefix):
            return line[len(prefix):].rstrip("\n")


_MOVE = """
import json, os, subprocess, sys
from cowork import app_secret
app_secret.read_handoff_from_stdin(timeout=10)
pipe = app_secret._pipe
next_line = pipe.readline()
child = subprocess.Popen(
    [sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"], stdout=subprocess.PIPE, text=True,
)
print("SPAWNED", flush=True)
child_read = child.communicate(timeout=30)[0].strip()
print("RESULT" + json.dumps({
    "fd0_is_null": os.path.samestat(os.fstat(0), os.stat(os.devnull)),
    "pipe_inheritable": os.get_inheritable(pipe.fileno()),
    "next_line": next_line,
    "child_read": child_read,
    "later_line": pipe.readline(),
}), flush=True)
"""


class TestStdinMove:
    """The hand-off read in a real process: the desktop's pipe leaves
    descriptor 0, and a process the server starts reads the null device."""

    def test_a_child_reads_the_null_device_and_never_the_desktops_pipe(self, tmp_path):
        process = subprocess.Popen(
            [sys.executable, "-c", _MOVE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=_cli_env(tmp_path, None), cwd=tmp_path,
        )
        lines = _stdout_lines(process.stdout)
        try:
            # The hand-off and the next line in one write: the next line must
            # not be lost in the read-ahead of the reader the hand-off used.
            process.stdin.write(_line(GOOD) + "next\n")
            process.stdin.flush()
            _wait_for(lines, "SPAWNED")
            # Written once the child runs: a child holding the pipe as its
            # stdin would read this line, and the server would not.
            process.stdin.write("later\n")
            process.stdin.close()
            result = json.loads(_wait_for(lines, "RESULT"))
            assert process.wait(timeout=30) == 0, process.stderr.read()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stderr.close()
        assert result == {
            "fd0_is_null": True,
            "pipe_inheritable": False,
            "next_line": "next\n",
            "child_read": "''",
            "later_line": "later\n",
        }


_WATCH = """
import atexit, json, subprocess, sys, time
import uvicorn
from cowork import app_secret, cli
# This script's own arguments: cowork-server takes none.
startup, shutdown = sys.argv[1:]
del sys.argv[1:]
cli.STDIN_CLOSED_EXIT_SECONDS = 1.0
atexit.register(lambda: print("EXIT_HANDLERS_RAN", flush=True))
watchers = []
real_watch_pipe = app_secret.watch_pipe
def watch_pipe(**kwargs):
    watchers.append(real_watch_pipe(**kwargs))
    return watchers[-1]
app_secret.watch_pipe = watch_pipe
def wait_for_should_exit(server):
    # Only a failing test waits this long.
    deadline = time.monotonic() + 30
    while not server.should_exit and time.monotonic() < deadline:
        time.sleep(0.02)
def run(self, sockets=None):
    if startup == "slow":
        print("STARTING", flush=True)
        # A startup step that the pipe closes during, such as a migration,
        # and that runs on past the forced exit's deadline.
        wait_for_should_exit(self)
        time.sleep(cli.STDIN_CLOSED_EXIT_SECONDS + 1)
        print("STARTUP_DONE", flush=True)
    self.started = True
    serving = {"watching": watchers != [None]}
    if shutdown == "hang":
        # As an artifact backend runs: in a session of its own.
        serving["child"] = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60) # cowork-watch-test-child"], start_new_session=True,
        ).pid
    print("SERVING" + json.dumps(serving), flush=True)
    if serving["watching"]:
        wait_for_should_exit(self)
    else:
        # Nothing else reads the pipe, so its end here shows the close arrived.
        app_secret._pipe.read()
    print("STOPPED" + json.dumps({
        "should_exit": self.should_exit, "drain": self.config.timeout_graceful_shutdown,
    }), flush=True)
    if shutdown == "hang":
        time.sleep(60)
uvicorn.Server.run = run
cli.main()
print("RETURNED", flush=True)
"""
#: The command line of the child _WATCH starts in its "hang" mode.
_SLEEPER = "import time; time.sleep(60) # cowork-watch-test-child"


def _logged_events(stderr: str) -> list[str]:
    events = []
    for line in stderr.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and "event" in record:
            events.append(record["event"])
    return events


def _gone(pid: int, *, timeout: float) -> bool:
    """Whether process ``pid`` ended within ``timeout``; an ended process
    its new parent has not reaped yet counts."""
    import psutil

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def _kill_the_sleeper(pid: int) -> None:
    """Kill the child _WATCH started, if it still runs; a pid the system has
    since given to another process is left alone."""
    import psutil

    try:
        process = psutil.Process(pid)
        if _SLEEPER in process.cmdline():
            process.kill()
    except psutil.Error:
        pass


class TestCliWatch:
    """cowork.cli.main wires the pipe's end to the server's stop: in a child
    process whose Server.run stands in for uvicorn's, watching should_exit.
    The child says when it serves and whether anything watches the pipe, so
    each step waits on what the child printed, never on a timing window."""

    def _start(
        self, tmp_path: Path, *, line: str, shutdown: str, startup: str = "fast"
    ) -> tuple[subprocess.Popen[str], queue.Queue[str]]:
        (tmp_path / "home").mkdir(exist_ok=True)
        process = subprocess.Popen(
            [sys.executable, "-c", _WATCH, startup, shutdown],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=_cli_env(tmp_path, "2"), cwd=tmp_path,
        )
        process.stdin.write(line)
        process.stdin.flush()
        return process, _stdout_lines(process.stdout)

    def _finish(self, process: subprocess.Popen[str], *, timeout: float) -> tuple[int, str]:
        try:
            returncode = process.wait(timeout=timeout)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        stderr = process.stderr.read()
        process.stderr.close()
        return returncode, stderr

    def test_the_pipes_end_stops_the_server(self, tmp_path):
        process, lines = self._start(tmp_path, line=_line({**GOOD, "stdin_held_open": True}), shutdown="return")
        assert json.loads(_wait_for(lines, "SERVING")) == {"watching": True}
        process.stdin.close()
        stopped = json.loads(_wait_for(lines, "STOPPED", timeout=10))
        returncode, stderr = self._finish(process, timeout=10)
        after = []
        while line := lines.get(timeout=10):
            after.append(line.rstrip("\n"))
        # The process ends in cli.main, after the exit handlers and without
        # the interpreter's teardown, so main never returns to the script.
        assert after == ["EXIT_HANDLERS_RAN"]
        assert stopped == {"should_exit": True, "drain": 1}
        assert returncode == 0, stderr
        assert _logged_events(stderr) == ["desktop_stdin_closed"]

    def test_without_the_key_the_pipes_end_stops_nothing(self, tmp_path):
        """Nothing watches the pipe, so nothing can stop the server at its
        end; the child reads the pipe to its end itself, which shows the
        close arrived before it reports."""
        process, lines = self._start(tmp_path, line=_line(GOOD), shutdown="return")
        assert json.loads(_wait_for(lines, "SERVING")) == {"watching": False}
        process.stdin.close()
        stopped = json.loads(_wait_for(lines, "STOPPED", timeout=10))
        _wait_for(lines, "RETURNED", timeout=10)
        returncode, stderr = self._finish(process, timeout=10)
        assert stopped == {"should_exit": False, "drain": 5}
        assert returncode == 0, stderr
        assert "desktop_stdin_closed" not in _logged_events(stderr)

    def test_a_shutdown_that_overruns_ends_the_process_and_its_children(self, tmp_path):
        """The forced exit skips the lifespan's shutdown of launched backends,
        so it stops the server's child processes first, one in a session of
        its own included."""
        process, lines = self._start(tmp_path, line=_line({**GOOD, "stdin_held_open": True}), shutdown="hang")
        child = json.loads(_wait_for(lines, "SERVING"))["child"]
        try:
            process.stdin.close()
            closed_at = time.monotonic()
            _wait_for(lines, "STOPPED", timeout=10)
            returncode, stderr = self._finish(process, timeout=10)
            # STDIN_CLOSED_EXIT_SECONDS is 1 s in this child.
            assert time.monotonic() - closed_at < 5
            assert returncode == 1
            assert _logged_events(stderr) == ["desktop_stdin_closed", "desktop_stdin_closed_forced_exit"]
            assert _gone(child, timeout=5)
        finally:
            _kill_the_sleeper(child)

    @pytest.mark.parametrize(
        ("shutdown", "returncode", "events"),
        [
            ("return", 0, ["desktop_stdin_closed"]),
            ("hang", 1, ["desktop_stdin_closed", "desktop_stdin_closed_forced_exit"]),
        ],
    )
    def test_a_pipe_that_closes_during_startup_lets_startup_finish(self, tmp_path, shutdown, returncode, events):
        """A migration cut in half can leave a database the next start
        refuses. So the forced exit's deadline counts from the end of
        startup, and the startup step outlasts it here and still finishes.
        A shutdown that overruns after it still ends the process."""
        process, lines = self._start(
            tmp_path, line=_line({**GOOD, "stdin_held_open": True}), startup="slow", shutdown=shutdown
        )
        _wait_for(lines, "STARTING")
        process.stdin.close()
        _wait_for(lines, "STARTUP_DONE", timeout=10)
        child = json.loads(_wait_for(lines, "SERVING", timeout=10)).get("child")
        try:
            stopped = json.loads(_wait_for(lines, "STOPPED", timeout=10))
            code, stderr = self._finish(process, timeout=10)
            assert stopped == {"should_exit": True, "drain": 1}
            assert code == returncode, stderr
            assert _logged_events(stderr) == events
        finally:
            if child is not None:
                _kill_the_sleeper(child)
