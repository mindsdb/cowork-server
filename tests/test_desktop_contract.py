"""Desktop sidecar spawn contract.

The Electron desktop app runs this server as a subprocess and talks to it
over an env-var contract (see cowork/src/main/server-process.ts in the
desktop repo): it picks a per-user port, passes it as COWORK_SERVER_PORT,
stamps the process with COWORK_SERVER_OWNER, points COWORK_HOME at the
build's data home (non-prod builds only; prod leaves it unset so the
server defaults to ~/.cowork), sets the four security switches
(cowork.launch_switches; serverSecuritySwitches in the desktop repo's
src/shared/server-launch.ts), and then polls /api/v1/health/ on the port
it chose.

These tests spawn the REAL server process with that exact env and assert
the contract end to end. Unit tests on AppSettings alone cannot catch a
broken spawn path: removing the COWORK_SERVER_PORT alias passed unit tests
while making every packaged desktop install health-check a port the server
never bound.
"""

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import time
import uuid

import httpx
import pytest
from sqlalchemy import create_engine

from cowork.common.settings.app_settings import get_app_settings
from test_migration_backup import BEFORE_NOTICES
from test_schema_migrations import _downgrade_to, _upgrade_to


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# The desktop spawns the sidecar from a clean login environment, not from
# whatever this pytest session has accumulated (conftest.py and other tests
# mutate os.environ). Passing only these OS plumbing vars through keeps the
# spawned server hermetic and the test immune to suite ordering.
_PASSTHROUGH_ENV = (
    "PATH",
    "HOME",
    "LANG",
    "TMPDIR",
    # Windows process plumbing.
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
)


def _security_switches(port: int) -> dict[str, str]:
    """The four switches the desktop app sets after the inherited variables,
    with the origins on the spawned port and the default renderer port."""
    origins = [f"http://{host}:{p}" for p in (port, 5173) for host in ("localhost", "127.0.0.1")]
    return {
        "COWORK_REQUIRE_AUTH": "true",
        "COWORK_TENANCY_MODE": "local",
        "COWORK_TRUST_IDENTITY_HEADERS": "false",
        "COWORK_ALLOWED_ORIGINS": json.dumps(origins),
    }


def _spawn_like_desktop(
    tmp_path, port: int, owner: str | None, port_var: str, proof_key: str | None = None,
    handoff_line: str | None = None, security_switches: bool = True,
) -> tuple[subprocess.Popen, "os.PathLike[str]"]:
    # Mirror the env block the desktop app builds before spawning the
    # sidecar. DATABASE_URI is pinned to a fresh SQLite file so the spawned
    # process cannot touch the shared test DB conftest.py points at.
    env = {k: os.environ[k] for k in _PASSTHROUGH_ENV if k in os.environ}
    env.update(
        {
            port_var: str(port),
            "COWORK_SERVER_HOST": "127.0.0.1",
            "COWORK_HOME": str(tmp_path / "home"),
            "DATABASE_URI": f"sqlite:///{tmp_path / 'contract.db'}",
            "PYTHONUNBUFFERED": "1",
        }
    )
    # Desktop builds before 2026-07-05 pass no owner, and builds before the
    # switches pass none of them.
    if owner is not None:
        env["COWORK_SERVER_OWNER"] = owner
    if security_switches:
        env.update(_security_switches(port))
    if proof_key is not None:
        env["COWORK_SERVER_HEALTH_PROOF_KEY"] = proof_key
    if handoff_line is not None:
        env["COWORK_APP_SECRET_STDIN"] = "2"
    # Server output goes to a file, not a PIPE: nobody drains a pipe while
    # we poll /health, so chatty startup logging could fill the pipe buffer
    # and block the child. The file doubles as failure diagnostics.
    log_path = tmp_path / "server.log"
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-c", "from cowork.cli import main; main()"],
            env=env,
            stdin=subprocess.PIPE if handoff_line is not None else None,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    if handoff_line is not None:
        # One line, then EOF, as the desktop app writes it.
        proc.stdin.write(handoff_line.encode())
        proc.stdin.close()
    return proc, log_path


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _read_log(log_path) -> str:
    try:
        return log_path.read_text(errors="replace")[-4000:]
    except OSError:
        return "<no server output captured>"


def _wait_for_health(proc: subprocess.Popen, port: int, log_path, deadline_s: float = 90.0) -> dict:
    url = f"http://127.0.0.1:{port}/api/v1/health/"
    deadline = time.monotonic() + deadline_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(
                f"server exited before becoming healthy (code {proc.returncode}):\n{_read_log(log_path)}"
            )
        try:
            response = httpx.get(url, timeout=2.0)
            if response.status_code == 200:
                return response.json()
        except httpx.HTTPError as err:
            last_error = err
        time.sleep(0.25)
    _stop(proc)
    pytest.fail(
        f"server never served /health on the desktop-assigned port {port} "
        f"within {deadline_s}s (last error: {last_error!r}). The desktop app "
        f"would report 'Server did not respond on /health'.\n{_read_log(log_path)}"
    )


# COWORK_SERVER_PORT is what every shipped desktop build passes; the
# COWORK_LISTEN_PORT case locks the newer name so neither alias can be
# dropped again without this suite failing.
@pytest.mark.parametrize("port_var", ["COWORK_SERVER_PORT", "COWORK_LISTEN_PORT"])
def test_desktop_spawn_contract(tmp_path, port_var):
    port = _free_port()
    owner = uuid.uuid4().hex
    proc, log_path = _spawn_like_desktop(tmp_path, port, owner, port_var)
    try:
        payload = _wait_for_health(proc, port, log_path)

        # The desktop adopts a server only when /health echoes the owner
        # token it stamped at spawn (server-process.ts adoption check).
        assert payload["status"] == "ok"
        assert payload["owner"] == owner

        # The About panel folds these into the unified version display.
        assert payload["server_version"]
        assert payload["anton_version"]
    finally:
        _stop(proc)


# Pre-token desktop builds still auto-update this server but never send the
# bearer token, so they must be served without it; owner-stamped builds send
# it and must be refused without it.
@pytest.mark.parametrize(("owner", "expected_status"), [(None, 200), ("owner-token", 401)])
def test_desktop_spawn_auth_without_token(tmp_path, owner, expected_status):
    port = _free_port()
    proc, log_path = _spawn_like_desktop(
        tmp_path, port, owner, "COWORK_SERVER_PORT", security_switches=owner is not None
    )
    try:
        _wait_for_health(proc, port, log_path)
        response = httpx.get(f"http://127.0.0.1:{port}/api/v1/settings/", timeout=5.0)
        assert response.status_code == expected_status
    finally:
        _stop(proc)


def test_desktop_spawn_health_proof_names_the_port_the_server_bound(tmp_path):
    """The app passes a proof key at spawn and a nonce on /health; the server
    answers the HMAC of the nonce and the port it is listening on, which a
    listener of another OS user on that port can't compute."""
    port = _free_port()
    key = secrets.token_hex(32)
    proc, log_path = _spawn_like_desktop(tmp_path, port, "owner-token", "COWORK_SERVER_PORT", proof_key=key)
    try:
        _wait_for_health(proc, port, log_path)
        nonce = secrets.token_hex(16)
        payload = httpx.get(f"http://127.0.0.1:{port}/api/v1/health/", params={"nonce": nonce}, timeout=5.0).json()

        expected = hmac.new(key.encode(), f"cowork-health-proof:{port}:{nonce}".encode(), hashlib.sha256).hexdigest()
        assert payload["proof"] == expected
        assert key not in repr(payload)
    finally:
        _stop(proc)


def test_desktop_spawn_with_the_launch_hand_off(tmp_path):
    """COWORK_APP_SECRET_STDIN=2: the token arrives on stdin, /health says so,
    the bearer check takes that token alone, and the copy an earlier launch
    mirrored into cowork-home's .env is gone."""
    port = _free_port()
    token, earlier = "cd" * 32, "0123456789abcdef" * 4
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(f"COWORK_AUTH_TOKEN={earlier}\n", encoding="utf-8")
    line = json.dumps({"app_secret": "ab" * 32, "auth_token": token, "window_proof": "ef" * 32}) + "\n"
    proc, log_path = _spawn_like_desktop(tmp_path, port, "owner-token", "COWORK_SERVER_PORT", handoff_line=line)
    try:
        payload = _wait_for_health(proc, port, log_path)
        assert payload["app_secret_protocol"] == 2

        url = f"http://127.0.0.1:{port}/api/v1/settings/"
        assert httpx.get(url, timeout=5.0).status_code == 401
        assert httpx.get(url, headers={"Authorization": f"Bearer {earlier}"}, timeout=5.0).status_code == 401
        assert httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=5.0).status_code == 200
        text = (home / ".env").read_text(encoding="utf-8")
        assert "COWORK_AUTH_TOKEN" not in text
        assert token not in text
    finally:
        _stop(proc)


def _move_database(uri: str, revision: str, *, move) -> None:
    """Upgrade or downgrade the contract database with *move*, outside any
    server, as an older or newer build left it."""
    engine = create_engine(uri)
    try:
        move(engine, uri, revision)
    finally:
        engine.dispose()
        get_app_settings.cache_clear()


def _start_like_desktop_until_healthy(tmp_path) -> str:
    """Spawn the server as the desktop app does, wait for /health, stop it,
    and return its output."""
    port = _free_port()
    proc, log_path = _spawn_like_desktop(tmp_path, port, "owner-token", "COWORK_SERVER_PORT")
    try:
        _wait_for_health(proc, port, log_path)
    finally:
        _stop(proc)
    return _read_log(log_path)


def _revisions(database) -> list[tuple[str]]:
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return connection.execute("SELECT version_num FROM alembic_version").fetchall()


def test_desktop_spawn_backs_up_a_database_it_migrates(tmp_path, monkeypatch):
    """The desktop app renames <db>.pre-migration back over the database after
    a start that took it fails (src/main/migration-backup.ts in the desktop
    repo), so the name is part of the spawn contract. A start that migrates an
    older database leaves the copy there, at the revision it migrated from.

    The desktop app judges a copy fresh by its identity (inode, size and mtime
    in ns, read with lstat) recorded before the spawn, not by any clock. So a
    second migrating start must leave a copy with a new inode, which the
    server's write to a temp file and rename over the backup name gives."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = f"sqlite:///{tmp_path / 'contract.db'}"
    backup = tmp_path / "contract.db.pre-migration"
    _move_database(uri, BEFORE_NOTICES, move=_upgrade_to)

    log = _start_like_desktop_until_healthy(tmp_path)

    assert backup.is_file(), log
    assert _revisions(backup) == [(BEFORE_NOTICES,)]
    first = os.lstat(backup)

    _move_database(uri, BEFORE_NOTICES, move=_downgrade_to)
    log = _start_like_desktop_until_healthy(tmp_path)

    second = os.lstat(backup)
    assert second.st_ino != first.st_ino, log
    assert _revisions(backup) == [(BEFORE_NOTICES,)]


def test_desktop_spawn_ignores_env_lines_for_the_security_switches(tmp_path):
    """Agent code can write cowork-home's .env. A line there for each of the
    four switches changes nothing for the server the app starts: it serves,
    keeps the bearer check on, and lists one event per line."""
    port = _free_port()
    token = "cd" * 32
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(
        "COWORK_REQUIRE_AUTH=false\nCOWORK_TENANCY_MODE=org\nCOWORK_TRUST_IDENTITY_HEADERS=true\n"
        "COWORK_ALLOWED_ORIGINS='[\"https://example.com\"]'\n",
        encoding="utf-8",
    )
    line = json.dumps({"app_secret": "ab" * 32, "auth_token": token, "window_proof": "ef" * 32}) + "\n"
    proc, log_path = _spawn_like_desktop(tmp_path, port, "owner-token", "COWORK_SERVER_PORT", handoff_line=line)
    try:
        _wait_for_health(proc, port, log_path)
        base = f"http://127.0.0.1:{port}/api/v1"
        assert httpx.get(f"{base}/conversations/", timeout=5.0).status_code == 401
        events = httpx.get(f"{base}/security/events", headers={"Authorization": f"Bearer {token}"}, timeout=5.0)
        assert events.status_code == 200, events.text
        assert [event["name"] for event in events.json()["events"]] == [
            "COWORK_REQUIRE_AUTH",
            "COWORK_TENANCY_MODE",
            "COWORK_TRUST_IDENTITY_HEADERS",
            "COWORK_ALLOWED_ORIGINS",
        ]
    finally:
        _stop(proc)
