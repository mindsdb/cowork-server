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
from sqlmodel import SQLModel

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.data_store_refusal import UPGRADE_UNSTAMPED_STORE_ENV, DataStoreRefusal, refusal_line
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
    handoff_line: str | None = None, hold_stdin: bool = False, settings: dict[str, str] | None = None,
    security_switches: bool = True,
) -> tuple[subprocess.Popen, "os.PathLike[str]"]:
    # Mirror the env block the desktop app builds before spawning the
    # sidecar. DATABASE_URI is pinned to a fresh SQLite file so the spawned
    # process cannot touch the shared test DB conftest.py points at, and HOME
    # to a fresh folder, so nothing the server or anton reads or writes under
    # the home folder is the developer's own.
    env = {k: os.environ[k] for k in _PASSTHROUGH_ENV if k in os.environ}
    env.update(
        {
            port_var: str(port),
            "COWORK_SERVER_HOST": "127.0.0.1",
            "COWORK_HOME": str(tmp_path / "home"),
            "HOME": str(tmp_path / "user-home"),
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
    # A test's own settings come last, so a mode it names wins over the switches.
    if settings:
        env.update(settings)
    if proof_key is not None:
        env["COWORK_SERVER_HEALTH_PROOF_KEY"] = proof_key
    if handoff_line is not None:
        env["COWORK_APP_SECRET_STDIN"] = "2"
    # Server output goes to a file, not a PIPE: nobody drains a pipe while
    # we poll /health, so chatty startup logging could fill the pipe buffer
    # and block the child. The file doubles as failure diagnostics.
    log_path = tmp_path / "server.log"
    # A working folder of its own: cowork.cli.main loads the .env file
    # find_dotenv finds walking up from it, and settings read its .env, so a
    # file in the checkout, or in a folder above the test's, would otherwise
    # join the test. PYTHONPATH keeps the import on this checkout's cowork.
    # The empty .env stops find_dotenv's walk up at the working folder.
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    (work / ".env").touch(exist_ok=True)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-c", "from cowork.cli import main; main()"],
            env=env,
            cwd=work,
            # Without a hand-off, stdin is the null device, as for a server
            # started by a supervisor.
            stdin=subprocess.PIPE if handoff_line is not None else subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    if handoff_line is not None:
        proc.stdin.write(handoff_line.encode())
        if hold_stdin:
            # The line, then stdin stays open until the caller closes it, as
            # a desktop that sends "stdin_held_open": true does.
            proc.stdin.flush()
        else:
            # One line, then EOF, as a desktop without that key writes it.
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


def _keeps_answering(proc: subprocess.Popen, port: int, log_path, *, seconds: float) -> None:
    """The server stays up and answers /health for ``seconds``."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"server exited (code {proc.returncode}):\n{_read_log(log_path)}"
        assert httpx.get(f"http://127.0.0.1:{port}/api/v1/health/", timeout=2.0).status_code == 200
        time.sleep(0.5)


def _signed(secret: str, message: str) -> str:
    """What the desktop expects for ``message`` from the server it handed ``secret``."""
    return hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()


def _logged_events(log_path) -> list[str]:
    events = []
    for line in log_path.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and "event" in record:
            events.append(record["event"])
    return events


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
    secret = "ab" * 32
    line = json.dumps({"app_secret": secret, "auth_token": token, "window_proof": "ef" * 32}) + "\n"
    proc, log_path = _spawn_like_desktop(tmp_path, port, "owner-token", "COWORK_SERVER_PORT", handoff_line=line)
    try:
        payload = _wait_for_health(proc, port, log_path)
        assert payload["app_secret_protocol"] == 2
        assert "stdin-watch" in payload["capabilities"]

        # A desktop launch with the hand-off also runs the preview listener on
        # its own port; an unknown path there is a 404 under the strict CSP.
        preview_port = payload["preview_port"]
        assert isinstance(preview_port, int) and preview_port != port
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            nothing = client.get(f"http://127.0.0.1:{preview_port}/nothing", headers={"Sec-Fetch-Site": "none"})
        assert nothing.status_code == 404
        assert nothing.headers["content-security-policy"] == "sandbox"

        # The proof names the process that answered, which is the one the
        # desktop spawned, so the desktop can require that it alone listens.
        challenge = secrets.token_hex(32)
        proved = httpx.get(
            f"http://127.0.0.1:{port}/api/v1/health/", headers={"X-Cowork-App-Challenge": challenge}, timeout=5.0
        ).json()
        assert proved["app_secret_proof"] == _signed(secret, challenge)
        assert proved["server_pid"] == proc.pid
        assert proved["app_secret_pid_proof"] == _signed(secret, f"{challenge}:{proc.pid}")

        url = f"http://127.0.0.1:{port}/api/v1/settings/"
        assert httpx.get(url, timeout=5.0).status_code == 401
        assert httpx.get(url, headers={"Authorization": f"Bearer {earlier}"}, timeout=5.0).status_code == 401
        assert httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=5.0).status_code == 200
        text = (home / ".env").read_text(encoding="utf-8")
        assert "COWORK_AUTH_TOKEN" not in text
        assert token not in text
        # This desktop closed stdin after the line and sent no
        # "stdin_held_open", so nothing reads the closed pipe as its exit.
        _keeps_answering(proc, port, log_path, seconds=2)
    finally:
        _stop(proc)


def test_the_server_exits_within_5_s_of_the_desktop_closing_stdin(tmp_path):
    """With "stdin_held_open": true the desktop holds stdin open for the
    server's life, so its end means the desktop quit or crashed without
    stopping the server. The server then stops within 5 s, even while an
    event stream is open."""
    port = _free_port()
    token = "cd" * 32
    line = json.dumps(
        {"app_secret": "ab" * 32, "auth_token": token, "window_proof": "ef" * 32, "stdin_held_open": True}
    ) + "\n"
    # No owner, as the desktop that holds stdin open stamps none.
    proc, log_path = _spawn_like_desktop(
        tmp_path, port, None, "COWORK_SERVER_PORT", handoff_line=line, hold_stdin=True,
    )
    try:
        _wait_for_health(proc, port, log_path)
        # Held open while the pipe closes, as the window's event streams are.
        with httpx.stream(
            "GET",
            f"http://127.0.0.1:{port}/api/v1/docs/events",
            params={"conversation_id": str(uuid.uuid4())},
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(5.0, read=None),
        ) as stream:
            assert stream.status_code == 200
            proc.stdin.close()
            closed_at = time.monotonic()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pytest.fail(f"server still running 15 s after stdin closed:\n{_read_log(log_path)}")
            took = time.monotonic() - closed_at
        assert took < 5, f"server took {took:.1f} s to exit after stdin closed:\n{_read_log(log_path)}"
        # Its own shutdown finished before the forced exit's deadline.
        assert proc.returncode == 0, _read_log(log_path)
        assert "desktop_stdin_closed" in _logged_events(log_path)
        assert "desktop_stdin_closed_forced_exit" not in _logged_events(log_path)
    finally:
        _stop(proc)


def _single_tenant_settings() -> dict[str, str]:
    """Single-tenant mode, as the self-hosted VM runs it. The server refuses
    that mode without Landlock (cowork.code_sandbox.check_startup), so the
    case runs only on a kernel that has it, and fails rather than skips on a
    Linux CI runner (_landlock_required)."""
    from anton.core.backends.sandbox import MIN_LANDLOCK_ABI

    from cowork import code_sandbox
    from tests.test_code_sandbox import _landlock_required

    abi = code_sandbox._probe_abi()
    if abi < MIN_LANDLOCK_ABI:
        if _landlock_required():
            pytest.fail(f"this runner must have Landlock ABI {MIN_LANDLOCK_ABI} or later, and it reports ABI {abi}")
        pytest.skip("single-tenant mode needs Landlock, and this kernel has none")
    return {
        "COWORK_TRUST_IDENTITY_HEADERS": "true",
        "COWORK_REQUIRE_AUTH": "true",
        "COWORK_AUTH_TOKEN": secrets.token_hex(32),
        "COWORK_CODE_SANDBOX": "landlock",
    }


@pytest.mark.parametrize("mode", ["local", "single-tenant", "org"])
def test_a_server_started_without_the_flag_ignores_stdin(tmp_path, mode):
    """No COWORK_APP_SECRET_STDIN, as from a terminal or a supervisor, and
    stdin at the null device: its immediate end stops nothing, in every
    tenancy the server runs in."""
    if mode == "single-tenant":
        settings = _single_tenant_settings()
    elif mode == "org":
        # Org mode keeps its pod-local state in the system temp folder unless told otherwise.
        settings = {"COWORK_TENANCY_MODE": "org", "COWORK_POD_SCRATCH_DIR": str(tmp_path / "pod")}
    else:
        settings = {}
    port = _free_port()
    # Not a desktop launch, so without the desktop's security switches: org
    # tenancy refuses the COWORK_REQUIRE_AUTH they set.
    proc, log_path = _spawn_like_desktop(
        tmp_path, port, None, "COWORK_SERVER_PORT", settings=settings, security_switches=False,
    )
    try:
        payload = _wait_for_health(proc, port, log_path)
        assert payload["org_mode"] is (mode == "org")
        _keeps_answering(proc, port, log_path, seconds=3)
        assert "desktop_stdin_closed" not in _logged_events(log_path)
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


def _dump(database) -> list[str]:
    """Every table, index and row of *database*, as SQL."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return list(connection.iterdump())


def _model_built_database(tmp_path) -> "os.PathLike[str]":
    """The contract database with tables made straight from the models and no
    migration stamp, as a ``create_all`` leaves it. The session's
    ``db_schema`` fixture has imported every model module."""
    database = tmp_path / "contract.db"
    engine = create_engine(f"sqlite:///{database}")
    try:
        SQLModel.metadata.create_all(engine)
    finally:
        engine.dispose()
    return database


def test_desktop_spawn_refuses_an_unstamped_database_with_a_line_that_names_why(tmp_path):
    """The desktop app shows the last ``cowork-server: `` line of a start that
    exits, and reads the code in its brackets (src/shared/server-launch.ts in
    the desktop repo). The start changes no table or row and writes no stamp
    and no backup. The file's bytes still differ afterwards, since the app's
    own connection sets the journal mode in the header before the migration
    runs; tests/test_data_store_refusal.py pins that the migration itself
    leaves every byte."""
    database = _model_built_database(tmp_path)
    before = _dump(database)
    port = _free_port()

    proc, log_path = _spawn_like_desktop(tmp_path, port, "owner-token", "COWORK_SERVER_PORT")
    try:
        exit_code = proc.wait(timeout=90)
    finally:
        _stop(proc)

    log = _read_log(log_path)
    refusals = [line for line in log_path.read_text(errors="replace").splitlines() if line.startswith("cowork-server: ")]
    assert refusals == [refusal_line(refusal=DataStoreRefusal.UNSTAMPED)], log
    assert exit_code == 3, log
    assert _dump(database) == before
    assert not (tmp_path / "contract.db.pre-migration").exists()


def test_desktop_spawn_updates_an_unstamped_database_when_the_launch_asks(tmp_path):
    """The desktop app sets the setting in the launch environment for the one
    start a person asks for. The server moves ``COWORK_*`` names out of its
    environment before it reads settings, and still reads this one."""
    database = _model_built_database(tmp_path)
    port = _free_port()

    proc, log_path = _spawn_like_desktop(
        tmp_path, port, "owner-token", "COWORK_SERVER_PORT", settings={UPGRADE_UNSTAMPED_STORE_ENV: "true"},
    )
    try:
        _wait_for_health(proc, port, log_path)
    finally:
        _stop(proc)

    assert len(_revisions(database)) == 1, _read_log(log_path)
    assert (tmp_path / "contract.db.pre-migration").is_file()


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
