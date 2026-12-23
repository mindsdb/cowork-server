"""The OAuth state file holds a connector's client secret, so on the desktop only
its user can read it.

On the desktop OAuthStateStore writes the file through dir_atomic_write, which
renames a new 0600 file over the name, so a link or a second name planted there
is replaced, never written through. The file's own folder, when missing, is
created 0700; folders above it take the default mode. A folder that already
exists keeps its mode, since it can be a home folder the user chose. A file
another account owns, or a link, reads as empty. A managed server, in org mode
or self-hosted, reads and writes the file as before: through a link, whoever
owns it, in place, with the umask's mode for a new file.

Each change reads the whole file and writes it back, so a read that fails for
any reason but a missing file raises rather than reading as empty, and one
lock serializes the changes in the process. A file that isn't UTF-8 JSON
holding an object, or holds an entry that isn't one, reads as corrupt, and the
next save replaces it. Each save drops the outcomes older than their lifetime,
and a failed save logs its errno before the start answers 500.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import stat
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.services.connectors.oauth import state as state_module
from cowork.services.connectors.oauth.state import OAuthStateStore
from tests._private_folders import report_entries_as_another_accounts, windows_grants

STATE_LOGGER = "cowork.services.connectors.oauth.state"

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX file modes and links only")


@pytest.fixture(autouse=True)
def _common_umask():
    # Under the common 022 umask a plain write leaves the file readable by
    # every account. A runner with a stricter umask would hide that.
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.fixture
def desktop(monkeypatch):
    """The desktop: the launcher asks for private folders, in local tenancy."""
    monkeypatch.setenv("COWORK_PRIVATE_PROJECT_DIRS", "true")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "false")
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    get_app_settings.cache_clear()
    assert get_app_settings().protect_desktop_project_dirs
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def managed(monkeypatch):
    """A managed server, in org mode, that keeps its operator's files as they are."""
    monkeypatch.delenv("COWORK_PRIVATE_PROJECT_DIRS", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    assert not get_app_settings().protect_desktop_project_dirs
    yield
    get_app_settings.cache_clear()


@pytest.fixture(params=["desktop", "managed"])
def launcher(request) -> str:
    request.getfixturevalue(request.param)
    return request.param


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def _start_sign_in(store: OAuthStateStore) -> None:
    store.set_pending(
        "google",
        state="state-1",
        verifier="verifier-1",
        redirect_uri="http://127.0.0.1:26866/api/v1/connectors/oauth/callback",
        started_at="2026-01-01T00:00:00+00:00",
        client_id="client-id",
        client_secret="client-secret",
    )


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_fresh_save_is_private(tmp_path):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))

    _start_sign_in(store)

    assert _mode(path) == 0o600
    assert store.get_pending("google")["clientSecret"] == "client-secret"


@posix_only
@pytest.mark.usefixtures("desktop")
def test_an_existing_world_readable_file_ends_private_after_a_save(tmp_path):
    path = tmp_path / "oauth_state.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o644)
    store = OAuthStateStore(str(path))

    _start_sign_in(store)

    assert _mode(path) == 0o600
    assert store.get_pending("google")["clientSecret"] == "client-secret"


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_link_at_the_name_is_replaced_not_written_through(tmp_path):
    # A save that wrote through the name and then tightened it would put the
    # secret into the link's target and leave the name a link.
    outside = tmp_path / "outside.json"
    outside.write_text("outside", encoding="utf-8")
    outside.chmod(0o644)
    home = tmp_path / "home"
    home.mkdir()
    path = home / "oauth_state.json"
    path.symlink_to(outside)

    _start_sign_in(OAuthStateStore(str(path)))

    assert outside.read_text(encoding="utf-8") == "outside"
    assert _mode(outside) == 0o644
    assert stat.S_ISREG(path.lstat().st_mode)
    assert _mode(path) == 0o600
    assert "client-secret" in path.read_text(encoding="utf-8")


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("planted", ["another-accounts-file", "link-to-another-accounts-file"])
def test_a_state_file_that_isnt_the_users_own_reads_as_empty_and_the_next_save_replaces_it(
    tmp_path, monkeypatch, caplog, planted
):
    # An older build left the home open where the umask allowed it. A
    # planted pending sign-in would hand the callback another account's
    # client, verifier and redirect, and a save would carry its entries over.
    planted_state = {
        "github": {"pending": {"state": "planted", "verifier": "planted", "clientId": "planted-client"}},
        "_outcomes": {"planted": {"status": "pending", "_ts": datetime.now(timezone.utc).isoformat()}},
    }
    path = tmp_path / "oauth_state.json"
    elsewhere = tmp_path / "elsewhere.json"
    if planted == "another-accounts-file":
        path.write_text(json.dumps(planted_state), encoding="utf-8")
        report_entries_as_another_accounts(monkeypatch, path.name)
    else:
        elsewhere.write_text(json.dumps(planted_state), encoding="utf-8")
        path.symlink_to(elsewhere)
    store = OAuthStateStore(str(path))
    caplog.set_level(logging.WARNING, logger=STATE_LOGGER)
    state_module._warn_left_unread.cache_clear()

    assert store.get_pending("github") is None
    assert store.get_outcome("planted") is None
    _start_sign_in(store)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved) == {"google", "_outcomes"}
    assert set(saved["_outcomes"]) == {"state-1"}
    assert stat.S_ISREG(path.lstat().st_mode)
    assert [record.event for record in caplog.records if record.name == STATE_LOGGER] == ["oauth_state_left_unread"]


@posix_only
@pytest.mark.usefixtures("managed")
@pytest.mark.parametrize("found", ["another-accounts-file", "link-to-another-file"])
def test_off_the_desktop_the_state_file_is_read_and_written_as_before(tmp_path, monkeypatch, caplog, found):
    # A managed server keeps its operator's file: read through a link,
    # whoever owns it, and written in place, so a link stays a link.
    kept_state = {
        "github": {"pending": {"state": "kept", "verifier": "kept", "clientId": "kept-client"}},
        "_outcomes": {"kept": {"status": "pending", "_ts": datetime.now(timezone.utc).isoformat()}},
    }
    path = tmp_path / "oauth_state.json"
    elsewhere = tmp_path / "elsewhere.json"
    written = path
    if found == "another-accounts-file":
        path.write_text(json.dumps(kept_state), encoding="utf-8")
        path.chmod(0o640)
        report_entries_as_another_accounts(monkeypatch, path.name)
    else:
        elsewhere.write_text(json.dumps(kept_state), encoding="utf-8")
        elsewhere.chmod(0o640)
        path.symlink_to(elsewhere)
        written = elsewhere
    store = OAuthStateStore(str(path))
    caplog.set_level(logging.WARNING, logger=STATE_LOGGER)
    state_module._warn_left_unread.cache_clear()

    assert store.get_pending("github")["clientId"] == "kept-client"
    assert store.get_outcome("kept") == {"status": "pending"}
    _start_sign_in(store)

    saved = json.loads(written.read_text(encoding="utf-8"))
    assert set(saved) == {"github", "google", "_outcomes"}
    assert set(saved["_outcomes"]) == {"kept", "state-1"}
    assert path.is_symlink() is (found == "link-to-another-file")
    # Written in place, so the file keeps the mode it had.
    assert _mode(written) == 0o640
    assert [record for record in caplog.records if record.name == STATE_LOGGER] == []


@posix_only
@pytest.mark.usefixtures("managed")
def test_off_the_desktop_a_new_state_file_and_its_folder_take_the_umasks_modes(tmp_path):
    path = tmp_path / "home" / "oauth_state.json"

    _start_sign_in(OAuthStateStore(str(path)))

    assert _mode(path.parent) == 0o755
    assert _mode(path) == 0o644


def test_a_failed_save_off_the_desktop_refuses_the_authorization_url_too(tmp_path, managed, caplog):
    from fastapi import HTTPException

    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    # A file where the state file's folder should be: its folder can't be made.
    (tmp_path / "home").write_text("", encoding="utf-8")
    caplog.set_level(logging.WARNING, logger=STATE_LOGGER)
    settings = OAuthSettings(state_path=str(tmp_path / "home" / "state.json"))

    with pytest.raises(HTTPException) as raised:
        OAuthService().start("github", settings, client_id="id", client_secret="secret")

    assert raised.value.status_code == 500
    assert [
        (record.event, record.reason) for record in caplog.records if record.name == STATE_LOGGER
    ] == [("oauth_state_save_failed", "EEXIST")]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_second_name_for_the_file_keeps_its_old_bytes_and_mode(tmp_path):
    path = tmp_path / "oauth_state.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o644)
    twin = tmp_path / "twin.json"
    os.link(path, twin)

    _start_sign_in(OAuthStateStore(str(path)))

    assert twin.read_text(encoding="utf-8") == "{}"
    assert _mode(twin) == 0o644
    assert _mode(path) == 0o600


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_missing_folder_is_created_private(tmp_path):
    path = tmp_path / "home" / "oauth_state.json"

    _start_sign_in(OAuthStateStore(str(path)))

    assert _mode(path.parent) == 0o700
    assert _mode(path) == 0o600


@posix_only
def test_an_existing_folder_keeps_its_mode(tmp_path):
    folder = tmp_path / "home"
    folder.mkdir()
    folder.chmod(0o755)

    _start_sign_in(OAuthStateStore(str(folder / "oauth_state.json")))

    assert _mode(folder) == 0o755


@pytest.mark.usefixtures("desktop")
def test_a_missing_folder_takes_the_default_mode_on_windows(tmp_path, monkeypatch):
    # On Windows, Python turns a 0o700 mkdir into an owner-only access list
    # that drops what the profile passes down, so the store asks for none.
    # The Windows job reads the real list; elsewhere the store is told it runs
    # on Windows, and its folder takes the default mode.
    if os.name != "nt":
        monkeypatch.setattr(state_module, "_IS_WINDOWS", True)
    path = tmp_path / "home" / "oauth_state.json"

    _start_sign_in(OAuthStateStore(str(path)))

    if os.name == "nt":
        # A list Python made owner-only would be protected from the parent's.
        assert windows_grants(path.parent)[1] is False
    else:
        assert _mode(path.parent) == 0o755


def test_a_failed_read_raises_and_leaves_the_file_unchanged(tmp_path, monkeypatch, launcher):
    # Read as empty, a failed read would let this change save a file that
    # holds only its own entry, dropping the other services' state.
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_sign_in(store)
    before = path.read_bytes()
    real_open = os.open
    real_read_bytes = Path.read_bytes

    def open_for_reading_fails(file, flags, *args, **kwargs):
        # The desktop's read opens the file itself, by name, for reading only.
        if os.path.basename(os.fspath(file)) == path.name and not flags & (os.O_WRONLY | os.O_RDWR):
            raise OSError(errno.EMFILE, "Too many open files")
        return real_open(file, flags, *args, **kwargs)

    def read_bytes_fails(self):
        # A managed server's read reads the file's bytes by its path.
        if self == path:
            raise OSError(errno.EMFILE, "Too many open files")
        return real_read_bytes(self)

    monkeypatch.setattr(os, "open", open_for_reading_fails)
    monkeypatch.setattr(Path, "read_bytes", read_bytes_fails)

    with pytest.raises(OSError) as raised:
        store.set_pending(
            "github",
            state="state-2",
            verifier="verifier-2",
            redirect_uri="http://127.0.0.1:26866/api/v1/connectors/oauth/github/callback",
            started_at="2026-01-01T00:00:00+00:00",
        )

    assert raised.value.errno == errno.EMFILE
    assert real_read_bytes(path) == before


@pytest.mark.usefixtures("desktop")
def test_invalid_destination_raises_before_publishing(tmp_path):
    (tmp_path / "folder").mkdir()
    store = OAuthStateStore(str(tmp_path / "folder" / ".."))
    with pytest.raises(ValueError, match="direct-child"):
        store._save(data={})


@pytest.mark.usefixtures("desktop")
def test_a_failed_save_refuses_the_authorization_url(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    def failed_write(*args, **kwargs):
        raise PermissionError("directory is read-only")

    monkeypatch.setattr(state_module, "dir_atomic_write", failed_write)
    settings = OAuthSettings(state_path=str(tmp_path / "state.json"))
    with pytest.raises(HTTPException, match="Could not save the connector sign-in state"):
        OAuthService().start("github", settings, client_id="id", client_secret="secret")


async def test_local_oauth_disk_work_uses_workers_and_terminal_status_is_consumed_once(tmp_path, monkeypatch):
    import asyncio

    from cowork.api.v1.endpoints.connectors import oauth
    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.schemas.connectors import OAuthStartRequest

    settings = OAuthSettings(state_path=str(tmp_path / "state.json"))
    monkeypatch.setattr(oauth, "OAuthSettings", lambda: settings)
    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    loop_thread = threading.get_ident()
    real_load = OAuthStateStore._load

    def load_on_worker(store):
        assert threading.get_ident() != loop_thread
        return real_load(store)

    monkeypatch.setattr(OAuthStateStore, "_load", load_on_worker)
    start = await oauth.start_oauth("github", None, LOCAL_SCOPE, OAuthStartRequest(client_id="id", client_secret="secret"))
    assert (await oauth.oauth_catalogue(None, LOCAL_SCOPE))["items"]
    assert await oauth.oauth_status(None, LOCAL_SCOPE, start.state) == {"status": "pending"}
    store = OAuthStateStore(settings.state_path)
    await asyncio.to_thread(store.set_outcome, start.state, {"status": "success"})
    polls = await asyncio.gather(*(oauth.oauth_status(None, LOCAL_SCOPE, start.state) for _ in range(2)))
    assert sorted(poll["status"] for poll in polls) == ["expired", "success"]


def test_a_change_waits_for_one_already_saving(tmp_path, monkeypatch):
    # The first change holds its save open. A second change that read the file
    # meanwhile would save it without the first one's outcome, and the first
    # save would then drop the second's.
    store = OAuthStateStore(str(tmp_path / "oauth_state.json"))
    saving = threading.Event()
    release = threading.Event()
    real_save = OAuthStateStore._save
    gated = [True]

    def gated_save(self, *args, **kwargs):
        if gated[0]:
            gated[0] = False
            saving.set()
            release.wait(timeout=10)
        real_save(self, *args, **kwargs)

    monkeypatch.setattr(OAuthStateStore, "_save", gated_save)
    first_change = threading.Thread(target=store.set_outcome, args=("state-1", {"status": "success"}))
    second_change = threading.Thread(target=store.set_outcome, args=("state-2", {"status": "error"}))

    first_change.start()
    try:
        assert saving.wait(timeout=10)
        second_change.start()
        # Without the lock the second change reads and saves before this
        # wait ends, ahead of the first change's save.
        second_change.join(timeout=0.5)
    finally:
        release.set()
        first_change.join(timeout=10)
    second_change.join(timeout=10)

    assert store.get_outcome("state-1") == {"status": "success"}
    assert store.get_outcome("state-2") == {"status": "error"}


def test_a_sign_in_start_racing_a_callback_keeps_both_changes(tmp_path, monkeypatch):
    # The start's save is held open while the provider's callback for an
    # earlier sign-in arrives. Without the start's lock, or without the
    # callback's, the callback reads and saves meanwhile, and the start's save
    # then puts back the earlier sign-in as still pending.
    store = OAuthStateStore(str(tmp_path / "oauth_state.json"))
    store.set_pending(
        "google",
        state="google-state",
        verifier="verifier-1",
        redirect_uri="http://127.0.0.1:26866/api/v1/connectors/oauth/google-drive/callback",
        started_at="2026-01-01T00:00:00+00:00",
    )
    saving = threading.Event()
    release = threading.Event()
    real_save = OAuthStateStore._save
    gated = [True]

    def gated_save(self, *args, **kwargs):
        if gated[0]:
            gated[0] = False
            saving.set()
            release.wait(timeout=10)
        real_save(self, *args, **kwargs)

    monkeypatch.setattr(OAuthStateStore, "_save", gated_save)
    start = threading.Thread(
        target=store.set_pending,
        args=("github",),
        kwargs={
            "state": "github-state",
            "verifier": "verifier-2",
            "redirect_uri": "http://127.0.0.1:26866/api/v1/connectors/oauth/github/callback",
            "started_at": "2026-01-01T00:01:00+00:00",
        },
    )
    callback = threading.Thread(target=store.clear_pending, args=("google",))

    start.start()
    try:
        assert saving.wait(timeout=10)
        callback.start()
        # Without either lock the callback reads and saves before this wait
        # ends, ahead of the start's save.
        callback.join(timeout=0.5)
    finally:
        release.set()
        start.join(timeout=10)
    callback.join(timeout=10)

    saved = store.read_all()
    assert saved["github"]["pending"]["state"] == "github-state"
    assert saved["google"]["pending"] == {}
    assert saved["google"]["lastSuccessAt"]


@pytest.mark.parametrize(
    "stored",
    [
        b"\xff\xfe{not utf-8",
        b"[]",
        b"null",
        json.dumps({"google": "x", "github": {"pending": "x"}, "_outcomes": {"state-1": "x"}}).encode(),
    ],
    ids=["not-utf-8", "a-list", "null", "entries-that-are-not-objects"],
)
def test_a_state_file_of_the_wrong_shape_reads_like_a_corrupt_one(tmp_path, monkeypatch, stored):
    from cowork.common.settings.app_settings import ConnectorSettings, OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    path = tmp_path / "oauth_state.json"
    path.write_bytes(stored)
    store = OAuthStateStore(str(path))

    assert store.get_pending("google") is None
    assert store.get_pending("github") is None
    assert store.get_outcome("state-1") is None
    items = OAuthService().get_catalogue(ConnectorSettings(), OAuthSettings(state_path=str(path)))
    assert items and not any(item["oauth"]["pending"] for item in items)

    _start_sign_in(store)

    assert store.get_pending("google")["clientSecret"] == "client-secret"


def test_an_outcome_with_a_naive_timestamp_still_reads(tmp_path):
    path = tmp_path / "oauth_state.json"
    path.write_text(
        json.dumps({"_outcomes": {"state-1": {"status": "success", "_ts": "2026-01-01T00:00:00"}}}),
        encoding="utf-8",
    )
    store = OAuthStateStore(str(path))

    assert store.get_outcome("state-1", consume_terminal=True) == {"status": "success"}
    assert store.get_outcome("state-1") is None


def test_each_save_drops_outcomes_older_than_their_lifetime(tmp_path):
    # An outcome leaves when its own state is polled. One never polled would
    # otherwise stay in the file for good.
    now = datetime.now(timezone.utc)
    path = tmp_path / "oauth_state.json"
    path.write_text(
        json.dumps({
            "_outcomes": {
                "never-polled": {"status": "success", "_ts": (now - state_module._OUTCOME_TTL - timedelta(minutes=1)).isoformat()},
                "recent": {"status": "pending", "_ts": now.isoformat()},
            }
        }),
        encoding="utf-8",
    )
    store = OAuthStateStore(str(path))

    store.set_outcome("new", {"status": "pending"})

    assert set(store.read_all()["_outcomes"]) == {"recent", "new"}


@pytest.mark.usefixtures("desktop")
def test_a_failed_save_logs_its_errno_before_the_500(tmp_path, monkeypatch, caplog):
    from fastapi import HTTPException

    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    def failed_write(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(state_module, "dir_atomic_write", failed_write)
    caplog.set_level(logging.WARNING, logger=STATE_LOGGER)
    settings = OAuthSettings(state_path=str(tmp_path / "state.json"))

    with pytest.raises(HTTPException) as raised:
        OAuthService().start("github", settings, client_id="id", client_secret="secret")

    assert raised.value.status_code == 500
    assert [
        (record.event, record.reason) for record in caplog.records if record.name == STATE_LOGGER
    ] == [("oauth_state_save_failed", "EROFS")]


def test_a_callback_for_a_sign_in_whose_start_time_has_no_time_zone_still_finishes(tmp_path, monkeypatch):
    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.connectors.oauth.google import OAuthService

    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    path = tmp_path / "oauth_state.json"
    path.write_text(
        json.dumps({
            "github": {
                "pending": {
                    "state": "state-1",
                    "verifier": "verifier-1",
                    "redirectUri": "http://127.0.0.1:26866/api/v1/connectors/oauth/github/callback",
                    "startedAt": "2026-01-01T00:00:00",
                    "clientId": "client-id",
                    "clientSecret": "client-secret",
                }
            }
        }),
        encoding="utf-8",
    )
    exchanged: list[str] = []

    def exchange(**kwargs):
        exchanged.append(kwargs["code"])
        raise RuntimeError("the test ends the sign-in at the token exchange")

    service = OAuthService()
    monkeypatch.setattr(service, "_exchange_code", exchange)

    service.callback("github", "auth-code", "state-1", "", OAuthSettings(state_path=str(path)), scope=LOCAL_SCOPE)

    # The start time can't be compared, so the callback goes on to the exchange.
    assert exchanged == ["auth-code"]


# ── The provider's callback takes no credential ────────────────────────────


def _send_an_error_callback(path: Path, *, state: str, error: str = "access_denied") -> None:
    """Send the Google Drive callback route an error, as a provider that cancelled the sign-in does, or any caller can."""
    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    OAuthService().callback("google-drive", "", state, error, OAuthSettings(state_path=str(path)), scope=None)


def _start_a_drive_sign_in(store: OAuthStateStore, state: str) -> None:
    store.set_pending(
        "google-drive",
        state=state,
        verifier=f"verifier-for-{state}",
        redirect_uri="http://127.0.0.1:26866/api/v1/connectors/oauth/google-drive/callback",
        started_at=datetime.now(timezone.utc).isoformat(),
    )


def test_an_error_callback_with_a_state_this_server_never_issued_writes_nothing(tmp_path, launcher):
    # Before, each such callback added an outcome holding the caller's text,
    # cleared the sign-in in progress and put the text in its last error.
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "issued-state")
    before = path.read_bytes()

    for number in range(100):
        _send_an_error_callback(path, state=f"never-issued-{number}", error="x" * 8_000)

    assert path.read_bytes() == before
    assert store.get_pending("google-drive")["state"] == "issued-state"


def test_a_cancel_at_the_provider_records_its_error_and_clears_its_own_sign_in(tmp_path, launcher):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "issued-state")

    _send_an_error_callback(path, state="issued-state")

    assert store.get_pending("google-drive") is None
    assert store.read_all()["google-drive"]["lastError"] == "Google Drive sign-in returned: access_denied"
    assert store.get_outcome("issued-state", consume_terminal=True) == {
        "status": "error",
        "error": "Google Drive sign-in returned: access_denied",
    }


def test_a_cancel_of_an_older_sign_in_keeps_the_newer_one_in_progress(tmp_path):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "older-state")
    _start_a_drive_sign_in(store, "newer-state")

    _send_an_error_callback(path, state="older-state")

    assert store.get_pending("google-drive")["state"] == "newer-state"
    assert store.get_outcome("older-state")["status"] == "error"
    assert store.get_outcome("newer-state") == {"status": "pending"}


@pytest.mark.parametrize("held_open", ["the-start", "the-error-callback"])
def test_a_sign_in_start_racing_an_error_callback_for_an_older_sign_in_keeps_both_changes(
    tmp_path, monkeypatch, held_open
):
    # The provider's error callback for an older Google Drive sign-in
    # arrives while a newer one starts, and the first of the two holds its
    # save open. finish_sign_in records the older sign-in's error, and clears
    # the sign-in in progress only when it is the older one, in one locked
    # change, and the start saves under the same lock, so either order ends
    # with the newer sign-in in progress and the older one's error recorded.
    # Without finish_sign_in's lock or the start's, the second change reads
    # and saves meanwhile: a held start's save then puts the older outcome
    # back as pending, and a held callback's save clears the newer sign-in.
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "older-state")
    saving = threading.Event()
    release = threading.Event()
    real_save = OAuthStateStore._save
    gated = [True]

    def gated_save(self, *args, **kwargs):
        if gated[0]:
            gated[0] = False
            saving.set()
            release.wait(timeout=10)
        real_save(self, *args, **kwargs)

    monkeypatch.setattr(OAuthStateStore, "_save", gated_save)
    start = threading.Thread(target=_start_a_drive_sign_in, args=(store, "newer-state"))
    callback = threading.Thread(target=_send_an_error_callback, args=(path,), kwargs={"state": "older-state"})
    first, second = (start, callback) if held_open == "the-start" else (callback, start)

    first.start()
    try:
        assert saving.wait(timeout=10)
        second.start()
        # Without either lock the second change reads and saves before this
        # wait ends, ahead of the first change's save.
        second.join(timeout=0.5)
    finally:
        release.set()
        first.join(timeout=10)
    second.join(timeout=10)

    assert store.get_pending("google-drive")["state"] == "newer-state"
    assert store.get_outcome("older-state") == {
        "status": "error",
        "error": "Google Drive sign-in returned: access_denied",
    }
    assert store.get_outcome("newer-state") == {"status": "pending"}


def test_an_error_callback_replayed_after_the_sign_in_finished_changes_nothing(tmp_path):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "finished-state")
    store.clear_pending("google-drive")
    store.set_outcome("finished-state", {"status": "success"})
    before = path.read_bytes()

    _send_an_error_callback(path, state="finished-state")

    assert path.read_bytes() == before
    assert store.get_outcome("finished-state") == {"status": "success"}


def test_an_error_callback_for_a_sign_in_past_its_lifetime_changes_nothing(tmp_path, launcher):
    # A sign-in nobody polled for longer than an outcome lives is over. A late
    # error for its state brings back no outcome, and the newer sign-in in
    # progress stays.
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "expired-state")
    _start_a_drive_sign_in(store, "newer-state")
    data = json.loads(path.read_text(encoding="utf-8"))
    past = datetime.now(timezone.utc) - state_module._OUTCOME_TTL - timedelta(minutes=1)
    data["_outcomes"]["expired-state"]["_ts"] = past.isoformat()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    before = path.read_bytes()

    _send_an_error_callback(path, state="expired-state")

    assert path.read_bytes() == before
    assert store.get_outcome("expired-state") is None
    assert store.get_pending("google-drive")["state"] == "newer-state"


def _send_a_code_callback(path: Path, *, state: str, code: str = "a-code") -> str:
    """Send the Google Drive callback route a code with ``state``, as the provider does when a sign-in finishes, or any caller can; returns the page."""
    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    return OAuthService().callback("google-drive", code, state, "", OAuthSettings(state_path=str(path)), scope=None)


def test_a_code_callback_with_a_state_this_server_never_issued_changes_nothing(tmp_path, launcher):
    # Before, it cleared the sign-in in progress and gave it a last error, so
    # the user's real callback then answered that the sign-in had expired.
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "issued-state")
    before = path.read_bytes()

    page = _send_a_code_callback(path, state="never-issued")

    assert "could not be verified" in page
    assert path.read_bytes() == before
    assert store.get_pending("google-drive")["state"] == "issued-state"


def test_an_older_sign_ins_late_code_callback_keeps_the_newer_sign_in(tmp_path, launcher):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "older-state")
    _start_a_drive_sign_in(store, "newer-state")
    before = path.read_bytes()

    _send_a_code_callback(path, state="older-state")

    assert path.read_bytes() == before
    assert store.get_pending("google-drive")["state"] == "newer-state"
    assert store.get_outcome("newer-state") == {"status": "pending"}


def test_the_users_own_code_callback_still_finishes_the_sign_in(tmp_path, monkeypatch, launcher):
    from cowork.services.connectors.oauth.google import OAuthService

    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    store.set_pending(
        "google-drive",
        state="issued-state",
        verifier="verifier",
        redirect_uri="http://127.0.0.1:26866/api/v1/connectors/oauth/google-drive/callback",
        started_at=datetime.now(timezone.utc).isoformat(),
        client_id="client-id",
        client_secret="client-secret",
    )
    exchanged: list[str] = []

    def exchange(self, **kwargs):
        exchanged.append(kwargs["code"])
        raise RuntimeError("the test ends the sign-in at the token exchange")

    monkeypatch.setattr(OAuthService, "_exchange_code", exchange)

    _send_a_code_callback(path, state="issued-state", code="the-users-code")

    assert exchanged == ["the-users-code"]


def test_a_save_keeps_only_the_newest_outcomes_up_to_the_cap(tmp_path):
    now = datetime.now(timezone.utc)
    dated = {
        f"dated-{number}": {"status": "pending", "_ts": (now - timedelta(seconds=number)).isoformat()}
        for number in range(state_module._OUTCOMES_MAX + 6)
    }
    undated = {"no-time": {"status": "pending"}, "naive-time": {"status": "pending", "_ts": "2026-01-01T00:00:00"}}
    path = tmp_path / "oauth_state.json"
    path.write_text(json.dumps({"_outcomes": {**undated, **dated}}), encoding="utf-8")
    store = OAuthStateStore(str(path))

    store.set_outcome("new", {"status": "pending"})

    kept = set(store.read_all()["_outcomes"])
    assert kept == {"new", *(f"dated-{number}" for number in range(state_module._OUTCOMES_MAX - 1))}


def test_repeated_sign_in_starts_keep_at_most_the_cap_of_outcomes(tmp_path):
    store = OAuthStateStore(str(tmp_path / "oauth_state.json"))

    for number in range(100):
        _start_a_drive_sign_in(store, f"state-{number}")

    outcomes = store.read_all()["_outcomes"]
    assert len(outcomes) == state_module._OUTCOMES_MAX
    assert "state-99" in outcomes


@pytest.mark.parametrize("result", [{"status": "success", "name": "example"}, {"status": "error", "error": "failed"}])
def test_finishing_a_provider_exchange_preserves_the_next_request(tmp_path, result):
    store = OAuthStateStore(str(tmp_path / "oauth_state.json"))
    _start_a_drive_sign_in(store, "a")
    assert store.match_pending("google-drive", state="a").matches
    _start_a_drive_sign_in(store, "b")
    assert store.finish_sign_in("google-drive", state="a", outcome=result)
    assert store.get_outcome("a", consume_terminal=True) == result
    assert store.get_pending("google-drive")["state"] == "b"
    assert store.get_outcome("b") == {"status": "pending"}


def test_a_callback_without_code_finishes_the_poll(tmp_path):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "issued")
    _send_a_code_callback(path, state="issued", code="")
    assert store.get_pending("google-drive") is None
    assert store.get_outcome("issued", consume_terminal=True)["status"] == "error"
    assert store.get_outcome("issued") is None


def test_a_different_service_or_expired_callback_does_not_change_a_request(tmp_path):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "issued")
    before = path.read_bytes()
    assert not store.finish_sign_in("gmail", state="issued", outcome={"status": "error", "error": "error"})
    assert path.read_bytes() == before
    data = json.loads(before)
    data["_outcomes"]["issued"]["_ts"] = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    path.write_text(json.dumps(data), encoding="utf-8")
    before = path.read_bytes()
    _send_an_error_callback(path, state="issued")
    assert path.read_bytes() == before


@pytest.mark.parametrize("status", [[], {}, None, "unexpected"])
def test_poll_skips_an_invalid_outcome_without_losing_others(tmp_path, status):
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    path.write_text(json.dumps({"_outcomes": {"bad": {"status": status}, "good": {"status": "success"}}}))
    assert store.get_outcome("bad", consume_terminal=True) is None
    assert store.get_outcome("good", consume_terminal=True) == {"status": "success"}


@pytest.mark.usefixtures("desktop")
def test_owner_lookup_failure_preserves_pending_sign_ins(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cowork.common import private_project

    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_sign_in(store)
    before = path.read_bytes()
    original = private_project._the_users_entry

    def unavailable(path, *, link, strict=False):
        if strict:
            raise OSError(errno.EIO, "owner lookup unavailable")
        return False

    def windows_owner(folder, name, *, seen):
        with monkeypatch.context() as patch:
            patch.setattr(private_project, "os", SimpleNamespace(name="nt"))
            patch.setattr(private_project, "_windows_file_is_the_users", unavailable)
            return original(folder, name, seen=seen)

    monkeypatch.setattr(private_project, "_the_users_entry", windows_owner)
    with pytest.raises(OSError, match="owner lookup unavailable"):
        store.clear_pending("google")
    assert path.read_bytes() == before


def test_an_evicted_sign_in_expires_for_both_poll_and_callback(tmp_path, monkeypatch):
    from cowork.common.settings.app_settings import OAuthSettings
    from cowork.services.connectors.oauth.google import OAuthService

    monkeypatch.setattr(state_module, "_OUTCOMES_MAX", 1)
    path = tmp_path / "oauth_state.json"
    store = OAuthStateStore(str(path))
    _start_a_drive_sign_in(store, "first")
    _start_sign_in(store)
    before = path.read_bytes()
    service = OAuthService()
    settings = OAuthSettings(state_path=str(path))
    assert service.poll_status("first", settings) == {"status": "expired"}
    assert "sign-in expired" in _send_a_code_callback(path, state="first")
    assert service.poll_status("state-1", settings) == {"status": "pending"}
    assert path.read_bytes() == before
