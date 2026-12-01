import asyncio

import pytest
from fastapi import HTTPException


def _delete_settings(session, *keys: str) -> None:
    from cowork.services.settings import SettingService

    service = SettingService(session)
    for key in keys:
        try:
            service.delete_setting(key)
        except ValueError:
            pass


def test_raw_settings_write_syncs_credentials_but_not_models(tmp_path, monkeypatch):
    # ENG-739: /settings/raw syncs credentials + provider selection to the DB,
    # but NOT model keys — a model in .env is CLI-only and must never be pushed
    # to the DB, or a bulk sync (web token refresh, re-login) would re-pin a
    # user who fixed a locked-model 403 via the picker. The .env line is still
    # written to disk for the standalone CLI.
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import _RawSettingsBody, write_raw_settings
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    env_path = tmp_path / ".anton" / ".env"
    env_path.parent.mkdir(parents=True)
    env_path.write_text(
        "\n".join(
            [
                "ANTON_MINDS_API_KEY=existing-key",
                "ANTON_PLANNING_PROVIDER=openai-compatible",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_endpoint, "_ENV_PATH", env_path)

    async def _no_warm(session, scope=None):
        return False

    monkeypatch.setattr(settings_endpoint, "warm_enabled_model_map", _no_warm)

    session = get_open_session()
    try:
        _delete_settings(session, "minds_api_key", "planning_provider", "planning_model")

        response = asyncio.run(
            write_raw_settings(_RawSettingsBody(content="ANTON_PLANNING_MODEL=_reason_"), session)
        )

        assert response == {"ok": True}
        raw = settings_endpoint.read_raw_settings()
        assert raw["ANTON_MINDS_API_KEY"] == "existing-key"
        # The model line IS preserved in .env (CLI-only surface)…
        assert raw["ANTON_PLANNING_MODEL"] == "_reason_"

        # …but is NOT synced to the DB: the row stays unset (resolves to a
        # default), while credentials + provider are synced as before.
        service = SettingService(session)
        assert service._fetch_row("planning_model") is None
        loaded = service.load()
        assert loaded.minds_api_key.get_secret_value() == "existing-key"
        assert loaded.planning_provider.value == "minds_cloud"
        assert loaded.planning_model != "_reason_"
    finally:
        _delete_settings(session, "minds_api_key", "planning_provider", "planning_model")
        session.close()


def test_raw_settings_write_rejects_invalid_db_values_before_env_write(tmp_path, monkeypatch):
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import _RawSettingsBody, write_raw_settings
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    env_path = tmp_path / ".anton" / ".env"
    env_path.parent.mkdir(parents=True)
    env_path.write_text("ANTON_PLANNING_PROVIDER=anthropic\n", encoding="utf-8")
    monkeypatch.setattr(settings_endpoint, "_ENV_PATH", env_path)

    session = get_open_session()
    try:
        _delete_settings(session, "planning_provider", "planning_model")

        with pytest.raises(HTTPException) as exc:
            asyncio.run(write_raw_settings(
                _RawSettingsBody(
                    content="\n".join(
                        [
                            "ANTON_PLANNING_PROVIDER=not-a-provider",
                            "ANTON_PLANNING_MODEL=_reason_",
                        ]
                    )
                ),
                session,
            ))

        assert exc.value.status_code == 400
        assert env_path.read_text(encoding="utf-8") == "ANTON_PLANNING_PROVIDER=anthropic\n"

        service = SettingService(session)
        assert service._fetch_row("planning_provider") is None
        assert service._fetch_row("planning_model") is None
    finally:
        _delete_settings(session, "planning_provider", "planning_model")
        session.close()


def _raw_settings_without_the_database(tmp_path, monkeypatch, *, sync=None):
    """The raw settings route over a .env in ``tmp_path``, with the database sync stubbed by ``sync`` and no warm."""
    from cowork import migrations
    from cowork.api.v1.endpoints import settings as settings_endpoint

    env_path = tmp_path / "home" / ".env"
    env_path.parent.mkdir(parents=True)
    env_path.write_text("ANTON_PLANNING_PROVIDER=openai-compatible\n", encoding="utf-8")
    monkeypatch.setattr(settings_endpoint, "_ENV_PATH", env_path)
    monkeypatch.setattr(migrations, "sync_env_vars_to_db", sync or (lambda session, values: None))

    async def _no_warm(session, scope=None):
        return False

    monkeypatch.setattr(settings_endpoint, "warm_enabled_model_map", _no_warm)
    return env_path


def test_a_desktop_raw_settings_save_syncs_the_env_and_the_database_off_the_event_loop(tmp_path, monkeypatch):
    # On the desktop the write syncs the .env and its folder to disk. On the
    # loop, every request, liveness included, waits through both syncs.
    import os
    import threading

    from cowork.api.v1.endpoints.settings import _RawSettingsBody, write_raw_settings
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_PRIVATE_PROJECT_DIRS", "true")
    get_app_settings.cache_clear()
    loop_thread = threading.get_ident()
    work_threads: list[tuple[str, int]] = []
    real_fsync = os.fsync

    def recorded_fsync(fd):
        work_threads.append(("fsync", threading.get_ident()))
        return real_fsync(fd)

    def recorded_sync(session, values):
        work_threads.append(("database sync", threading.get_ident()))

    env_path = _raw_settings_without_the_database(tmp_path, monkeypatch, sync=recorded_sync)
    monkeypatch.setattr(os, "fsync", recorded_fsync)
    try:
        asyncio.run(write_raw_settings(_RawSettingsBody(content="ANTON_MINDS_API_KEY=the-users-key\n"), None))
    finally:
        get_app_settings.cache_clear()

    assert "ANTON_MINDS_API_KEY=the-users-key" in env_path.read_text(encoding="utf-8")
    assert {work for work, _ in work_threads} == {"fsync", "database sync"}
    assert all(thread != loop_thread for _, thread in work_threads)


def test_two_raw_settings_saves_at_once_both_land_in_the_env(tmp_path, monkeypatch):
    # Each save reads the .env, merges and writes it back. Off the loop and
    # without a lock, the second save reads before the first writes, and its
    # write drops the first one's key.
    import time

    from cowork.api.v1.endpoints.settings import _RawSettingsBody, write_raw_settings

    def slow_sync(session, values):
        time.sleep(0.2)

    env_path = _raw_settings_without_the_database(tmp_path, monkeypatch, sync=slow_sync)

    async def both() -> None:
        await asyncio.gather(
            write_raw_settings(_RawSettingsBody(content="ANTON_FIRST_KEY=first\n"), None),
            write_raw_settings(_RawSettingsBody(content="ANTON_SECOND_KEY=second\n"), None),
        )

    asyncio.run(both())

    saved = env_path.read_text(encoding="utf-8")
    assert "ANTON_FIRST_KEY=first" in saved
    assert "ANTON_SECOND_KEY=second" in saved
