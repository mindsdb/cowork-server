"""A user who never picked a Memory mode gets Autopilot, and a user who picked
one keeps it: the stored default, and the value the harness hands anton at every
session build."""
from __future__ import annotations

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.models.setting import Setting
from cowork.services.settings import SettingService


@pytest.fixture(autouse=True)
def no_memory_mode_in_the_environment(monkeypatch):
    """Neither the cowork name nor anton's own name for the setting is set."""
    monkeypatch.delenv("MEMORY_MODE", raising=False)
    monkeypatch.delenv("ANTON_MEMORY_MODE", raising=False)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture()
def engine():
    import cowork.models.setting  # noqa: F401

    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(eng)
    return eng


def _fresh_user(engine) -> UserSettings:
    """A user's settings loaded from a database with no stored row."""
    with Session(engine) as session:
        return SettingService(session, LOCAL_SCOPE).load()


def test_a_user_who_never_picked_a_mode_has_autopilot(engine):
    assert UserSettings.model_fields["memory_mode"].default == "autopilot"
    assert _fresh_user(engine).memory_mode == "autopilot"


def test_a_user_who_picked_off_keeps_off(engine):
    with Session(engine) as session:
        SettingService(session, LOCAL_SCOPE).upsert_setting("memory_mode", "off")
    assert _fresh_user(engine).memory_mode == "off"
    with Session(engine) as session:
        assert [row.value for row in session.exec(select(Setting).where(Setting.key == "memory_mode"))] == ["off"]


def test_the_overlay_hands_anton_autopilot_for_a_user_who_never_picked(engine):
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton_settings = AntonSettings(_env_file=None)
    applied = _overlay_user_settings(anton_settings, _fresh_user(engine))

    assert "memory_mode" in applied
    assert anton_settings.memory_mode == "autopilot"


def test_the_overlay_beats_antons_own_environment_value(engine, monkeypatch):
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    monkeypatch.setenv("ANTON_MEMORY_MODE", "copilot")
    anton_settings = AntonSettings(_env_file=None)
    assert anton_settings.memory_mode == "copilot"

    _overlay_user_settings(anton_settings, _fresh_user(engine))

    assert anton_settings.memory_mode == "autopilot"
