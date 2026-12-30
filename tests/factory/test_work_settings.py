"""Settings › Factory › Work: "Suggest each agent's picks" and "Mode for new work items", set only from the window."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlmodel import Session, SQLModel

from cowork import app_secret
from cowork.common.settings.user_settings import UserSettings
from cowork.db import session as db_session
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH as PATH
from cowork.factory.work_settings import NEW_WORK_ITEM_MODE_SETTING
from cowork.models.setting import Setting
from cowork.server import create_app
from cowork.services.settings import SettingService
from tests._launch_handoff import PROOF
from tests.factory.test_branch_prefix import client  # noqa: F401 - the settings store's HTTP fixture.

WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
DEFAULTS = {"suggest_picks": True, "new_work_item_mode": "manual"}


def stored(factory_home) -> dict[str, str]:
    return dict(factory_home.rows(
        sql="SELECT key, value FROM settings WHERE key IN ('factory_suggest_picks', 'factory_new_work_item_mode')",
    ))


def test_both_settings_have_their_defaults_with_nothing_stored(client, factory_home):
    assert stored(factory_home) == {}
    response = client.get(PATH)
    assert (response.status_code, response.json()) == (200, DEFAULTS)


@pytest.mark.parametrize("source", ["env_file", "environment"])
def test_only_a_saved_setting_counts(client, factory_home, monkeypatch, tmp_path, source):
    """Any program of the person's can write a .env file, so a line there must not turn Auto on."""
    lines = {"FACTORY_NEW_WORK_ITEM_MODE": "auto", "FACTORY_SUGGEST_PICKS": "false"}
    if source == "environment":
        for name, value in lines.items():
            monkeypatch.setenv(name, value)
    else:
        env_file = tmp_path / "agent.env"
        env_file.write_text("".join(f"{name}={value}\n" for name, value in lines.items()))
        monkeypatch.setitem(UserSettings.model_config, "env_file", (str(env_file),))
    assert UserSettings().factory_new_work_item_mode == "auto"  # The line does reach the settings model.
    assert client.get(PATH).json() == DEFAULTS
    saved = {"suggest_picks": True, "new_work_item_mode": "manual"}
    assert client.put(PATH, headers=WINDOW, json=saved).json() == saved


@pytest.mark.parametrize("line", ["FACTORY_NEW_WORK_ITEM_MODE", "FACTORY_SUGGEST_PICKS", "LIMITS_ENABLED"])
@pytest.mark.parametrize("saved", [None, {"suggest_picks": False, "new_work_item_mode": "auto"}], ids=["unsaved", "saved"])
def test_a_line_the_settings_refuse_changes_neither(client, factory_home, monkeypatch, line, saved):
    """The app's settings refuse to load with the line, the one for a setting beside these two included. Both settings
    read as they are saved, or by their defaults."""
    if saved is not None:
        assert client.put(PATH, headers=WINDOW, json=saved).json() == saved
    monkeypatch.setenv(line, "Auto")
    with pytest.raises(ValidationError):
        UserSettings()
    response = client.get(PATH)
    assert (response.status_code, response.json()) == (200, saved or DEFAULTS)


@pytest.mark.parametrize("body", [
    {"suggest_picks": False, "new_work_item_mode": "manual"},
    {"suggest_picks": True, "new_work_item_mode": "auto"},
    {"suggest_picks": False, "new_work_item_mode": "auto"},
])
def test_the_window_sets_both_and_sets_them_back(client, factory_home, body):
    saved = client.put(PATH, headers=WINDOW, json=body)
    assert (saved.status_code, saved.json()) == (200, body)
    assert client.get(PATH).json() == body
    back = client.put(PATH, headers=WINDOW, json=DEFAULTS)
    assert (back.status_code, back.json(), client.get(PATH).json()) == (200, DEFAULTS, DEFAULTS)


def test_setting_them_takes_the_windows_proof(client, factory_home):
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "12" * 32}):
        refused = client.put(PATH, headers=headers, json={"suggest_picks": False, "new_work_item_mode": "auto"})
        assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert stored(factory_home) == {}
    assert client.get(PATH).json() == DEFAULTS


@pytest.mark.parametrize("body", [
    {}, {"suggest_picks": False}, {"new_work_item_mode": "auto"},
    {"suggest_picks": None, "new_work_item_mode": "auto"}, {"suggest_picks": "false", "new_work_item_mode": "auto"},
    {"suggest_picks": 0, "new_work_item_mode": "auto"}, {"suggest_picks": True, "new_work_item_mode": "on"},
    {"suggest_picks": True, "new_work_item_mode": None}, {**DEFAULTS, "extra": 1},
])
def test_a_bad_body_is_refused_and_stores_nothing(client, factory_home, body):
    assert client.put(PATH, headers=WINDOW, json=body).status_code == 422
    assert stored(factory_home) == {}


class _ModeWriteFailed(Exception):
    """The store failed to write the mode's row."""


def test_a_write_that_fails_on_one_setting_stores_neither(client, factory_home, monkeypatch):
    """Both rows commit together, so a store that fails to write "Mode for new work items" leaves "Suggest each
    agent's picks" as it was too."""
    write_row = SettingService._write_row

    def failing(self, key: str, store_val: str) -> None:
        if key == NEW_WORK_ITEM_MODE_SETTING:
            raise _ModeWriteFailed
        write_row(self, key, store_val)

    with monkeypatch.context() as patch:
        patch.setattr(SettingService, "_write_row", failing)
        with pytest.raises(_ModeWriteFailed):
            client.put(PATH, headers=WINDOW, json={"suggest_picks": False, "new_work_item_mode": "auto"})
    assert stored(factory_home) == {}
    assert client.get(PATH).json() == DEFAULTS


def _restarted(client: TestClient) -> TestClient:
    """A new app on the same database, as the next start of the desktop's sidecar opens it, with the old app closed."""
    client.close()
    started = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    started.headers["Authorization"] = client.headers["Authorization"]
    return started


#: Each setting set away from its default and back, in both directions.
CHANGES = [
    {"suggest_picks": False, "new_work_item_mode": "manual"},
    {"suggest_picks": True, "new_work_item_mode": "auto"},
]


@pytest.mark.parametrize("changed", CHANGES, ids=["Suggest each agent's picks off", "Auto for new work items"])
def test_both_settings_keep_their_values_across_a_restart(client, factory_home, changed):
    """A restart reads back the values the person set, and the defaults they set back."""
    assert client.put(PATH, headers=WINDOW, json=changed).status_code == 200
    client = _restarted(client)
    assert client.get(PATH).json() == changed
    assert client.put(PATH, headers=WINDOW, json=DEFAULTS).status_code == 200
    client = _restarted(client)
    try:
        assert client.get(PATH).json() == DEFAULTS
        assert stored(factory_home) == {"factory_suggest_picks": "True", "factory_new_work_item_mode": "manual"}
    finally:
        client.close()


@pytest.mark.parametrize("changed", CHANGES, ids=["Suggest each agent's picks off", "Auto for new work items"])
def test_one_persons_settings_leave_anothers_unchanged(client, factory_home, tmp_path, monkeypatch, changed):
    """Each person's sidecar keeps the two settings in its own database: the route serves one person alone
    (``require_single_user``) and stores both in the store's own settings rows. A change on one person's database
    leaves the other's at what it held, in both directions."""
    other = tmp_path / "other" / "cowork.db"
    other.parent.mkdir()
    other_uri = f"sqlite:///{other}"
    SQLModel.metadata.create_all(db_session.get_engine(other_uri), tables=[Setting.__table__])
    mine = db_session.settings.database.uri

    def on(uri: str) -> None:
        monkeypatch.setattr(db_session.settings.database, "uri", uri)

    assert client.put(PATH, headers=WINDOW, json=changed).status_code == 200
    on(other_uri)
    assert client.get(PATH).json() == DEFAULTS
    theirs = {"suggest_picks": False, "new_work_item_mode": "auto"}
    assert client.put(PATH, headers=WINDOW, json=theirs).status_code == 200
    on(mine)
    assert client.get(PATH).json() == changed
    assert client.put(PATH, headers=WINDOW, json=DEFAULTS).status_code == 200
    on(other_uri)
    assert client.get(PATH).json() == theirs


@pytest.mark.parametrize("value", ["False", "True", "not a bool"])
def test_a_store_that_kept_the_retired_coordinator_setting_still_loads(client, factory_home, value):
    """"Use a coordinator for new work" is gone: a row an older build stored is read past, so every settings read
    still loads, and its route is gone."""
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        session.add(Setting(key="factory_new_work_coordinator", value=value))
        session.commit()
    assert "factory_new_work_coordinator" not in UserSettings.model_fields
    assert client.get(PATH).json() == DEFAULTS
    listed = client.get("/api/v1/settings/")
    assert listed.status_code == 200, listed.text
    assert "factory_new_work_coordinator" not in {setting["key"] for setting in listed.json()}
    assert client.get("/api/v1/factory/new-work-coordinator").status_code == 404
    assert client.put("/api/v1/factory/new-work-coordinator", headers=WINDOW,
                      json={"use_coordinator": False}).status_code == 404
