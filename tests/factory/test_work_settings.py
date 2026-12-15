"""Settings › Factory › Work: "Suggest each agent's picks" and "Mode for new work items", set only from the window."""

import pytest

from cowork import app_secret
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH as PATH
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
