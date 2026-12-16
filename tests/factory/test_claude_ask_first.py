"""The remembered "Ask in the Inbox for this agent" for Claude Code: on until the window stores it off."""

import pytest

from cowork import app_secret
from cowork.factory.contract import FACTORY_CLAUDE_ASK_FIRST_PATH as PATH
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH
from tests._launch_handoff import PROOF
from tests.factory.test_branch_prefix import client  # noqa: F401 - the settings store's HTTP fixture.
from tests.factory.test_work_settings import _restarted

WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def stored(factory_home) -> dict[str, str]:
    return dict(factory_home.rows(sql="SELECT key, value FROM settings WHERE key = 'factory_claude_ask_first'"))


def test_it_is_on_with_nothing_stored(client, factory_home):
    assert stored(factory_home) == {}
    response = client.get(PATH)
    assert (response.status_code, response.json()) == (200, {"on": True})


def test_the_window_turns_it_off_and_back_on(client, factory_home):
    off = client.put(PATH, headers=WINDOW, json={"on": False})
    assert (off.status_code, off.json(), client.get(PATH).json()) == (200, {"on": False}, {"on": False})
    assert stored(factory_home) == {"factory_claude_ask_first": "False"}
    on = client.put(PATH, headers=WINDOW, json={"on": True})
    assert (on.status_code, on.json(), client.get(PATH).json()) == (200, {"on": True}, {"on": True})
    assert stored(factory_home) == {"factory_claude_ask_first": "True"}


def test_turning_it_off_takes_the_windows_proof(client, factory_home):
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "12" * 32}):
        refused = client.put(PATH, headers=headers, json={"on": False})
        assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert stored(factory_home) == {}
    assert client.get(PATH).json() == {"on": True}


@pytest.mark.parametrize("body", [{}, {"on": None}, {"on": "false"}, {"on": 0}, {"on": False, "extra": 1}])
def test_a_bad_body_is_refused_and_stores_nothing(client, factory_home, body):
    assert client.put(PATH, headers=WINDOW, json=body).status_code == 422
    assert stored(factory_home) == {}


@pytest.mark.parametrize("value", [False, True], ids=["off", "on again"])
def test_it_keeps_its_value_across_a_restart(client, factory_home, value):
    if value:
        assert client.put(PATH, headers=WINDOW, json={"on": False}).status_code == 200
    assert client.put(PATH, headers=WINDOW, json={"on": value}).status_code == 200
    client = _restarted(client)
    try:
        assert client.get(PATH).json() == {"on": value}
    finally:
        client.close()


def test_a_save_of_the_work_settings_leaves_it_as_the_card_set_it(client, factory_home):
    """The Work settings' PUT writes its two settings only, so a save from Settings › Factory › Work after a card's
    click never sets the click back."""
    assert client.put(PATH, headers=WINDOW, json={"on": False}).status_code == 200
    saved = client.put(FACTORY_WORK_SETTINGS_PATH, headers=WINDOW, json={"suggest_picks": False, "new_work_item_mode": "auto"})
    assert saved.status_code == 200
    assert client.get(PATH).json() == {"on": False}
    assert client.put(PATH, headers=WINDOW, json={"on": True}).status_code == 200
    assert client.get(FACTORY_WORK_SETTINGS_PATH).json() == {"suggest_picks": False, "new_work_item_mode": "auto"}
