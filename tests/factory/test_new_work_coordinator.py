"""Use a coordinator for new work: on until the person turns it off, set only from the window."""

from cryptography.fernet import Fernet
from sqlmodel import Session

from cowork import app_secret
from cowork.db import session as db_session
from cowork.factory.contract import FACTORY_NEW_WORK_COORDINATOR_PATH as PATH
from cowork.models.setting import Setting
from tests._launch_handoff import PROOF
from tests.factory.test_branch_prefix import client  # noqa: F401 - the settings store's HTTP fixture.

WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def stored(factory_home) -> list[tuple]:
    return factory_home.rows(sql="SELECT value FROM settings WHERE key = 'factory_new_work_coordinator'")


def test_the_setting_is_on_with_nothing_stored(client, factory_home):
    assert stored(factory_home) == []
    response = client.get(PATH)
    assert (response.status_code, response.json()) == (200, {"use_coordinator": True})


def test_the_window_turns_it_off_and_on_again(client, factory_home):
    off = client.put(PATH, headers=WINDOW, json={"use_coordinator": False})
    assert (off.status_code, off.json()) == (200, {"use_coordinator": False})
    assert client.get(PATH).json() == {"use_coordinator": False}
    assert stored(factory_home) == [("False",)]
    on = client.put(PATH, headers=WINDOW, json={"use_coordinator": True})
    assert (on.status_code, on.json()) == (200, {"use_coordinator": True})
    assert client.get(PATH).json() == {"use_coordinator": True}


def test_setting_it_takes_the_windows_proof(client, factory_home):
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "12" * 32}):
        refused = client.put(PATH, headers=headers, json={"use_coordinator": False})
        assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert stored(factory_home) == []
    assert client.get(PATH).json() == {"use_coordinator": True}


def test_a_bad_body_is_refused(client, factory_home):
    for body in ({}, {"use_coordinator": None}, {"use_coordinator": "false"}, {"use_coordinator": 0},
                 {"use_coordinator": False, "extra": 1}):
        assert client.put(PATH, headers=WINDOW, json=body).status_code == 422, body
    assert stored(factory_home) == []


def test_another_settings_secret_the_key_file_cant_open_leaves_the_read_alone(client, factory_home, key_file):
    foreign = Fernet(Fernet.generate_key()).encrypt(b"not this key's").decode()
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        session.add(Setting(key="anthropic_api_key", value=foreign))
        session.commit()
    assert client.get(PATH).json() == {"use_coordinator": True}
    off = client.put(PATH, headers=WINDOW, json={"use_coordinator": False})
    assert (off.status_code, off.json()) == (200, {"use_coordinator": False})
