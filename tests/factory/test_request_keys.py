"""A page, ask or session key that names a path finds nothing, before any row is read,
and a page image path keeps each plain part as it is."""

import time
from uuid import uuid4

import pytest

from cowork.factory import tray
from cowork.factory.contract import GoCheckRequest
from cowork.factory.engine_launch import launch_engine
from cowork.factory.launches import GoRefused
from cowork.factory.library import LibraryError, page_key
from cowork.factory.library_files import _named_parts
from cowork.factory.tray_contracts import TraySendNote, TraySendRequest

UNUSED_DB = "sqlite:///unused.db"


def test_a_page_id_is_its_own_key():
    assert page_key("pg_0123456789abcdef0123456789abcdef") == "pg_0123456789abcdef0123456789abcdef"


def test_a_page_id_that_names_a_path_is_not_found():
    with pytest.raises(LibraryError) as refused:
        page_key("pg_1/../pg_2")
    assert refused.value.code == "not_found"


def test_a_tray_send_to_a_page_id_that_names_a_path_is_not_found():
    request = TraySendRequest(page_id="pg_1/../pg_2", notes=[TraySendNote(note_id="n_1", resolved_version=1, line=1, number=1)])
    with pytest.raises(tray.TrayError) as refused:
        tray.send_notes(db_uri=UNUSED_DB, owner_user_id="owner", request=request)
    assert refused.value.code == "not_found"


def test_an_engine_go_for_an_ask_id_that_names_a_path_is_not_found():
    request = GoCheckRequest(
        ask_id="ask_1/../ask_2", session_id=str(uuid4()), telemetry="cowork", harness_version=None,
        harness="codex_engine",
    )
    with pytest.raises(GoRefused) as refused:
        launch_engine(
            db_uri=UNUSED_DB, request=request, create_task=lambda **_: None, deadline=time.monotonic() + 60,
        )
    assert (refused.value.status_code, refused.value.detail) == (404, "go_not_found")


def test_an_image_path_keeps_each_plain_part():
    parts = ("assets", "photo one.png", "trailing.", "C")
    assert _named_parts(parts=parts) == parts


@pytest.mark.parametrize("part", ["..", "a/b", ""])
def test_an_image_path_part_that_leaves_its_folder_is_not_found(part):
    with pytest.raises(LibraryError) as refused:
        _named_parts(parts=("assets", part))
    assert refused.value.code == "not_found"
