"""A page's history lists every version, a save from the window's editor adds
the user's text as a new version, and a restore saves an old one as a new version."""

import hashlib
import json
import logging
import os
import stat
import sys
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import pytest
from pydantic import ValidationError

from cowork import app_secret
from cowork.common.structured_logging import make_formatter
from cowork.factory import events, library
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.event_stream import append_event
from cowork.factory.library_routes import PageSave
from cowork.factory.mcp_tools import LibraryWriteInput
from cowork.factory.notifier import notifier_for
from cowork.factory.records import launch_pick
from cowork.factory.watched_files import NamedFileSnapshot
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}

FIRST = "# Clock test\n\nThe clock drifts.\n"
SECOND = "# Clock test\n\nThe clock drifts.\n\nThe cause is the NTP poll.\n"
FOURTH = "# Clock test\n\nThe clock drifts by 2 s.\n\nThe cause is the NTP poll interval.\n"


def _sha256(text: str | bytes) -> str:
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def _file(*, factory_home, library_api, page_id):
    detail = library_api.get(f"{PAGES}/{page_id}").json()
    return factory_home.home / "library" / detail["project_id"] / detail["path"]


def _versions(*, library_api, page_id):
    response = library_api.get(f"{PAGES}/{page_id}/versions")
    assert response.status_code == 200
    return response.json()["versions"]


def _restore(*, library_api, page_id, version, base_version, headers=WINDOW, restore_id=None):
    restore = {"base_version": base_version, "restore_id": restore_id or str(uuid.uuid4())}
    return library_api.post(f"{PAGES}/{page_id}/versions/{version}/restore", json=restore, headers=headers)


@pytest.fixture
def clock_test(factory_home, write_report, library_api):
    """Clock test at version 4: two agent saves, one with a summary, an edit
    made outside Cowork, and an agent save that rewrote two paragraphs."""
    page = write_report(markdown=FIRST)
    write_report(markdown=SECOND, base_version=1, summary="Add the cause")
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    path.write_bytes(SECOND.encode() + b"edited outside\n")
    assert library_api.get(f"{PAGES}/{page.page_id}").json()["version"] == 3
    write_report(markdown=FOURTH, base_version=3)
    return page.page_id


def test_the_list_names_every_version_newest_first_with_its_saver_and_summary(clock_test, library_api):
    versions = _versions(library_api=library_api, page_id=clock_test)
    assert [version["version"] for version in versions] == [4, 3, 2, 1]
    assert [version["actor"] for version in versions] == [
        {"kind": "session", "id": "start-12"}, {"kind": "external", "id": None},
        {"kind": "session", "id": "start-12"}, {"kind": "session", "id": "start-12"},
    ]
    assert [version["summary"] for version in versions] == [None, None, "Add the cause", None]
    assert [version["base_version"] for version in versions] == [3, 2, 1, None]
    assert all(version["restored_from"] is None and version["page_id"] == clock_test for version in versions)
    assert versions[3]["sha256"] == _sha256(FIRST)
    assert "body_markdown" not in versions[0]


def test_the_list_keeps_an_outside_edit_made_since_the_page_opened(factory_home, write_report, library_api):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    path.write_bytes(FIRST.encode() + b"edited outside\n")
    versions = _versions(library_api=library_api, page_id=page.page_id)
    assert [(version["version"], version["actor"]["kind"]) for version in versions] == [(2, "external"), (1, "session")]
    assert versions[0]["sha256"] == _sha256(path.read_bytes())


def test_the_list_is_404_for_a_page_the_owner_lacks(write_report, library_api):
    others = write_report(owner="someone-else")
    for page_id in ("pg_missing", others.page_id, "pg_ünicode"):
        assert library_api.get(f"{PAGES}/{page_id}/versions").status_code == 404


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_saves_the_old_body_as_a_new_user_version_and_keeps_every_version(
    factory_home, clock_test, library_api, monkeypatch,
):
    changes = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: changes.append(True))
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)

    restored = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert restored.status_code == 201
    assert restored.json() == {"page_id": clock_test, "version": 5, "concurrent_with": None}
    versions = _versions(library_api=library_api, page_id=clock_test)
    assert [version["version"] for version in versions] == [5, 4, 3, 2, 1]
    head = versions[0]
    assert head["actor"] == {"kind": "user", "id": "owner"}
    assert (head["restored_from"], head["base_version"], head["summary"]) == (2, 4, None)
    assert head["sha256"] == versions[3]["sha256"] == _sha256(SECOND) == _sha256(path.read_bytes())
    assert library_api.get(f"{PAGES}/{clock_test}").json()["body_markdown"] == SECOND

    undone = _restore(library_api=library_api, page_id=clock_test, version=4, base_version=5)
    assert undone.json() == {"page_id": clock_test, "version": 6, "concurrent_with": None}
    versions = _versions(library_api=library_api, page_id=clock_test)
    assert [version["version"] for version in versions] == [6, 5, 4, 3, 2, 1]
    assert versions[0]["restored_from"] == 4
    assert path.read_bytes() == FOURTH.encode()
    assert changes == [True, True]
    # No session wrote the restores, so the stream names no new report.
    reports = factory_home.rows(sql="SELECT data FROM factory_events WHERE kind = 'report.written'")
    assert len(reports) == 3


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_commits_with_a_pending_marker_and_the_next_read_finishes_its_write(
    factory_home, clock_test, library_api, monkeypatch,
):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)

    def interrupted(**_):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", interrupted)
        restored = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert restored.json() == {"page_id": clock_test, "version": 5, "concurrent_with": None}
    # The version is durable and its marker names it, while the file still holds version 4.
    heads = "SELECT head_version, pending_version FROM library_pages WHERE page_id = ?"
    assert factory_home.rows(sql=heads, parameters=(clock_test,)) == [(5, 5)]
    assert path.read_bytes() == FOURTH.encode()

    assert library_api.get(f"{PAGES}/{clock_test}").json()["body_markdown"] == SECOND
    assert factory_home.rows(sql=heads, parameters=(clock_test,)) == [(5, None)]
    assert path.read_bytes() == SECOND.encode()


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_keeps_an_outside_edit_as_its_own_version_first(factory_home, clock_test, library_api):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)
    edited = FOURTH.encode() + b"edited outside\n"
    path.write_bytes(edited)

    restored = _restore(library_api=library_api, page_id=clock_test, version=3, base_version=4)
    assert restored.json() == {"page_id": clock_test, "version": 6, "concurrent_with": 5}
    versions = _versions(library_api=library_api, page_id=clock_test)
    assert [(version["version"], version["actor"]["kind"]) for version in versions[:2]] == [(6, "user"), (5, "external")]
    assert versions[1]["sha256"] == _sha256(edited)
    assert versions[0]["sha256"] == versions[3]["sha256"]
    assert path.read_bytes() == SECOND.encode() + b"edited outside\n"


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_after_the_head_moved_lands_on_top_and_names_the_head(clock_test, library_api):
    restored = _restore(library_api=library_api, page_id=clock_test, version=1, base_version=3)
    assert restored.status_code == 201
    assert restored.json() == {"page_id": clock_test, "version": 5, "concurrent_with": 4}
    for base_version in (0, 6, "4"):
        refused = _restore(library_api=library_api, page_id=clock_test, version=1, base_version=base_version)
        assert refused.status_code == 422
    assert len(_versions(library_api=library_api, page_id=clock_test)) == 5


@pytest.mark.parametrize("held", [True, False], ids=["handoff", "no-handoff"])
def test_a_restore_without_the_window_proof_is_403_and_adds_no_version(
    factory_home, clock_test, library_api, request, held,
):
    if held:
        request.getfixturevalue("handoff_held")
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)
    before = path.read_bytes()
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4, headers=headers)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
    assert len(_versions(library_api=library_api, page_id=clock_test)) == 4
    assert path.read_bytes() == before


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_of_a_version_the_page_lacks_is_404_and_keeps_nothing(
    factory_home, clock_test, write_report, library_api,
):
    others = write_report(owner="someone-else", title="Not yours")
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)
    # An outside edit waits in the file. A refused restore commits no version, not even that one.
    path.write_bytes(FOURTH.encode() + b"edited outside\n")
    for page_id, version in (
        (clock_test, 9), (clock_test, 0), (clock_test, 2**63), ("pg_missing", 1), (others.page_id, 1),
    ):
        refused = _restore(library_api=library_api, page_id=page_id, version=version, base_version=4)
        assert refused.status_code == 404, (page_id, version)
    count = factory_home.rows(sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(clock_test,))
    assert count == [(4,)]


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_refuses_a_file_it_cannot_keep_and_leaves_it(factory_home, clock_test, library_api, monkeypatch):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)
    before = path.read_bytes()

    def unreadable(**_):
        raise OSError("the disk failed")

    monkeypatch.setattr(library, "_page_snapshot", unreadable)
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "page_file_unreadable"}
    monkeypatch.setattr(library, "_page_snapshot", lambda **_: NamedFileSnapshot("too_large"))
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "page_file_too_large"
    monkeypatch.setattr(library, "_page_snapshot", lambda **_: NamedFileSnapshot("link"))
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "page_file_link"}
    count = factory_home.rows(sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(clock_test,))
    assert count == [(4,)]
    assert path.read_bytes() == before


def _launch(*, factory_home, session_id, name, work_item_id, flow_agent="start_work", **data):
    append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="alpha", session_id=session_id, work_item_id=work_item_id, harness="claude_code",
        source="launcher", data=events.SessionLaunchingData(name=name, flow_agent=flow_agent, mode="manual", **data),
    ))


def _update(*, factory_home, page_id, markdown, base_version):
    """Save a version as ``update-7``, a Review agent started to update the page from its own work item."""
    pick = events.HarnessPick(harness="claude_code", launch_mode="own_login", mode="manual")
    _launch(factory_home=factory_home, session_id="update-7", name="start-work-7", work_item_id="wi_7",
            flow_agent="review", launch=launch_pick(launched=pick), started_by="library_update", update_page_id=page_id)
    return library.write_page(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id="alpha", session_id="update-7",
        flow_agent="start_work", harness="claude_code", work_item_id="wi_7", kind="findings", title="Clock test",
        markdown=markdown, page_id=page_id, base_version=base_version,
    )


def test_a_version_an_update_agent_saved_names_that_agent_while_the_page_keeps_its_writer(
    factory_home, write_report, library_api,
):
    _launch(factory_home=factory_home, session_id="start-12", name="start-work-12", work_item_id="wi_12")
    page = write_report(markdown=FIRST)
    _update(factory_home=factory_home, page_id=page.page_id, markdown=SECOND, base_version=1)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    path.write_bytes(SECOND.encode() + b"edited outside\n")

    versions = _versions(library_api=library_api, page_id=page.page_id)
    assert [(version["version"], version["actor"]) for version in versions] == [
        (3, {"kind": "external", "id": None}), (2, {"kind": "session", "id": "update-7"}),
        (1, {"kind": "session", "id": "start-12"}),
    ]
    assert "actor_name" not in versions[0]
    assert [version["actor_name"] for version in versions[1:]] == ["start-work-7", "start-work-12"]
    # The window names each version by its launch's agent, as it names the page's writer.
    assert "actor_flow_agent" not in versions[0]
    assert [version["actor_flow_agent"] for version in versions[1:]] == ["review", "start_work"]
    detail = library_api.get(f"{PAGES}/{page.page_id}").json()
    assert (detail["writer_session_id"], detail["writer_name"]) == ("start-12", "start-work-12")


@pytest.mark.usefixtures("handoff_held")
def test_one_version_names_the_agent_that_saved_it_as_the_list_does(factory_home, write_report, library_api):
    """Compare and a raced save's diff read each side through the one-version route."""
    _launch(factory_home=factory_home, session_id="start-12", name="start-work-12", work_item_id="wi_12")
    page = write_report(markdown=FIRST)
    _update(factory_home=factory_home, page_id=page.page_id, markdown=SECOND, base_version=1)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    path.write_bytes(SECOND.encode() + b"edited outside\n")
    assert [version["version"] for version in _versions(library_api=library_api, page_id=page.page_id)] == [3, 2, 1]
    assert _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=3).status_code == 201

    names = {}
    for number in (1, 2, 3, 4):
        response = library_api.get(f"{PAGES}/{page.page_id}/versions/{number}")
        assert response.status_code == 200
        version = response.json()
        names[number] = (
            version["actor"]["kind"], version.get("actor_name", "absent"), version.get("actor_flow_agent", "absent"),
        )
    assert names == {
        1: ("session", "start-work-12", "start_work"), 2: ("session", "start-work-7", "review"),
        3: ("external", "absent", "absent"), 4: ("user", "absent", "absent"),
    }


def test_an_update_agents_save_leaves_the_writers_answer_date(factory_home, write_report, library_api):
    page = write_report(markdown=FIRST, asked="Why does the clock drift?")
    answered = library_api.get(f"{PAGES}/{page.page_id}").json()["answered_at"]
    assert answered is not None
    _update(factory_home=factory_home, page_id=page.page_id, markdown=SECOND, base_version=1)
    detail = library_api.get(f"{PAGES}/{page.page_id}").json()
    assert (detail["version"], detail["asked"], detail["answered_at"]) == (2, "Why does the clock drift?", answered)
    assert detail["updated_at"] != detail["answered_at"]


def _save(*, library_api, page_id, base_version, body, summary=None, headers=WINDOW, save_id=None):
    save = {"base_version": base_version, "body_markdown": body, "save_id": save_id or str(uuid.uuid4())}
    if summary is not None:
        save["summary"] = summary
    return library_api.post(f"{PAGES}/{page_id}/versions", json=save, headers=headers)


def _version_count(*, factory_home, page_id) -> int:
    """The page's stored versions, read from the database without the outside-change check a list runs."""
    (count,), = factory_home.rows(sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(page_id,))
    return count


def _report_count(*, factory_home) -> int:
    (count,), = factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind = 'report.written'")
    return count


@pytest.mark.usefixtures("handoff_held")
def test_a_save_adds_the_text_as_a_user_version_and_writes_the_file(
    factory_home, write_report, library_api, monkeypatch,
):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    opened = library_api.post(f"{PAGES}/{page.page_id}/read", json={"version": 1}, headers=WINDOW)
    assert opened.status_code == 204
    read_state = "SELECT read_at FROM library_pages WHERE page_id = ?"
    (read_at,), = factory_home.rows(sql=read_state, parameters=(page.page_id,))
    assert read_at is not None
    reports = _report_count(factory_home=factory_home)
    changes = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: changes.append(True))

    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND, summary=" Add the\n  cause ")
    assert saved.status_code == 201
    assert saved.json() == {"page_id": page.page_id, "version": 2, "concurrent_with": None}
    head = _versions(library_api=library_api, page_id=page.page_id)[0]
    assert head["actor"] == {"kind": "user", "id": "owner"}
    assert (head["version"], head["base_version"], head["summary"], head["restored_from"]) == (2, 1, "Add the cause", None)
    assert head["sha256"] == _sha256(SECOND)
    assert path.read_bytes() == SECOND.encode()
    heads = "SELECT head_version, pending_version FROM library_pages WHERE page_id = ?"
    assert factory_home.rows(sql=heads, parameters=(page.page_id,)) == [(2, None)]
    assert changes == [True]
    # No session wrote the save, so the stream names no new report, and the page stays read.
    assert _report_count(factory_home=factory_home) == reports
    assert factory_home.rows(sql=read_state, parameters=(page.page_id,)) == [(read_at,)]


@pytest.mark.usefixtures("handoff_held")
def test_the_page_file_route_serves_the_image_a_saved_version_names(factory_home, write_report, library_api):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    image = b"\x89PNG\r\n\x1a\n" + bytes(64)
    images = path.parent.parent / "images"
    images.mkdir()
    (images / "drift.png").write_bytes(image)

    body = FIRST + "\n![Drift](../images/drift.png)\n"
    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=body)
    assert saved.json() == {"page_id": page.page_id, "version": 2, "concurrent_with": None}
    served = library_api.get(f"{PAGES}/{page.page_id}/files/images/drift.png")
    assert (served.status_code, served.headers["content-type"], served.content) == (200, "image/png", image)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("raced_by", ["session", "external"])
def test_a_save_after_the_head_moved_lands_on_top_and_names_the_head(
    factory_home, write_report, library_api, raced_by,
):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    if raced_by == "session":
        write_report(markdown=SECOND, base_version=1)
        raced = SECOND.encode()
    else:
        raced = FIRST.encode() + b"edited outside\n"
        path.write_bytes(raced)

    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=FOURTH)
    assert saved.status_code == 201
    assert saved.json() == {"page_id": page.page_id, "version": 3, "concurrent_with": 2}
    versions = _versions(library_api=library_api, page_id=page.page_id)
    assert [(version["version"], version["actor"]["kind"], version["base_version"]) for version in versions] == [
        (3, "user", 1), (2, raced_by, 1), (1, "session", None),
    ]
    assert versions[1]["sha256"] == _sha256(raced)
    assert path.read_bytes() == FOURTH.encode()


@pytest.mark.usefixtures("handoff_held")
def test_a_body_over_the_limit_is_413_and_one_at_the_limit_is_kept(factory_home, write_report, library_api):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    # The limit counts UTF-8 bytes with the byte order mark, not characters.
    at_limit = "﻿" + "x" * (LIBRARY_MAX_BODY_BYTES - 3)
    over = at_limit + "é"
    assert len(over) < LIBRARY_MAX_BODY_BYTES

    refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=over)
    assert refused.status_code == 413
    assert refused.json()["detail"] == {
        "error": "too_large", "size": LIBRARY_MAX_BODY_BYTES + 2, "limit": LIBRARY_MAX_BODY_BYTES,
    }
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()

    kept = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=at_limit)
    assert kept.status_code == 201
    assert kept.json()["version"] == 2
    assert path.read_bytes() == at_limit.encode()
    assert len(path.read_bytes()) == LIBRARY_MAX_BODY_BYTES


@pytest.mark.parametrize("held", [True, False], ids=["handoff", "no-handoff"])
def test_a_save_without_the_window_proof_is_403_and_adds_no_version(
    factory_home, write_report, library_api, request, held,
):
    if held:
        request.getfixturevalue("handoff_held")
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND, headers=headers)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()


@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_page_the_owner_lacks_or_moved_to_the_trash_is_404(factory_home, write_report, library_api):
    others = write_report(owner="someone-else", title="Not yours")
    trashed = write_report(title="Trashed")
    library.trash_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=trashed.page_id)
    for page_id in ("pg_missing", others.page_id, trashed.page_id, "pg_ünicode"):
        refused = _save(library_api=library_api, page_id=page_id, base_version=1, body=SECOND)
        assert (refused.status_code, refused.json()["detail"]) == (404, "not_found"), page_id
    assert factory_home.rows(sql="SELECT count(*) FROM page_versions") == [(2,)]


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, as a user")
@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_read_only_folder_is_409_and_adds_no_version(factory_home, write_report, library_api):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    writable = stat.S_IMODE(path.parent.stat().st_mode)
    path.parent.chmod(0o555)
    try:
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
        restored = _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1)
    finally:
        path.parent.chmod(writable)
    # A restore writes the same file as a save, so it refuses the same folder.
    for refusal in (refused, restored):
        assert (refusal.status_code, refusal.json()["detail"]) == (409, {"error": "page_file_read_only"})
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()
    assert _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND).status_code == 201


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="BSD file flags")
@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_locked_file_is_409_and_adds_no_version(factory_home, write_report, library_api):
    # Finder's Locked makes the publish's rename over the file fail.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    os.chflags(path, stat.UF_IMMUTABLE)
    try:
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
        restored = _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1)
    finally:
        os.chflags(path, 0)
    for refusal in (refused, restored):
        assert (refusal.status_code, refusal.json()["detail"]) == (409, {"error": "page_file_read_only"})
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()


class _WindowsStat:
    """A stat result as Windows answers it for a file with the read-only
    attribute, which makes MoveFileExW refuse to replace the file."""

    st_file_attributes = stat.FILE_ATTRIBUTE_READONLY

    def __init__(self, *, info: os.stat_result):
        self._info = info

    def __getattr__(self, name: str):
        return getattr(self._info, name)


@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_file_with_windows_read_only_attribute_is_409_and_adds_no_version(
    factory_home, write_report, library_api, monkeypatch,
):
    # On Windows the publish's rename over such a file fails, while os.access
    # answers that its folder is writable.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    lstat = library.dir_lstat
    monkeypatch.setattr(library, "dir_lstat", lambda folder, name: _WindowsStat(info=lstat(folder, name)))
    refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    restored = _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1)
    for refusal in (refused, restored):
        assert (refusal.status_code, refusal.json()["detail"]) == (409, {"error": "page_file_read_only"})
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="BSD file flags")
@pytest.mark.usefixtures("handoff_held")
def test_a_save_into_an_append_only_folder_is_409_and_leaves_no_temporary_file(factory_home, write_report, library_api):
    # The folder takes new files, and os.access calls it writable, but no
    # rename inside it succeeds, so the publish could neither replace the
    # page's file nor remove its temporary file.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    before = sorted(entry.name for entry in path.parent.iterdir())
    os.chflags(path.parent, stat.UF_APPEND)
    try:
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
        restored = _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1)
        after = sorted(entry.name for entry in path.parent.iterdir())
    finally:
        os.chflags(path.parent, 0)
    for refusal in (refused, restored):
        assert (refusal.status_code, refusal.json()["detail"]) == (409, {"error": "page_file_read_only"})
    assert after == before
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, as a user")
@pytest.mark.usefixtures("handoff_held")
def test_a_save_replaces_a_file_whose_mode_alone_is_read_only_as_an_agents_save_does(
    factory_home, write_report, library_api,
):
    # The publish renames a new file over the page's file, which the folder's
    # write bit allows, so refusing the user here would stop only the user.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    path.chmod(0o444)
    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    assert (saved.status_code, saved.json()["version"]) == (201, 2)
    assert path.read_bytes() == SECOND.encode()
    path.chmod(0o444)
    assert write_report(markdown=FOURTH, base_version=2).version == 3
    assert path.read_bytes() == FOURTH.encode()
    heads = "SELECT head_version, pending_version FROM library_pages WHERE page_id = ?"
    assert factory_home.rows(sql=heads, parameters=(page.page_id,)) == [(3, None)]


@pytest.mark.usefixtures("handoff_held")
def test_a_save_or_restore_where_the_pages_file_or_folder_is_not_one_is_409_and_adds_no_version(
    factory_home, write_report, library_api,
):
    # The publish couldn't write a file in either place, so a version kept
    # here would wait behind its marker for good while reads said "ok".
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    path.unlink()
    path.mkdir()
    for refusal in (
        _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND),
        _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1),
    ):
        assert (refusal.status_code, refusal.json()["detail"]) == (409, {"error": "page_file_unreadable"})
    assert path.is_dir()
    path.rmdir()

    folder = path.parent
    moved = folder.with_name("moved-folder")
    folder.rename(moved)
    folder.write_bytes(b"a file where the kind's folder belongs\n")
    for refusal in (
        _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND),
        _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1),
    ):
        assert (refusal.status_code, refusal.json()["detail"]) == (409, {"error": "page_file_unreadable"})
    assert folder.read_bytes() == b"a file where the kind's folder belongs\n"
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1


@pytest.mark.usefixtures("handoff_held")
def test_a_save_refuses_a_file_it_cannot_keep_with_409_and_leaves_it(
    factory_home, write_report, library_api, monkeypatch,
):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    for held, detail in (
        (b"y" * (LIBRARY_MAX_BODY_BYTES + 1), {"error": "page_file_too_large", "max_bytes": LIBRARY_MAX_BODY_BYTES}),
        (b"\xff\xfe not text\n", {"error": "page_file_not_text"}),
    ):
        path.write_bytes(held)
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
        assert (refused.status_code, refused.json()["detail"]) == (409, detail)
        assert path.read_bytes() == held
    path.write_bytes(FIRST.encode())

    def unreadable(**_):
        raise OSError("the disk failed")

    with monkeypatch.context() as patch:
        patch.setattr(library, "_page_snapshot", unreadable)
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_unreadable"})
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links")
@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_linked_file_or_folder_is_409_and_leaves_the_target(factory_home, write_report, library_api):
    # Each link's target can't be written: the file is locked where the system
    # has file flags, and the folder is read-only. A check that followed the
    # link would answer page_file_read_only for the target in the page's place.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    target = path.with_name("elsewhere.md")
    target.write_bytes(b"the link's target\n")
    path.unlink()
    path.symlink_to(target)
    if hasattr(os, "chflags"):
        os.chflags(target, stat.UF_IMMUTABLE)
    try:
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    finally:
        if hasattr(os, "chflags"):
            os.chflags(target, 0)
    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_link"})
    assert path.is_symlink()
    assert target.read_bytes() == b"the link's target\n"

    path.unlink()
    path.write_bytes(FIRST.encode())
    moved = path.parent.with_name("moved-folder")
    path.parent.rename(moved)
    path.parent.symlink_to(moved, target_is_directory=True)
    moved.chmod(0o555)
    try:
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    finally:
        moved.chmod(0o755)
    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_link"})
    assert (moved / path.name).read_bytes() == FIRST.encode()
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links")
@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_linked_file_on_a_full_disk_names_the_link_first(
    factory_home, write_report, library_api, monkeypatch,
):
    # A link at the page's path isn't a regular file, and its folder can be
    # written, so without the link check the room check would answer first.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    target = path.with_name("elsewhere.md")
    target.write_bytes(b"the link's target\n")
    path.unlink()
    path.symlink_to(target)
    monkeypatch.setattr(library.shutil, "disk_usage", lambda folder: _DiskUsage(total=1, used=1, free=0))
    refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_link"})
    assert target.read_bytes() == b"the link's target\n"
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1


class _DiskUsage(NamedTuple):
    total: int
    used: int
    free: int


MEBIBYTE = 1024 * 1024

#: A body over the 1 MiB margin, so one copy and the margin fit where two copies don't.
LARGE = "x" * (3 * MEBIBYTE // 2)


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_save_is_507_when_the_disk_the_store_shares_lacks_room_for_two_copies_and_a_mebibyte(
    factory_home, write_report, library_api, monkeypatch,
):
    # The store and the page's folder share the test's disk. The commit writes
    # the body into the store before the publish writes it beside the page's
    # file, so a check that counted one copy would keep the first save.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    size = len(LARGE.encode())
    free = 0
    asked = []

    def disk_usage(folder):
        asked.append(Path(folder))
        return _DiskUsage(total=4 * size, used=4 * size - free, free=free)

    monkeypatch.setattr(library.shutil, "disk_usage", disk_usage)
    for free in (size + MEBIBYTE, 2 * size + MEBIBYTE - 1):
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=LARGE)
        assert (refused.status_code, refused.json()["detail"]) == (507, {"error": "disk_full"}), free
    assert asked == [path.parent, path.parent]
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()

    free = 2 * size + MEBIBYTE
    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=LARGE)
    assert (saved.status_code, saved.json()["version"]) == (201, 2)
    assert path.read_bytes() == LARGE.encode()


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_is_507_and_adds_no_version_when_the_disk_lacks_room(
    factory_home, clock_test, library_api, monkeypatch,
):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)
    before = path.read_bytes()
    monkeypatch.setattr(library.shutil, "disk_usage", lambda folder: _DiskUsage(total=1, used=1, free=0))
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert (refused.status_code, refused.json()["detail"]) == (507, {"error": "disk_full"})
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 4
    assert path.read_bytes() == before


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_save_on_two_disks_is_507_when_either_lacks_room_for_one_copy_and_a_mebibyte(
    factory_home, write_report, library_api, monkeypatch,
):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    store = factory_home.database.parent
    size = len(LARGE.encode())
    free: dict[Path, int] = {}
    asked = []

    def disk_usage(folder):
        asked.append(Path(folder))
        return _DiskUsage(total=4 * size, used=4 * size - free[Path(folder)], free=free[Path(folder)])

    monkeypatch.setattr(library, "_on_one_disk", lambda **_: False)
    monkeypatch.setattr(library.shutil, "disk_usage", disk_usage)
    for short in (path.parent, store):
        free.update({path.parent: size + MEBIBYTE, store: size + MEBIBYTE})
        free[short] -= 1
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=LARGE)
        assert (refused.status_code, refused.json()["detail"]) == (507, {"error": "disk_full"}), short
        assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
        assert path.read_bytes() == FIRST.encode()

    free.update({path.parent: size + MEBIBYTE, store: size + MEBIBYTE})
    asked.clear()
    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=LARGE)
    assert (saved.status_code, saved.json()["version"]) == (201, 2)
    assert asked == [path.parent, store]
    assert path.read_bytes() == LARGE.encode()


def _cap_store_growth(*, db_uri: str, pages: int) -> None:
    """Let the factory writer's connection grow the store by at most
    ``pages`` database pages. Past the cap, SQLite answers ``SQLITE_FULL``,
    as it does when the store's disk is full."""
    with write_transaction(db_uri=db_uri) as session:
        connection = session.connection()
        (count,), = connection.exec_driver_sql("PRAGMA page_count").fetchall()
        connection.exec_driver_sql(f"PRAGMA max_page_count = {count + pages}").fetchall()


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_save_is_507_and_keeps_nothing_when_the_stores_disk_fills_as_it_writes_the_version(
    factory_home, write_report, library_api,
):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)

    _cap_store_growth(db_uri=factory_home.db_uri, pages=0)
    refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=LARGE)
    assert (refused.status_code, refused.json()["detail"]) == (507, {"error": "disk_full"})
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()

    _cap_store_growth(db_uri=factory_home.db_uri, pages=1_000_000)
    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=LARGE)
    assert (saved.status_code, saved.json()["version"]) == (201, 2)
    assert path.read_bytes() == LARGE.encode()


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_save_or_restore_while_another_process_holds_the_writer_is_503_and_adds_no_version(
    factory_home, write_report, library_api, caplog,
):
    # The save never began, so the window treats it as not saved and retries.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    # Limit the wait on this test's pooled writer so the request reaches the real SQLite lock at once.
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.connection().exec_driver_sql("PRAGMA busy_timeout=10")
    with closing(factory_home.connect()) as other, caplog.at_level(logging.WARNING, logger=library.__name__):
        other.execute("BEGIN IMMEDIATE")
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
        restored = _restore(library_api=library_api, page_id=page.page_id, version=1, base_version=1)
        other.rollback()
    for refusal in (refused, restored):
        assert (refusal.status_code, refusal.json()["detail"]) == (503, {"error": "store_busy"})
        assert int(refusal.headers["Retry-After"]) >= 1
    # The request's own log line names only a 503, so the sidecar names the cause.
    assert [(warning.event, warning.page_id, warning.reason) for warning in _library_warnings(caplog=caplog)] == [
        ("factory_library_store_busy", page.page_id, "SQLITE_BUSY"),
    ] * 2
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1
    assert path.read_bytes() == FIRST.encode()
    assert _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND).status_code == 201


@pytest.mark.usefixtures("handoff_held")
def test_a_save_sent_again_with_its_id_answers_the_version_it_made_and_adds_none(
    factory_home, write_report, library_api, caplog,
):
    page = write_report(markdown=FIRST)
    write_report(markdown=SECOND, base_version=1)
    save_id = str(uuid.uuid4())

    first = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=FOURTH, save_id=save_id)
    with caplog.at_level(logging.WARNING, logger=library.__name__):
        again = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=FOURTH, save_id=save_id)
    assert first.json() == again.json() == {"page_id": page.page_id, "version": 3, "concurrent_with": 2}
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 3
    replayed, = _library_warnings(caplog=caplog)
    assert (replayed.event, replayed.page_id, replayed.version) == ("factory_library_save_replayed", page.page_id, 3)
    # The JSON log keeps only the fields EVENT_FIELDS names, so the version reaches the operator too.
    line = json.loads(make_formatter().format(replayed))
    assert (line["event"], line["page_id"], line["version"]) == ("factory_library_save_replayed", page.page_id, 3)
    # An id names one body: the same id with other text refuses and adds nothing.
    other = _save(library_api=library_api, page_id=page.page_id, base_version=3, body=SECOND, save_id=save_id)
    assert (other.status_code, other.json()["detail"]) == (422, "invalid_argument")
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 3
    # A save with its own id still lands, and names no race when its base is the head.
    landed = _save(library_api=library_api, page_id=page.page_id, base_version=3, body=SECOND)
    assert landed.json() == {"page_id": page.page_id, "version": 4, "concurrent_with": None}


@pytest.mark.usefixtures("handoff_held")
def test_two_saves_with_one_id_that_wait_for_the_writer_land_once(factory_home, write_report):
    # The window gave up on the first post at its timeout while it waited for
    # the writer, and sent the save again: both now wait for the lock.
    page = write_report(markdown=FIRST)
    save_id = str(uuid.uuid4())
    answers = []

    def save():
        answers.append(library.save_page_version(
            db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page.page_id, base_version=1,
            markdown=SECOND, summary=None, save_id=save_id,
        ))

    with write_transaction(db_uri=factory_home.db_uri):
        posts = [threading.Thread(target=save) for _ in range(2)]
        for post in posts:
            post.start()
        # Both posts reach the writer lock before it frees.
        time.sleep(0.2)
    for post in posts:
        post.join(timeout=30)
    assert [(answer.version, answer.concurrent_with) for answer in answers] == [(2, None), (2, None)]
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 2


@pytest.mark.usefixtures("handoff_held")
def test_a_restore_sent_again_with_its_id_answers_the_version_it_made_and_adds_none(
    factory_home, clock_test, library_api,
):
    # The window gave up on the first restore at its timeout, and the user
    # pressed Restore again once the head had moved to that restore's version.
    restore_id = str(uuid.uuid4())
    first = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4, restore_id=restore_id)
    again = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=5, restore_id=restore_id)
    assert first.status_code == again.status_code == 201
    assert first.json() == again.json() == {"page_id": clock_test, "version": 5, "concurrent_with": None}
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 5
    assert _versions(library_api=library_api, page_id=clock_test)[0]["restored_from"] == 2
    # A restore with its own id lands as a version of its own.
    landed = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=5)
    assert landed.json() == {"page_id": clock_test, "version": 6, "concurrent_with": None}


def _library_warnings(*, caplog) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == library.__name__ and record.levelno == logging.WARNING]


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_save_whose_publication_finds_the_store_full_is_201_and_leaves_its_marker(
    factory_home, write_report, library_api, monkeypatch, caplog,
):
    # The version committed before the publication failed, so a 500 here
    # would send the window's Retry to save a second copy.
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    edited = LARGE.encode()
    publish = library.publish_pending_page

    def publish_on_a_full_store(**kwargs):
        # An editor writes the file after the save's commit, and the store's
        # disk fills before the publication can keep that edit as a version.
        path.write_bytes(edited)
        _cap_store_growth(db_uri=factory_home.db_uri, pages=0)
        publish(**kwargs)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=library.__name__):
        patch.setattr(library, "publish_pending_page", publish_on_a_full_store)
        saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND)
    assert (saved.status_code, saved.json()) == (201, {"page_id": page.page_id, "version": 2, "concurrent_with": None})
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 2
    heads = "SELECT head_version, pending_version FROM library_pages WHERE page_id = ?"
    assert factory_home.rows(sql=heads, parameters=(page.page_id,)) == [(2, 2)]
    assert path.read_bytes() == edited
    warning, = _library_warnings(caplog=caplog)
    assert (warning.event, warning.page_id, warning.error_class, warning.reason) == (
        "factory_library_publish_pending", page.page_id, "OperationalError", "SQLITE_FULL",
    )

    # With room in the store, the next read keeps the edit as its own version, and the file keeps it.
    _cap_store_growth(db_uri=factory_home.db_uri, pages=1_000_000)
    detail = library_api.get(f"{PAGES}/{page.page_id}").json()
    assert (detail["version"], detail["body_markdown"], detail["file_state"]) == (3, LARGE, "ok")
    assert factory_home.rows(sql=heads, parameters=(page.page_id,)) == [(3, None)]
    assert path.read_bytes() == edited


@pytest.mark.sqlite_only
@pytest.mark.usefixtures("handoff_held")
def test_a_restore_is_507_and_keeps_nothing_when_the_stores_disk_fills_as_it_writes_the_version(
    factory_home, clock_test, library_api,
):
    # A restore reuses the stored body, so only its version row grows the
    # store. Restores fill the store's pages until one needs a new page. Each
    # restore picks the version whose body the file doesn't hold, so a refused
    # restore that still wrote its body would change the file.
    other_version = {FOURTH: (2, SECOND), SECOND: (4, FOURTH)}
    path = _file(factory_home=factory_home, library_api=library_api, page_id=clock_test)
    _cap_store_growth(db_uri=factory_home.db_uri, pages=0)
    head, on_file = 4, FOURTH
    for _ in range(1_000):
        version, body = other_version[on_file]
        restored = _restore(library_api=library_api, page_id=clock_test, version=version, base_version=head)
        if restored.status_code != 201:
            break
        head, on_file = restored.json()["version"], body
        assert path.read_bytes() == on_file.encode()
    assert (restored.status_code, restored.json()["detail"]) == (507, {"error": "disk_full"})
    assert head > 5
    assert _version_count(factory_home=factory_home, page_id=clock_test) == head
    heads = "SELECT head_version, pending_version FROM library_pages WHERE page_id = ?"
    assert factory_home.rows(sql=heads, parameters=(clock_test,)) == [(head, None)]
    assert path.read_bytes() == on_file.encode()

    _cap_store_growth(db_uri=factory_home.db_uri, pages=1_000_000)
    version, body = other_version[on_file]
    restored = _restore(library_api=library_api, page_id=clock_test, version=version, base_version=head)
    assert (restored.status_code, restored.json()["version"]) == (201, head + 1)
    assert path.read_bytes() == body.encode()


@pytest.mark.usefixtures("handoff_held")
def test_a_save_with_a_base_the_page_lacks_text_that_is_not_unicode_or_a_long_summary_is_422(
    factory_home, write_report, library_api,
):
    page = write_report(markdown=FIRST)
    for base_version in (0, 2, "1"):
        refused = _save(library_api=library_api, page_id=page.page_id, base_version=base_version, body=SECOND)
        assert refused.status_code == 422, base_version
    above = _save(library_api=library_api, page_id=page.page_id, base_version=2, body=SECOND)
    assert above.json()["detail"] == "invalid_argument"
    # A JSON escape of half a surrogate pair reaches the route as a lone surrogate.
    lone = library_api.post(
        f"{PAGES}/{page.page_id}/versions",
        content=b'{"base_version": 1, "body_markdown": "\\ud83d", "save_id": "' + str(uuid.uuid4()).encode() + b'"}',
        headers={**WINDOW, "Content-Type": "application/json"},
    )
    assert (lone.status_code, lone.json()["detail"]) == (422, "invalid_argument")
    too_long = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=SECOND, summary="x" * 201)
    assert too_long.status_code == 422
    assert _version_count(factory_home=factory_home, page_id=page.page_id) == 1


class _SummaryOutcome(NamedTuple):
    accepted: bool
    summary: str | None


def _summary_outcome(
    *, model: type[PageSave] | type[LibraryWriteInput], fields: dict[str, object], summary: str,
) -> _SummaryOutcome:
    try:
        validated = model.model_validate({**fields, "summary": summary})
    except ValidationError:
        return _SummaryOutcome(accepted=False, summary=None)
    return _SummaryOutcome(accepted=True, summary=validated.summary)


def test_a_saves_summary_is_folded_and_bounded_by_the_same_rule_as_library_writes():
    # PageSave and LibraryWriteInput both take PageSummary, and each must keep
    # taking it.
    cases = [
        ("Add the cause", _SummaryOutcome(accepted=True, summary="Add the cause")),
        ("  Add\nthe\r\n  cause\t", _SummaryOutcome(accepted=True, summary="Add the cause")),
        ("‮Add the cause⁩", _SummaryOutcome(accepted=True, summary="Add the cause")),
        (" \n\t ", _SummaryOutcome(accepted=True, summary=None)),
        ("x" * 200, _SummaryOutcome(accepted=True, summary="x" * 200)),
        ("x" * 200 + "\n\n", _SummaryOutcome(accepted=True, summary="x" * 200)),
        ("x " * 101, _SummaryOutcome(accepted=False, summary=None)),
        ("x" * 201, _SummaryOutcome(accepted=False, summary=None)),
    ]
    save = {"base_version": 1, "body_markdown": FIRST, "save_id": str(uuid.uuid4())}
    write = {"kind": "findings", "title": "Clock test", "markdown": FIRST}
    for summary, expected in cases:
        assert _summary_outcome(model=PageSave, fields=save, summary=summary) == expected, summary
        assert _summary_outcome(model=LibraryWriteInput, fields=write, summary=summary) == expected, summary


@pytest.mark.usefixtures("handoff_held")
def test_a_byte_order_mark_and_crlf_are_kept_byte_for_byte_in_the_file_and_every_read(
    factory_home, write_report, library_api,
):
    page = write_report(markdown=FIRST)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    body = "﻿# Clock test\r\n\r\nThe clock drifts.\r\n"

    saved = _save(library_api=library_api, page_id=page.page_id, base_version=1, body=body)
    assert saved.json() == {"page_id": page.page_id, "version": 2, "concurrent_with": None}
    assert path.read_bytes() == b"\xef\xbb\xbf# Clock test\r\n\r\nThe clock drifts.\r\n"
    stored = library.get_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page.page_id)
    assert stored.body_markdown == body
    detail = library_api.get(f"{PAGES}/{page.page_id}").json()
    assert detail["body_markdown"].startswith("﻿")
    assert "\r\n" in detail["body_markdown"]
    assert (detail["body_markdown"], detail["version"], detail["file_state"]) == (body, 2, "ok")
    assert library_api.get(f"{PAGES}/{page.page_id}/versions/2").json()["body_markdown"] == body
    # The file holds the saved bytes, so no read finds an outside version.
    versions = _versions(library_api=library_api, page_id=page.page_id)
    assert [(version["version"], version["actor"]["kind"]) for version in versions] == [(2, "user"), (1, "session")]


@pytest.mark.usefixtures("handoff_held")
def test_a_save_to_a_work_items_note_page_writes_it(
    factory_home, factory_work_item_project, write_report, library_api,
):
    # write_report's setup runs the factory migrations, after the project's tables exist.
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Clock drift", text="The clock drifts.\n"),
    )
    path = _file(factory_home=factory_home, library_api=library_api, page_id=item.notes_page_id)
    body = "The clock drifts by 2 s.\n"

    saved = _save(library_api=library_api, page_id=item.notes_page_id, base_version=1, body=body)
    assert saved.json() == {"page_id": item.notes_page_id, "version": 2, "concurrent_with": None}
    detail = library_api.get(f"{PAGES}/{item.notes_page_id}").json()
    assert (detail["kind"], detail["body_markdown"], detail["work_item_id"]) == ("user_story", body, item.id)
    assert path.read_bytes() == body.encode()
