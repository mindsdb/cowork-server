"""A page's history lists every version, and a restore saves an old one as a new version."""

import hashlib

import pytest

from cowork import app_secret
from cowork.factory import events, library
from cowork.factory.event_stream import append_event
from cowork.factory.notifier import notifier_for
from cowork.factory.records import launch_pick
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


def _restore(*, library_api, page_id, version, base_version, headers=WINDOW):
    return library_api.post(
        f"{PAGES}/{page_id}/versions/{version}/restore", json={"base_version": base_version}, headers=headers,
    )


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

    monkeypatch.setattr(library, "_read_page_file", unreadable)
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "page_file_unreadable"}
    monkeypatch.setattr(library, "_read_page_file", lambda **_: "too_large")
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "page_file_too_large"
    monkeypatch.setattr(library, "_read_page_file", lambda **_: "link")
    refused = _restore(library_api=library_api, page_id=clock_test, version=2, base_version=4)
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "page_file_link"}
    count = factory_home.rows(sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(clock_test,))
    assert count == [(4,)]
    assert path.read_bytes() == before


def _launch(*, factory_home, session_id, name, work_item_id, **data):
    append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="alpha", session_id=session_id, work_item_id=work_item_id, harness="claude_code",
        source="launcher", data=events.SessionLaunchingData(name=name, flow_agent="start_work", mode="manual", **data),
    ))


def _update(*, factory_home, page_id, markdown, base_version):
    """Save a version as ``update-7``, an agent started to update the page from its own work item."""
    pick = events.HarnessPick(harness="claude_code", launch_mode="own_login", mode="manual")
    _launch(factory_home=factory_home, session_id="update-7", name="start-work-7", work_item_id="wi_7",
            launch=launch_pick(launched=pick), started_by="library_update", update_page_id=page_id)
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
        names[number] = (version["actor"]["kind"], version.get("actor_name", "absent"))
    assert names == {
        1: ("session", "start-work-12"), 2: ("session", "start-work-7"), 3: ("external", "absent"), 4: ("user", "absent"),
    }


def test_an_update_agents_save_leaves_the_writers_answer_date(factory_home, write_report, library_api):
    page = write_report(markdown=FIRST, asked="Why does the clock drift?")
    answered = library_api.get(f"{PAGES}/{page.page_id}").json()["answered_at"]
    assert answered is not None
    _update(factory_home=factory_home, page_id=page.page_id, markdown=SECOND, base_version=1)
    detail = library_api.get(f"{PAGES}/{page.page_id}").json()
    assert (detail["version"], detail["asked"], detail["answered_at"]) == (2, "Why does the clock drift?", answered)
    assert detail["updated_at"] != detail["answered_at"]
