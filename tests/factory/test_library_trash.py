"""An archived page comes back with every version on Restore, and stays until the user deletes it."""

import asyncio
import hashlib
import logging
import sys
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.script import ScriptDirectory

from cowork import app_secret, server
from cowork.common import paths
from cowork.factory import library, library_purge, start, write_path
from cowork.factory.ask_records import Ask, RuleItem, ask_row
from cowork.factory.connection_rules import migration_engine
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.library import LibraryError, capture_outside_edits, get_agent_page
from cowork.factory.library_contracts import DELETABLE_KINDS, PAGE_KINDS
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.memory_versions import publish_rule_slots, save_rule_items
from cowork.factory.models import LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.watched_files import NamedFileSnapshot
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF
from tests.test_router_probe_lifespan import boot  # noqa: F401  (a fixture)

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
KEPT_KINDS = sorted(set(PAGE_KINDS) - DELETABLE_KINDS)


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _file(*, factory_home, page_id):
    path, = factory_home.rows(sql="SELECT project_id || '/' || path FROM library_pages WHERE page_id = ?", parameters=(page_id,))
    return factory_home.home / "library" / path[0]


def _listed_ids(*, library_api, **params):
    response = library_api.get(PAGES, params={"project_id": "alpha", **params})
    assert response.status_code == 200
    return {page["page_id"]: page for page in response.json()["pages"]}


def _version_count(*, factory_home, page_id):
    (count,), = factory_home.rows(sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(page_id,))
    return count


def _pending_version(*, factory_home, page_id):
    (pending,), = factory_home.rows(sql="SELECT pending_version FROM library_pages WHERE page_id = ?", parameters=(page_id,))
    return pending


def _read_as_agent(*, factory_home, page_id):
    return get_agent_page(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id="alpha", page_id=page_id,
        session_id="start-12", work_item_id="wi_12", coordinator=False,
    )


def _trash(*, library_api, page_id, headers=WINDOW):
    return library_api.delete(f"{PAGES}/{page_id}", headers=headers)


def _delete(*, library_api, page_id, headers=WINDOW):
    """Delete for good as the window does once its dialog said the page's file goes, which it says for every page
    of the store's Library folder."""
    return library_api.post(f"{PAGES}/{page_id}/delete", headers=headers, json={"keep_file": False})


def _trashed_at(*, factory_home, page_id, at):
    """Set when the page was archived, stored in the column's own format, as a Delete stores it."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(LibraryPageRow, page_id).trashed_at = at


def _days_ago(days):
    return datetime.now(UTC) - timedelta(days=days)


def _page_ids(*, factory_home):
    return {page_id for (page_id,) in factory_home.rows(sql="SELECT page_id FROM library_pages")}


def _delete_warnings(*, caplog):
    return [
        record for record in caplog.records
        if record.name in (library.__name__, library_purge.__name__) and record.levelno == logging.WARNING
    ]


@pytest.fixture
def clock_test(write_report):
    """Clock test at version 3, written by start-12 on work item 12."""
    page = write_report(markdown="one")
    write_report(markdown="two", base_version=1)
    write_report(markdown="three", base_version=2)
    return page.page_id


@pytest.fixture
def held_write(factory_home, clock_test, write_report, monkeypatch):
    """Clock test's version 4, saved while its file couldn't be written, so
    its pending marker stays and the file still holds version 3."""

    def unwritable(**_):
        raise PermissionError("the folder is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", unwritable)
        write_report(markdown="four", page_id=clock_test, base_version=3)
    assert _pending_version(factory_home=factory_home, page_id=clock_test) == 4
    assert _file(factory_home=factory_home, page_id=clock_test).read_bytes() == b"three"
    return clock_test


@pytest.mark.usefixtures("handoff_held")
def test_a_page_in_the_trash_leaves_every_list_and_library_read_and_keeps_its_file(factory_home, clock_test, library_api):
    path = _file(factory_home=factory_home, page_id=clock_test)
    before = datetime.now(UTC)
    moved = _trash(library_api=library_api, page_id=clock_test)
    after = datetime.now(UTC)
    assert moved.status_code == 204
    assert clock_test not in _listed_ids(library_api=library_api)
    assert clock_test not in _listed_ids(library_api=library_api, q="three")
    trashed = _listed_ids(library_api=library_api, include_trashed="true")[clock_test]
    trashed_at = datetime.fromisoformat(trashed["trashed_at"])
    assert before <= trashed_at <= after
    assert "purge_at" not in trashed
    assert path.read_bytes() == b"three"
    with pytest.raises(LibraryError) as refused:
        _read_as_agent(factory_home=factory_home, page_id=clock_test)
    assert refused.value.code == "not_found"
    for response in (
        library_api.get(f"{PAGES}/{clock_test}"),
        library_api.get(f"{PAGES}/{clock_test}/versions"),
        library_api.get(f"{PAGES}/{clock_test}/versions/1"),
        library_api.post(
            f"{PAGES}/{clock_test}/versions/1/restore", json={"base_version": 3, "restore_id": str(uuid.uuid4())},
            headers=WINDOW,
        ),
        library_api.post(f"{PAGES}/{clock_test}/read", json={"version": 3}, headers=WINDOW),
        library_api.post(f"{PAGES}/{clock_test}/file", headers=WINDOW),
        _trash(library_api=library_api, page_id=clock_test),
    ):
        assert response.status_code == 404, response.request.url
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_restore_puts_the_page_back_with_every_version(factory_home, clock_test, library_api):
    assert _trash(library_api=library_api, page_id=clock_test).status_code == 204
    restored = library_api.post(f"{PAGES}/{clock_test}/restore", headers=WINDOW)
    assert restored.status_code == 204
    listed = _listed_ids(library_api=library_api)[clock_test]
    assert (listed["trashed_at"], listed["head_version"]) == (None, 3)
    assert "purge_at" not in listed
    assert _read_as_agent(factory_home=factory_home, page_id=clock_test).version == 3
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    assert library_api.post(f"{PAGES}/{clock_test}/restore", headers=WINDOW).status_code == 404


@pytest.mark.usefixtures("handoff_held")
def test_archive_restore_and_delete_tell_an_open_library(factory_home, clock_test, library_api, monkeypatch):
    calls = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: calls.append("state"))
    _trash(library_api=library_api, page_id=clock_test)
    library_api.post(f"{PAGES}/{clock_test}/restore", headers=WINDOW)
    assert calls == ["state", "state"]
    _trash(library_api=library_api, page_id=clock_test)
    assert _delete(library_api=library_api, page_id=clock_test).status_code == 204
    assert calls == ["state"] * 4


# write_report runs the factory migrations.
@pytest.mark.usefixtures("handoff_held", "write_report")
@pytest.mark.parametrize("kind", sorted(PAGE_KINDS))
def test_every_deletable_kind_moves_to_the_trash_and_every_other_kind_stays(
    factory_home, library_api, page_of_kind, kind,
):
    page_id = page_of_kind(kind=kind)
    path = _file(factory_home=factory_home, page_id=page_id)
    response = _trash(library_api=library_api, page_id=page_id)
    (trashed_at,), = factory_home.rows(sql="SELECT trashed_at FROM library_pages WHERE page_id = ?", parameters=(page_id,))
    if kind in DELETABLE_KINDS:
        assert response.status_code == 204
        assert trashed_at is not None
    else:
        assert response.status_code == 409
        assert response.json()["detail"] == {"error": "kind_not_deletable"}
        assert trashed_at is None
    assert path.read_bytes() == f"# {kind}\n".encode()


def test_the_kept_kinds_are_the_note_and_the_project_pages():
    assert KEPT_KINDS == ["context", "log", "readme", "resume", "state", "user_story"]
    # No page of kind prompt can be stored with a file, and Delete would refuse one.
    assert "prompt" not in DELETABLE_KINDS


@pytest.mark.parametrize("held", [True, False], ids=["handoff", "no-handoff"])
def test_archive_restore_delete_and_restore_file_without_the_window_proof_are_403_and_change_nothing(
    factory_home, clock_test, library_api, request, held,
):
    if held:
        request.getfixturevalue("handoff_held")
    path = _file(factory_home=factory_home, page_id=clock_test)
    path.unlink()
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        for response in (
            _trash(library_api=library_api, page_id=clock_test, headers=headers),
            library_api.post(f"{PAGES}/{clock_test}/file", headers=headers),
        ):
            assert response.status_code == 403
            assert response.json()["detail"] == "window_proof_required"
    assert not path.exists()
    assert factory_home.rows(sql="SELECT trashed_at FROM library_pages WHERE page_id = ?", parameters=(clock_test,)) == [(None,)]
    if held:
        assert _trash(library_api=library_api, page_id=clock_test).status_code == 204
    else:
        _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(1))
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        for refused in (
            library_api.post(f"{PAGES}/{clock_test}/restore", headers=headers),
            _delete(library_api=library_api, page_id=clock_test, headers=headers),
        ):
            assert refused.status_code == 403
            assert refused.json()["detail"] == "window_proof_required"
    (trashed_at,), = factory_home.rows(sql="SELECT trashed_at FROM library_pages WHERE page_id = ?", parameters=(clock_test,))
    assert trashed_at is not None
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_archive_restore_and_delete_are_404_for_an_unknown_page_and_another_owners_page(
    factory_home, write_report, library_api,
):
    others = write_report(owner="someone-else", title="Not yours")
    for page_id in ("pg_missing", others.page_id, "pg_é"):
        assert _trash(library_api=library_api, page_id=page_id).status_code == 404
        assert library_api.post(f"{PAGES}/{page_id}/restore", headers=WINDOW).status_code == 404
        deleted = _delete(library_api=library_api, page_id=page_id)
        assert (deleted.status_code, deleted.json()["detail"]) == (404, "not_found")
    _trashed_at(factory_home=factory_home, page_id=others.page_id, at=_days_ago(1))
    assert _delete(library_api=library_api, page_id=others.page_id).status_code == 404
    assert others.page_id in _page_ids(factory_home=factory_home)
    assert _version_count(factory_home=factory_home, page_id=others.page_id) == 1


@pytest.mark.usefixtures("handoff_held")
def test_an_agent_write_while_its_page_is_in_the_trash_starts_a_new_page(factory_home, clock_test, write_report, library_api):
    _trash(library_api=library_api, page_id=clock_test)
    with pytest.raises(LibraryError) as refused:
        write_report(markdown="four", page_id=clock_test, base_version=3)
    # The agent's own page reads as gone, as library_read answers, not as another writer's page.
    assert refused.value.code == "not_found"
    fresh = write_report(markdown="a new start")
    assert fresh.page_id != clock_test and fresh.version == 1
    library_api.post(f"{PAGES}/{clock_test}/restore", headers=WINDOW)
    # Two listed pages now share the title, and the newer one takes the write.
    again = write_report(markdown="a second save", base_version=1)
    assert (again.page_id, again.version) == (fresh.page_id, 2)
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_the_start_check_skips_a_page_in_the_trash_without_reading_its_file(factory_home, clock_test, library_api, monkeypatch):
    _trash(library_api=library_api, page_id=clock_test)
    path = _file(factory_home=factory_home, page_id=clock_test)
    path.write_bytes(b"edited while in the Trash")
    read, read_whole = library._page_snapshot, library_purge._whole_file
    names = []

    def recorded(*, location, **options):
        names.append(location.name)
        return read(location=location, **options)

    def recorded_whole(*, folder, name):
        names.append(name)
        return read_whole(folder=folder, name=name)

    monkeypatch.setattr(library, "_page_snapshot", recorded)
    monkeypatch.setattr(library_purge, "_whole_file", recorded_whole)
    capture_outside_edits(db_uri=factory_home.db_uri)
    assert path.name not in names
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_the_start_check_leaves_a_page_moved_to_the_trash_while_it_ran(factory_home, clock_test, monkeypatch):
    path = _file(factory_home=factory_home, page_id=clock_test)
    path.write_bytes(b"edited outside Cowork")
    read = library_purge._whole_file
    reads = []

    def trashed_during_the_read(*, folder, name):
        # The check's first read takes no lock, so the page can move to the Trash meanwhile.
        if name == path.name:
            reads.append(name)
            _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(0))
        return read(folder=folder, name=name)

    monkeypatch.setattr(library_purge, "_whole_file", trashed_during_the_read)
    capture_outside_edits(db_uri=factory_home.db_uri)
    assert reads == [path.name]
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_the_file_check_answers_missing_for_a_page_in_the_trash_without_reading_its_file(
    factory_home, clock_test, library_api, monkeypatch,
):
    _trash(library_api=library_api, page_id=clock_test)
    names = []

    def recorded(*, location):
        names.append(location.name)
        return NamedFileSnapshot(b"three")

    monkeypatch.setattr(library, "_page_snapshot", recorded)
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=clock_test) == "missing"
    assert names == []


@pytest.mark.usefixtures("handoff_held")
def test_a_page_in_the_trash_keeps_its_pending_write_and_its_file_through_a_list_and_a_start(
    factory_home, held_write, library_api,
):
    assert _trash(library_api=library_api, page_id=held_write).status_code == 204
    path = _file(factory_home=factory_home, page_id=held_write)
    path.write_bytes(b"edited while in the Trash")
    assert held_write in _listed_ids(library_api=library_api, include_trashed="true")
    assert (_version_count(factory_home=factory_home, page_id=held_write), path.read_bytes()) == (
        4, b"edited while in the Trash",
    )
    write_path.dispose_engines()
    start.after_public_migrations(db_uri=factory_home.db_uri)
    assert (_version_count(factory_home=factory_home, page_id=held_write), path.read_bytes()) == (
        4, b"edited while in the Trash",
    )
    assert _pending_version(factory_home=factory_home, page_id=held_write) == 4


@pytest.mark.usefixtures("handoff_held")
def test_restore_publishes_the_write_its_page_held_in_the_trash(factory_home, held_write, library_api):
    assert _trash(library_api=library_api, page_id=held_write).status_code == 204
    assert library_api.post(f"{PAGES}/{held_write}/restore", headers=WINDOW).status_code == 204
    assert _file(factory_home=factory_home, page_id=held_write).read_bytes() == b"four"
    assert _pending_version(factory_home=factory_home, page_id=held_write) is None
    assert _version_count(factory_home=factory_home, page_id=held_write) == 4


@pytest.mark.usefixtures("handoff_held")
def test_a_page_archived_31_days_ago_stays_through_a_start(factory_home, clock_test, library_api):
    path = _file(factory_home=factory_home, page_id=clock_test)
    assert _trash(library_api=library_api, page_id=clock_test).status_code == 204
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))

    write_path.dispose_engines()
    start.after_public_migrations(db_uri=factory_home.db_uri)

    assert clock_test in _listed_ids(library_api=library_api, include_trashed="true")
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    assert path.read_bytes() == b"three"
    # Nothing removes an archived page on a timer while the sidecar runs either.
    assert not hasattr(library_purge, "purge_trash_hourly")


@pytest.mark.usefixtures("handoff_held")
def test_delete_removes_an_archived_page_with_its_file_and_keeps_a_blob_another_page_names(
    factory_home, clock_test, write_report, library_api,
):
    # Fixture notes shares version 1's body with Clock test, so that blob must stay.
    fixture_notes = write_report(title="Fixture notes", markdown="one")
    other = write_report(title="Archived too", markdown="other")
    path = _file(factory_home=factory_home, page_id=clock_test)
    for page_id in (clock_test, other.page_id):
        assert _trash(library_api=library_api, page_id=page_id).status_code == 204

    deleted = _delete(library_api=library_api, page_id=clock_test)

    assert (deleted.status_code, deleted.content) == (204, b"")
    assert clock_test not in _page_ids(factory_home=factory_home)
    assert clock_test not in _listed_ids(library_api=library_api, include_trashed="true")
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 0
    assert not path.exists()
    blobs = {row[0] for row in factory_home.rows(sql="SELECT sha256 FROM page_blobs")}
    assert _sha256(b"one") in blobs
    assert not {_sha256(b"two"), _sha256(b"three")} & blobs
    assert _version_count(factory_home=factory_home, page_id=fixture_notes.page_id) == 1
    assert _version_count(factory_home=factory_home, page_id=other.page_id) == 1
    assert _file(factory_home=factory_home, page_id=other.page_id).read_bytes() == b"other"
    assert _delete(library_api=library_api, page_id=clock_test).status_code == 404


@pytest.mark.usefixtures("handoff_held")
def test_delete_refuses_a_listed_page_with_409_not_archived_and_changes_nothing(factory_home, clock_test, library_api):
    path = _file(factory_home=factory_home, page_id=clock_test)
    refused = _delete(library_api=library_api, page_id=clock_test)
    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "not_archived"})
    assert clock_test in _listed_ids(library_api=library_api)
    assert factory_home.rows(sql="SELECT trashed_at FROM library_pages WHERE page_id = ?", parameters=(clock_test,)) == [(None,)]
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    assert path.read_bytes() == b"three"


@pytest.mark.usefixtures("handoff_held")
def test_deleting_a_page_keeps_the_bytes_of_a_saved_project_rule(
    factory_home, factory_work_item_project, write_report, library_api,
):
    uri = factory_home.db_uri
    project = factory_work_item_project
    markdown = "## Always\n- Use ISO dates.\n"
    page_id = write_report(project=project, markdown=markdown).page_id
    page_file = _file(factory_home=factory_home, page_id=page_id)
    ask = ask_row(
        ask=Ask(ask_id="iso-dates", kind="rule_proposal", session_id="start-12", summary="Dates", answerable_in=["inbox"]),
        source="sidecar", user_id="owner", project_id=project,
    )
    item = RuleItem(scope="project", slot="rules", rule_kind="always", text="Use ISO dates.",
                    quote="Use ISO dates.", quote_turn_id="turn-1", decision="save")
    with write_transaction(db_uri=uri) as session:
        project_path = memory_project_path(session=session, project_id=project)
        project_path.mkdir(parents=True, exist_ok=True)
        save_rule_items(session=session, db_uri=uri, ask=ask, items=[item], at=datetime.now(UTC))

    assert _trash(library_api=library_api, page_id=page_id).status_code == 204
    assert _delete(library_api=library_api, page_id=page_id).status_code == 204
    assert page_id not in _page_ids(factory_home=factory_home)
    assert _version_count(factory_home=factory_home, page_id=page_id) == 0
    assert not page_file.exists()
    publish_rule_slots(db_uri=uri, ask_id=ask.ask_id)
    assert (project_path / ".anton" / "memory" / "rules.md").read_bytes() == markdown.encode()


@pytest.mark.usefixtures("handoff_held")
def test_a_delete_that_cannot_remove_the_file_is_409_and_leaves_the_page_archived(
    factory_home, clock_test, library_api, monkeypatch,
):
    _trash(library_api=library_api, page_id=clock_test)
    path = _file(factory_home=factory_home, page_id=clock_test)

    def refused(*_):
        raise PermissionError("the folder is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "dir_unlink", refused)
        response = _delete(library_api=library_api, page_id=clock_test)
    assert (response.status_code, response.json()["detail"]) == (409, {"error": "page_file_unwritable"})
    assert path.exists()
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    assert clock_test in _listed_ids(library_api=library_api, include_trashed="true")
    assert _delete(library_api=library_api, page_id=clock_test).status_code == 204
    assert not path.exists()
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links")
@pytest.mark.usefixtures("handoff_held")
def test_a_link_on_the_way_to_the_file_refuses_the_delete(factory_home, clock_test, library_api):
    _trash(library_api=library_api, page_id=clock_test)
    path = _file(factory_home=factory_home, page_id=clock_test)
    kind_folder = path.parent
    elsewhere = factory_home.home / "elsewhere"
    kind_folder.rename(elsewhere)
    kind_folder.symlink_to(elsewhere, target_is_directory=True)
    response = _delete(library_api=library_api, page_id=clock_test)
    assert (response.status_code, response.json()["detail"]) == (409, {"error": "page_file_unwritable"})
    assert (elsewhere / path.name).read_bytes() == b"three"
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    kind_folder.unlink()
    elsewhere.rename(kind_folder)
    assert _delete(library_api=library_api, page_id=clock_test).status_code == 204
    assert not path.exists()
    assert clock_test not in _page_ids(factory_home=factory_home)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("file_there", [True, False], ids=["file", "already-gone"])
def test_the_delete_syncs_the_folder_after_the_unlink_and_before_the_rows_go(
    factory_home, clock_test, library_api, monkeypatch, file_there,
):
    _trash(library_api=library_api, page_id=clock_test)
    path = _file(factory_home=factory_home, page_id=clock_test)
    if not file_there:
        # An earlier delete's unlink, which a crash may have left unsynced.
        path.unlink()
    steps = []
    unlink = library_purge.dir_unlink
    sync = library_purge.dir_fsync

    def recorded_unlink(folder, name):
        steps.append(("unlink", name))
        unlink(folder, name)

    def recorded_sync(folder):
        steps.append(("sync", folder.path, clock_test in _page_ids(factory_home=factory_home)))
        sync(folder)

    monkeypatch.setattr(library_purge, "dir_unlink", recorded_unlink)
    monkeypatch.setattr(library_purge, "dir_fsync", recorded_sync)
    assert _delete(library_api=library_api, page_id=clock_test).status_code == 204
    # The sync comes while the page's row is still committed, so the rows go only after it.
    assert steps == [("unlink", path.name), ("sync", path.parent, True)]
    assert not path.exists()
    assert clock_test not in _page_ids(factory_home=factory_home)


@pytest.mark.usefixtures("handoff_held")
def test_a_folder_that_cannot_sync_is_logged_and_the_page_still_goes(
    factory_home, clock_test, library_api, monkeypatch, caplog,
):
    _trash(library_api=library_api, page_id=clock_test)
    path = _file(factory_home=factory_home, page_id=clock_test)

    def unsyncable(_folder):
        raise OSError("the volume can't sync a folder")

    monkeypatch.setattr(library_purge, "dir_fsync", unsyncable)
    with caplog.at_level(logging.WARNING):
        assert _delete(library_api=library_api, page_id=clock_test).status_code == 204
    warning, = _delete_warnings(caplog=caplog)
    assert (warning.event, warning.page_id) == ("factory_library_delete_sync", clock_test)
    assert not path.exists()
    assert clock_test not in _page_ids(factory_home=factory_home)


@pytest.mark.usefixtures("handoff_held")
def test_the_delete_removes_the_temporary_copy_a_crashed_publish_left(
    factory_home, clock_test, write_report, library_api, monkeypatch,
):
    path = _file(factory_home=factory_home, page_id=clock_test)

    def crash(*_):
        raise OSError("the process died before the rename")

    # A publish that dies between its write and its rename, a swap where the volume swaps, leaves its temporary
    # copy behind.
    with monkeypatch.context() as patch:
        patch.setattr(paths, "dir_replace", crash)
        patch.setattr(paths, "dir_swap", crash)
        patch.setattr(paths, "dir_unlink", lambda *_: None)
        write_report(markdown="four", page_id=clock_test, base_version=3)
    leftover, = (entry for entry in path.parent.iterdir() if entry.name.endswith(".tmp"))
    assert leftover.read_bytes() == b"four"
    # An earlier build named its copy ``.<name>.<uuid4 hex>.tmp``. In the store's Library folder, Cowork's own, a
    # crash there left one that goes too.
    legacy = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    legacy.write_bytes(b"three")
    # Names that only look like a copy of this page's file belong to someone else: a copy of another file
    # beside it, and an editor's own temporary file.
    others = [
        path.parent / f"{paths._staged_copy_prefix(f'{path.name}x')}{'0' * 16}.tmp",
        path.parent / f"{paths._staged_copy_prefix(path.name)}draft.tmp",
        path.parent / f".{path.name}x.{'0' * 32}.tmp",
        path.parent / f".{path.name}.{'0' * 31}.tmp",
        path.parent / f".{path.name}.draft.tmp",
    ]
    for other in others:
        other.write_bytes(b"not this page's")
    _trash(library_api=library_api, page_id=clock_test)
    assert _delete(library_api=library_api, page_id=clock_test).status_code == 204
    assert not path.exists()
    assert not leftover.exists()
    assert not legacy.exists()
    assert all(other.read_bytes() == b"not this page's" for other in others)


async def test_the_lifespan_runs_no_library_purge(boot, factory_home, monkeypatch):  # noqa: F811
    from cowork.factory import ask_broker, environment, lineage

    app, _order, _probe = boot()
    store = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=store)
    monkeypatch.setattr(server, "run_dev_setup", lambda: store)
    monkeypatch.setattr(ask_broker, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    monkeypatch.setattr(environment, "factory_owner_user_id", lambda: None)
    async with server.lifespan(app):
        names = {running.get_coro().__name__ for running in asyncio.all_tasks()}
    assert "watch_library" in names
    assert "index_library_text" in names
    assert "purge_trash_hourly" not in names


@pytest.mark.usefixtures("handoff_held")
def test_a_downgrade_drops_trashed_at_and_its_index_and_keeps_every_page(factory_home, clock_test, library_api):
    assert _trash(library_api=library_api, page_id=clock_test).status_code == 204
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection

            def schema():
                columns = {row[1] for row in connection.exec_driver_sql("PRAGMA table_info(library_pages)")}
                indexes = {row[1] for row in connection.exec_driver_sql("PRAGMA index_list(library_pages)")}
                return "trashed_at" in columns, "ix_library_trashed" in indexes

            assert schema() == (True, True)
            parent = ScriptDirectory.from_config(config).get_revision("c6f39bddcce9").down_revision
            command.downgrade(config, parent)
            assert schema() == (False, False)
            assert connection.exec_driver_sql("SELECT page_id FROM library_pages").all() == [(clock_test,)]
            command.upgrade(config, "heads")
            assert schema() == (True, True)
    finally:
        engine.dispose()
    # A rollback forgets the Trash, so the page comes back listed.
    assert factory_home.rows(sql="SELECT trashed_at FROM library_pages WHERE page_id = ?", parameters=(clock_test,)) == [(None,)]
