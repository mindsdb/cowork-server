"""A page moves to the Trash for 30 days, comes back with every version on Restore, and then goes for good."""

import asyncio
import hashlib
import logging
import sys
import time
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.script import ScriptDirectory

from cowork import app_secret, server
from cowork.common import paths
from cowork.factory import connection_rules, library, library_purge, start, write_path
from cowork.factory.ask_records import Ask, RuleItem, ask_row
from cowork.factory.connection_rules import migration_engine
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.library import LibraryError, capture_outside_edits, get_agent_page
from cowork.factory.library_contracts import DELETABLE_KINDS, PAGE_KINDS
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.memory_versions import publish_rule_slots, save_rule_items
from cowork.factory.models import LibraryPageRow
from cowork.factory.notifier import notifier_for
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


def _trashed_at(*, factory_home, page_id, at):
    """Set when the page moved to the Trash, stored in the column's own format, as a Delete stores it."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(LibraryPageRow, page_id).trashed_at = at


def _days_ago(days):
    return datetime.now(UTC) - timedelta(days=days)


def _page_ids(*, factory_home):
    return {page_id for (page_id,) in factory_home.rows(sql="SELECT page_id FROM library_pages")}


def _purge_warnings(*, caplog):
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
    assert datetime.fromisoformat(trashed["purge_at"]) == trashed_at + timedelta(days=30)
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
    assert (listed["trashed_at"], listed["purge_at"], listed["head_version"]) == (None, None, 3)
    assert _read_as_agent(factory_home=factory_home, page_id=clock_test).version == 3
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    assert library_api.post(f"{PAGES}/{clock_test}/restore", headers=WINDOW).status_code == 404


@pytest.mark.usefixtures("handoff_held")
def test_trash_and_restore_tell_an_open_library(factory_home, clock_test, library_api, monkeypatch):
    calls = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: calls.append("state"))
    _trash(library_api=library_api, page_id=clock_test)
    library_api.post(f"{PAGES}/{clock_test}/restore", headers=WINDOW)
    assert calls == ["state", "state"]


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
    assert KEPT_KINDS == ["context", "log", "note", "readme", "resume", "state"]
    # No page of kind prompt can be stored with a file, and Delete would refuse one.
    assert "prompt" not in DELETABLE_KINDS


@pytest.mark.parametrize("held", [True, False], ids=["handoff", "no-handoff"])
def test_trash_restore_and_restore_file_without_the_window_proof_are_403_and_change_nothing(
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
        refused = library_api.post(f"{PAGES}/{clock_test}/restore", headers=headers)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
    (trashed_at,), = factory_home.rows(sql="SELECT trashed_at FROM library_pages WHERE page_id = ?", parameters=(clock_test,))
    assert trashed_at is not None
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_trash_is_404_for_an_unknown_page_and_another_owners_page(write_report, library_api):
    others = write_report(owner="someone-else", title="Not yours")
    for page_id in ("pg_missing", others.page_id, "pg_é"):
        assert _trash(library_api=library_api, page_id=page_id).status_code == 404
        assert library_api.post(f"{PAGES}/{page_id}/restore", headers=WINDOW).status_code == 404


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
    read = library._read_page_file
    names = []

    def recorded(*, location):
        names.append(location.name)
        return read(location=location)

    monkeypatch.setattr(library, "_read_page_file", recorded)
    capture_outside_edits(db_uri=factory_home.db_uri)
    assert path.name not in names
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_the_start_check_leaves_a_page_moved_to_the_trash_while_it_ran(factory_home, clock_test, monkeypatch):
    _file(factory_home=factory_home, page_id=clock_test).write_bytes(b"edited outside Cowork")
    read = library._read_page_file

    def trashed_during_the_read(*, location):
        _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(0))
        return read(location=location)

    monkeypatch.setattr(library, "_read_page_file", trashed_during_the_read)
    capture_outside_edits(db_uri=factory_home.db_uri)
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3


@pytest.mark.usefixtures("handoff_held")
def test_the_file_check_answers_missing_for_a_page_in_the_trash_without_reading_its_file(
    factory_home, clock_test, library_api, monkeypatch,
):
    _trash(library_api=library_api, page_id=clock_test)
    names = []

    def recorded(*, location):
        names.append(location.name)
        return b"three"

    monkeypatch.setattr(library, "_read_page_file", recorded)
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
def test_the_next_start_purges_a_page_due_with_its_file_and_keeps_a_blob_another_page_names(
    factory_home, clock_test, write_report, library_api,
):
    # Fixture notes shares version 1's body with Clock test, so that blob must stay.
    fixture_notes = write_report(title="Fixture notes", markdown="one")
    recent = write_report(title="Trashed yesterday", markdown="recent")
    path = _file(factory_home=factory_home, page_id=clock_test)
    for page_id in (clock_test, recent.page_id):
        assert _trash(library_api=library_api, page_id=page_id).status_code == 204
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))
    _trashed_at(factory_home=factory_home, page_id=recent.page_id, at=_days_ago(29))

    write_path.dispose_engines()
    start.after_public_migrations(db_uri=factory_home.db_uri)

    assert clock_test not in _page_ids(factory_home=factory_home)
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 0
    assert not path.exists()
    blobs = {row[0] for row in factory_home.rows(sql="SELECT sha256 FROM page_blobs")}
    assert _sha256(b"one") in blobs
    assert not {_sha256(b"two"), _sha256(b"three")} & blobs
    assert _version_count(factory_home=factory_home, page_id=fixture_notes.page_id) == 1
    assert _version_count(factory_home=factory_home, page_id=recent.page_id) == 1
    assert _file(factory_home=factory_home, page_id=recent.page_id).read_bytes() == b"recent"


@pytest.mark.usefixtures("handoff_held")
def test_purging_a_page_keeps_the_bytes_of_a_saved_project_rule(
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
    _trashed_at(factory_home=factory_home, page_id=page_id, at=_days_ago(31))
    assert library_purge.purge_trash(db_uri=uri) == 1
    assert page_id not in _page_ids(factory_home=factory_home)
    assert _version_count(factory_home=factory_home, page_id=page_id) == 0
    assert not page_file.exists()
    publish_rule_slots(db_uri=uri, ask_id=ask.ask_id)
    assert (project_path / ".anton" / "memory" / "rules.md").read_bytes() == markdown.encode()


@pytest.mark.usefixtures("handoff_held")
def test_the_purge_takes_a_page_a_minute_past_its_30_days_and_keeps_one_a_minute_short(
    factory_home, clock_test, write_report, library_api,
):
    short = write_report(title="A minute short", markdown="short")
    for page_id in (clock_test, short.page_id):
        assert _trash(library_api=library_api, page_id=page_id).status_code == 204
    now = datetime.now(UTC)
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=now - timedelta(days=30, minutes=1))
    _trashed_at(factory_home=factory_home, page_id=short.page_id, at=now - timedelta(days=30) + timedelta(minutes=1))
    assert library_purge.purge_trash(db_uri=factory_home.db_uri, now=now) == 1
    remaining = _page_ids(factory_home=factory_home)
    assert clock_test not in remaining
    assert short.page_id in remaining
    assert _file(factory_home=factory_home, page_id=short.page_id).read_bytes() == b"short"


@pytest.mark.usefixtures("handoff_held")
def test_the_running_purge_counts_its_pages_and_tells_an_open_library(factory_home, clock_test, library_api, monkeypatch):
    calls = []
    _trash(library_api=library_api, page_id=clock_test)
    _file(factory_home=factory_home, page_id=clock_test).unlink()
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: calls.append("state"))
    now = datetime.now(UTC)
    assert library_purge.purge_trash(db_uri=factory_home.db_uri, now=now + timedelta(days=29)) == 0
    assert calls == []
    assert library_purge.purge_trash(db_uri=factory_home.db_uri, now=now + timedelta(days=31)) == 1
    assert calls == ["state"]
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 0


@pytest.mark.usefixtures("handoff_held")
def test_a_running_purge_that_fails_partway_still_tells_an_open_library(
    factory_home, clock_test, write_report, library_api, monkeypatch,
):
    also_due = write_report(title="Also due", markdown="also due")
    for page_id in (clock_test, also_due.page_id):
        assert _trash(library_api=library_api, page_id=page_id).status_code == 204
        _trashed_at(factory_home=factory_home, page_id=page_id, at=_days_ago(31))
    calls = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: calls.append("state"))
    purge_page = library_purge._purge_page
    purged = []

    def fails_after_the_first(**kwargs):
        if purged:
            raise RuntimeError("the store went away")
        purged.append(kwargs["page_id"])
        return purge_page(**kwargs)

    monkeypatch.setattr(library_purge, "_purge_page", fails_after_the_first)
    with pytest.raises(RuntimeError):
        library_purge.purge_trash(db_uri=factory_home.db_uri)
    assert calls == ["state"]
    first, = purged
    remaining = _page_ids(factory_home=factory_home)
    assert first not in remaining
    assert {clock_test, also_due.page_id} - {first} <= remaining


@pytest.mark.usefixtures("handoff_held")
def test_a_purge_that_cannot_remove_the_file_leaves_the_page_for_the_next_purge(
    factory_home, clock_test, library_api, monkeypatch,
):
    _trash(library_api=library_api, page_id=clock_test)
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))
    path = _file(factory_home=factory_home, page_id=clock_test)

    def refused(*_):
        raise PermissionError("the folder is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "dir_unlink", refused)
        library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    assert path.exists()
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    assert not path.exists()
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links")
@pytest.mark.usefixtures("handoff_held")
def test_a_link_on_the_way_to_the_file_leaves_the_page_for_the_next_purge(
    factory_home, clock_test, library_api, caplog,
):
    _trash(library_api=library_api, page_id=clock_test)
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))
    path = _file(factory_home=factory_home, page_id=clock_test)
    kind_folder = path.parent
    elsewhere = factory_home.home / "elsewhere"
    kind_folder.rename(elsewhere)
    kind_folder.symlink_to(elsewhere, target_is_directory=True)
    with caplog.at_level(logging.WARNING):
        library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    warning, = _purge_warnings(caplog=caplog)
    assert (warning.event, warning.page_id) == ("factory_library_purge", clock_test)
    assert (elsewhere / path.name).read_bytes() == b"three"
    assert _version_count(factory_home=factory_home, page_id=clock_test) == 3
    kind_folder.unlink()
    elsewhere.rename(kind_folder)
    library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    assert not path.exists()
    assert clock_test not in _page_ids(factory_home=factory_home)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("file_there", [True, False], ids=["file", "already-gone"])
def test_the_purge_syncs_the_folder_after_the_unlink_and_before_the_rows_go(
    factory_home, clock_test, library_api, monkeypatch, file_there,
):
    _trash(library_api=library_api, page_id=clock_test)
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))
    path = _file(factory_home=factory_home, page_id=clock_test)
    if not file_there:
        # An earlier purge's unlink, which a crash may have left unsynced.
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
    library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    # The sync comes while the page's row is still committed, so the rows go only after it.
    assert steps == [("unlink", path.name), ("sync", path.parent, True)]
    assert not path.exists()
    assert clock_test not in _page_ids(factory_home=factory_home)


@pytest.mark.usefixtures("handoff_held")
def test_a_folder_that_cannot_sync_is_logged_and_the_page_still_goes(
    factory_home, clock_test, library_api, monkeypatch, caplog,
):
    _trash(library_api=library_api, page_id=clock_test)
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))
    path = _file(factory_home=factory_home, page_id=clock_test)

    def unsyncable(_folder):
        raise OSError("the volume can't sync a folder")

    monkeypatch.setattr(library_purge, "dir_fsync", unsyncable)
    with caplog.at_level(logging.WARNING):
        library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    warning, = _purge_warnings(caplog=caplog)
    assert (warning.event, warning.page_id) == ("factory_library_purge_sync", clock_test)
    assert not path.exists()
    assert clock_test not in _page_ids(factory_home=factory_home)


@pytest.mark.usefixtures("handoff_held")
def test_the_purge_removes_the_temporary_copy_a_crashed_publish_left(
    factory_home, clock_test, write_report, library_api, monkeypatch,
):
    path = _file(factory_home=factory_home, page_id=clock_test)

    def crash(*_):
        raise OSError("the process died before the rename")

    # A publish that dies between its write and its rename leaves its temporary copy behind.
    with monkeypatch.context() as patch:
        patch.setattr(paths, "dir_replace", crash)
        patch.setattr(paths, "dir_unlink", lambda *_: None)
        write_report(markdown="four", page_id=clock_test, base_version=3)
    leftover, = (entry for entry in path.parent.iterdir() if entry.name.endswith(".tmp"))
    assert leftover.read_bytes() == b"four"
    # Names that only look like a copy of this page's file belong to someone else: a copy of another file
    # beside it, and an editor's own temporary file.
    others = [
        path.parent / f"{paths._staged_copy_prefix(f'{path.name}x')}{'0' * 16}.tmp",
        path.parent / f"{paths._staged_copy_prefix(path.name)}draft.tmp",
        path.parent / f".{path.name}.{'0' * 32}.tmp",
    ]
    for other in others:
        other.write_bytes(b"not this page's")
    _trash(library_api=library_api, page_id=clock_test)
    _trashed_at(factory_home=factory_home, page_id=clock_test, at=_days_ago(31))
    library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
    assert not path.exists()
    assert not leftover.exists()
    assert all(other.read_bytes() == b"not this page's" for other in others)


@pytest.mark.usefixtures("handoff_held")
def test_a_held_writer_stops_the_start_purge_once_instead_of_waiting_per_page(
    factory_home, write_report, library_api, monkeypatch, caplog,
):
    busy_timeout_s = 0.5
    pages = [write_report(title=f"Page {index}", markdown=f"page {index}").page_id for index in range(8)]
    for page_id in pages:
        assert _trash(library_api=library_api, page_id=page_id).status_code == 204
        _trashed_at(factory_home=factory_home, page_id=page_id, at=_days_ago(31))
    write_path.dispose_engines()
    monkeypatch.setattr(write_path, "APP_RULES", connection_rules.ConnectionRules(
        foreign_keys=True, busy_timeout_ms=int(busy_timeout_s * 1000),
    ))
    # A start that waited once per page would take 8 busy timeouts.
    bound_s = len(pages) * busy_timeout_s / 2
    with closing(factory_home.connect()) as other:
        other.execute("BEGIN IMMEDIATE")
        with caplog.at_level(logging.WARNING):
            began = time.monotonic()
            library_purge.purge_trash_at_start(db_uri=factory_home.db_uri)
            assert time.monotonic() - began < bound_s
    warning, = _purge_warnings(caplog=caplog)
    assert (warning.event, warning.unpurged_pages) == ("factory_library_start_purge_busy", len(pages))
    assert set(pages) <= _page_ids(factory_home=factory_home)
    assert all(_file(factory_home=factory_home, page_id=page_id).exists() for page_id in pages)


async def test_the_running_purge_checks_every_hour_and_outlives_a_failed_run(monkeypatch):
    waits = []
    runs = []

    async def wait(seconds):
        waits.append(seconds)
        if len(waits) > 2:
            raise asyncio.CancelledError

    def purge(*, db_uri):
        runs.append(db_uri)
        if len(runs) == 1:
            raise OSError("the store is busy")
        return 0

    monkeypatch.setattr(library_purge, "asyncio", SimpleNamespace(sleep=wait, to_thread=asyncio.to_thread))
    monkeypatch.setattr(library_purge, "purge_trash", purge)
    with pytest.raises(asyncio.CancelledError):
        await library_purge.purge_trash_hourly(db_uri="sqlite:///store.db")
    assert waits == [3600.0] * 3
    assert runs == ["sqlite:///store.db"] * 2


async def test_the_lifespan_runs_the_purge_on_the_factory_store_and_stops_it(boot, factory_home, monkeypatch):  # noqa: F811
    from cowork.factory import ask_broker, environment, lineage

    app, _order, _probe = boot()
    store = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=store)
    monkeypatch.setattr(server, "run_dev_setup", lambda: store)
    monkeypatch.setattr(ask_broker, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    monkeypatch.setattr(environment, "factory_owner_user_id", lambda: None)
    monkeypatch.setattr(library_purge, "PURGE_CHECK_INTERVAL", timedelta(milliseconds=10))
    ran = asyncio.Event()
    loop = asyncio.get_running_loop()
    runs = []

    def purge(*, db_uri):
        runs.append(db_uri)
        loop.call_soon_threadsafe(ran.set)
        return 0

    monkeypatch.setattr(library_purge, "purge_trash", purge)
    async with server.lifespan(app):
        await asyncio.wait_for(ran.wait(), 3)
        task, = (running for running in asyncio.all_tasks() if running.get_coro().__name__ == "purge_trash_hourly")
    assert task.cancelled()
    assert set(runs) == {store}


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
