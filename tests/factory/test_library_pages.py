"""Exercise the Factory store through real file publication and migration boundaries."""

import errno
import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, Event, current_thread

import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy.exc import OperationalError

from cowork.factory import connection_rules, library, start, work_items, write_path
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.event_stream import append_event
from cowork.factory.events import ReasonData, SessionEnded, SessionLaunching, SessionLaunchingData, TurnStarted, TurnStartedData
from cowork.factory.library import LibraryError, get_page, list_pages, write_page
from cowork.factory.library_contracts import (
    ANCHOR_CONTEXT_MAX,
    ANCHOR_QUOTE_MAX,
    ANCHOR_QUOTE_PART,
    Anchor,
)
from cowork.factory.lineage import FactoryMigrationFailed, factory_alembic_config, run_factory_migrations
from cowork.factory.work_item_contracts import WorkItemCreate, canonical_work_item_id

OWNER = "owner"
PROJECT = "alpha"


@pytest.fixture
def store(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return {
        "db_uri": factory_home.db_uri, "owner_user_id": OWNER, "project_id": PROJECT,
        "session_id": "writer", "flow_agent": "start_work", "harness": "claude_code",
        "work_item_id": "wi_12", "kind": "findings", "title": "A report?", "markdown": "first",
    }


def _detail(*, home, page_id):
    return get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id)


def _file(*, home, page):
    return home.home / "library" / page.project_id / page.path


def test_outside_versions_name_only_the_unique_working_session_at_detection(factory_home, store):
    def launch(*, session_id, owner=OWNER, project=PROJECT, working=True):
        scope = dict(user_id=owner, project_id=project, session_id=session_id, harness="claude_code")
        append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
            **scope, source="launcher", data=SessionLaunchingData(name=f"Agent {session_id}", flow_agent="build", mode="manual"),
        ))
        if working:
            append_event(db_uri=factory_home.db_uri, event=TurnStarted(
                **scope, source="hook", data=TurnStartedData(turn_index=1, opened_by="user"),
            ))

    page_id = write_page(**store).page_id
    path = _file(home=factory_home, page=_detail(home=factory_home, page_id=page_id))
    launch(session_id="another-owner", owner="other")
    launch(session_id="another-project", project="other")
    launch(session_id="idle", working=False)
    path.write_text("changed before any Working session")
    library.capture_outside_edits(db_uri=factory_home.db_uri)
    launch(session_id="build")
    path.write_text("changed during Build")
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"
    launch(session_id="review")
    path.write_text("changed while Build and Review both work")
    write_page(**store, page_id=page_id, base_version=3)
    versions = library.list_page_versions(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id).versions
    assert [v.actor.model_dump() for v in versions if v.actor.kind == "external"] == [
        {"kind": "external", "id": None}, {"kind": "external", "id": "build", "name": "Agent build"},
        {"kind": "external", "id": None},
    ]


def test_repeated_saves_keep_every_version_deduplicate_and_attribute_events(factory_home, store):
    created = write_page(**store)
    for version in range(1, 100):
        result = write_page(**store, base_version=version)
        assert result.page_id == created.page_id
        assert result.version == version + 1 and result.concurrent_with is None
    detail = _detail(home=factory_home, page_id=created.page_id)
    assert detail.head_version == detail.version == 100
    assert detail.writer_session_id == "writer" and detail.writer_flow_agent == "start_work"
    assert detail.work_item_id == "wi_12" and detail.project_id == PROJECT
    assert detail.docs_artifact_id is None
    assert _file(home=factory_home, page=detail).read_bytes() == b"first"
    assert factory_home.rows(sql="SELECT count(*), count(restored_from), count(distinct sha256) FROM page_versions") == [(100, 0, 1)]
    assert factory_home.rows(sql="SELECT count(*) FROM page_blobs") == [(1,)]
    assert factory_home.rows(sql="""
        SELECT count(*) FROM factory_events WHERE kind='report.written' AND session_id='writer'
          AND work_item_id='wi_12' AND project_id='alpha' AND data->>'page_id'=?
        """, parameters=(created.page_id,)) == [(100,)]


def test_publication_uses_the_store_database_folder_or_its_library_override(factory_home, store, monkeypatch, tmp_path):
    from cowork.common.settings.app_settings import get_app_settings

    other_home = tmp_path / "account"
    monkeypatch.setenv("COWORK_HOME", str(other_home))
    get_app_settings.cache_clear()
    first = write_page(**store)
    page = _detail(home=factory_home, page_id=first.page_id)
    assert _file(home=factory_home, page=page).read_bytes() == b"first"
    assert not (other_home / "library").exists()

    explicit = tmp_path / "org-2" / "pages"
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(explicit))
    get_app_settings.cache_clear()
    second = write_page(**{**store, "title": "Another title", "markdown": "second"})
    page = _detail(home=factory_home, page_id=second.page_id)
    assert (explicit / page.project_id / page.path).read_bytes() == b"second"
    assert not _file(home=factory_home, page=page).exists()


@pytest.mark.sqlite_only
@pytest.mark.parametrize("override", ["", "   "])
def test_blank_override_publishes_beside_the_database(factory_home, store, monkeypatch, tmp_path, override):
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COWORK_LIBRARY_DIR", override)
    get_app_settings.cache_clear()
    assert get_app_settings().library_dir is None
    written = write_page(**store)
    page = _detail(home=factory_home, page_id=written.page_id)
    assert _file(home=factory_home, page=page).read_bytes() == b"first"
    assert not (tmp_path / page.project_id).exists()


def test_page_byline_keeps_each_original_launch_name_after_exit_and_relaunch(factory_home, store):
    def launch(session_id, name, *, owner=OWNER, project=PROJECT, work_item_id="wi_12"):
        append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
            user_id=owner, project_id=project, session_id=session_id, harness="claude_code", source="launcher",
            work_item_id=work_item_id,
            data=SessionLaunchingData(name=name, flow_agent="build", mode="manual"),
        ))

    launch("a", "Build, part A")
    launch("b", "Build, part B")
    launch("a", "Other owner", owner="other")
    launch("a", "Other project", project="other")
    launch("a", "Other work item", work_item_id="wi_13")
    first = write_page(**{**store, "session_id": "a", "flow_agent": "build"})
    second = write_page(**{**store, "session_id": "b", "flow_agent": "build"})
    append_event(db_uri=factory_home.db_uri, event=SessionEnded(
        user_id=OWNER, project_id=PROJECT, session_id="b", harness="claude_code", source="launcher",
        data=ReasonData(reason="closed"),
    ))
    launch("a", "Later launch")
    pages = list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=PROJECT)
    assert {page.page_id: page.writer_name for page in pages} == {
        first.page_id: "Build, part A", second.page_id: "Build, part B",
    }
    assert _detail(home=factory_home, page_id=second.page_id).writer_name == "Build, part B"


@pytest.mark.sqlite_only
def test_committed_changes_and_reads_succeed_while_publication_waits_for_a_writer(
    factory_home, factory_work_item_project, store, monkeypatch, caplog,
):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    # Limit the wait on this test's pooled writer so every retry reaches the real SQLite lock.
    with write_path.write_transaction(db_uri=store["db_uri"]) as db:
        db.connection().exec_driver_sql("PRAGMA busy_timeout=10")
    publish = library.publish_pending_page

    def publish_with_competing_writer(**kwargs):
        with closing(factory_home.connect()) as other:
            other.execute("BEGIN IMMEDIATE")
            publish(**kwargs)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=library.__name__):
        patch.setattr(library, "publish_pending_page", publish_with_competing_writer)
        patch.setattr(work_items, "publish_pending_page", publish_with_competing_writer)
        saved = write_page(**{**store, "markdown": "second"}, base_version=1)
        item = work_items.create_work_item(
            db_uri=store["db_uri"], owner_user_id=OWNER, project_id=factory_work_item_project,
            item=WorkItemCreate(title="Required change", text="Full description"),
        )
        # A busy writer clears by itself, so its warning names it apart from a full disk.
        assert [(record.event, record.page_id, record.reason) for record in _library_warnings(caplog=caplog)] == [
            ("factory_library_publish_pending", saved.page_id, "SQLITE_BUSY"),
            ("factory_library_publish_pending", item.notes_page_id, "SQLITE_BUSY"),
            ("factory_library_publish_pending", item.findings_page_id, "SQLITE_BUSY"),
        ]
        assert saved.version == 2
        assert _detail(home=factory_home, page_id=saved.page_id).body_markdown == "second"
        listed = list_pages(db_uri=store["db_uri"], owner_user_id=OWNER)
        assert {p.page_id: p.head_version for p in listed} == {saved.page_id: 2, item.findings_page_id: 1}
        assert file.read_bytes() == b"first"
        assert dict(factory_home.rows(sql="SELECT page_id,pending_version FROM library_pages")) == {
            saved.page_id: 2, item.notes_page_id: 1, item.findings_page_id: 1,
        }

    assert _detail(home=factory_home, page_id=saved.page_id).version == 2
    note = _detail(home=factory_home, page_id=item.notes_page_id)
    assert _file(home=factory_home, page=note).read_text() == "Full description"
    findings = _detail(home=factory_home, page_id=item.findings_page_id)
    assert _file(home=factory_home, page=findings).read_text() == findings.body_markdown
    assert file.read_bytes() == b"second"
    assert factory_home.rows(sql="SELECT COUNT(pending_version) FROM library_pages") == [(0,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(4,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_work_items") == [(1,)]


def test_matching_with_and_without_work_items_keeps_projects_and_writers_separate(factory_home, store):
    root = write_page(**store)
    peer = write_page(**{**store, "session_id": "peer"})
    alone = write_page(**{**store, "work_item_id": None})
    other = write_page(**{**store, "project_id": "other", "work_item_id": None})
    assert len({root.page_id, peer.page_id, alone.page_id, other.page_id}) == 4
    assert write_page(**{**store, "work_item_id": None}, base_version=1).page_id == alone.page_id
    query = {"db_uri": factory_home.db_uri, "owner_user_id": OWNER}
    assert {page.page_id for page in list_pages(**query, project_id=PROJECT)} == {root.page_id, peer.page_id, alone.page_id}
    assert {page.page_id for page in list_pages(**query, work_item_id="wi_12")} == {root.page_id, peer.page_id}
    assert [page.page_id for page in list_pages(**query, writer_session_id="peer")] == [peer.page_id]
    assert list_pages(**{**query, "owner_user_id": "other"}) == []
    with pytest.raises(LibraryError, match="not_found"):
        get_page(**query, page_id=root.page_id, project_id="other")


def test_the_folder_tree_and_path_reads_of_a_store_project(factory_home, store):
    """A project that keeps its pages in the store's Library folder holds no
    page of the list's folder group, so ``folder_tree`` leaves its list as it
    is, and ``path`` finds a page by its path under that folder's rule,
    which folds case."""
    report = write_page(**store)
    other = write_page(**{**store, "title": "Another report", "work_item_id": None})
    query = {"db_uri": factory_home.db_uri, "owner_user_id": OWNER, "project_id": PROJECT}
    listed = list_pages(**query)
    assert {page.page_id for page in listed} == {report.page_id, other.page_id}
    assert list_pages(**query, folder_tree=True) == listed
    path = _detail(home=factory_home, page_id=report.page_id).path
    assert [page.page_id for page in list_pages(**query, path=path)] == [report.page_id]
    assert [page.page_id for page in list_pages(**query, path=path.upper(), folder_tree=True)] == [report.page_id]
    assert list_pages(**query, path=f"{path}.md") == []
    with pytest.raises(LibraryError, match="project_required"):
        list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, path=path)


@pytest.mark.parametrize("change,code", [
    ({"session_id": "peer", "base_version": 1}, "not_your_page"),
    ({"kind": "context", "base_version": 1}, "not_your_page"),
    ({"kind": "readme", "base_version": 1}, "not_your_page"),
    ({"kind": "resume", "base_version": 1}, "not_your_page"),
    ({"kind": "state", "base_version": 1}, "not_your_page"),
    ({"kind": "log", "base_version": 1}, "not_your_page"),
    ({"kind": "prompt", "base_version": 1}, "not_your_page"),
    ({"kind": "unrecognized", "base_version": 1}, "invalid_argument"),
    ({"markdown": "é" * (LIBRARY_MAX_BODY_BYTES // 2) + "x", "base_version": 1}, "invalid_argument"),
    ({}, "base_version_required"),
])
def test_refusal_preserves_file_version_and_blob(factory_home, store, change, code):
    created = write_page(**store)
    with pytest.raises(LibraryError, match=code) as error:
        write_page(**{**store, "page_id": created.page_id, "markdown": "changed", **change})
    if code == "base_version_required":
        assert error.value.details == {"head_version": 1, "page_id": created.page_id}
    if change.get("kind") == "unrecognized":
        assert "findings" in error.value.details["kinds"]
    page = _detail(home=factory_home, page_id=created.page_id)
    assert _file(home=factory_home, page=page).read_bytes() == b"first"
    assert page.version == 1 and page.body_markdown == "first"
    assert factory_home.rows(sql="SELECT count(*) FROM page_blobs") == [(1,)]


def test_racing_writes_from_the_same_base_keep_both_and_publish_the_head(factory_home, store):
    first = write_page(**store)
    barrier = Barrier(2)

    def race(text):
        barrier.wait(timeout=5)
        return write_page(**{**store, "markdown": text}, page_id=first.page_id, base_version=1), text

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = sorted(executor.map(race, ("new A", "new B")), key=lambda item: item[0].version)
    assert [(r.version, r.concurrent_with) for r, _ in results] == [(2, None), (3, 2)]
    detail = _detail(home=factory_home, page_id=first.page_id)
    assert detail.body_markdown == results[-1][1] == _file(home=factory_home, page=detail).read_text()
    assert factory_home.rows(sql="SELECT version,base_version FROM page_versions ORDER BY version") == [(1, None), (2, 1), (3, 1)]


def test_delayed_publication_cannot_overwrite_a_later_commit(factory_home, store, monkeypatch):
    created = write_page(**store)
    committed, release = Event(), Event()
    publish = library.publish_pending_page

    def delay(**kwargs):
        if current_thread().name.startswith("older-write"):
            committed.set()
            assert release.wait(timeout=10)
        publish(**kwargs)

    monkeypatch.setattr(library, "publish_pending_page", delay)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="older-write") as executor:
        older = executor.submit(write_page, **{**store, "markdown": "second"}, base_version=1)
        try:
            assert committed.wait(timeout=10)
            newer = write_page(**{**store, "markdown": "third"}, base_version=1)
        finally:
            release.set()
        assert older.result().version == 2
    assert (newer.version, newer.concurrent_with) == (3, 2)
    detail = _detail(home=factory_home, page_id=created.page_id)
    assert detail.body_markdown == _file(home=factory_home, page=detail).read_text() == "third"


def test_project_rename_keeps_the_original_path_and_refreshes_the_display_name(factory_home, factory_work_item_project, store):
    from uuid import UUID

    from sqlmodel import Session

    from cowork.db.session import get_engine
    from cowork.models.project import Project

    created = write_page(**{**store, "project_id": factory_work_item_project})
    before = _detail(home=factory_home, page_id=created.page_id)
    before_file = _file(home=factory_home, page=before)
    identity = before_file.stat()
    with Session(get_engine(factory_home.db_uri)) as session:
        project = session.get(Project, UUID(factory_work_item_project))
        project.display_name = "New Project Name"
        session.commit()
    after = _detail(home=factory_home, page_id=created.page_id)
    assert after.project_name == "New Project Name"
    assert (after.project_id, after.path) == (before.project_id, before.path)
    assert _file(home=factory_home, page=after).stat().st_ino == identity.st_ino


@pytest.mark.parametrize("during", ["before-rename", "after-rename"])
@pytest.mark.parametrize("recover", ["read", pytest.param("startup", marks=pytest.mark.sqlite_only)])
def test_pending_is_replayed_without_another_version_or_event(factory_home, store, monkeypatch, during, recover):
    first = write_page(**store)
    page = _detail(home=factory_home, page_id=first.page_id)
    file = _file(home=factory_home, page=page)
    real_publish = library._publish_file

    def interrupted(**kwargs):
        if during == "after-rename":
            real_publish(**kwargs)
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", interrupted)
        write_page(**{**store, "markdown": "next"}, base_version=1)
    assert file.read_text() == ("next" if during == "after-rename" else "first")
    assert factory_home.rows(sql="SELECT pending_version FROM library_pages") == [(2,)]
    if recover == "startup":
        start.after_public_migrations(db_uri=factory_home.db_uri)
    else:
        assert _detail(home=factory_home, page_id=first.page_id).body_markdown == "next"
    assert file.read_text() == "next"
    assert factory_home.rows(sql="SELECT head_version,pending_version FROM library_pages") == [(2, None)]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(2,)]


@pytest.mark.sqlite_only
@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX process exit")
def test_killed_writer_leaves_pending_head_for_the_next_start(factory_home, store):
    first = write_page(**store)
    old_file = _file(home=factory_home, page=_detail(home=factory_home, page_id=first.page_id))
    # Simulate a cold start: no runtime pool from this test holds the database open.
    write_path.dispose_engines()
    script = """
import json, os, signal, sys
from cowork.factory import library

def die_before_rename(*, location, body, **_options):
    os.kill(os.getpid(), signal.SIGKILL)

library._publish_file = die_before_rename
library.write_page(**json.load(sys.stdin))
"""
    result = subprocess.run(
        [sys.executable, "-c", script], input=json.dumps({**store, "markdown": "after crash", "base_version": 1}),
        text=True, capture_output=True, timeout=30, check=False,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr
    assert old_file.read_text() == "first"
    assert factory_home.rows(sql="SELECT head_version,pending_version FROM library_pages") == [(2, 2)]
    start.after_public_migrations(db_uri=factory_home.db_uri)
    assert old_file.read_text() == "after crash"
    assert not (factory_home.home / "cowork.db-wal").exists()
    assert not (factory_home.home / "cowork.db-shm").exists()
    assert factory_home.rows(sql="SELECT pending_version FROM library_pages") == [(None,)]
    # The start finished the cut-short save before its outside-edit check, so
    # the old file never reads as an outside version, now or at the next read.
    assert _versions(home=factory_home, page_id=first.page_id) == [
        (1, None, "session", "writer"), (2, 1, "session", "writer"),
    ]
    assert _detail(home=factory_home, page_id=first.page_id).version == 2
    assert len(_versions(home=factory_home, page_id=first.page_id)) == 2


def _versions(*, home, page_id):
    return home.rows(sql="""
        SELECT version, base_version, actor->>'kind', actor->>'id'
          FROM page_versions WHERE page_id = ? ORDER BY version
        """, parameters=(page_id,))


def _stored_body(*, home, page_id, version):
    (body,), = home.rows(sql="""
        SELECT b.body FROM page_versions v JOIN page_blobs b ON b.sha256 = v.sha256
         WHERE v.page_id = ? AND v.version = ?
        """, parameters=(page_id, version))
    return body


def test_open_keeps_an_outside_edit_as_a_version_and_an_unchanged_or_missing_file_adds_none(factory_home, store):
    first = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=first.page_id))
    assert _detail(home=factory_home, page_id=first.page_id).version == 1
    assert _versions(home=factory_home, page_id=first.page_id) == [(1, None, "session", "writer")]
    file.write_bytes(b"external")
    detail = _detail(home=factory_home, page_id=first.page_id)
    assert (detail.version, detail.head_version, detail.body_markdown) == (2, 2, "external")
    assert _detail(home=factory_home, page_id=first.page_id).version == 2
    assert _versions(home=factory_home, page_id=first.page_id) == [
        (1, None, "session", "writer"), (2, 1, "external", None),
    ]
    assert file.read_bytes() == b"external"
    assert factory_home.rows(sql="SELECT pending_version FROM library_pages") == [(None,)]
    file.unlink()
    assert _detail(home=factory_home, page_id=first.page_id).body_markdown == "external"
    assert not file.exists()
    assert len(_versions(home=factory_home, page_id=first.page_id)) == 2


@pytest.mark.sqlite_only
def test_a_busy_writer_leaves_an_outside_edit_for_the_next_read_and_fails_no_read_or_start(
    factory_home, store, monkeypatch,
):
    first = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=first.page_id))
    file.write_bytes(b"external")
    # Limit the wait of every engine made from here on, so each check reaches the real SQLite lock.
    write_path.dispose_engines()
    monkeypatch.setattr(write_path, "APP_RULES", connection_rules.ConnectionRules(foreign_keys=True, busy_timeout_ms=10))
    with closing(factory_home.connect()) as other:
        other.execute("BEGIN IMMEDIATE")
        library.capture_outside_edits(db_uri=store["db_uri"])
        detail = _detail(home=factory_home, page_id=first.page_id)
        assert (detail.version, detail.body_markdown) == (1, "first")
        assert len(_versions(home=factory_home, page_id=first.page_id)) == 1
    assert _detail(home=factory_home, page_id=first.page_id).body_markdown == "external"
    assert _versions(home=factory_home, page_id=first.page_id) == [
        (1, None, "session", "writer"), (2, 1, "external", None),
    ]


def test_a_save_keeps_an_outside_edit_first_and_names_it_as_the_race(factory_home, store):
    created = write_page(**store)
    for version in range(1, 4):
        write_page(**{**store, "markdown": f"v{version + 1}\n"}, base_version=version)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    file.write_bytes(b"v4\nedited outside\n")
    # The writer saves from the text it last wrote, without reading the page.
    result = write_page(**{**store, "markdown": "v4\nDone\n"}, base_version=4)
    assert (result.version, result.concurrent_with) == (6, 5)
    assert _versions(home=factory_home, page_id=created.page_id)[4:] == [
        (5, 4, "external", None), (6, 4, "session", "writer"),
    ]
    assert _stored_body(home=factory_home, page_id=created.page_id, version=5) == b"v4\nedited outside\n"
    assert file.read_bytes() == b"v4\nDone\n"
    assert factory_home.rows(sql="""
        SELECT CAST(data->>'version' AS INTEGER), CAST(data->>'concurrent_with' AS INTEGER),
               data->>'concurrent_actor'
          FROM factory_events WHERE kind = 'report.written' ORDER BY seq DESC LIMIT 1
        """) == [(6, 5, "external")]
    # The kept edit is stamped no later than the save that follows it.
    (external_at,), (session_at,) = factory_home.rows(sql="""
        SELECT created_at FROM page_versions WHERE page_id = ? AND version IN (5, 6) ORDER BY version
        """, parameters=(created.page_id,))
    assert external_at <= session_at


def test_report_written_names_its_version_and_the_head_it_raced(factory_home, store):
    # cowork's Library reads these four fields by name.
    created = write_page(**store)
    write_page(**{**store, "markdown": "second"}, base_version=1)
    write_page(**{**store, "markdown": "raced"}, page_id=created.page_id, base_version=1)
    assert factory_home.rows(sql="""
        SELECT data->>'page_id', CAST(data->>'version' AS INTEGER),
               CAST(data->>'concurrent_with' AS INTEGER), data->>'concurrent_actor'
          FROM factory_events WHERE kind = 'report.written' ORDER BY seq
        """) == [(created.page_id, 1, None, None), (created.page_id, 2, None, None), (created.page_id, 3, 2, "session")]


def test_anchor_limits_match_the_desktop_resolver_and_count_code_points():
    # cowork's anchorResolver.ts pins the same three values.
    assert (ANCHOR_QUOTE_MAX, ANCHOR_QUOTE_PART, ANCHOR_CONTEXT_MAX) == (500, 250, 32)
    emoji = "\N{GRINNING FACE}"
    fields = {"page_id": "pg_a", "version": 1, "block_line": 1}
    Anchor(**fields, quote=emoji * ANCHOR_QUOTE_MAX, end_quote=emoji * ANCHOR_QUOTE_PART,
           prefix=emoji * ANCHOR_CONTEXT_MAX, suffix=emoji * ANCHOR_CONTEXT_MAX)
    for field, size in (
        ("quote", ANCHOR_QUOTE_MAX), ("end_quote", ANCHOR_QUOTE_PART), ("prefix", ANCHOR_CONTEXT_MAX),
        ("suffix", ANCHOR_CONTEXT_MAX),
    ):
        values = {"quote": "q", "prefix": "", "suffix": "", field: emoji * (size + 1)}
        with pytest.raises(ValueError):
            Anchor(**fields, **values)


@pytest.mark.sqlite_only
def test_start_keeps_an_edit_made_while_the_sidecar_was_down_once(factory_home, store):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    file.write_bytes(b"edited while down")
    write_path.dispose_engines()
    start.after_public_migrations(db_uri=factory_home.db_uri)
    start.after_public_migrations(db_uri=factory_home.db_uri)
    assert _versions(home=factory_home, page_id=created.page_id) == [
        (1, None, "session", "writer"), (2, 1, "external", None),
    ]
    assert _stored_body(home=factory_home, page_id=created.page_id, version=2) == b"edited while down"


def test_an_outside_file_over_the_limit_refuses_the_save_and_stays(factory_home, store):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    file.write_bytes(b"x" * LIBRARY_MAX_BODY_BYTES)
    assert _detail(home=factory_home, page_id=created.page_id).version == 2
    too_large = b"y" * (LIBRARY_MAX_BODY_BYTES + 1)
    file.write_bytes(too_large)
    with pytest.raises(LibraryError) as refused:
        write_page(**{**store, "markdown": "replacement"}, base_version=2)
    assert (refused.value.code, refused.value.details) == ("page_file_too_large", {"max_bytes": LIBRARY_MAX_BODY_BYTES})
    assert file.read_bytes() == too_large
    assert _detail(home=factory_home, page_id=created.page_id).version == 2
    assert len(_versions(home=factory_home, page_id=created.page_id)) == 2


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, as a user")
def test_an_unreadable_file_refuses_the_save_and_keeps_its_bytes(factory_home, store):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    file.write_bytes(b"the user's words")
    file.chmod(0o000)
    try:
        assert _detail(home=factory_home, page_id=created.page_id).body_markdown == "first"
        with pytest.raises(LibraryError) as refused:
            write_page(**{**store, "markdown": "replacement"}, base_version=1)
        assert refused.value.code == "page_file_unreadable"
    finally:
        file.chmod(0o600)
    assert file.read_bytes() == b"the user's words"
    assert len(_versions(home=factory_home, page_id=created.page_id)) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="links and FIFOs on POSIX")
def test_a_link_or_fifo_at_the_page_path_adds_no_version_and_reads_nothing_through_it(factory_home, store, tmp_path):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    secret = tmp_path / "credentials"
    secret.write_bytes(b"token=planted-secret")
    file.unlink()
    file.symlink_to(secret)
    assert _detail(home=factory_home, page_id=created.page_id).body_markdown == "first"
    with pytest.raises(LibraryError, match="page_file_link"):
        write_page(**{**store, "markdown": "second"}, base_version=1)
    assert file.is_symlink()
    assert secret.read_bytes() == b"token=planted-secret"
    file.unlink()
    os.mkfifo(file)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert pool.submit(_detail, home=factory_home, page_id=created.page_id).result(timeout=10).version == 1
        finally:
            # A read that waits on the FIFO goes on once a writer opens it and
            # ends at the writer's close, so the pool's exit can't hang on it.
            # With no reader waiting, the open fails with ENXIO.
            try:
                os.close(os.open(file, os.O_WRONLY | os.O_NONBLOCK))
            except OSError as error:
                if error.errno != errno.ENXIO:
                    raise
    assert _versions(home=factory_home, page_id=created.page_id) == [
        (1, None, "session", "writer"),
    ]
    # PostgreSQL keeps the blob as BYTEA and has no instr(), so the test searches the bytes in Python.
    assert not [body for (body,) in factory_home.rows(sql="SELECT body FROM page_blobs") if b"planted" in bytes(body)]


def test_an_outside_edit_that_is_not_utf8_never_becomes_a_version_and_a_save_leaves_it(factory_home, store):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    file.write_bytes(b"caf\xe9\n")
    detail = _detail(home=factory_home, page_id=created.page_id)
    assert (detail.version, detail.body_markdown, detail.file_state) == (1, "first", "not_text")
    with pytest.raises(LibraryError) as refused:
        write_page(**store, base_version=1)
    assert refused.value.code == "page_file_not_text"
    assert file.read_bytes() == b"caf\xe9\n"
    assert factory_home.rows(sql="SELECT count(*) FROM page_versions") == [(1,)]


def test_a_kept_outside_edit_tells_open_readers_and_an_unchanged_read_does_not(factory_home, store, monkeypatch):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    calls = []

    class Notifier:
        def publish_state_change(self):
            calls.append("state")

    monkeypatch.setattr(library, "notifier_for", lambda *, db_uri: Notifier())
    _detail(home=factory_home, page_id=created.page_id)
    assert calls == []
    file.write_bytes(b"external")
    _detail(home=factory_home, page_id=created.page_id)
    assert calls == ["state"]


def _library_warnings(*, caplog) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == library.__name__ and record.levelno == logging.WARNING]


def _interrupt_publication(**kwargs):
    raise OSError("interrupted")


def test_an_edit_that_lands_between_a_saves_commit_and_its_rename_is_kept(factory_home, store, monkeypatch):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    edited = b"first\nuser line typed during the save\n"
    real = library.notifier_for
    calls = []

    class Editor:
        def publish(self):
            # The user's editor saves after the save's check and commit, before its rename.
            calls.append("publish")
            file.write_bytes(edited)
            real(db_uri=store["db_uri"]).publish()

        def publish_state_change(self):
            calls.append("state")
            real(db_uri=store["db_uri"]).publish_state_change()

    with monkeypatch.context() as patch:
        patch.setattr(library, "notifier_for", lambda *, db_uri: Editor())
        saved = write_page(**{**store, "markdown": "second"}, base_version=1)
    assert (saved.version, saved.concurrent_with) == (2, None)
    assert calls == ["publish", "state"]
    assert file.read_bytes() == edited
    assert _versions(home=factory_home, page_id=created.page_id) == [
        (1, None, "session", "writer"), (2, 1, "session", "writer"), (3, 2, "external", None),
    ]
    assert _stored_body(home=factory_home, page_id=created.page_id, version=3) == edited
    assert factory_home.rows(sql="SELECT head_version, pending_version FROM library_pages") == [(3, None)]
    detail = _detail(home=factory_home, page_id=created.page_id)
    assert (detail.version, detail.body_markdown) == (3, edited.decode())
    assert len(_versions(home=factory_home, page_id=created.page_id)) == 3


@pytest.mark.parametrize("recover", [pytest.param("startup", marks=pytest.mark.sqlite_only), "read"])
def test_an_edit_made_while_a_pending_write_waits_is_kept_and_stays_in_the_file(
    factory_home, store, monkeypatch, recover,
):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", _interrupt_publication)
        write_page(**{**store, "markdown": "next"}, base_version=1)
    assert file.read_bytes() == b"first"
    assert factory_home.rows(sql="SELECT head_version, pending_version FROM library_pages") == [(2, 2)]
    # The user edits the file they see while the marker is still set.
    edited = b"first\nuser's own line\n"
    file.write_bytes(edited)
    if recover == "startup":
        write_path.dispose_engines()
        start.after_public_migrations(db_uri=factory_home.db_uri)
    else:
        assert _detail(home=factory_home, page_id=created.page_id).body_markdown == edited.decode()
    assert file.read_bytes() == edited
    assert _versions(home=factory_home, page_id=created.page_id) == [
        (1, None, "session", "writer"), (2, 1, "session", "writer"), (3, 2, "external", None),
    ]
    assert _stored_body(home=factory_home, page_id=created.page_id, version=3) == edited
    assert factory_home.rows(sql="SELECT head_version, pending_version FROM library_pages") == [(3, None)]


@pytest.mark.sqlite_only
@pytest.mark.parametrize("refusal", [
    "too_large",
    pytest.param("unreadable", marks=pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, as a user",
    )),
])
def test_a_pending_write_leaves_a_file_it_cannot_keep_and_the_next_save_refuses(
    factory_home, store, monkeypatch, caplog, refusal,
):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", _interrupt_publication)
        write_page(**{**store, "markdown": "next"}, base_version=1)
    kept = b"y" * (LIBRARY_MAX_BODY_BYTES + 1) if refusal == "too_large" else b"the user's words"
    file.write_bytes(kept)
    if refusal == "unreadable":
        file.chmod(0o000)
    try:
        write_path.dispose_engines()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=library.__name__):
            start.after_public_migrations(db_uri=factory_home.db_uri)
        # The recovery leaves the file and its marker, and the check after it reads nothing to keep.
        assert [record.event for record in _library_warnings(caplog=caplog)] == (
            ["factory_library_publish_too_large"] if refusal == "too_large"
            else ["factory_library_publish_pending", "factory_library_start_check"]
        )
        assert _detail(home=factory_home, page_id=created.page_id).body_markdown == "next"
        for _ in range(2):
            with pytest.raises(LibraryError) as refused:
                write_page(**{**store, "markdown": "replacement"}, base_version=2)
            assert refused.value.code == f"page_file_{refusal}"
    finally:
        file.chmod(0o600)
    assert file.read_bytes() == kept
    assert len(_versions(home=factory_home, page_id=created.page_id)) == 2
    assert factory_home.rows(sql="SELECT head_version, pending_version FROM library_pages") == [(2, 2)]


@pytest.mark.sqlite_only
def test_a_held_writer_stops_the_start_check_once_instead_of_waiting_per_page(factory_home, store, monkeypatch, caplog):
    busy_timeout_s = 0.5
    pages = [write_page(**{**store, "title": f"Page {index}"}).page_id for index in range(20)]
    files = [_file(home=factory_home, page=_detail(home=factory_home, page_id=page_id)) for page_id in pages]
    write_path.dispose_engines()
    monkeypatch.setattr(write_path, "APP_RULES", connection_rules.ConnectionRules(
        foreign_keys=True, busy_timeout_ms=int(busy_timeout_s * 1000),
    ))
    # A start that waited once per page would take 20 busy timeouts.
    bound_s = len(pages) * busy_timeout_s / 2
    with closing(factory_home.connect()) as other:
        other.execute("BEGIN IMMEDIATE")
        with caplog.at_level(logging.WARNING, logger=library.__name__):
            # An unchanged file is hashed with no lock, so it never waits.
            began = time.monotonic()
            library.capture_outside_edits(db_uri=store["db_uri"])
            assert time.monotonic() - began < bound_s
            assert _library_warnings(caplog=caplog) == []
            for index, file in enumerate(files):
                file.write_bytes(f"edited {index}".encode())
            began = time.monotonic()
            library.capture_outside_edits(db_uri=store["db_uri"])
            assert time.monotonic() - began < bound_s
        warning, = _library_warnings(caplog=caplog)
        assert (warning.event, warning.unchecked_pages) == ("factory_library_start_check_busy", len(pages))
    assert factory_home.rows(sql="SELECT count(*) FROM page_versions") == [(len(pages),)]
    # Each page left is checked again at its next open.
    for index, page_id in enumerate(pages):
        assert _detail(home=factory_home, page_id=page_id).body_markdown == f"edited {index}"
    assert factory_home.rows(sql="""
        SELECT count(*) FROM page_versions WHERE actor->>'kind' = 'external'
        """) == [(len(pages),)]


@pytest.mark.sqlite_only
def test_a_sqlite_error_in_the_outside_check_still_serves_the_head(factory_home, store, caplog):
    created = write_page(**store)
    file = _file(home=factory_home, page=_detail(home=factory_home, page_id=created.page_id))
    edited = b"x" * (LIBRARY_MAX_BODY_BYTES // 2)
    file.write_bytes(edited)
    # Cap the store at its size, so keeping the edit fails with SQLITE_FULL as on a
    # full disk. The pooled writer is one connection, so the cap holds for each check.
    with write_path.write_transaction(db_uri=store["db_uri"]) as db:
        connection = db.connection()
        (page_count,) = connection.exec_driver_sql("PRAGMA page_count").one()
        connection.exec_driver_sql(f"PRAGMA max_page_count={page_count}")
    with caplog.at_level(logging.WARNING, logger=library.__name__):
        detail = _detail(home=factory_home, page_id=created.page_id)
    assert (detail.version, detail.body_markdown) == (1, "first")
    warning, = _library_warnings(caplog=caplog)
    assert (warning.event, warning.error_class) == ("factory_library_check_failed", "OperationalError")
    # A save makes the same check on its own path and fails there.
    with pytest.raises(OperationalError) as full:
        write_page(**{**store, "markdown": "replacement"}, base_version=1)
    assert full.value.orig.sqlite_errorcode & 0xff == sqlite3.SQLITE_FULL
    assert file.read_bytes() == edited
    write_path.dispose_engines()
    assert _detail(home=factory_home, page_id=created.page_id).version == 2
    assert _stored_body(home=factory_home, page_id=created.page_id, version=2) == edited


def _seed_old_store(*, db_uri: str, title: str):
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "c619e0527a74")
            items = sa.Table("factory_work_items", sa.MetaData(), autoload_with=connection)
            connection.execute(items.insert(), {
                "id": 7, "number": 3, "owner_user_id": OWNER, "project_id": PROJECT,
                "item_type": "work_item", "state": "draft", "mode": "manual", "priority": 0,
                "parts": [], "prs": [], "combined_from": [], "work_kind_fixed": False, "title": title,
                "sources": [{"provider": "github", "ref": "owner/repo#1", "url": "https://example.test/path"}],
                "created_at": datetime(2026, 11, 15, tzinfo=UTC), "updated_at": datetime.now(UTC),
            })
    finally:
        engine.dispose()


def test_migration_backfills_the_note_in_the_database_and_recovers_its_file(factory_home, empty_factory_database):
    _seed_old_store(db_uri=factory_home.db_uri, title="Café")
    run_factory_migrations(db_uri=factory_home.db_uri)
    (work_item_id, page_id), = factory_home.rows(sql="SELECT id, notes_page_id FROM factory_work_items")
    assert canonical_work_item_id(work_item_id=work_item_id) == work_item_id
    assert factory_home.rows(sql="SELECT pending_version FROM library_pages") == [(1,)]
    query = {"db_uri": factory_home.db_uri, "owner_user_id": OWNER}
    assert list_pages(**query) == []
    assert list_pages(**query, work_item_id="wi_7") == []
    note, = list_pages(**query, work_item_id=work_item_id)
    assert (note.page_id, note.work_item_id, note.work_item_title) == (page_id, work_item_id, "Café")
    assert note.kind == "user_story" and note.writer_session_id is None
    assert note.body_markdown == "Café\n\nhttps://example.test/path"
    assert _file(home=factory_home, page=note).read_bytes() == note.body_markdown.encode()
    assert Path(note.path).name.startswith("2026-11-15-caf-")
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(0,)]


def test_replaying_an_old_store_on_another_day_reuses_its_published_note_and_findings(
    factory_home, empty_factory_database, monkeypatch,
):
    _seed_old_store(db_uri=factory_home.db_uri, title="Café")
    with closing(sqlite3.connect(":memory:")) as backup:
        with closing(factory_home.connect()) as database:
            database.backup(backup)
        start.after_public_migrations(db_uri=factory_home.db_uri)
        original = factory_home.rows(sql="SELECT kind, page_id, path FROM library_pages ORDER BY kind")
        (previous_item,), = factory_home.rows(sql="SELECT id FROM factory_work_items")
        with closing(factory_home.connect()) as database:
            backup.backup(database)

    class NextYear(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2030, 1, 1, tzinfo=tz)

    monkeypatch.setattr(work_items, "datetime", NextYear)
    start.after_public_migrations(db_uri=factory_home.db_uri)
    assert factory_home.rows(sql="SELECT kind, page_id, path FROM library_pages ORDER BY kind") == original
    (findings_kind, findings_page_id, findings_path), (note_kind, page_id, relative_path) = original
    assert (findings_kind, note_kind) == ("findings", "user_story")
    (work_item_id,), = factory_home.rows(sql="SELECT id FROM factory_work_items")
    assert work_item_id != previous_item
    restored = work_items.get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=work_item_id)
    assert (restored.notes_page_id, restored.findings_page_id) == (page_id, findings_page_id)
    detail = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=findings_page_id)
    assert detail.is_findings_document and detail.work_item_id == work_item_id
    assert Path(findings_path).name.startswith("2026-11-15-")
    scope = {"db_uri": factory_home.db_uri, "owner_user_id": OWNER, "work_item_id": work_item_id}
    work_items.join_work_item(**scope, session_id="builder")
    saved = write_page(**scope, project_id=PROJECT, session_id="builder", flow_agent="build", harness="claude_code",
                       kind="findings", title="First report", markdown="Reproduced after restore.")
    assert saved.page_id == findings_page_id
    read = library.get_agent_page(**scope, project_id=PROJECT, session_id="builder", coordinator=False, page_id=findings_page_id)
    assert read.is_findings_document and "Reproduced after restore." in read.body_markdown
    with pytest.raises(LibraryError, match="not_found"):
        library.get_agent_page(**scope, project_id=PROJECT, session_id="unrelated", coordinator=False, page_id=findings_page_id)
    folder = factory_home.home / "library" / PROJECT
    assert set(folder.rglob("*.md")) == {folder / relative_path, folder / findings_path}
    assert (folder / relative_path).read_bytes() == "Café\n\nhttps://example.test/path".encode()


def test_oversized_historical_note_names_the_work_item_and_rolls_back(factory_home, empty_factory_database):
    _seed_old_store(db_uri=factory_home.db_uri, title="é" * (LIBRARY_MAX_BODY_BYTES // 2))
    with pytest.raises(FactoryMigrationFailed) as error:
        run_factory_migrations(db_uri=factory_home.db_uri)
    assert "wi_7" in str(error.value.__cause__)
    assert factory_home.rows(sql="SELECT notes_page_id FROM factory_work_items") == [(None,)]
    assert factory_home.rows(sql="SELECT version_num FROM alembic_version_factory") == [("c619e0527a74",)]
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name='library_pages'") == []
