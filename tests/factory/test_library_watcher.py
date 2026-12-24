"""Exercise the native, nonrecursive watcher and the counts a reconnecting Library reads."""

import asyncio
import sqlite3
import sys
import threading
from contextlib import asynccontextmanager, contextmanager, suppress
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from cowork.factory import library_watcher
from cowork.factory.library import get_page, write_page
from cowork.factory.library_action_contracts import LibraryActionRequest
from cowork.factory.library_actions import apply_action, undo_action


async def _until(check, *, timeout=5):
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.04)


@asynccontextmanager
async def _running(*, home):
    task = asyncio.create_task(library_watcher.watch_library(db_uri=home.db_uri))
    try:
        await _until(lambda: home.db_uri in library_watcher._active, timeout=30)
        watcher = library_watcher._active[home.db_uri]
        await _until(lambda: bool(watcher.entries or watcher.stops), timeout=30)
        yield watcher
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _page(*, home, project="alpha", kind="findings"):
    written = write_page(db_uri=home.db_uri, owner_user_id="owner", project_id=project,
                         session_id="start-12", flow_agent="start_work", harness="claude_code",
                         work_item_id="wi_12", kind=kind, title=f"Clock test {kind}", markdown="original")
    ((relative,),) = home.rows(sql="SELECT path FROM library_pages WHERE page_id=?", parameters=(written.page_id,))
    return written.page_id, home.home / "library" / project / relative


def _versions(*, home, page_id):
    return home.rows(sql="SELECT version FROM page_versions WHERE page_id=? ORDER BY version", parameters=(page_id,))


@pytest.mark.asyncio
async def test_native_editor_save_and_new_folder_open_only_registered_names(watched_home, monkeypatch):
    home = watched_home
    page, path = _page(home=home)
    seen = []
    check_page = library_watcher.check_page_file

    def observed_check(*, db_uri, page_id, notify, keep_unread):
        seen.append(page_id)
        return check_page(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)
    async with _running(home=home) as watcher:
        await _until(lambda: bool(seen))
        seen.clear()
        checkout = path.parent / "checkout"
        checkout.mkdir()
        (checkout / "nested.md").write_text("unregistered")
        (path.parent / "notes.md").write_text("unregistered")
        images = path.parent.parent / "images"
        images.mkdir()
        (images / "plot.png").write_bytes(b"image")
        await _until(lambda: {"checkout", "notes.md"} <= watcher.entries[path.parent])
        assert seen == []
        assert _versions(home=home, page_id=page) == [(1,)]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("atomic edit")
        tmp.replace(path)
        await _until(lambda: _versions(home=home, page_id=page) == [(1,), (2,)])
        second, second_path = _page(home=home, kind="plan")
        second_path.write_text("new folder edit")
        await _until(lambda: _versions(home=home, page_id=second) == [(1,), (2,)])
        assert _versions(home=home, page_id=page) == [(1,), (2,)]
        assert seen and set(seen) <= {page, second}


@pytest.mark.asyncio
async def test_bulk_trash_and_undo_refresh_watched_pages_and_recover_outside_edits(watched_home):
    home = watched_home
    pages = [_page(home=home, kind=kind) for kind in ("findings", "plan")]
    request = LibraryActionRequest(
        request_id=uuid4(), project_id="alpha", action="trash",
        pages=[{"page_id": page, "head_version": 1} for page, _ in pages],
    )
    async with _running(home=home) as watcher:
        await _until(lambda: all(watcher.pages.get(path) == page for page, path in pages))
        apply_action(db_uri=home.db_uri, owner="owner", request=request)
        await _until(lambda: all(path not in watcher.pages for _, path in pages))
        for page, path in pages:
            path.write_text("edited in Trash")
            assert _versions(home=home, page_id=page) == [(1,)]
        undo_action(db_uri=home.db_uri, owner="owner", project="alpha", action_id=request.request_id)
        await _until(lambda: all(_versions(home=home, page_id=page) == [(1,), (2,)] for page, _ in pages))
        for page, path in pages:
            assert watcher.pages[path] == page
            assert get_page(db_uri=home.db_uri, owner_user_id="owner", page_id=page).body_markdown == "edited in Trash"


@pytest.mark.asyncio
async def test_watch_resumes_when_a_registered_folder_returns_and_the_store_writer_clears(watched_home, monkeypatch):
    home = watched_home
    page, path = _page(home=home)
    away = home.home / "folder-away"
    path.parent.rename(away)
    check = library_watcher.check_page_file
    blocked = []

    def busy_once(*, db_uri, page_id, notify, keep_unread):
        if not blocked:
            blocked.append(page_id)
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise OperationalError(None, None, error)
        return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    monkeypatch.setattr(library_watcher, "check_page_file", busy_once)
    task = asyncio.create_task(library_watcher.watch_library(db_uri=home.db_uri))
    try:
        await _until(lambda: home.db_uri in library_watcher._active, timeout=30)
        watcher = library_watcher._active[home.db_uri]
        await _until(lambda: path.parent in watcher.missing_page_folders, timeout=30)
        (away / path.name).write_text("edited outside while the folder was away")
        away.rename(path.parent)
        await _until(lambda: len(_versions(home=home, page_id=page)) == 2)
        assert blocked == [page]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_only_over_limit_project_stops_once_memory_stays_live_and_restart_recovers(watched_home, monkeypatch):
    home = watched_home
    page, path = _page(home=home)
    other, other_path = _page(home=home, project="beta")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    slot = home.home / "memory" / "rules.md"
    def slot_count():
        return home.rows(sql="SELECT count(*) FROM factory_memory_slot_versions WHERE slot='rules'")[0][0]

    async with _running(home=home) as watcher:
        (path.parent / "one").touch()
        await _until(lambda: len(watcher.entries.get(path.parent, ())) == 2)
        assert library_watcher.watcher_status(db_uri=home.db_uri, owner="owner", project_id="alpha") is None
        (path.parent / ".second").touch()
        await _until(lambda: path.parent not in watcher.roots and path.parent in watcher.stops)
        status = library_watcher.watcher_status(db_uri=home.db_uri, owner="owner", project_id="alpha")
        assert status and (status.entries, status.largest_folder) == (3, "findings")
        assert library_watcher.watcher_status(db_uri=home.db_uri, owner="another", project_id="alpha") is None
        assert library_watcher.watcher_status(db_uri=home.db_uri, owner="owner", project_id="beta") is None
        path.write_text("edit while stopped")
        slot.write_text("outside slot edit")
        other_path.write_text("edit in other project")
        await _until(lambda: slot_count() == 1 and len(_versions(home=home, page_id=other)) == 2)
        assert _versions(home=home, page_id=page) == [(1,)]
        assert get_page(db_uri=home.db_uri, owner_user_id="owner", page_id=page).body_markdown == "edit while stopped"
        (path.parent / ".second").unlink()
        (path.parent / "one").unlink()
        assert home.rows(sql="""SELECT source, project_id, json_extract(data,'$.entries'),
                         json_extract(data,'$.largest_folder') FROM factory_events WHERE kind='library.watcher_stopped'""") == [
            ("sidecar", "alpha", 3, "findings")]
    slot.write_text("offline slot edit")
    async with _running(home=home) as restarted:
        assert restarted.stops == {}
        await _until(lambda: slot_count() == 2)
        path.write_text("watch resumed")
        await _until(lambda: len(_versions(home=home, page_id=page)) == 3)


def _configured(*, home, monkeypatch, initial=()):
    def subscription(*_, **__):
        yield set(initial)
        while True:
            yield set()

    monkeypatch.setattr(library_watcher, "watch", subscription)
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    watcher._configure()
    return watcher


# `library_watcher.watch` is chosen at import, so on a Mac this test would run the macOS helper with
# one watch per folder, a mix the desktop never runs. That helper reports the beside page's new
# findings/ folder as added, which marks it replaced too. test_library_own_folder_watcher.py covers macOS.
@pytest.mark.skipif(sys.platform == "darwin", reason="checks the Linux and Windows watch mode")
def test_a_page_folder_gone_before_the_subscription_keeps_every_watch_and_rechecks_only_new_pages(
    watched_home, monkeypatch,
):
    """A git switch can take a page folder away after the discovery finds it
    and before the subscription opens it. The subscription skips the missing
    path (``ignore_permission_denied``), so every other watch stays, the
    memory tier's included. Only the pages that pass found are checked: one
    beside a watched page at once, and the one in the folder that went away
    once the audit finds that folder back. Each page folder has its own
    watch here, as on Linux and Windows. On macOS a new page folder opens no
    subscription, which test_library_own_folder_watcher.py covers."""
    home = watched_home
    monkeypatch.setattr(library_watcher, "_MACOS", False)
    page, path = _page(home=home)
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    watcher._configure()
    try:
        assert {path.parent, home.home / "memory"} <= watcher.roots
        beside = write_page(db_uri=home.db_uri, owner_user_id="owner", project_id="alpha", session_id="start-12",
                            flow_agent="start_work", harness="claude_code", work_item_id="wi_12", kind="findings",
                            title="Clock test, beside", markdown="original").page_id
        gone, gone_path = _page(home=home, kind="plan")
        away = home.home / "plan-away"
        real_watch = library_watcher.watch
        checked = []
        check = library_watcher.check_page_file

        def observed_check(*, db_uri, page_id, notify, keep_unread):
            checked.append(page_id)
            return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

        def switch_then_watch(*paths, **options):
            gone_path.parent.rename(away)
            return real_watch(*paths, **options)

        monkeypatch.setattr(library_watcher, "check_page_file", observed_check)
        monkeypatch.setattr(library_watcher, "watch", switch_then_watch)
        watcher._configure()

        assert watcher.subscription is not None
        assert {path.parent, home.home / "memory", gone_path.parent} <= watcher.roots
        assert path.parent in watcher.entries and watcher.unavailable_roots == {gone_path.parent}
        assert checked == [beside]
        monkeypatch.setattr(library_watcher, "watch", real_watch)
        away.rename(gone_path.parent)
        watcher._audit(now=1)
        assert watcher.replaced_roots == {gone_path.parent} and watcher.refresh.is_set()
        watcher._configure()
        assert gone_path.parent not in watcher.unavailable_roots
        assert set(checked) == {beside, gone} and page not in checked
    finally:
        if watcher.subscription is not None:
            watcher.subscription.close()


def test_a_poll_watcher_that_refuses_a_page_folder_gone_since_the_discovery_keeps_the_previous_watches(
    watched_home, monkeypatch,
):
    """A poll watcher, unlike the native ones, refuses a path that doesn't
    exist. When it refuses a page folder that a git switch took away after
    the discovery found it, the previous subscription and its watches stay,
    the memory tier's included, a root marked replaced stays so, and the
    watcher configures again. That pass leaves the folder out and rechecks
    the page the refused pass registered, and only that page. With no
    previous subscription to keep, the refusal goes to the run loop."""
    home = watched_home
    page, path = _page(home=home)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    previous, roots, folders = watcher.subscription, watcher.roots, set(watcher.entries)
    tier = home.home / "memory"
    assert {path.parent, tier} <= roots
    beside = write_page(db_uri=home.db_uri, owner_user_id="owner", project_id="alpha", session_id="start-12",
                        flow_agent="start_work", harness="claude_code", work_item_id="wi_12", kind="findings",
                        title="Clock test, beside", markdown="original").page_id
    _, gone_path = _page(home=home, kind="plan")
    checked = []
    check = library_watcher.check_page_file

    def observed_check(*, db_uri, page_id, notify, keep_unread):
        checked.append(page_id)
        return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    def refused(*_, **__):
        raise FileNotFoundError("No such file or directory")
        yield set()

    def subscribed(*_, **__):
        while True:
            yield set()

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)
    monkeypatch.setattr(library_watcher, "watch", refused)
    watcher.replaced_roots = {tier}
    watcher.refresh.clear()
    watcher._configure()

    assert (watcher.subscription, watcher.roots, set(watcher.entries)) == (previous, roots, folders)
    assert watcher.replaced_roots == {tier} and watcher.refresh.is_set()
    assert checked == []
    gone_path.parent.rename(home.home / "plan-away")
    monkeypatch.setattr(library_watcher, "watch", subscribed)
    watcher._configure()
    assert watcher.subscription is not previous and watcher.roots == roots
    assert checked == [beside] and page not in checked
    watcher.subscription.close()

    monkeypatch.setattr(library_watcher, "watch", refused)
    fresh = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    with pytest.raises(FileNotFoundError):
        fresh._configure()
    assert (fresh.subscription, fresh.roots) == (None, frozenset())


@pytest.mark.parametrize("replacement", [False, True])
def test_snapshot_and_older_events_never_stop_a_project_below_the_limit(watched_home, monkeypatch, replacement):
    home = watched_home
    page, path = _page(home=home)
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    folder = path.parent
    if replacement:
        watcher = _configured(home=home, monkeypatch=monkeypatch)
        watcher.replaced_roots.add(folder)
    else:
        watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)

    def subscribe(*_, **__):
        transient = folder / "scratch"
        transient.touch()
        first_batch = {(library_watcher.Change.added, str(transient))}
        transient.unlink()
        (folder / "permanent").touch()
        yield first_batch
        while True:
            yield set()

    monkeypatch.setattr(library_watcher, "watch", subscribe)
    watcher._configure()
    assert watcher.entries[folder] == {path.name, "permanent"}
    assert watcher.stops == {}
    assert _versions(home=home, page_id=page) == [(1,)]


def test_case_only_rename_matches_the_volume_and_leaves_distinct_files_alone(watched_home, monkeypatch):
    home = watched_home
    page, path = _page(home=home)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    alternate = path.with_name(path.name.upper())
    on_same_volume_name = alternate.exists()
    if on_same_volume_name:
        path.rename(alternate)
    alternate.write_text("outside edit")
    watcher._process(changes={(library_watcher.Change.modified, str(alternate))})
    assert len(_versions(home=home, page_id=page)) == (2 if on_same_volume_name else 1)
    if on_same_volume_name:
        alternate.write_text("later edit")
        watcher._process(changes={(library_watcher.Change.modified, str(alternate))})
        assert len(_versions(home=home, page_id=page)) == 3


def test_batch_keeps_latest_observed_body_and_only_notifies_for_a_state_change(watched_home, monkeypatch):
    home = watched_home
    page, path = _page(home=home)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    wakes = []
    monkeypatch.setattr(library_watcher.notifier_for(db_uri=home.db_uri), "publish_state_change", lambda: wakes.append(1))
    for body in ("first completed save", "second completed save"):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(body)
        temporary.replace(path)
    event = {(library_watcher.Change.modified, str(path))}
    watcher._process(changes=event)
    watcher._process(changes=event)
    assert get_page(db_uri=home.db_uri, owner_user_id="owner", page_id=page).body_markdown == "second completed save"
    assert _versions(home=home, page_id=page) == [(1,), (2,)]
    assert wakes == [1]
    path.write_bytes(b"\xff")
    watcher._process(changes=event)
    watcher._process(changes=event)
    assert wakes == [1, 1]
    path.write_text("second completed save")
    watcher._process(changes=event)
    assert wakes == [1, 1, 1]


def test_missing_notifications_recover_registered_edits_and_direct_counts(watched_home, monkeypatch):
    home = watched_home
    page, path = _page(home=home)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    assert watcher.entries[path.parent] == {path.name}
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    direct = path.parent / "checkout"
    direct.mkdir()
    (direct / "nested").write_text("ignored")
    path.write_text("missed native event")
    watcher._audit(now=1)
    assert watcher.entries[path.parent] == {path.name, "checkout"}
    assert _versions(home=home, page_id=page) == [(1,), (2,)]

    def unexpected_listing(*args, **kwargs):
        pytest.fail("An idle folder was enumerated")

    with monkeypatch.context() as quiet:
        quiet.setattr(library_watcher, "dir_scandir", unexpected_listing)
        watcher._audit(now=10)
    (path.parent / "another").touch()
    watcher._audit(now=31)
    assert watcher.stops[path.parent].status.entries == 3


def test_transient_open_retries_the_registered_file_and_terminal_refusals_stay_quiet(watched_home, monkeypatch):
    import errno

    home = watched_home
    page, path = _page(home=home)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    event = {(library_watcher.Change.modified, str(path))}
    path.write_text("recover when reopened")
    with monkeypatch.context() as busy:
        def exhausted(**_):
            raise OSError(errno.EMFILE, "temporarily out of handles")
        busy.setattr(library_watcher, "check_page_file", exhausted)
        watcher._process(changes=event)
        first = watcher.retry_files[path][1]
        watcher._process(changes=event)
        assert watcher.retry_files[path][1] > first
    watcher._process(changes=event)
    assert path not in watcher.retry_files
    assert _versions(home=home, page_id=page) == [(1,), (2,)]
    path.write_bytes(b"\xff")
    watcher._process(changes=event)
    assert path not in watcher.retry_files


def test_registration_wakes_only_its_store_and_skips_stopped_folders(watched_home, monkeypatch):
    home = watched_home
    _, path = _page(home=home)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    folder = path.parent.stat()
    watcher.stops[path.parent] = library_watcher.StoppedFolder(
        project_id="alpha", status=library_watcher.WatcherStopStatus(entries=10_001, largest_folder="findings"),
        identity=library_watcher.FolderIdentity(device=folder.st_dev, inode=folder.st_ino),
    )
    other = library_watcher.LibraryWatcher(db_uri="sqlite:///" + str(home.home / "other.db"))
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    monkeypatch.setitem(library_watcher._active, other.db_uri, other)
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=path)
    assert not watcher.refresh.is_set() and not other.refresh.is_set()
    library_watcher.refresh_watch_targets(db_uri=home.db_uri)
    assert watcher.refresh.is_set() and not other.refresh.is_set()


def test_idle_audit_has_a_bounded_fair_rotation(watched_home, monkeypatch):
    from collections import deque

    watcher = _configured(home=watched_home, monkeypatch=monkeypatch)
    folder = next(iter(watcher.roots))
    paths = [folder / f"registered-{n}" for n in range(1000)]
    watcher.audit_files = deque(paths)
    watcher.file_stamps.update(dict.fromkeys(paths))
    inspected = []

    def absent(*, folder, name):
        inspected.append(folder.path / name)
        return None

    monkeypatch.setattr(library_watcher, "child_stamp", absent)
    watcher._audit(now=1)
    assert inspected == paths[:32]
    watcher._audit(now=2)
    assert inspected == paths[:64]


def test_refused_root_does_not_reconfigure_other_live_watches(watched_home, monkeypatch):
    import errno
    from contextlib import contextmanager

    home = watched_home
    _, first = _page(home=home)
    second_page, second = _page(home=home, project="beta")
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    open_root = watcher._page_folder

    @contextmanager
    def open_available_folder(*, folder):
        if folder == first.parent:
            raise OSError(errno.EACCES, "folder is not readable")
        with open_root(folder=folder) as pinned:
            yield pinned

    with monkeypatch.context() as patch:
        patch.setattr(watcher, "_page_folder", open_available_folder)
        second.write_text("another live folder")
        for tick in (1, 2):
            watcher._audit(now=tick)
        assert watcher.unavailable_roots == {first.parent}
        assert not watcher.refresh.is_set()
        assert _versions(home=home, page_id=second_page) == [(1,), (2,)]
    watcher._audit(now=3)
    assert watcher.refresh.is_set()
    assert watcher.replaced_roots == {first.parent}


@pytest.mark.skipif(library_watcher.os.name == "nt", reason="a backslash is a POSIX filename character")
def test_configured_library_and_adopted_project_may_have_a_backslash(watched_home, factory_work_item_project, monkeypatch):
    from uuid import UUID
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.factory.write_path import write_transaction
    from cowork.models.project import Project

    home = watched_home
    configured = home.home / "library\\files"
    adopted = home.home / "adopted\\project"
    tier = adopted / ".anton" / "memory"
    tier.mkdir(parents=True)
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(configured))
    get_app_settings.cache_clear()
    with write_transaction(db_uri=home.db_uri) as session:
        project = session.get_one(Project, UUID(factory_work_item_project))
        project.path = str(adopted)
    page, default_path = _page(home=home)
    path = configured / default_path.relative_to(home.home / "library")
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    assert tier in watcher.roots and path.parent in watcher.roots
    path.write_text("ordinary page")
    slot = tier / "rules.md"
    slot.write_text("ordinary slot")
    watcher._process(changes={(library_watcher.Change.modified, str(path)), (library_watcher.Change.added, str(slot))})
    assert len(_versions(home=home, page_id=page)) == 2
    assert home.rows(sql="SELECT slot,version FROM factory_memory_slot_versions") == [("rules", 1)]


def test_discovery_reads_each_pages_project_and_waits_for_a_page_folder_gone_from_a_projects_own_folder(
    watched_home, factory_work_item_project, tmp_path,
):
    import shutil

    from tests.factory.conftest import _set_folder

    home = watched_home
    own = tmp_path / "Team notes"
    own.mkdir()
    _set_folder(db_uri=home.db_uri, project_id=factory_work_item_project, folder=own)
    store_page, store_path = _page(home=home)
    own_page, _ = _page(home=home, project=factory_work_item_project)
    ((relative,),) = home.rows(sql="SELECT path FROM library_pages WHERE page_id=?", parameters=(own_page,))
    own_path = own / relative
    assert own_path.read_text() == "original"
    # A git switch to a branch without the folder takes it away for a while.
    shutil.rmtree(own_path.parent)

    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    page_folders, _ = watcher._discover()

    assert watcher.pages == {store_path: store_page, own_path: own_page}
    assert page_folders == {store_path.parent}
    assert watcher.missing_page_folders == {own_path.parent}
    # The project with its own folder gets no kind folders in the store's Library folder.
    assert {folder.project_id for folder in watcher.folders.values()} == {"alpha", factory_work_item_project}
    assert [path for path, folder in watcher.folders.items() if folder.project_id == factory_work_item_project] == [
        own_path.parent,
    ]
    own_path.parent.mkdir()
    assert watcher._page_folder_exists(folder=own_path.parent)


def test_a_publish_into_a_projects_own_folder_wakes_the_watch_only_for_a_page_it_does_not_know(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A publish into a folder the watch already watches, for a page it
    already registered, leaves the watch as it is."""
    from tests.factory.conftest import _set_folder

    home = watched_home
    own = tmp_path / "Team notes"
    own.mkdir()
    _set_folder(db_uri=home.db_uri, project_id=factory_work_item_project, folder=own)
    own_page, _ = _page(home=home, project=factory_work_item_project)
    ((relative,),) = home.rows(sql="SELECT path FROM library_pages WHERE page_id=?", parameters=(own_page,))
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    assert watcher.pages[own / relative] == own_page

    watcher.refresh.clear()
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=own / relative)
    assert not watcher.refresh.is_set()
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=own / "findings" / "new.md")
    assert watcher.refresh.is_set()


@contextmanager
def _looping(watcher, configure):
    """Run the watcher's loop on a thread with ``configure`` as its configure pass, and no folder to watch."""
    watcher._configure = configure
    watcher._audit = lambda *, now: None
    watcher._missing_page_folder_found = lambda: False
    with patch.object(library_watcher, "watch_in_child"):
        thread = threading.Thread(target=watcher.run)
        thread.start()
        try:
            yield
        finally:
            watcher.stop()
            thread.join(10)


def _waited(watcher, refresh, *, timeout=5.0, stop=None):
    return library_watcher.wait_for_watch_targets(
        refresh=refresh, timeout=timeout, stop=stop if stop is not None else threading.Event(),
    )


def test_a_refresh_is_reached_by_the_next_pass_that_opens_its_watches(factory_home):
    """A refresh's wait ends once a configure pass that began after it ends with its watches open."""
    watcher = library_watcher.LibraryWatcher(db_uri=factory_home.db_uri)
    with patch.dict(library_watcher._active, {factory_home.db_uri: watcher}):
        with _looping(watcher, lambda: True):
            first = library_watcher.refresh_watch_targets(db_uri=factory_home.db_uri)
            assert first is not None and _waited(watcher, first)
            second = library_watcher.refresh_watch_targets(db_uri=factory_home.db_uri)
            assert second is not None and second.ticket == first.ticket + 1
            assert _waited(watcher, second)
            assert watcher.configured >= second.ticket


def test_a_pass_that_gives_up_on_a_gone_folder_does_not_reach_the_refresh(factory_home):
    """A configure pass that keeps the previous watches because a page folder went away (``_configure`` answers
    False, and asks for another pass) leaves the refresh waiting; the next pass, which opens its watches, reaches
    it."""
    watcher = library_watcher.LibraryWatcher(db_uri=factory_home.db_uri)
    script: list[str] = []
    next_pass_held, let_it_go = threading.Event(), threading.Event()

    def configure():
        step = script.pop(0) if script else "open"
        if step == "give up":
            watcher.refresh.set()
            return False
        if step == "hold":
            next_pass_held.set()
            assert let_it_go.wait(5)
        return True

    with patch.dict(library_watcher._active, {factory_home.db_uri: watcher}), _looping(watcher, configure):
        assert _waited(watcher, library_watcher.WatchRefresh(watcher=watcher, ticket=0))
        script.extend(["give up", "hold"])
        refresh = library_watcher.refresh_watch_targets(db_uri=factory_home.db_uri)
        assert refresh is not None
        assert next_pass_held.wait(5)
        assert watcher.configured < refresh.ticket
        assert not _waited(watcher, refresh, timeout=0.3)
        let_it_go.set()
        assert _waited(watcher, refresh)


def test_a_refresh_wait_ends_false_on_its_timeout_its_stop_or_the_watcher_s_end(factory_home):
    """The wait is bounded: it answers False when its time runs out, when its stop is set, and when the watcher's
    run ends, so a Save's run never waits on a watcher that is gone."""
    watcher = library_watcher.LibraryWatcher(db_uri=factory_home.db_uri)
    refresh = library_watcher.WatchRefresh(watcher=watcher, ticket=watcher.request_refresh())
    assert not _waited(watcher, refresh, timeout=0.2)
    stop = threading.Event()
    stop.set()
    assert not _waited(watcher, refresh, stop=stop)
    watcher.done.set()
    assert not _waited(watcher, refresh)


def test_no_watcher_answers_no_refresh(factory_home):
    """With no watcher running for the store, a refresh answers None, so a Save has nothing to wait for."""
    with patch.dict(library_watcher._active, {}, clear=True):
        assert library_watcher.refresh_watch_targets(db_uri=factory_home.db_uri) is None
