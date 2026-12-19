"""Watch each folder that holds a page in a project's own Library folder."""

import asyncio
import json
import logging
import os
import sys
import threading
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from cowork.common.structured_logging import make_formatter
from cowork.factory import library, library_actions, library_watcher
from cowork.factory import library_watch_runner
from cowork.factory.library_action_contracts import LibraryActionPage, LibraryActionRequest
from cowork.factory.models import FactoryProjectLibraryFolder, LibraryPageRow
from cowork.factory.write_path import write_transaction
from tests.factory.test_library_own_folder_files import _edit, _listed, _own_folder, _versions
from tests.factory.test_library_project_folder import LISTED, OWNER, _put, _row, _store_page
from tests.factory.test_library_watcher import _configured, _page, _running, _until

Change = library_watcher.Change


@pytest.mark.asyncio
async def test_an_outside_edit_to_a_nested_listed_file_adds_one_external_version(
    watched_home, factory_work_item_project, tmp_path,
):
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    page_id, file = _listed(
        db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path=LISTED, body=b"# Notes\n",
    )

    async with _running(home=home) as watcher:
        await _until(lambda: file.parent in watcher.roots)
        assert watcher.folders[file.parent].relative == "reports/Q4 review"
        _edit(file=file, body=b"# Notes\n\nA line from the user's editor.\n")
        await _until(lambda: len(_versions(home=home, page_id=page_id)) == 2, timeout=5)
    # The watcher's thread has ended. Its audit passes over the file again and finds nothing new.
    assert file in watcher.audit_files
    watcher._audit(now=1)

    assert _versions(home=home, page_id=page_id) == [(1, "external"), (2, "external")]
    assert library.get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == (
        "# Notes\n\nA line from the user's editor.\n"
    )
    assert file.read_bytes() == b"# Notes\n\nA line from the user's editor.\n"


def test_watcher_matches_path_spellings_that_refer_to_the_same_file(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Case and Unicode variants can identify the same file on some volumes.
    Only an event for the registered file should create an external version."""
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    old_id, _ = _listed(
        db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path="Findings/old.md", body=b"old",
    )
    agent_id = _store_page(db_uri=home.db_uri, project_id=factory_work_item_project)
    stored = _row(db_uri=home.db_uri, page_id=agent_id).path
    assert stored.startswith("findings/")
    nfc = unicodedata.normalize("NFC", "Café/Menü.md")
    menu_id, menu = _listed(db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path=nfc, body=b"m")
    (folder / "drafts").mkdir()
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    opened = []
    check = library_watcher.check_page_file

    def observed_check(*, db_uri, page_id, notify, keep_unread):
        opened.append(page_id)
        return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)

    agent_file = folder / stored
    agent_file.write_bytes(b"# Edited by the user\n")
    on_disk = folder / "Findings" / agent_file.name
    case_insensitive = on_disk.parent.samefile(agent_file.parent)
    watcher._process(changes={(Change.modified, os.fspath(on_disk))})
    if not case_insensitive:
        # Findings and findings are separate watched folders on this volume.
        assert opened == []
        assert _versions(home=home, page_id=agent_id) == [(1, "user")]
        watcher._process(changes={(Change.modified, os.fspath(agent_file))})
    assert opened == [agent_id]
    assert _versions(home=home, page_id=agent_id) == [(1, "user"), (2, "external")]

    menu.write_bytes(b"m, edited")
    reported = folder / unicodedata.normalize("NFD", "Café") / unicodedata.normalize("NFD", "Menü.md")
    normalization_insensitive = reported.exists()
    opened.clear()
    watcher._process(changes={(Change.modified, os.fspath(reported))})
    assert _versions(home=home, page_id=menu_id) == (
        [(1, "external"), (2, "external")] if normalization_insensitive else [(1, "external")]
    )

    opened.clear()
    (folder / "Findings" / "scratch.md").write_bytes(b"unregistered")
    (folder / "drafts" / "old.md").write_bytes(b"a folder no page is in")
    watcher._process(changes={
        (Change.modified, os.fspath(folder / "Findings" / "scratch.md")),
        (Change.modified, os.fspath(folder / "drafts" / "old.md")),
    })
    assert opened == []
    assert _versions(home=home, page_id=old_id) == [(1, "external")]
    assert {on_disk.parent, agent_file.parent} <= watcher.roots


def test_a_stop_past_the_entry_limit_in_one_subfolder_leaves_the_projects_other_folders_watched(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    big_id, big_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="notes/2026/a.md", body=b"a")
    small_id, small_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="notes/b.md", body=b"b")
    root_id, _ = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="README.md", body=b"# Readme\n")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    big = big_file.parent
    assert {big, small_file.parent, folder} <= watcher.roots
    assert (watcher.folders[folder].relative, watcher.folders[small_file.parent].relative) == (".", "notes")

    for name in ("x.png", "y.png"):
        (big / name).write_bytes(b"")
    watcher._process(changes={(Change.added, os.fspath(big / "x.png")), (Change.added, os.fspath(big / "y.png"))})

    stopped = library_watcher.WatcherStopStatus(entries=3, largest_folder="notes/2026")
    identity = library_watcher.FolderIdentity(device=big.stat().st_dev, inode=big.stat().st_ino)
    assert watcher.stops == {big: library_watcher.StoppedFolder(project_id=project, status=stopped, identity=identity)}
    assert library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project) == stopped
    assert home.rows(sql="""SELECT project_id, json_extract(data, '$.entries'), json_extract(data, '$.largest_folder')
                     FROM factory_events WHERE kind = 'library.watcher_stopped'""") == [(project, 3, "notes/2026")]
    assert watcher.refresh.is_set()
    watcher.refresh.clear()
    watcher._configure()
    assert big not in watcher.roots and {small_file.parent, folder} <= watcher.roots

    big_file.write_bytes(b"a, edited while stopped")
    small_file.write_bytes(b"b, edited")
    watcher._process(changes={
        (Change.modified, os.fspath(big_file)), (Change.modified, os.fspath(small_file)),
    })
    assert _versions(home=home, page_id=big_id) == [(1, "external")]
    assert _versions(home=home, page_id=small_id) == [(1, "external"), (2, "external")]
    assert _versions(home=home, page_id=root_id) == [(1, "external")]
    # A registered page published again into the stopped folder leaves the watch as it is.
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=big_file)
    assert not watcher.refresh.is_set()
    # A new page wakes the watch to register it, in the stopped folder as beside it.
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=big / "new.md")
    assert watcher.refresh.is_set()
    watcher.refresh.clear()
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=small_file.parent / "new.md")
    assert watcher.refresh.is_set()


def _stop_events(*, home) -> list[tuple[str, int]]:
    """Each ``library.watcher_stopped`` event's folder and count, oldest first."""
    return home.rows(sql="""SELECT json_extract(data, '$.largest_folder'), json_extract(data, '$.entries')
                     FROM factory_events WHERE kind = 'library.watcher_stopped' ORDER BY seq""")


def test_a_page_names_the_stop_of_its_own_folder_and_a_stop_at_the_top_names_dot(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Two folders of one project pass the limit: the Library folder's top,
    named ``.``, and ``inbox``, while ``notes`` stays watched. The list names
    the stop with the most entries. A page names the stop of the folder that
    holds it, so a page at the top names ``.``, and a page in ``notes`` names
    none."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    top_id, _ = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="README.md", body=b"# Readme\n")
    inbox_id, inbox_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="inbox/todo.md", body=b"t")
    notes_id, notes_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="notes/b.md", body=b"b")
    for name in ("x.png", "y.png", "z.png"):
        (inbox_file.parent / name).write_bytes(b"")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    watcher._configure()

    top = library_watcher.WatcherStopStatus(entries=3, largest_folder=".")
    inbox = library_watcher.WatcherStopStatus(entries=4, largest_folder="inbox")
    assert sorted(_stop_events(home=home)) == [(".", 3), ("inbox", 4)]
    assert notes_file.parent in watcher.roots and not {folder, inbox_file.parent} & watcher.roots

    def status(page_id=None):
        return library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project, page_id=page_id)

    assert status() == inbox
    assert (status(page_id=top_id), status(page_id=inbox_id), status(page_id=notes_id)) == (top, inbox, None)
    notes_file.write_bytes(b"b, edited")
    watcher._process(changes={(Change.modified, os.fspath(notes_file))})
    assert _versions(home=home, page_id=notes_id) == [(1, "external"), (2, "external")]


def test_a_stop_is_named_only_while_a_page_of_the_project_is_still_in_its_folder(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Once the last page in a stopped folder goes to Archived, the Library
    names that stop no more, and the discovery that finds it so tells the
    desktop to read the stops again. The folder's watch stays stopped for
    the run."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    inbox_id, inbox_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="inbox/todo.md", body=b"t")
    _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="notes/b.md", body=b"b")
    for name in ("x.png", "y.png"):
        (inbox_file.parent / name).write_bytes(b"")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    stopped = library_watcher.WatcherStopStatus(entries=3, largest_folder="inbox")
    assert library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project) == stopped

    library_actions.apply_action(db_uri=home.db_uri, owner=OWNER, request=LibraryActionRequest(
        request_id=uuid4(), project_id=project, action="trash",
        pages=[LibraryActionPage(page_id=inbox_id, head_version=1)],
    ))
    changes = []
    monkeypatch.setattr(library_watcher.notifier_for(db_uri=home.db_uri), "publish_state_change",
                        lambda: changes.append(1))
    watcher._configure()

    assert library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project) is None
    assert inbox_file.parent in watcher.stops and inbox_file.parent not in watcher.roots
    assert changes == [1]
    watcher._configure()
    assert changes == [1]


def test_a_store_kind_folders_stop_is_named_no_more_once_its_project_keeps_its_own_folder(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A project's ``findings`` folder in the store's Library folder stops.
    Then the user saves a folder of their own for the project, whose own
    ``findings`` is another folder, so the Library names no stop."""
    home = watched_home
    project = factory_work_item_project
    page_id = _store_page(db_uri=home.db_uri, project_id=project)
    store_folder = home.home / "library" / project / "findings"
    assert (store_folder / Path(_row(db_uri=home.db_uri, page_id=page_id).path).name).exists()
    for name in ("x.png", "y.png"):
        (store_folder / name).write_bytes(b"")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    stopped = library_watcher.WatcherStopStatus(entries=3, largest_folder="findings")
    assert library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project) == stopped

    _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    watcher._configure()

    assert library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project) is None
    assert library_watcher.watcher_status(
        db_uri=home.db_uri, owner=OWNER, project_id=project, page_id=page_id,
    ) is None


def test_a_page_published_into_a_stopped_folder_wakes_the_watcher_and_names_the_stop(
    watched_home, factory_work_item_project, monkeypatch,
):
    """A store project's ``findings`` folder stops, and an agent then
    publishes a second findings page into it. The publish wakes the watcher,
    whose discovery registers the page, watches the folder no more and stops
    it no second time, and tells the desktop to read the stops again. The new
    page then names its folder's stop, as the first one does."""
    home = watched_home
    project = factory_work_item_project
    first = _store_page(db_uri=home.db_uri, project_id=project)
    store_folder = home.home / "library" / project / "findings"
    for name in ("x.png", "y.png"):
        (store_folder / name).write_bytes(b"")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    watcher._configure()
    assert set(watcher.stops) == {store_folder} and store_folder not in watcher.roots

    def status(page_id):
        return library_watcher.watcher_status(db_uri=home.db_uri, owner=OWNER, project_id=project, page_id=page_id)

    stopped = library_watcher.WatcherStopStatus(entries=3, largest_folder="findings")
    watcher.refresh.clear()
    second = _store_page(db_uri=home.db_uri, project_id=project)
    assert watcher.refresh.is_set()
    assert (status(first), status(second)) == (stopped, None)
    changes = []
    monkeypatch.setattr(library_watcher.notifier_for(db_uri=home.db_uri), "publish_state_change",
                        lambda: changes.append(1))
    watcher.refresh.clear()
    watcher._configure()

    assert (status(first), status(second)) == (stopped, stopped)
    assert changes == [1]
    assert store_folder not in watcher.roots and _stop_events(home=home) == [("findings", 3)]


def test_two_stored_spellings_of_one_folder_stop_once_and_a_later_spelling_stays_stopped(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A listed ``Findings/old.md`` and an agent's page stored under
    ``findings/`` name one folder on APFS, and each spelling is a watched
    folder. Past the limit, that folder stops once, with one event, under
    both spellings. A page listed later under ``FINDINGS/`` finds the folder
    stopped. A page published under a fourth spelling wakes the watcher,
    whose discovery finds that spelling stopped too, with no second event,
    and published again it wakes nothing. On a volume that keeps case apart,
    each spelling is a folder of its own, and only the one past the limit
    stops."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    old_id, old = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="Findings/old.md", body=b"o")
    agent_id = _store_page(db_uri=home.db_uri, project_id=project)
    agent = folder / _row(db_uri=home.db_uri, page_id=agent_id).path
    case_insensitive = agent.parent.samefile(old.parent)
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    assert {old.parent, agent.parent} <= watcher.roots and watcher.stops == {}

    for name in ("x.png", "y.png"):
        (old.parent / name).write_bytes(b"")
    watcher._process(changes={(Change.added, os.fspath(old.parent / name)) for name in ("x.png", "y.png")})

    # Either spelling may stop first, and the other then shares its stop.
    ((stopped_as, entries),) = events = _stop_events(home=home)
    assert stopped_as in ({"Findings", "findings"} if case_insensitive else {"Findings"})
    assert entries == (4 if case_insensitive else 3)
    assert set(watcher.stops) == ({old.parent, agent.parent} if case_insensitive else {old.parent})
    assert len({id(stop) for stop in watcher.stops.values()}) == 1
    later_id, later = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="FINDINGS/new.md", body=b"n")
    watcher.refresh.clear()
    watcher._configure()
    assert _stop_events(home=home) == events
    assert (later.parent in watcher.stops, later.parent in watcher.roots) == (case_insensitive, not case_insensitive)
    assert library_watcher.watcher_status(
        db_uri=home.db_uri, owner=OWNER, project_id=project, page_id=later_id,
    ) == (watcher.stops[old.parent].status if case_insensitive else None)
    _, fourth = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="fINDINGS/next.md", body=b"x")
    watcher.refresh.clear()
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=fourth)
    assert watcher.refresh.is_set()
    watcher.refresh.clear()
    watcher._configure()
    assert _stop_events(home=home) == events
    assert (fourth.parent in watcher.stops, fourth.parent in watcher.roots) == (case_insensitive, not case_insensitive)
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=fourth)
    assert not watcher.refresh.is_set()
    assert _versions(home=home, page_id=old_id) == [(1, "external")]


def test_two_folders_that_share_a_key_but_not_a_folder_keep_their_own_events(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """On a volume that keeps case apart, ``Notes/`` and ``notes/`` are two
    folders with one ``path_key``. A key that folds ``drafts-b`` into
    ``drafts-a`` stands in for that on any volume. An event in one folder
    never changes the other's entries, opens its page of the same name, or
    marks it replaced, and a stop of one leaves the other watched."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="drafts-a/same.md", body=b"a")
    b_id, b_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="drafts-b/same.md", body=b"b")
    key = library_watcher._path_key
    monkeypatch.setattr(library_watcher, "_path_key", lambda *, path: key(path=Path(
        os.fspath(path).replace("drafts-b", "drafts-a"),
    )))
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    a, b = folder / "drafts-a", b_file.parent
    assert {a, b} <= watcher.roots
    opened = []
    check = library_watcher.check_page_file

    def observed_check(*, db_uri, page_id, notify, keep_unread):
        opened.append(page_id)
        return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)
    (b / "new.md").write_bytes(b"")
    b_file.write_bytes(b"b, edited")
    watcher._process(changes={(Change.added, os.fspath(b / "new.md")), (Change.modified, os.fspath(b_file))})

    assert (watcher.entries[a], watcher.entries[b]) == ({"same.md"}, {"same.md", "new.md"})
    assert opened == [b_id]
    watcher._process(changes={(Change.deleted, os.fspath(b))})
    assert watcher.replaced_roots == {b}

    # Past the limit, ``drafts-a`` stops alone: ``drafts-b`` shares its key, not its folder.
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    for name in ("x.png", "y.png"):
        (a / name).write_bytes(b"")
    watcher._process(changes={(Change.added, os.fspath(a / name)) for name in ("x.png", "y.png")})
    watcher._configure()
    assert (set(watcher.stops), b in watcher.roots, _stop_events(home=home)) == ({a}, True, [("drafts-a", 3)])


def test_a_folder_under_another_name_with_a_stopped_folders_identity_keeps_its_own_watch(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """``drafts-a`` stops past the limit. A page is then listed in
    ``drafts-c``, a folder under another name that its volume gives
    ``drafts-a``'s device and inode, as ext4 can reuse an inode after a git
    switch. A stop matches only another spelling of its own folder, so
    ``drafts-c`` is watched on its own, and an edit there adds a version."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    _, a_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="drafts-a/same.md", body=b"a")
    for name in ("x.png", "y.png"):
        (a_file.parent / name).write_bytes(b"")
    monkeypatch.setattr(library_watcher, "LIBRARY_WATCH_ENTRY_LIMIT", 2)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    monkeypatch.setitem(library_watcher._active, home.db_uri, watcher)
    assert set(watcher.stops) == {a_file.parent}

    c_id, c_file = _listed(db_uri=home.db_uri, project_id=project, folder=folder, path="drafts-c/same.md", body=b"c")
    c = c_file.parent
    reused = watcher.stops[a_file.parent].identity
    own = library_watcher.FolderIdentity(device=c.stat().st_dev, inode=c.stat().st_ino)
    identity = library_watcher._folder_identity
    monkeypatch.setattr(library_watcher, "_folder_identity", lambda *, folder: (
        reused if identity(folder=folder) == own else identity(folder=folder)
    ))
    watcher._configure()

    assert c in watcher.roots and c not in watcher.stops
    assert _stop_events(home=home) == [("drafts-a", 3)]
    assert library_watcher.watcher_status(
        db_uri=home.db_uri, owner=OWNER, project_id=project, page_id=c_id,
    ) is None
    c_file.write_bytes(b"c, edited")
    watcher._process(changes={(Change.modified, os.fspath(c_file))})
    assert _versions(home=home, page_id=c_id) == [(1, "external"), (2, "external")]


def test_the_watcher_warns_of_pages_no_library_folder_holds_once_for_each_count(
    watched_home, factory_work_item_project, tmp_path, caplog,
):
    """A delete of a project takes its own folder's row, so its listed pages
    fit no Library folder. Each discovery leaves them out, and the watcher
    logs one warning with their count, again only when that count changes.
    The JSON log keeps the count."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    pages = [_listed(db_uri=home.db_uri, project_id=project, folder=folder, path=f"{name}.md", body=b"x")[0]
             for name in ("a", "b")]
    with write_transaction(db_uri=home.db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(project)))
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        watcher._discover()
        watcher._discover()
        with write_transaction(db_uri=home.db_uri) as session:
            page = session.get(LibraryPageRow, pages[0])
            page.trashed_at = datetime.now(UTC)
            session.add(page)
        watcher._discover()
        watcher._discover()

    lines = [json.loads(make_formatter().format(record)) for record in caplog.records
             if getattr(record, "event", None) == "factory_library_watch_unplaced"]
    assert [line.get("count") for line in lines] == [2, 1]


def test_a_missing_own_folder_is_checked_once_and_its_page_folders_wait_for_it(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A project's own Library folder on a drive the user unplugged takes
    every page folder in it away. The check for a returned folder then opens
    none of them until the Library folder itself is back."""
    home = watched_home
    project = factory_work_item_project
    folder = _own_folder(db_uri=home.db_uri, project_id=project, tmp_path=tmp_path)
    files = [_listed(db_uri=home.db_uri, project_id=project, folder=folder, path=f"{name}/x.md", body=b"x")[1]
             for name in ("a", "b", "c")]
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    away = tmp_path / "unplugged"
    folder.rename(away)
    watcher._discover()
    assert watcher.missing_page_folders == {file.parent for file in files}
    opened = []
    exists = watcher._page_folder_exists

    def observed_exists(*, folder):
        opened.append(folder)
        return exists(folder=folder)

    monkeypatch.setattr(watcher, "_page_folder_exists", observed_exists)
    assert not watcher._missing_page_folder_found()
    assert opened == []
    folder.mkdir()
    assert not watcher._missing_page_folder_found()
    assert sorted(opened) == [file.parent for file in files]
    folder.rmdir()
    away.rename(folder)
    assert watcher._missing_page_folder_found()


def _recorded(*, monkeypatch):
    """Stand in for the native watch, and record the paths each subscription names and whether it takes
    what is below them."""
    opened = []

    def subscription(*paths, recursive, **_):
        opened.append((paths, recursive))
        while True:
            yield set()

    monkeypatch.setattr(library_watcher, "watch", subscription)
    return opened


@pytest.mark.parametrize("macos", [True, False])
def test_macos_names_each_library_folder_once_and_other_systems_each_page_folder(
    watched_home, factory_work_item_project, tmp_path, monkeypatch, macos,
):
    """macOS starts its event stream again for each path a watch names, so
    there the watch names the project's own Library folder, the store's and
    the memory tier once each, with what is below them. Linux and Windows
    keep one watch for each folder that holds a page, without recursion."""
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    for path in ("top.md", LISTED, "notes/2026/12/deep.md"):
        _listed(db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path=path, body=b"listed")
    _, stored = _page(home=home)
    tier = home.home / "memory"
    monkeypatch.setattr(library_watcher, "_MACOS", macos)
    opened = _recorded(monkeypatch=monkeypatch)

    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    watcher._configure()

    own = {folder, (folder / LISTED).parent, folder / "notes" / "2026" / "12"}
    assert own | {stored.parent, tier} <= watcher.roots
    if macos:
        assert opened == [(tuple(sorted({folder, home.home / "library", tier})), True)]
    else:
        assert opened == [(tuple(sorted(watcher.roots)), False)]
    assert watcher.watched == opened[0][0]


@pytest.mark.parametrize("macos", [True, False])
def test_on_macos_a_watched_path_inside_another_is_left_out(watched_home, tmp_path, monkeypatch, macos):
    """A memory tier inside a project's own Library folder, and a project's
    own Library folder inside another's, are already covered there."""
    outer = library._own_folder(folder=tmp_path / "notes")
    inner = library._own_folder(folder=tmp_path / "notes" / "team")
    tier = tmp_path / "notes" / "work" / ".anton" / "memory"
    watcher = library_watcher.LibraryWatcher(db_uri=watched_home.db_uri)
    watcher.folders = {
        tmp_path / "notes" / "a": library.WatchedFolder(project_id="p1", folder=outer.below("a"), relative="a"),
        tmp_path / "notes" / "team" / "b": library.WatchedFolder(project_id="p2", folder=inner.below("b"), relative="b"),
    }
    roots = frozenset({*watcher.folders, tier})
    monkeypatch.setattr(library_watcher, "_MACOS", macos)

    assert watcher._watch_paths(roots=roots) == ((tmp_path / "notes",) if macos else tuple(sorted(roots)))


@pytest.mark.parametrize(("macos", "subscriptions"), [(True, 1), (False, 2)])
def test_a_new_page_folder_in_a_watched_library_folder_opens_a_new_subscription_only_off_macos(
    watched_home, factory_work_item_project, tmp_path, monkeypatch, macos, subscriptions,
):
    """On macOS the open subscription already covers a folder that gets its
    first page, so nothing opens again. The folder is listed, its page is
    checked, and an event for the page is acted on, as on the other systems."""
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    _listed(db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path="top.md", body=b"top")
    monkeypatch.setattr(library_watcher, "_MACOS", macos)
    opened = _recorded(monkeypatch=monkeypatch)
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    watcher._configure()
    assert len(opened) == 1

    page_id, file = _listed(
        db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path="notes/2026/new.md", body=b"new",
    )
    watcher._configure()

    assert len(opened) == subscriptions
    assert file.parent in watcher.roots and watcher.entries[file.parent] == {"new.md"}
    assert file in watcher.file_stamps
    _edit(file=file, body=b"new, and edited outside")
    watcher._process(changes={(Change.modified, str(file))})
    assert _versions(home=home, page_id=page_id) == [(1, "external"), (2, "external")]


def test_on_macos_a_page_folder_gone_after_the_discovery_is_checked_until_it_returns(watched_home, monkeypatch):
    """A git switch can take a page folder away after the discovery finds
    it. Its Library folder is already watched, so no subscription opens and
    every other watch stays. The folder reads as unavailable until the
    audit finds it back, and its page is checked then."""
    home = watched_home
    _, path = _page(home=home)
    monkeypatch.setattr(library_watcher, "_MACOS", True)
    opened = _recorded(monkeypatch=monkeypatch)
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    watcher._configure()
    gone, gone_path = _page(home=home, kind="plan")
    away = home.home / "plan-away"
    discover = watcher._discover
    checked = []
    check = library_watcher.check_page_file

    def observed_check(*, db_uri, page_id, notify, keep_unread):
        checked.append(page_id)
        return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    def discover_then_switch():
        found = discover()
        gone_path.parent.rename(away)
        return found

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)
    monkeypatch.setattr(watcher, "_discover", discover_then_switch)
    watcher._configure()

    assert len(opened) == 1
    assert {path.parent, home.home / "memory", gone_path.parent} <= watcher.roots
    assert path.parent in watcher.entries and watcher.unavailable_roots == {gone_path.parent}
    assert gone not in checked
    monkeypatch.setattr(watcher, "_discover", discover)
    away.rename(gone_path.parent)
    watcher._audit(now=1)
    assert watcher.replaced_roots == {gone_path.parent} and watcher.refresh.is_set()
    watcher._configure()
    assert gone_path.parent not in watcher.unavailable_roots and gone_path.parent in watcher.entries
    assert gone in checked


def test_events_below_a_library_folder_but_outside_its_page_folders_cost_no_read(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A watch that takes everything below a Library folder also reports a
    checkout copied anywhere in it. Each such event is dropped by its path:
    no page is checked, no file or folder is looked at, no count moves and
    the watch isn't configured again. An unregistered file directly in a
    page folder still counts as one of its entries."""
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    _, file = _listed(
        db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, path="notes/page.md", body=b"page",
    )
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    watcher.refresh.clear()
    entries = {root: set(names) for root, names in watcher.entries.items()}
    looked = []
    monkeypatch.setattr(library_watcher, "check_page_file", lambda **_: pytest.fail("checked a page"))
    monkeypatch.setattr(library_watcher, "child_stamp", lambda **kwargs: looked.append(kwargs["name"]))
    copied = [
        folder / "checkout" / "README.md",
        folder / "checkout" / "src" / "page.md",
        folder / "notes" / "node_modules" / "package" / "index.js",
        folder / "notes" / "copied" / "page.md",
        folder / ".git" / "index.lock",
    ]

    watcher._process(changes={(change, str(path)) for path in copied for change in (Change.added, Change.modified)})

    assert looked == [] and watcher.entries == entries and not watcher.refresh.is_set()
    watcher._process(changes={(Change.added, str(folder / "notes" / "copied"))})
    assert watcher.entries[file.parent] == {"page.md", "copied"} and looked == []


def _never_answers(*, monkeypatch):
    """Open each watch in a helper process that never writes a line, as one
    that is still waiting for the system to start its watch."""
    command = library_watch_runner.ChildCommand(
        argv=[sys.executable, "-I", "-c", "import time; time.sleep(120)"], environment={},
    )
    monkeypatch.setattr(library_watch_runner, "child_command", lambda: command)
    monkeypatch.setattr(library_watcher, "watch", library_watch_runner.watch_in_child)


def test_stop_ends_a_worker_that_waits_for_its_helper(watched_home, monkeypatch, caplog):
    """The sidecar's shutdown never waits for a helper that is still opening
    its watch, and the watch it ends is logged as no failure."""
    home = watched_home
    caplog.set_level(logging.WARNING, logger=library_watcher.__name__)
    _page(home=home)
    _never_answers(monkeypatch=monkeypatch)
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    worker = threading.Thread(target=watcher.run)
    worker.start()
    try:
        deadline = time.monotonic() + 20
        while not watcher.helpers and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(watcher.helpers) == 1 and worker.is_alive()
    finally:
        watcher.stop()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert all(helper.ended for helper in watcher.helpers)
    assert [record.getMessage() for record in caplog.records] == []


def test_a_helper_opened_after_the_stop_ends_at_once(watched_home, monkeypatch):
    """The stop can come between the worker's last look at it and the
    helper's start. That helper is ended where it starts, so the worker
    doesn't wait for it."""
    home = watched_home
    _page(home=home)
    _never_answers(monkeypatch=monkeypatch)
    watcher = library_watcher.LibraryWatcher(db_uri=home.db_uri)
    watcher.stop()

    with pytest.raises(RuntimeError):
        watcher._configure()

    assert len(watcher.helpers) == 1 and all(helper.ended for helper in watcher.helpers)
    assert watcher.subscription is None


#: A notes folder's shape: 1,500 folders that hold a page, three levels down.
PAGE_FOLDERS = 1_500


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS starts its event stream again for each watched path")
@pytest.mark.asyncio
async def test_a_large_library_folders_watch_opens_without_holding_the_event_loop(
    watched_home, factory_work_item_project, tmp_path,
):
    """With one watch for each of 1,500 page folders, opened in the sidecar's
    own interpreter, the event loop waited for minutes and answered no
    request. The watch now opens in seconds, and the loop never waits a
    second for it."""
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    paths = [f"a{index % 20:02d}/b{index % 350:03d}/c{index:05d}/page.md" for index in range(PAGE_FOLDERS)]
    for path in paths:
        _put(folder=folder, path=path, body=b"# page\n")
    with write_transaction(db_uri=home.db_uri) as session:
        for path in paths:
            library.list_folder_file_in_transaction(
                session=session, owner_user_id=OWNER, project_id=factory_work_item_project, path=path, kind="source",
                title="Listed", body=b"# page\n", changed_at=datetime(2026, 12, 4, 9, 30, tzinfo=UTC),
                at=datetime.now(UTC),
            )
    longest = 0.0

    async def beat():
        nonlocal longest
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            longest = max(longest, now - last)
            last = now

    heartbeat = asyncio.create_task(beat())
    started = time.monotonic()
    try:
        async with _running(home=home) as watcher:
            await _until(lambda: len(watcher.entries) >= PAGE_FOLDERS, timeout=60)
            opened = time.monotonic() - started
    finally:
        heartbeat.cancel()

    assert longest < 1.0, f"the event loop waited {longest:.1f} s"
    assert opened < 60, f"the watch took {opened:.1f} s to open"
